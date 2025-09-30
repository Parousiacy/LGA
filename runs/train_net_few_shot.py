#!/usr/bin/env python3
# Copyright (C) Alibaba Group Holding Limited. 

"""Train a video classification model."""
import numpy as np
import pprint
import torch
import torch.nn.functional as F
import math
import os
import oss2 as oss
import torch.nn as nn
import json
import models.utils.losses as losses
import models.utils.optimizer as optim
import utils.checkpoint as cu
import utils.distributed as du
import utils.logging as logging
import utils.metrics as metrics
import utils.misc as misc
import utils.bucket as bu
from utils.meters import TrainMeter, ValMeter
from ipdb import set_trace
from models.base.builder import build_model
from datasets.base.builder import build_loader, shuffle_dataset
from utils.misc import get_num_gpus
from datasets.utils.mixup import Mixup

logger = logging.get_logger(__name__)


def train_epoch(
    train_loader, model, model_ema, optimizer, train_meter, cur_epoch, mixup_fn, cfg, writer=None, val_meter=None, val_loader=None
):
    """
    Perform the video training for one epoch.
    Args:
        train_loader (loader): video training loader.
        model (model): the video model to train.
        optimizer (optim): the optimizer to perform optimization on the model's
            parameters.
        train_meter (TrainMeter): training meters to log the training performance.
        cur_epoch (int): current epoch of training.
        cfg (CfgNode): configs. Details can be found in
            slowfast/config/defaults.py
        writer (TensorboardWriter, optional): TensorboardWriter object
            to writer Tensorboard log.
    """
    # Enable train mode.
    model.train()
    norm_train = False
    top1_prec_max = 0
    for module in model.modules():
        if isinstance(module, (nn.BatchNorm3d, nn.LayerNorm)) and module.training:
            norm_train = True
    logger.info(f"Norm training: {norm_train}")
    train_meter.iter_tic()
    data_size = len(train_loader)

    data_size = cfg.SOLVER.STEPS_ITER     
    for cur_iter, task_dict in enumerate(train_loader):
        
        '''['support_set', 'support_labels', 'target_set', 'target_labels', 'real_target_labels', 'batch_class_list', "real_support_labels"]'''
        if cur_iter >= cfg.TRAIN.NUM_TRAIN_TASKS:
                break
        # Save a checkpoint.
        cur_epoch = cur_iter//cfg.SOLVER.STEPS_ITER
        # if (cur_iter + 1) % cfg.TRAIN.VAL_FRE_ITER == 0 and cur_iter>=200:   # 
        if (cur_iter + 1) % cfg.TRAIN.VAL_FRE_ITER == 0:   # 
            
            if cfg.OSS.ENABLE:
                model_bucket_name = cfg.OSS.CHECKPOINT_OUTPUT_PATH.split('/')[2]
                model_bucket = bu.initialize_bucket(cfg.OSS.KEY, cfg.OSS.SECRET, cfg.OSS.ENDPOINT, model_bucket_name)
            else:
                model_bucket = None
            cur_epoch_save = cur_iter//cfg.TRAIN.VAL_FRE_ITER
            # cu.save_checkpoint(cfg.OUTPUT_DIR, model, model_ema, optimizer, str(cur_epoch_save+cfg.TRAIN.NUM_FOLDS-1), cfg, model_bucket)
            
            val_meter.set_model_ema_enabled(False)
            top1_prec = eval_epoch(val_loader, model, val_meter, cur_epoch_save+cfg.TRAIN.NUM_FOLDS-1, cfg, writer)

            if model_ema is not None:
                val_meter.set_model_ema_enabled(True)
                top1_prec = eval_epoch(val_loader, model_ema.module, val_meter, cur_epoch_save+cfg.TRAIN.NUM_FOLDS-1, cfg, writer)

            if top1_prec > top1_prec_max:
                cu.save_checkpoint(cfg.OUTPUT_DIR, model, model_ema, optimizer, cur_epoch_save+cfg.TRAIN.NUM_FOLDS-1, top1_prec_max, top1_prec, cfg, model_bucket) # save the best model
                top1_prec_max = top1_prec #update top1_prec_max for next epoch
            
            model.train()

        if misc.get_num_gpus(cfg):
            for k in task_dict.keys():
                task_dict[k] = task_dict[k][0].cuda(non_blocking=True)
            

        if mixup_fn is not None:
            inputs, labels["supervised_mixup"] = mixup_fn(inputs, labels["supervised"])


        # Update the learning rate.
        lr = optim.get_epoch_lr(cur_epoch + cfg.TRAIN.NUM_FOLDS * float(cur_iter) / data_size, cfg)
        optim.set_lr(optimizer, lr)

        if cfg.DETECTION.ENABLE:
            # Compute the predictions.
            preds = model(inputs, meta["boxes"])

        else:
            model_dict = model(task_dict)

        target_logits = model_dict['logits']



        # Loss Design 
        # (1) Cross_entropy loss
        loss =  F.cross_entropy(model_dict["logits"], task_dict["target_labels"].long()) /cfg.TRAIN.BATCH_SIZE
        # (2) Classification aux loss
        if hasattr(cfg.TRAIN, "USE_CLASSIFICATION") and cfg.TRAIN.USE_CLASSIFICATION:
            loss +=  cfg.TRAIN.USE_CLASSIFICATION_VALUE * F.cross_entropy(model_dict["class_logits"], torch.cat([task_dict["real_support_labels"], task_dict["real_target_labels"]], 0).long()) /cfg.TRAIN.BATCH_SIZE
        
        # print(loss)
        if "support_pre_text" in model_dict.keys() and model_dict["support_pre_text"] is not None:
            loss += 0.2*F.cross_entropy(model_dict["support_pre_text"], task_dict['support_labels'].long()) /cfg.TRAIN.BATCH_SIZE
            # print(F.cross_entropy(model_dict["support_pre_text"], task_dict['support_labels'].long()) /cfg.TRAIN.BATCH_SIZE)
        if "target_pre_text" in model_dict.keys() and model_dict["target_pre_text"] is not None:
            loss += 0.2*F.cross_entropy(model_dict["target_pre_text"], task_dict['target_labels'].long()) /cfg.TRAIN.BATCH_SIZE
            # print(F.cross_entropy(model_dict["target_pre_text"], task_dict['target_labels'].long()) /cfg.TRAIN.BATCH_SIZE)
        
        # CONTRASTIVE LOSS
        if "logits_s2q" in model_dict.keys() and model_dict["logits_s2q"] is not None:
            loss += cfg.TRAIN.USE_CONTRASTIVE_COFF * F.cross_entropy(model_dict["logits_s2q"], task_dict["target_labels"].long()) /cfg.TRAIN.BATCH_SIZE
        if "logits_q2s" in model_dict.keys() and model_dict["logits_q2s"] is not None:
            loss += cfg.TRAIN.USE_CONTRASTIVE_COFF * F.cross_entropy(model_dict["logits_q2s"], task_dict["target_labels"].long()) /cfg.TRAIN.BATCH_SIZE

        # cfg.TRAIN.SIMI_COFF = 0.25
        # print("loss",loss)
        if "visual_token_logits" in model_dict.keys() and model_dict["visual_token_logits"] is not None:
            # print(model_dict["visual_token_logits"])
            loss += 1.0 * model_dict["visual_token_logits"] /cfg.TRAIN.BATCH_SIZE
        if "temporal_token_logits" in model_dict.keys() and model_dict["temporal_token_logits"] is not None:
            # print(model_dict["temporal_token_logits"])
            loss += 1.0 * model_dict["temporal_token_logits"] /cfg.TRAIN.BATCH_SIZE
            
        # clip text superivsed loss
        # print(loss , F.cross_entropy(model_dict["support_logits"], torch.arange(5).long().to(model_dict["support_logits"].device)) + F.cross_entropy(model_dict["target_logits"], task_dict["target_labels"].long()))
        # loss = loss + model_dict["clip_loss"] /cfg.TRAIN.BATCH_SIZE

        # Mask Loss
        # print(loss ,(F.cross_entropy(model_dict["support_logits"], torch.arange(5).long().to(model_dict["support_logits"].device)) + F.cross_entropy(model_dict["target_logits"], task_dict["target_labels"].long())))
        # loss = loss + 0.2*(F.cross_entropy(model_dict["support_logits"], torch.arange(5).long().to(model_dict["support_logits"].device)) + F.cross_entropy(model_dict["target_logits"], task_dict["target_labels"].long())) /cfg.TRAIN.BATCH_SIZE
       
        # check Nan Loss.
        if math.isnan(loss):
            # logger.info(f"logits: {model_dict}")
            loss.backward(retain_graph=False)
            optimizer.zero_grad()
            continue

        

        loss = loss / cfg.TRAIN.BATCH_SIZE_PER_TASK  # 梯度累积
        # print(loss)
        
        if hasattr(cfg.TRAIN,"CLIP_GRAD_NORM") and cfg.TRAIN.CLIP_GRAD_NORM:
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=cfg.TRAIN.CLIP_GRAD_NORM)

        # check Nan Grad. Debug Only.
        # for name, param in model.named_parameters():
            # if param.requires_grad:
        #         print(name)
            # if param.grad is None:
            #     print(f"Parameter {name} did not receive any gradient")

        loss.backward(retain_graph=False)
        # optimize
        if ((cur_iter + 1) % cfg.TRAIN.BATCH_SIZE_PER_TASK == 0): # 梯度累积 回传优化
            # loss.backward(retain_graph=False)
            optimizer.step() 
            optimizer.zero_grad()
        # self.scheduler.step()


        if hasattr(cfg, "MULTI_MODAL") and\
            cfg.PRETRAIN.PROTOTYPE.ENABLE and\
            cur_epoch < cfg.PRETRAIN.PROTOTYPE.FREEZE_EPOCHS:
            for name, p in model.named_parameters():
                if "prototypes" in name:
                    p.grad = None
        # Update the parameters.
        # optimizer.step()
        if model_ema is not None:
            model_ema.update(model)

        if cfg.DETECTION.ENABLE or cfg.PRETRAIN.ENABLE:
            if misc.get_num_gpus(cfg) > 1:
                loss = du.all_reduce([loss])[0]
            loss = loss.item()

            train_meter.iter_toc()
            # Update and log stats.
            train_meter.update_stats(
                None, None, loss, lr, inputs["video"].shape[0] if isinstance(inputs, dict) else inputs.shape[0]
            )
            # write to tensorboard format if available.
            if writer is not None:
                writer.add_scalars(
                    {"Train/loss": loss, "Train/lr": lr},
                    global_step=data_size * cur_epoch + cur_iter,
                )
            if cfg.PRETRAIN.ENABLE:
                train_meter.update_custom_stats(loss_in_parts)

        else:
            top1_err, top5_err = None, None
            if isinstance(task_dict['target_labels'], dict):
                top1_err_all = {}
                top5_err_all = {}
                num_topks_correct, b = metrics.joint_topks_correct(preds, labels["supervised"], (1, 5))
                for k, v in num_topks_correct.items():
                    # Compute the errors.
                    top1_err_split, top5_err_split = [
                        (1.0 - x / b) * 100.0 for x in v
                    ]

                    # Gather all the predictions across all the devices.
                    if misc.get_num_gpus(cfg) > 1:
                        top1_err_split, top5_err_split = du.all_reduce(
                            [top1_err_split, top5_err_split]
                        )

                    # Copy the stats from GPU to CPU (sync point).
                    top1_err_split, top5_err_split = (
                        top1_err_split.item(),
                        top5_err_split.item(),
                    )
                    if "joint" not in k:
                        top1_err_all["top1_err_"+k] = top1_err_split
                        top5_err_all["top5_err_"+k] = top5_err_split
                    else:
                        top1_err = top1_err_split
                        top5_err = top5_err_split
                if misc.get_num_gpus(cfg) > 1:
                    loss = du.all_reduce([loss])[0].item()
                    for k, v in loss_in_parts.items():
                        loss_in_parts[k] = du.all_reduce([v])[0].item()
                else:
                    loss = loss.item()
                    for k, v in loss_in_parts.items():
                        loss_in_parts[k] = v.item()
                train_meter.update_custom_stats(loss_in_parts)
                train_meter.update_custom_stats(top1_err_all)
                train_meter.update_custom_stats(top5_err_all)
            else:
                # Compute the errors.
                preds = target_logits
                num_topks_correct = metrics.topks_correct(preds, task_dict['target_labels'], (1, 5))
                top1_err, top5_err = [
                    (1.0 - x / preds.size(0)) * 100.0 for x in num_topks_correct
                ]

                # Gather all the predictions across all the devices.
                if misc.get_num_gpus(cfg) > 1:
                    loss, top1_err, top5_err = du.all_reduce(
                        [loss, top1_err, top5_err]
                    )

                # Copy the stats from GPU to CPU (sync point).
                loss, top1_err, top5_err = (
                    loss.item(),
                    top1_err.item(),
                    top5_err.item(),
                )

            train_meter.iter_toc()
            # Update and log stats.
            train_meter.update_stats(
                top1_err,
                top5_err,
                loss,
                lr,
                train_loader.batch_size
                * max(
                    misc.get_num_gpus(cfg), 1
                ),  # If running  on CPU (cfg.NUM_GPUS == 1), use 1 to represent 1 CPU.
            )
            
            # write to tensorboard format if available.
            if writer is not None:
                writer.add_scalars(
                    {
                        "Train/loss": loss,
                        "Train/lr": lr,
                        "Train/Top1_err": top1_err,
                        "Train/Top5_err": top5_err,
                    },
                    global_step=data_size * cur_epoch + cur_iter,
                )

        train_meter.log_iter_stats(cur_epoch, cur_iter)
        train_meter.iter_tic()

    # Log epoch stats.
    train_meter.log_epoch_stats(cur_epoch+cfg.TRAIN.NUM_FOLDS-1)
    train_meter.reset()


@torch.no_grad()
def eval_epoch(val_loader, model, val_meter, cur_epoch, cfg, writer=None):
    """
    Evaluate the model on the val set.
    Args:
        val_loader (loader): data loader to provide validation data.
        model (model): model to evaluate the performance.
        val_meter (ValMeter): meter instance to record and calculate the metrics.
        cur_epoch (int): number of the current epoch of training.
        cfg (CfgNode): configs. Details can be found in
            slowfast/config/defaults.py
        writer (TensorboardWriter, optional): TensorboardWriter object
            to writer Tensorboard log.
    """

    # Evaluation mode enabled. The running stats would not be updated.
    model.eval()
    set_ramdom_seed(cfg.RANDOM_SEED) #重置随机数
    val_meter.iter_tic()
    #--------------------------------test-----------------------------------
    top1_per_class = {}
    num_per_class = {}
    #--------------------------------test-----------------------------------
    for cur_iter, task_dict in enumerate(val_loader):
        if cur_iter >= cfg.TRAIN.NUM_EVAL_TASKS:
            break
        if misc.get_num_gpus(cfg):

            for k in task_dict.keys():
                task_dict[k] = task_dict[k][0].cuda(non_blocking=True)

        if cfg.DETECTION.ENABLE:
            # Compute the predictions.
            preds = model(inputs, meta["boxes"])
            ori_boxes = meta["ori_boxes"]
            metadata = meta["metadata"]

            if misc.get_num_gpus(cfg):
                preds = preds.cpu()
                ori_boxes = ori_boxes.cpu()
                metadata = metadata.cpu()

            if misc.get_num_gpus(cfg) > 1:
                preds = torch.cat(du.all_gather_unaligned(preds), dim=0)
                ori_boxes = torch.cat(du.all_gather_unaligned(ori_boxes), dim=0)
                metadata = torch.cat(du.all_gather_unaligned(metadata), dim=0)

            val_meter.iter_toc()
            # Update and log stats.
            val_meter.update_stats(preds, ori_boxes, metadata)

        elif cfg.PRETRAIN.ENABLE and (cfg.PRETRAIN.GENERATOR == 'PCMGenerator'):
            preds, logits = model(inputs)
            if "move_x" in preds.keys():
                preds["move_joint"] = preds["move_x"]
            elif "move_y" in preds.keys():
                preds["move_joint"] = preds["move_y"]
            num_topks_correct = metrics.topks_correct(preds["move_joint"], labels["self-supervised"]["move_joint"].reshape(preds["move_joint"].shape[0]), (1, 5))
            top1_err, top5_err = [
                (1.0 - x / preds["move_joint"].shape[0]) * 100.0 for x in num_topks_correct
            ]
            if misc.get_num_gpus(cfg) > 1:
                top1_err, top5_err = du.all_reduce([top1_err, top5_err])
            top1_err, top5_err = top1_err.item(), top5_err.item()
            val_meter.iter_toc()
            val_meter.update_stats(
                top1_err,
                top5_err,
                preds["move_joint"].shape[0]
                * max(
                    misc.get_num_gpus(cfg), 1
                ),
            )
            val_meter.update_predictions(preds, labels)
        else:
            # preds, logits = model(inputs)
            model_dict = model(task_dict)

            # loss, loss_in_parts, weight = losses.calculate_loss(cfg, preds, logits, labels, cur_epoch + cfg.TRAIN.NUM_FOLDS * float(cur_iter) / data_size)
            target_logits = model_dict['logits']
            loss =  F.cross_entropy(model_dict["logits"], task_dict["target_labels"].long()) /cfg.TRAIN.BATCH_SIZE


            top1_err, top5_err = None, None
            if isinstance(task_dict['target_labels'], dict):
                top1_err_all = {}
                top5_err_all = {}
                num_topks_correct, b = metrics.joint_topks_correct(preds, labels["supervised"], (1, 5))
                for k, v in num_topks_correct.items():
                    # Compute the errors.
                    top1_err_split, top5_err_split = [
                        (1.0 - x / b) * 100.0 for x in v
                    ]

                    # Gather all the predictions across all the devices.
                    if misc.get_num_gpus(cfg) > 1:
                        top1_err_split, top5_err_split = du.all_reduce(
                            [top1_err_split, top5_err_split]
                        )

                    # Copy the stats from GPU to CPU (sync point).
                    top1_err_split, top5_err_split = (
                        top1_err_split.item(),
                        top5_err_split.item(),
                    )
                    if "joint" not in k:
                        top1_err_all["top1_err_"+k] = top1_err_split
                        top5_err_all["top5_err_"+k] = top5_err_split
                    else:
                        top1_err = top1_err_split
                        top5_err = top5_err_split
                val_meter.update_custom_stats(top1_err_all)
                val_meter.update_custom_stats(top5_err_all)
            else:
                # Compute the errors.
                labels = task_dict['target_labels']
                preds = target_logits
                num_topks_correct = metrics.topks_correct(preds, task_dict['target_labels'], (1, 5))
                #--------------------------------------------------------------------test----------------------------------------------------------------------
                _top_max_k_vals, top_max_k_inds = torch.topk(
                                                        preds, 1, dim=1, largest=True, sorted=True
                                                    )
                for index, score in enumerate(top_max_k_inds):
                    if str(task_dict['real_target_labels'][index].cpu().item()) in num_per_class:
                        num_per_class[str(task_dict['real_target_labels'][index].cpu().item())] += 1
                        # top1_per_class[str(task_dict['real_target_labels'].cpu().item())] += 1
                    else:
                        num_per_class[str(task_dict['real_target_labels'][index].cpu().item())] = 1
                    if str(task_dict['real_target_labels'][index].cpu().item()) not in top1_per_class:
                        top1_per_class[str(task_dict['real_target_labels'][index].cpu().item())] = 0
                    if score[0] == labels[index]:
                        top1_per_class[str(task_dict['real_target_labels'][index].cpu().item())] += 1
                #--------------------------------------------------------------------test----------------------------------------------------------------------
                top1_err, top5_err = [
                    (1.0 - x / preds.size(0)) * 100.0 for x in num_topks_correct
                ]

                # Gather all the predictions across all the devices.
                if misc.get_num_gpus(cfg) > 1:
                    loss, top1_err, top5_err = du.all_reduce(
                        [loss, top1_err, top5_err]
                    )

                # Copy the stats from GPU to CPU (sync point).
                loss, top1_err, top5_err = (
                    loss.item(),
                    top1_err.item(),
                    top5_err.item(),
                )
            val_meter.iter_toc()
            # Update and log stats.
            val_meter.update_stats(
                top1_err,
                top5_err,
                val_loader.batch_size
                * max(
                    misc.get_num_gpus(cfg), 1
                ),  # If running  on CPU (cfg.NUM_GPUS == 1), use 1 to represent 1 CPU.
            )
            # write to tensorboard format if available.
            if writer is not None:
                writer.add_scalars(
                    {"Val/Top1_err": top1_err, "Val/Top5_err": top5_err},
                    global_step=len(val_loader) * cur_epoch + cur_iter,
                )

            val_meter.update_predictions(preds, labels)

        val_meter.log_iter_stats(cur_epoch, cur_iter)
        val_meter.iter_tic()

    # Log epoch stats.
    top1_prec = val_meter.log_epoch_stats(cur_epoch, return_top1_prec=True)
    #------------------------------------test-------------------------------------
    for perclass in top1_per_class: # 每个类别的准确率
        # top1_per_class[perclass] = num_per_class[perclass]
        logger.info("class: {}, acc: {}".format(perclass, top1_per_class[perclass]/num_per_class[perclass]))
    #------------------------------------test-------------------------------------

    # write to tensorboard format if available.
    if writer is not None:
        if cfg.DETECTION.ENABLE:
            writer.add_scalars(
                {"Val/mAP": val_meter.full_map}, global_step=cur_epoch
            )
        else:
            all_preds = [pred.clone().detach() for pred in val_meter.all_preds]
            all_labels = [
                label.clone().detach() for label in val_meter.all_labels
            ]
            if misc.get_num_gpus(cfg):
                all_preds = [pred.cpu() for pred in all_preds]
                all_labels = [label.cpu() for label in all_labels]
            writer.plot_eval(
                preds=all_preds, labels=all_labels, global_step=cur_epoch
            )

    val_meter.reset()

    return top1_prec


def set_ramdom_seed(seed):
    # Set random seed from configs.
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    

def train_few_shot(cfg):
    """
    Train a video model for many epochs on train set and evaluate it on val set.
    Args:
        cfg (CfgNode): configs. Details can be found in
            slowfast/config/defaults.py
    """
    # Set up environment.
    du.init_distributed_training(cfg)
    # Set random seed from configs.
    set_ramdom_seed(cfg.RANDOM_SEED)

    # Setup logging format.
    logging.setup_logging(cfg, cfg.TRAIN.LOG_FILE)
    # cfg.SUBACTION_LIST=[]
    if hasattr(cfg.TRAIN, "SUBACTION_TXT_TRAIN") and cfg.TRAIN.SUBACTION_TXT_TRAIN is not None:
        # Subaction list is provided. Load the subaction list.
        if cfg.TRAIN.SUBACTION_TXT_TRAIN[-3:]=='txt':
            cfg.TRAIN.SUBACTION_TXT_TRAIN = [line.strip() for line in open(cfg.TRAIN.SUBACTION_TXT_TRAIN, 'r').readlines()]
        elif cfg.TRAIN.SUBACTION_TXT_TRAIN[-4:]=='json':
            cfg.TRAIN.SUBACTION_TXT_TRAIN = [item for item in json.load(open(cfg.TRAIN.SUBACTION_TXT_TRAIN, 'r'))]
    if hasattr(cfg.TRAIN, "SUBACTION_TXT_TEST") and cfg.TRAIN.SUBACTION_TXT_TEST is not None:
        # Subaction list is provided. Load the subaction list.
        if cfg.TRAIN.SUBACTION_TXT_TRAIN[-3:]=='txt':
            cfg.TRAIN.SUBACTION_TXT_TEST = [line.strip() for line in open(cfg.TRAIN.SUBACTION_TXT_TEST, 'r').readlines()]
        elif cfg.TRAIN.SUBACTION_TXT_TEST[-4:]=='json':
            cfg.TRAIN.SUBACTION_TXT_TEST = [item for item in json.load(open(cfg.TRAIN.SUBACTION_TXT_TEST, 'r'))]

    # Print config.
    if cfg.LOG_CONFIG_INFO:
        logger.info("Train with config:")
        logger.info(pprint.pformat(cfg))

    # Build the video model and print model statistics.
    model, model_ema = build_model(cfg)
    if cfg.NUM_GPUS > 1 and cfg.SINGLE_PROCESS:
        model = model.cuda(0)

    if du.is_master_proc() and cfg.LOG_MODEL_INFO:
        misc.log_model_info(model, cfg, use_train_input=True)

    if cfg.OSS.ENABLE:
        model_bucket_name = cfg.OSS.CHECKPOINT_OUTPUT_PATH.split('/')[2]
        model_bucket = bu.initialize_bucket(cfg.OSS.KEY, cfg.OSS.SECRET, cfg.OSS.ENDPOINT, model_bucket_name)
    else:
        model_bucket = None

    # Construct the optimizer.
    optimizer = optim.construct_optimizer(model, cfg)
    
    # Load a checkpoint to resume training if applicable.
    start_epoch = cu.load_train_checkpoint(cfg, model, model_ema, optimizer, model_bucket)

    # Create the video train and val loaders.
    # 加载model 之后 重新初始化一次随机数种子
    set_ramdom_seed(cfg.RANDOM_SEED)

    train_loader = build_loader(cfg, "train")
    val_loader = build_loader(cfg, "test") if cfg.TRAIN.EVAL_PERIOD != 0 else None  # val
    


    # Create meters.
    if cfg.DETECTION.ENABLE:
        train_meter = AVAMeter(len(train_loader), cfg, mode="train")
        val_meter = AVAMeter(len(val_loader), cfg, mode="val")
    else:
        train_meter = TrainMeter(len(train_loader), cfg)
        val_meter = ValMeter(len(val_loader), cfg) if val_loader is not None else None

    if cfg.AUGMENTATION.MIXUP.ENABLE or cfg.AUGMENTATION.CUTMIX.ENABLE:
        logger.info("Enabling mixup/cutmix.")
        mixup_fn = Mixup(cfg)
        cfg.TRAIN.LOSS_FUNC = "soft_target"
    else:
        logger.info("Mixup/cutmix disabled.")
        mixup_fn = None

    # set up writer for logging to Tensorboard format.
    if cfg.TENSORBOARD.ENABLE and du.is_master_proc(
        misc.get_num_gpus(cfg)
    ):
        pass
    else:
        writer = None

    # Perform the training loop.
    logger.info("Start epoch: {}".format(start_epoch + 1))

    assert (cfg.SOLVER.MAX_EPOCH-start_epoch)%cfg.TRAIN.NUM_FOLDS == 0, "Total training epochs should be divisible by cfg.TRAIN.NUM_FOLDS."

    cur_epoch = 0
    shuffle_dataset(train_loader, cur_epoch)
    

    train_epoch(
        train_loader, model, model_ema, optimizer, train_meter, cur_epoch, mixup_fn, cfg, writer, val_meter, val_loader
    )
    # torch.cuda.empty_cache()
    if writer is not None:
        writer.close()
    if model_bucket is not None:
        filename = os.path.join(cfg.OUTPUT_DIR, cfg.TRAIN.LOG_FILE)
        bu.put_to_bucket(
            model_bucket, 
            cfg.OSS.CHECKPOINT_OUTPUT_PATH + 'log/',
            filename,
            cfg.OSS.CHECKPOINT_OUTPUT_PATH.split('/')[2]
        )

