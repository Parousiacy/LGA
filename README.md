# Beyond Label Semantics: Language-Guided Action Anatomy for Few-shot Action Recognition (ICCV-2025)
### Official Pytorch Implementation of [LGA](https://arxiv.org/abs/2507.16287)

<img src = "Framework.png" width="800">

> **Beyond Label Semantics: Language-Guided Action Anatomy for Few-shot Action Recognition**<br>
> Zefeng Qian, Xincheng Yao, Yifei Huang, Chongyang Zhang, Jiangyong Ying, Hong Sun
>
>
<!-- > [Paper](https://arxiv.org/abs/2507.16287) -->
>
>
> **Abstract:** *Few-shot action recognition (FSAR) aims to classify human actions in videos with only a small number of labeled samples per category. 
The scarcity of training data has driven recent efforts to incorporate additional modalities, particularly text. 
However, the subtle variations in human posture, motion dynamics, and the object interactions that occur during different phases, are critical inherent knowledge of actions that cannot be fully exploited by action labels alone.
In this work, we propose $\textbf{L}$anguage-$\textbf{G}$uided Action $\textbf{A}$natomy (LGA), a novel framework that goes beyond label semantics by leveraging Large Language Models (LLMs) to dissect the essential representational characteristics hidden beneath action labels.
Guided by the prior knowledge encoded in LLM, LGA effectively captures rich spatiotemporal cues in few-shot scenarios.
Specifically, for text, we prompt an off-the-shelf LLM to anatomize labels into sequences of atomic action descriptions, focusing on the three core elements of action (subject, motion, object).
For videos, a Visual Anatomy Module segments actions into atomic video phases to capture the sequential structure of actions.
A fine-grained fusion strategy then integrates textual and visual features at the atomic level, resulting in more generalizable prototypes. 
Finally, we introduce a Multimodal Matching mechanism, comprising both video-video and video-text matching, to ensure robust few-shot classification. 
Experimental results demonstrate that LGA achieves state-of-the-art performance across multiple FSAR benchmarks.*

This code is based on [pytorch-video-understanding](https://github.com/alibaba-mmai-research/TAdaConv) codebase, which provides a comprehensive video understanding solution for video classification and temporal detection. 

## Installation

Requirements:
- Python>=3.6
- torch>=1.5
- torchvision (version corresponding with torch)
- simplejson==3.11.1
- decord>=0.6.0
- pyyaml
- einops
- oss2
- psutil
- tqdm
- pandas

optional requirements
- fvcore (for flops calculation)

Or you can create environments with the following command:
```
conda env create -f environment.yaml
```

## Data preparation

First, you need to download the datasets from their original source (If you have already downloaded, please ignore this step
):

- [SSV2](https://20bn.com/datasets/something-something#download)
- [Kinetics](https://github.com/Showmax/kinetics-downloader)
- [UCF101](https://www.crcv.ucf.edu/data/UCF101.php)
- [HMDB51](https://serre-lab.clps.brown.edu/resource/hmdb-a-large-human-motion-database/#Downloads)

Then, prepare data according to the [splits](configs/projects/LGA) we provide.

## Running
The entry file for all the runs are `runs/run.py`. 

Before running, some settings need to be configured in the config file. 
The codebase is designed to be experiment friendly for rapid development of new models and representation learning approaches, in that the config files are designed in a hierarchical way.

For an example run, open `configs/projects/LGA/kinetics100/LGA_K100_1shot_v1.yaml`

A. Set `DATA.DATA_ROOT_DIR` and `DATA.DATA_ANNO_DIR` to point to the kinetics dataset, 

B. Set the valid gpu number `NUM_GPUS`

Then the codebase can be run by:
```
python runs/run.py --cfg configs/projects/LGA/kinetics100/LGA_K100_1shot_v1.yaml
```

## Acknowledgments
This codebase is built upon [CLIP-FSAR](https://github.com/alibaba-mmai-research/CLIP-FSAR), We thank the authors for making their code publicly available.

## Citation
If you find this code useful, please cite our paper.

~~~~
article{qian2025beyond,
  title={Beyond Label Semantics: Language-Guided Action Anatomy for Few-shot Action Recognition},
  author={Qian, Zefeng and Yao, Xincheng and Huang, Yifei and Zhang, Chongyang and Ying, Jiangyong and Sun, Hong},
  journal={arXiv preprint arXiv:2507.16287},
  year={2025}
}
~~~~
