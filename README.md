<div align="center">

# ConOVSIS: All-in-One Open-Vocabulary Salient Instance Segmentation for Condition-Constrained Scenes

[![License](https://img.shields.io/badge/License-Apache--2.0-blue?style=flat-square)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.7.0-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![CUDA](https://img.shields.io/badge/CUDA-12.8-76B900?style=flat-square&logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-toolkit)
[![Detectron2](https://img.shields.io/badge/Detectron2-0.6-4B8BBE?style=flat-square)](https://github.com/facebookresearch/detectron2)

<!-- [![Paper](https://img.shields.io/badge/Paper-arXiv-b31b1b?style=flat-square)](https://arxiv.org/) -->
<!-- [![Models](https://img.shields.io/badge/Models-Download-green?style=flat-square)](#model-zoo) -->

</div>

## Overview

**ConOVSIS** is an all-in-one framework for open-vocabulary salient instance segmentation under diverse condition constraints, including rain, snow, fog, blur, low light, overexposure, reflection, and underwater scenes. It combines the semantic generalization of CLIP with condition-aware structural cues extracted by a frozen DINOv3 encoder.


## Installation

### Requirements

The code has been tested with:

- Ubuntu 22.04.5 LTS
- Python 3.10.19
- PyTorch 2.7.0 and Torchvision 0.22.0
- CUDA 12.8 and cuDNN 9.7
- Detectron2 0.6

### Create the environment

```bash
conda env create -f environment_ovs.yml
conda activate ovs

python -m pip install \
  open_clip_torch==3.2.0 \
  timm==1.0.22 \
  opencv-python-headless \
  pandas \
  scipy

python -m pip install -e detectron2
```

### Compile Multi-Scale Deformable Attention

Make sure `CUDA_HOME` points to the CUDA toolkit used by PyTorch.

```bash
cd covis/modeling/pixeldecoder/ops
sh make.sh
cd ../../../..
```

## Dataset Preparation

Download the [ConOVSIS](https://drive.google.com/file/xxx), and organize them as follows:

```text
covis/
├── train/
├── val/
└── annotations/
    ├── instances_train.json
    └── instances_val.json
```

## Pretrained Models

### OpenCLIP ConvNeXt



```bash
bash download.sh
```

### DINOv3



```text
pretrained/
├── convnext_b.bin
├── convnext_l.bin
├── dinov3_vits16_pretrain_lvd1689m-08c60483.pth
├── dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth
└── dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth
```

### Degradation Text Prototypes

```bash
python tools/build_degradation_text_prototypes.py \
  --build-both \
  --device cuda
```

## Training


### ConvNeXt-B

```bash
CUDA_VISIBLE_DEVICES=0,1 python train_net.py \
  --num-gpus 2 \
  --config-file configs/convnext_base_covis.yaml \
  OUTPUT_DIR output/convnext_b
```

### ConvNeXt-L

```bash
CUDA_VISIBLE_DEVICES=0,1 python train_net.py \
  --num-gpus 2 \
  --config-file configs/convnext_large_covis.yaml \
  OUTPUT_DIR output/convnext_l
```


## Evaluation

```bash
CUDA_VISIBLE_DEVICES=0 python train_net.py \
  --num-gpus 1 \
  --eval-only \
  --config-file configs/convnext_base_covis.yaml \
  MODEL.WEIGHTS output/convnext_b/model_final.pth \
  MODEL.PIXELDECODER.BACKBONE_SOURCE dinov3 \
  MODEL.PIXELDECODER.DEPTHANYTHING_MODEL vitl \
  MODEL.PIXELDECODER.DINOV3_WEIGHTS pretrained/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth \
  OUTPUT_DIR output/convnext_b_eval
```

To summarize seen, unseen, and all validation classes with `calculate_metrics.py`:


```bash
python calculate_metrics.py
```

## Acknowledgements

This repository builds upon the following projects:

- [Detectron2](https://github.com/facebookresearch/detectron2)
- [Mask2Former](https://github.com/facebookresearch/Mask2Former)
- [FC-CLIP](https://github.com/bytedance/fc-clip)
- [OpenCLIP](https://github.com/mlfoundations/open_clip)
- [DINOv3](https://github.com/facebookresearch/dinov3)

We thank the authors for releasing their code and pretrained models.
