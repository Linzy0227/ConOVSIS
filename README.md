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

**ConOVSIS** is an all-in-one framework for open-vocabulary salient instance segmentation under diverse condition constraints, including rain, snow, fog, blur, low light, overexposure, reflection, and underwater scenes.

## 🛠 Installation

See [installation instructions](INSTALL.md).


---

## Dataset Preparation

Download the [ConOVSIS](https://drive.google.com/drive/folders/11i7HjKfkc9qVJk7nTTPesEXJvuRojP8h?usp=drive_link), and organize them as follows:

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

```bash
sh train.sh
```

### Evaluate

```bash
sh test.sh
```

## 🙏 Acknowledgements

We thank the authors of the following excellent works:

- [Mask2Former](https://github.com/facebookresearch/Mask2Former)
- [FC-CLIP](https://github.com/bytedance/fc-clip)
- [MARIS](https://github.com/LiBingyu01/MARIS/tree/main)

## Dataset Usage Notice

The ConOVSIS dataset includes data sourced from other publicly available datasets. For uses other than academic research, please comply with the licenses and terms of use of the respective source datasets.
