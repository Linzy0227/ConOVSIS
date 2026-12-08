#!/usr/bin/env bash
set -e

mkdir -p pretrained

wget -O pretrained/convnext_b.bin \
  https://huggingface.co/laion/CLIP-convnext_base_w_320-laion_aesthetic-s13B-b82K-augreg/resolve/main/open_clip_pytorch_model.bin

wget -O pretrained/convnext_l.bin \
  https://huggingface.co/laion/CLIP-convnext_large_d_320.laion2B-s29B-b131K-ft-soup/resolve/main/open_clip_pytorch_model.bin

# DINOv3 LVD-1689M checkpoints. Override the URLs with the authorized download
# links from https://ai.meta.com/resources/models-and-libraries/dinov3-downloads/
# when required: DINOV3_VITS_URL, DINOV3_VITB_URL and DINOV3_VITL_URL.
wget -O pretrained/dinov3_vits16_pretrain_lvd1689m-08c60483.pth \
  "${DINOV3_VITS_URL:-https://dl.fbaipublicfiles.com/dinov3/dinov3_vits16/dinov3_vits16_pretrain_lvd1689m-08c60483.pth}"

wget -O pretrained/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth \
  "${DINOV3_VITB_URL:-https://dl.fbaipublicfiles.com/dinov3/dinov3_vitb16/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth}"

wget -O pretrained/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth \
  "${DINOV3_VITL_URL:-https://dl.fbaipublicfiles.com/dinov3/dinov3_vitl16/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth}"
