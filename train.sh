CUDA_VISIBLE_DEVICES=0,1 python train_net.py \
  --num-gpus 2 \
  --config-file configs/convnext_large_covis.yaml \
  OUTPUT_DIR output/convnext_l_covis_l_nomguot \
  MODEL.PIXELDECODER.DEPTHANYTHING_MODEL vitl \
  MODEL.PIXELDECODER.DINOv2_WEIGHTS pretrained/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth \
  OUTPUT_DIR output/convnext_l