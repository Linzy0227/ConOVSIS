CUDA_VISIBLE_DEVICES=0,1 python train_net.py \
  --num-gpus 2 \
  --config-file configs/convnext_large_covis.yaml \
  MODEL.PIXELDECODER.BACKBONE_SOURCE dinov3 \
  MODEL.PIXELDECODER.DEPTHANYTHING_MODEL vitl \
  MODEL.PIXELDECODER.DINOV3_WEIGHTS pretrained/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth \
  OUTPUT_DIR output/convnext_l
