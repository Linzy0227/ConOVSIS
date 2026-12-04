CUDA_VISIBLE_DEVICES=0 python train_net.py \
  --num-gpus 1 \
  --eval-only \
  --config-file configs/convnext_large_covis.yaml \
  MODEL.WEIGHTS output/convnext_l_covis_l/model_final.pth \
  MODEL.PIXELDECODER.BACKBONE_SOURCE dinov3 \
  MODEL.PIXELDECODER.DEPTHANYTHING_MODEL vitl \
  MODEL.PIXELDECODER.DINOV3_WEIGHTS pretrained/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth \
  OUTPUT_DIR output/convnext_l