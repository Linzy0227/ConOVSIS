CUDA_VISIBLE_DEVICES=0 python train_net.py \
  --num-gpus 1 \
  --eval-only \
  --config-file configs/convnext_large_covis.yaml \
  MODEL.WEIGHTS output/convnext_l/model_final.pth \
  OUTPUT_DIR output/convnext_l
