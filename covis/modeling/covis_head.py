"""
This file may have been modified by Bytedance Ltd. and/or its affiliates ("Bytedance's Modifications").
All Bytedance's Modifications are Copyright (year) Bytedance Ltd. and/or its affiliates. 

Reference: https://github.com/facebookresearch/Mask2Former/blob/main/mask2former/modeling/meta_arch/mask_former_head.py
"""

from typing import Dict

from torch import nn

from detectron2.config import configurable
from detectron2.layers import ShapeSpec
from detectron2.modeling import SEM_SEG_HEADS_REGISTRY

from .transdecoder.covis_transformer_decoder import build_transformer_decoder
from .pixeldecoder.msdeformattn import build_pixel_decoder
from .pixeldecoder.structure_extractor import StructureFeatureExtractor


def _resolve_degradation_prototypes(cfg) -> str:
    prototype_path = cfg.MODEL.PIXELDECODER.DEGRADATION_PROTOTYPES
    if prototype_path is None:
        prototype_path = ""
    prototype_path = str(prototype_path).strip()
    if prototype_path and prototype_path.lower() != "auto":
        return prototype_path

    model_name = getattr(cfg.MODEL.COVIS, "CLIP_MODEL_NAME", "")
    if not model_name:
        return prototype_path
    return f"pretrained/degradation_text_prototypes_{model_name}.pt"


@SEM_SEG_HEADS_REGISTRY.register()
class COVISHead(nn.Module):

    @configurable
    def __init__(
        self,
        input_shape: Dict[str, ShapeSpec],
        *,
        num_classes: int,
        pixel_decoder: nn.Module,
        loss_weight: float = 1.0,
        ignore_value: int = -1,
        transformer_predictor: nn.Module,
        mask_dim:int,
        transformer_in_feature: str,
        pixeldecoder_cfg: Dict,
    ):
        """
        NOTE: this interface is experimental.
        Args:
            input_shape: shapes (channels and stride) of the input features
            num_classes: number of classes to predict
            pixel_decoder: the pixel decoder module
            loss_weight: loss weight
            ignore_value: category id to be ignored during training.
            transformer_predictor: the transformer decoder that makes prediction
            transformer_in_feature: input feature name to the transformer_predictor
            pixeldecoder_cfg: pixel decoder configuration
        """
        super().__init__()
        input_shape = sorted(input_shape.items(), key=lambda x: x[1].stride)
        self.in_features = [k for k, v in input_shape]

        self.ignore_value = ignore_value
        self.common_stride = 4
        self.loss_weight = loss_weight

        self.pixel_decoder = pixel_decoder
        self.predictor = transformer_predictor
        self.transformer_in_feature = transformer_in_feature
        
        self.num_classes = num_classes

        da_type = pixeldecoder_cfg["DA_TYPE"]

        if da_type == "vitl":
            struct_channels = [1024, 1024, 1024]   
        elif da_type == "vitb":
            struct_channels = [768, 768, 768]
        elif da_type == "vits":
            struct_channels = [384, 384, 384]
        elif da_type == "vitg":
            struct_channels = [1536, 1536, 1536]
        else:
            raise ValueError(f"Unsupported PIXELDECODER DEPTHANYTHING_MODEL: {da_type}")

        self.structure_input_hw = pixeldecoder_cfg["INPUT_HW"]
        self.proj_cls = nn.Conv2d(struct_channels[-1], mask_dim, kernel_size=1)
        self.structure_extractor = None
        if pixeldecoder_cfg["ENABLED"]:
            self.structure_extractor = StructureFeatureExtractor(
                feat_channels=256,
                struct_channels=struct_channels,
                depthanything_model_type=da_type,
                backbone_source=pixeldecoder_cfg["BACKBONE_SOURCE"],
                dinov2_weights=pixeldecoder_cfg["DINOv2_WEIGHTS"],
                dinov3_weights=pixeldecoder_cfg["DINOV3_WEIGHTS"],
                depth_anything_v2_weights=pixeldecoder_cfg[
                    "DEPTH_ANYTHING_V2_WEIGHTS"
                ],
                degradation_prototypes=pixeldecoder_cfg["DEGRADATION_PROTOTYPES"],
                detach_structure=pixeldecoder_cfg["DETACH_STRUCTURE"],
            )

    @classmethod
    def from_config(cls, cfg, input_shape: Dict[str, ShapeSpec]):
        if cfg.MODEL.MASK_FORMER.TRANSFORMER_IN_FEATURE == "multi_scale_pixel_decoder":
            transformer_predictor_in_channels = cfg.MODEL.SEM_SEG_HEAD.CONVS_DIM
        else:
            raise NotImplementedError

        pixeldecoder = cfg.MODEL.PIXELDECODER
        pixeldecoder_cfg = {
            "ENABLED": pixeldecoder.ENABLED,
            "DA_TYPE": pixeldecoder.DEPTHANYTHING_MODEL,
            "BACKBONE_SOURCE": pixeldecoder.BACKBONE_SOURCE,
            "DINOv2_WEIGHTS": pixeldecoder.DINOv2_WEIGHTS,
            "DINOV3_WEIGHTS": pixeldecoder.DINOV3_WEIGHTS,
            "DEPTH_ANYTHING_V2_WEIGHTS": (
                pixeldecoder.DEPTH_ANYTHING_V2_WEIGHTS
            ),
            "INPUT_HW": pixeldecoder.INPUT_HW,
            "DEGRADATION_PROTOTYPES": _resolve_degradation_prototypes(cfg),
            "DETACH_STRUCTURE": pixeldecoder.DETACH_STRUCTURE,
        }

        return {
            "input_shape": {
                k: v for k, v in input_shape.items() if k in cfg.MODEL.SEM_SEG_HEAD.IN_FEATURES
            },
            "ignore_value": cfg.MODEL.SEM_SEG_HEAD.IGNORE_VALUE,
            "num_classes": cfg.MODEL.SEM_SEG_HEAD.NUM_CLASSES,
            "pixel_decoder": build_pixel_decoder(cfg, input_shape),
            "loss_weight": cfg.MODEL.SEM_SEG_HEAD.LOSS_WEIGHT,
            "transformer_in_feature": cfg.MODEL.MASK_FORMER.TRANSFORMER_IN_FEATURE,
            "transformer_predictor": build_transformer_decoder(
                cfg,
                transformer_predictor_in_channels,
                mask_classification=True,
            ),
            "mask_dim": cfg.MODEL.SEM_SEG_HEAD.MASK_DIM,
            "pixeldecoder_cfg": pixeldecoder_cfg,
        }

    def forward(self, features, mask=None):
        return self.layers(features, mask)

    def layers(self, features, mask=None):
        mask_features, transformer_encoder_features, multi_scale_features = self.pixel_decoder.forward_features(features)
        
        cls_token = None
        route_logits = None
        if self.structure_extractor is not None and 'input_rgb' in features:
            if "clip_image_embed" not in features:
                raise KeyError(
                    "features['clip_image_embed'] is required when PIXELDECODER is enabled."
                )
            structure_features, cls_token = self.structure_extractor.extract_structure_features(
                features['input_rgb'],
                input_hw=self.structure_input_hw,
            )
            if structure_features is not None:
                cls_token = self.proj_cls(cls_token)
                multi_scale_features, route_logits = self.structure_extractor.inject_structure(
                    structure_features,
                    multi_scale_features,
                    features["clip_image_embed"],
                )
        
        if self.transformer_in_feature == "multi_scale_pixel_decoder":
            predictions = self.predictor(multi_scale_features, 
                                        mask_features, 
                                        cls_token,
                                        mask,
                                        text_classifier=features["text_classifier"], 
                                        num_templates=features["num_templates"],
                                        raw_clip_features=features["raw_clip_features"],
                                        )
        else:
            raise NotImplementedError
        if route_logits is not None:
            predictions["route_logits"] = route_logits
        return predictions
