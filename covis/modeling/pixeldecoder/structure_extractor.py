"""Structure feature extraction and semantic-structural calibration."""

import sys
from pathlib import Path
from typing import Optional, Tuple
from urllib.parse import urlparse

import torch
from torch import nn
from torch.nn import functional as F

sys.path.append("./")

from .dinov3_backbone import DINOV3_SPECS, build_dinov3_backbone


_DINOv2_SPECS = {
    "vits": {
        "layers": [2, 5, 8, 11],
        "url": "https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth",
    },
    "vitb": {
        "layers": [2, 5, 8, 11],
        "url": "https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_pretrain.pth",
    },
    "vitl": {
        "layers": [4, 11, 17, 23],
        "url": "https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/dinov2_vitl14_pretrain.pth",
    },
    "vitg": {
        "layers": [9, 19, 29, 39],
        "url": "https://dl.fbaipublicfiles.com/dinov2/dinov2_vitg14/dinov2_vitg14_pretrain.pth",
    },
}

_DEPTH_ANYTHING_V2_SPECS = {
    "vitl": {
        "layers": [4, 11, 17, 23],
    },
}


def _is_url(path: str) -> bool:
    return urlparse(path).scheme in {"http", "https"}


def _unwrap_state_dict(checkpoint):
    if not isinstance(checkpoint, dict):
        return checkpoint
    for key in ("state_dict", "model", "teacher"):
        value = checkpoint.get(key)
        if isinstance(value, dict):
            return value
    return checkpoint


def _strip_prefix_if_present(state_dict, prefix: str):
    if any(key.startswith(prefix) for key in state_dict):
        return {
            key[len(prefix):] if key.startswith(prefix) else key: value
            for key, value in state_dict.items()
        }
    return state_dict


def _load_dinov2_state_dict(weights: str, model_type: str):
    if weights in ("", "official", None):
        weights = _DINOv2_SPECS[model_type]["url"]

    if _is_url(weights):
        checkpoint = torch.hub.load_state_dict_from_url(
            weights,
            model_dir="pretrained",
            map_location="cpu",
            check_hash=False,
        )
    else:
        weights_path = Path(weights)
        if not weights_path.exists():
            raise FileNotFoundError(
                f"DINOv2 weights not found: {weights}. "
                f"Use 'official' or download {_DINOv2_SPECS[model_type]['url']}"
            )
        checkpoint = torch.load(weights_path, map_location="cpu")

    state_dict = _unwrap_state_dict(checkpoint)
    for prefix in ("module.", "backbone.", "student.", "teacher."):
        state_dict = _strip_prefix_if_present(state_dict, prefix)
    return state_dict


def _build_dinov2_backbone(model_type: str = "vits", weights: str = "official") -> nn.Module:
    if model_type not in _DINOv2_SPECS:
        raise ValueError(f"Unsupported DINOv2 model type: {model_type}")

    from dinov2.dinov2 import DINOv2

    model = DINOv2(model_name=model_type)
    state_dict = _load_dinov2_state_dict(weights, model_type)
    model.load_state_dict(state_dict, strict=True)

    model = model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def _extract_depth_anything_v2_encoder_state_dict(checkpoint):
    """Extract the DINOv2 encoder from an official Depth Anything V2 file."""
    state_dict = _unwrap_state_dict(checkpoint)
    if not isinstance(state_dict, dict):
        raise TypeError(
            "Depth Anything V2 checkpoint must contain a state dictionary"
        )

    state_dict = _strip_prefix_if_present(state_dict, "module.")
    for prefix in (
        "pretrained.",
        "model.pretrained.",
        "depth_model.pretrained.",
    ):
        encoder_state = {
            key[len(prefix):]: value
            for key, value in state_dict.items()
            if key.startswith(prefix)
        }
        if encoder_state:
            return encoder_state

    if any(key.startswith("depth_head.") for key in state_dict):
        raise KeyError(
            "Depth Anything V2 checkpoint contains a depth head but no "
            "'pretrained.' encoder keys."
        )

    # Also accept an encoder-only checkpoint.
    return state_dict


def _build_depth_anything_v2_backbone(
    model_type: str = "vitl",
    weights: str = "",
) -> nn.Module:
    if model_type not in _DEPTH_ANYTHING_V2_SPECS:
        raise ValueError(
            "Depth Anything V2 ablation currently supports only Large: "
            "DEPTHANYTHING_MODEL=vitl"
        )
    if weights in ("", "official", None):
        raise ValueError(
            "Set MODEL.PIXELDECODER.DEPTH_ANYTHING_V2_WEIGHTS to the local "
            "official depth_anything_v2_vitl.pth checkpoint (or a URL)."
        )

    if _is_url(weights):
        checkpoint = torch.hub.load_state_dict_from_url(
            weights,
            model_dir="pretrained",
            map_location="cpu",
            check_hash=False,
        )
    else:
        weights_path = Path(weights)
        if not weights_path.exists():
            raise FileNotFoundError(
                f"Depth Anything V2 weights not found: {weights}"
            )
        checkpoint = torch.load(weights_path, map_location="cpu")

    from dinov2.dinov2 import DINOv2

    model = DINOv2(model_name=model_type)
    encoder_state = _extract_depth_anything_v2_encoder_state_dict(checkpoint)
    model.load_state_dict(encoder_state, strict=True)

    model = model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def load_degradation_text_prototypes(path: str) -> Tuple[Optional[list], torch.Tensor]:
    checkpoint = torch.load(path, map_location="cpu")
    if isinstance(checkpoint, dict):
        names = checkpoint.get("names", None)
        prototypes = checkpoint["prototypes"]
    elif torch.is_tensor(checkpoint):
        names = None
        prototypes = checkpoint
    else:
        raise TypeError(f"Unsupported prototype file format: {type(checkpoint)}")

    if prototypes.dim() != 2:
        raise ValueError(f"prototypes must be [K, text_dim], got {tuple(prototypes.shape)}")

    prototypes = F.normalize(prototypes.float(), dim=-1)
    return names, prototypes


class SSCalibration(nn.Module):
    """CLIP-routed semantic-structural calibration with DINO local FiLM."""

    def __init__(
        self,
        rgb_dim: int = 256,
        structure_dim: int = 512,
        text_dim: int = 512,
        num_degradations: int = 8,
        detach_structure: bool = True,
        local_route_scale: float = 0.5,
    ) -> None:
        super().__init__()
        if num_degradations <= 0:
            raise ValueError(f"num_degradations must be positive, got {num_degradations}")
        if local_route_scale < 0:
            raise ValueError(f"local_route_scale must be non-negative, got {local_route_scale}")

        self.gamma_scale = 0.3
        self.beta_scale = 0.1
        self.local_route_scale = local_route_scale
        self.detach_structure = detach_structure

        self.text_proj = nn.Sequential(
            nn.LayerNorm(text_dim),
            nn.Linear(text_dim, rgb_dim),
            nn.GELU(),
        )
        self.beta = nn.Parameter(torch.zeros((1, rgb_dim, 1, 1)), requires_grad=True)
        self.gamma = nn.Parameter(torch.zeros((1, rgb_dim, 1, 1)), requires_grad=True)

        self.proj_dino = nn.Conv2d(structure_dim, rgb_dim, kernel_size=1, bias=True)
        self.to_gamma = nn.Conv2d(rgb_dim, rgb_dim, kernel_size=1, bias=True)
        self.to_beta = nn.Conv2d(rgb_dim, rgb_dim, kernel_size=1, bias=True)

        self.route_to_local = nn.Linear(
            num_degradations,
            2 * rgb_dim,
            bias=True,
        )

        nn.init.zeros_(self.route_to_local.weight)
        nn.init.zeros_(self.route_to_local.bias)

    def forward(
        self,
        rgb_feat: torch.Tensor,
        structure_feat: torch.Tensor,
        text_embed: torch.Tensor,
        route_weights: torch.Tensor,
    ) -> torch.Tensor:
        text_embed = text_embed.to(device=rgb_feat.device, dtype=rgb_feat.dtype)
        route_weights = route_weights.to(device=rgb_feat.device, dtype=rgb_feat.dtype)

        cond = torch.sigmoid(self.text_proj(text_embed))
        gating_factors = cond.unsqueeze(-1).unsqueeze(-1)

        feat_cond = rgb_feat * self.gamma + self.beta
        feat_cond = feat_cond * gating_factors
        feat_cond = feat_cond + rgb_feat

        if self.detach_structure:
            structure_feat = structure_feat.detach()
        structure_feat = self.proj_dino(structure_feat)
        if structure_feat.shape[-2:] != rgb_feat.shape[-2:]:
            structure_feat = F.interpolate(
                structure_feat,
                size=rgb_feat.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )

        local_gamma = torch.tanh(self.to_gamma(structure_feat)) * self.gamma_scale
        local_beta = torch.tanh(self.to_beta(structure_feat)) * self.beta_scale

        route_params = self.route_to_local(route_weights)
        gamma_route, beta_route = route_params.chunk(2, dim=-1)

        gamma_route = (
            1.0 + self.local_route_scale * torch.tanh(gamma_route)
        ).unsqueeze(-1).unsqueeze(-1)
        beta_route = (
            1.0 + self.local_route_scale * torch.tanh(beta_route)
        ).unsqueeze(-1).unsqueeze(-1)

        conditioned_gamma = gamma_route * local_gamma
        conditioned_beta = beta_route * local_beta

        fused = feat_cond * (1.0 + conditioned_gamma) + conditioned_beta
        return fused

    
class StructureFeatureExtractor(nn.Module):
    def __init__(
        self,
        feat_channels: int,
        struct_channels: list[int],
        depthanything_model_type: str = "vits",
        backbone_source: str = "dinov2",
        dinov2_weights: str = "official",
        dinov3_weights: str = "official",
        depth_anything_v2_weights: str = "",
        degradation_prototypes: str = "",
        detach_structure: bool = True,
    ) -> None:
        super().__init__()
        self.model_type = depthanything_model_type
        source_aliases = {
            "depthanythingv2": "depth_anything_v2",
            "depthanything_v2": "depth_anything_v2",
            "depth-anything-v2": "depth_anything_v2",
            "dav2": "depth_anything_v2",
        }
        self.backbone_source = source_aliases.get(
            backbone_source.lower(), backbone_source.lower()
        )
        self.depth_model = None

        if self.backbone_source == "dinov2":
            self.structure_backbone = _build_dinov2_backbone(
                depthanything_model_type, dinov2_weights
            )
            self.intermediate_layer_idx = _DINOv2_SPECS[
                depthanything_model_type
            ]["layers"]
        elif self.backbone_source == "dinov3":
            self.structure_backbone = build_dinov3_backbone(
                depthanything_model_type, dinov3_weights
            )
            self.intermediate_layer_idx = DINOV3_SPECS[
                depthanything_model_type
            ]["layers"]
        elif self.backbone_source == "depth_anything_v2":
            self.structure_backbone = _build_depth_anything_v2_backbone(
                depthanything_model_type, depth_anything_v2_weights
            )
            self.intermediate_layer_idx = _DEPTH_ANYTHING_V2_SPECS[
                depthanything_model_type
            ]["layers"]
        else:
            raise ValueError(
                "Unsupported PIXELDECODER backbone source: "
                f"{backbone_source}. Expected dinov2, dinov3, or "
                "depth_anything_v2."
            )

        if not degradation_prototypes:
            raise ValueError(
                "MODEL.PIXELDECODER.DEGRADATION_PROTOTYPES is required for "
                "SSCalibration. "
                "Build it with tools/build_degradation_text_prototypes.py first."
            )
        prototype_path = Path(degradation_prototypes)
        if not prototype_path.exists() and not prototype_path.is_absolute():
            prototype_path = Path(__file__).resolve().parents[3] / degradation_prototypes
        if not prototype_path.exists():
            raise FileNotFoundError(
                f"Degradation text prototypes not found: {degradation_prototypes}. "
                "Build it with tools/build_degradation_text_prototypes.py first."
            )
        self.degradation_names, text_prototypes = load_degradation_text_prototypes(str(prototype_path))
        self.eps = 1e-6
        self.clip_temperature = 0.07
        self.num_degradations = text_prototypes.shape[0]
        self.text_dim = text_prototypes.shape[1]
        self.register_buffer(
            "degradation_text_bank",
            F.normalize(text_prototypes.float(), dim=-1, eps=self.eps),
            persistent=True,
        )

        self.fusion_blocks = nn.ModuleList(
            [
                SSCalibration(
                    rgb_dim=feat_channels,
                    structure_dim=structure_channels,
                    text_dim=self.text_dim,
                    num_degradations=self.num_degradations,
                    detach_structure=detach_structure,
                )
                for structure_channels in struct_channels
            ]
        )

    def get_clip_text_condition(
        self,
        clip_image_embed: torch.Tensor,
        hard_routing: bool = False,
        return_route_weights: bool = False,
    ):
        if clip_image_embed is None:
            raise ValueError(
                "clip_image_embed is required for CLIP-routed PIXELDECODER fusion."
            )
        if clip_image_embed.dim() != 2:
            raise ValueError(f"clip_image_embed must be [B, D], got {tuple(clip_image_embed.shape)}")
        if clip_image_embed.shape[1] != self.text_dim:
            raise ValueError(
                f"CLIP/text dim mismatch: expected {self.text_dim}, got {clip_image_embed.shape[1]}"
            )

        image_embed = F.normalize(clip_image_embed.detach().float(), dim=-1, eps=self.eps)
        text_bank = self.degradation_text_bank.to(device=image_embed.device, dtype=image_embed.dtype)
        route_logits = torch.matmul(image_embed, text_bank.t()) / self.clip_temperature

        if hard_routing:
            route_indices = route_logits.argmax(dim=-1)
            route_weights = F.one_hot(
                route_indices,
                num_classes=self.num_degradations,
            ).to(dtype=image_embed.dtype)
        else:
            route_weights = F.softmax(route_logits, dim=-1)

        text_embed = torch.matmul(route_weights, text_bank)

        if return_route_weights:
            return text_embed, route_logits, route_weights
        return text_embed, route_logits

    def forward_features_extra(self, x: torch.Tensor):
        patch_size = getattr(self.structure_backbone, "patch_size", 14)
        if isinstance(patch_size, tuple):
            patch_size = patch_size[0]
        patch_h, patch_w = x.shape[-2] // patch_size, x.shape[-1] // patch_size
        out_features = self.structure_backbone.get_intermediate_layers(
            x,
            n=self.intermediate_layer_idx,
            return_class_token=True,
        )

        out_feats = []
        cls_token_map = None
        for token, cls_token in out_features:
            cls_token = cls_token.unsqueeze(1).expand_as(token)
            token = token.permute(0, 2, 1).reshape((token.shape[0], token.shape[-1], patch_h, patch_w))
            cls_token_map = cls_token.permute(0, 2, 1).reshape(
                (cls_token.shape[0], cls_token.shape[-1], patch_h, patch_w)
            )
            out_feats.append(token)
        return out_feats, cls_token_map

    @torch.no_grad()
    def extract_structure_features(self, x_rgb: torch.Tensor, input_hw: int = None):
        if self.structure_backbone is None:
            return None, None
        if input_hw is not None:
            patch_size = getattr(self.structure_backbone, "patch_size", 14)
            if isinstance(patch_size, tuple):
                patch_size = patch_size[0]
            if input_hw % patch_size != 0:
                raise ValueError(
                    f"PIXELDECODER.INPUT_HW={input_hw} must be divisible by "
                    f"the {self.backbone_source} patch size ({patch_size})."
                )
            x_rgb = F.interpolate(x_rgb, size=input_hw, mode="bilinear", align_corners=False)
        structure_features, cls_token = self.forward_features_extra(x_rgb)
        return structure_features[1:], cls_token

    def inject_structure(self, structure_features, visual_features, clip_image_embed):
        text_embed, route_logits, route_weights = self.get_clip_text_condition(
            clip_image_embed,
            return_route_weights=True,
        )
        fused_features = [
            self.fusion_blocks[i](
                visual_features[i],
                structure_features[i],
                text_embed,
                route_weights,
            )
            for i in range(len(structure_features))
        ]
        return fused_features, route_logits
