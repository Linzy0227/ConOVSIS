import sys
from pathlib import Path
from urllib.parse import urlparse

import torch
from torch import nn


DINOV3_SPECS = {
    "vits": {
        "layers": [2, 5, 8, 11],
        "constructor": "dinov3_vits16",
    },
    "vitb": {
        "layers": [2, 5, 8, 11],
        "constructor": "dinov3_vitb16",
    },
    "vitl": {
        "layers": [4, 11, 17, 23],
        "constructor": "dinov3_vitl16",
    },
}

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
_DINOV3_REPOSITORY = _PROJECT_ROOT / "dinov3"


def _is_url(path: str) -> bool:
    return urlparse(path).scheme in {"http", "https"}


def _get_official_constructor(model_type: str):
    if not (_DINOV3_REPOSITORY / "dinov3" / "hub" / "backbones.py").is_file():
        raise FileNotFoundError(
            f"Official DINOv3 repository not found: {_DINOV3_REPOSITORY}. "
            "Clone https://github.com/facebookresearch/dinov3.git there."
        )

    repository = str(_DINOV3_REPOSITORY)
    if repository not in sys.path:
        sys.path.insert(0, repository)

    from dinov3.hub import backbones

    constructor_name = DINOV3_SPECS[model_type]["constructor"]
    return getattr(backbones, constructor_name)


def _load_dinov3_state_dict(weights: str):
    if _is_url(weights):
        return torch.hub.load_state_dict_from_url(
            weights,
            model_dir=str(_PROJECT_ROOT / "pretrained"),
            map_location="cpu",
            check_hash=False,
        )

    weights_path = Path(weights).expanduser()
    if not weights_path.is_absolute() and not weights_path.is_file():
        weights_path = _PROJECT_ROOT / weights_path
    if not weights_path.is_file():
        raise FileNotFoundError(f"DINOv3 weights not found: {weights}")

    state_dict = torch.load(weights_path, map_location="cpu")
    if not isinstance(state_dict, dict):
        raise TypeError("DINOv3 checkpoint must be a state dictionary")
    return state_dict


def build_dinov3_backbone(
    model_type: str = "vitl",
    weights: str = "official",
) -> nn.Module:
    if model_type not in DINOV3_SPECS:
        raise ValueError(
            f"Unsupported DINOv3 model type: {model_type}. "
            f"Expected one of {tuple(DINOV3_SPECS)}."
        )

    constructor = _get_official_constructor(model_type)
    if weights in ("official", None):
        model = constructor(pretrained=True)
    elif weights == "":
        raise ValueError(
            "MODEL.PIXELDECODER.DINOV3_WEIGHTS must be 'official', "
            "a local official checkpoint, or a checkpoint URL."
        )
    else:
        model = constructor(pretrained=False)
        model.load_state_dict(_load_dinov3_state_dict(weights), strict=True)

    model = model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model
