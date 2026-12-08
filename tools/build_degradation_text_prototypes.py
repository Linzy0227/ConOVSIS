"""Build degradation text prototypes for SSCalibration."""

from __future__ import annotations

import argparse
from collections import OrderedDict
from pathlib import Path

import torch
import torch.nn.functional as F

import open_clip


DEGRADATION_PROMPT_GROUPS = OrderedDict(
    {
        "clean": [
            "a clean image with clear visibility",
            "a sharp image without visual degradation",
            "a normal well-exposed image",
            "a clear scene with natural contrast",
            "an image with reliable local details",
        ],
        "low_light": [
            "a low-light image with poor visibility",
            "a dark underexposed image",
            "a night scene with weak illumination",
            "a dimly lit image with missing details",
            "an image degraded by insufficient lighting",
        ],
        "fog": [
            "a foggy image with reduced visibility",
            "a hazy image with low contrast",
            "a misty scene with blurred distant objects",
            "an image degraded by fog",
            "a scene where haze obscures object boundaries",
        ],
        "rain": [
            "a rainy image with visible rain streaks",
            "an image degraded by rain",
            "a wet scene with rainfall artifacts",
            "an image with rain streaks and blurred details",
            "a rainy outdoor scene with corrupted local texture",
        ],
        "snow": [
            "a snowy image with snow particles",
            "an image degraded by snow",
            "a scene partially occluded by falling snow",
            "an image with bright snowflakes and weak object boundaries",
            "a snowy scene with corrupted local details",
        ],
        "underwater_color_shift": [
            "an underwater image with color distortion",
            "an image captured underwater with bluish green color cast",
            "an underwater image with strong color shift",
            "an underwater image with color attenuation and blurred details",
        ],
        "underwater_low_light": [
            "an underwater scene with low contrast",
            "an underwater low-light image with poor visibility",
            "a dark underwater scene with weak illumination",
        ],
        "underwater_highlight_reflection": [
            "an underwater image with highlight reflection artifacts",
            "an underwater scene with specular highlights on the water surface",
        ],
        "underwater_overexposure": [
            "an overexposed underwater image with blown highlights",
            "an underwater image degraded by excessive exposure",
        ],
        "underwater_turbidity": [
            "an image degraded by underwater scattering",
            "an underwater image with water turbidity",
            "a turbid underwater scene with suspended particles",
        ],
        "underwater_motion_blur": [
            "an underwater image with motion blur",
            "an underwater scene with blurred moving objects",
        ],
        "reflection": [
            "an image with strong reflection artifacts",
            "a scene degraded by mirror-like reflections",
            "an image with glass reflection interference",
            "an image with water surface reflection artifacts",
            "a scene with specular reflections corrupting local details",
        ],
        "blur": [
            "a blurry image with unclear boundaries",
            "a motion-blurred image",
            "a defocused image with weak local details",
            "an image degraded by camera shake",
            "an image with blurred edges and smeared texture",
        ],
        "overexposure": [
            "an overexposed image with saturated bright regions",
            "a washed-out image with blown highlights",
            "an image degraded by excessive exposure",
            "a too bright image with lost local details",
            "a scene with strong glare and overexposed regions",
        ],
    }
)

MODEL_VARIANTS = OrderedDict(
    {
        "base": ("convnext_base_w_320", "./pretrained/convnext_b.bin"),
        "large": ("convnext_large_d_320", "./pretrained/convnext_l.bin"),
    }
)


def encode_text(model, tokenizer, prompts, device):
    tokens = tokenizer(prompts).to(device)
    with torch.no_grad():
        try:
            text_features = model.encode_text(tokens, normalize=True)
        except TypeError:
            text_features = model.encode_text(tokens)
            text_features = F.normalize(text_features, dim=-1)
    return text_features


def build_prototypes(model_name: str, pretrained: str, device: str):
    model, _, _ = open_clip.create_model_and_transforms(model_name, pretrained=pretrained)
    model = model.to(device).eval()
    tokenizer = open_clip.get_tokenizer(model_name)

    names = []
    prototypes = []
    for name, prompts in DEGRADATION_PROMPT_GROUPS.items():
        text_features = encode_text(model, tokenizer, prompts, device)
        text_features = F.normalize(text_features, dim=-1)
        prototype = F.normalize(text_features.mean(dim=0, keepdim=True), dim=-1).squeeze(0)
        names.append(name)
        prototypes.append(prototype.cpu())

    return names, torch.stack(prototypes, dim=0)


def resolve_output_path(output: str, model_name: str) -> Path:
    output = str(output).strip()
    if not output or output.lower() == "auto":
        safe_model_name = model_name.replace("/", "_")
        return Path(f"pretrained/degradation_text_prototypes_{safe_model_name}.pt")
    return Path(output)


def save_prototypes(names, prototypes, model_name: str, pretrained: str, output: str) -> None:
    output = resolve_output_path(output, model_name)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "names": names,
            "prototypes": prototypes,
            "model_name": model_name,
            "pretrained": pretrained,
        },
        output,
    )
    print(f"Saved {len(names)} degradation prototypes to {output}")
    print(f"Prototype shape: {tuple(prototypes.shape)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-name", default="convnext_large_d_320")
    parser.add_argument("--pretrained", default="./pretrained/convnext_l.bin")
    parser.add_argument("--output", default="auto")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--build-both",
        action="store_true",
        help="Build both convnext_base_w_320 and convnext_large_d_320 prototype files.",
    )
    args = parser.parse_args()

    if args.build_both:
        for model_name, pretrained in MODEL_VARIANTS.values():
            names, prototypes = build_prototypes(model_name, pretrained, args.device)
            save_prototypes(names, prototypes, model_name, pretrained, "auto")
        return

    names, prototypes = build_prototypes(args.model_name, args.pretrained, args.device)
    save_prototypes(names, prototypes, args.model_name, args.pretrained, args.output)


if __name__ == "__main__":
    main()
