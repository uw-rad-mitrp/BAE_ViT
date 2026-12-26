#!/usr/bin/env python3
"""Estimate bone age from a hand radiograph with the BAE-ViT ONNX model.

    pip install onnxruntime huggingface_hub pillow numpy
    python predict.py hand.png --sex male                 # center crop: one pass
    python predict.py hand.png --sex male --multi-crop    # median of 10 random crops

The model is downloaded from https://huggingface.co/mitrp/bae-vit on first use (pass --model to use a local
onnx/baevit.onnx). No GPU and none of the training code are needed.

Both test-time strategies are the ones in this repository's evaluation code, as reported in Table 1 of the paper
(mean absolute error on the RSNA test set: 4.4 months center crop, 4.1 months multi-crop):

    center crop  Resize(585, bicubic) -> CenterCrop(512)                        data/build.py build_transform
    multi-crop   Resize(665, bicubic) -> RandomCrop(512, padding=4), 10 crops,  data/build.py med_multi_crop_transform
                 median of the 10 outputs                                       main.py

The original code draws the random crops from torch's global RNG. Here they come from a small fixed-seed
generator (mulberry32, seed 0), the same one the web demo uses, so an image always gives the same answer and
this script and https://uw-rad-mitrp.github.io/BAE_ViT/ agree.

Research use only. Not a medical device; not for clinical decisions.
Model weights: CC BY-NC 4.0. This script: MIT.
"""
import argparse

import numpy as np
from PIL import Image

INPUT_SIZE = 512
CENTER_RESIZE = 585      # int(256 / 224 * 512)
MULTI_CROP_RESIZE = 665  # int(1.3 * 512)
MULTI_CROP_PADDING = 4
MULTI_CROP_COUNT = 10
MULTI_CROP_SEED = 0


def load_session(model_path=None):
    """ONNX Runtime session for onnx/baevit.onnx (downloaded from Hugging Face unless a path is given)."""
    import onnxruntime as ort
    if model_path is None:
        from huggingface_hub import snapshot_download
        # config.json describes the model. It is also the file Hugging Face counts as a download of this
        # repository (https://huggingface.co/docs/hub/models-download-stats), so it is fetched with the weights.
        root = snapshot_download("mitrp/bae-vit", allow_patterns=["config.json", "onnx/*"])
        model_path = root + "/onnx/baevit.onnx"
    return ort.InferenceSession(model_path)


def _resize_short_side(img, size):
    """torchvision Resize(int): short side -> size, long side -> int(size * long / short)."""
    w, h = img.size
    return img.resize((size, int(size * h / w)) if w <= h else (int(size * w / h), size), Image.BICUBIC)


def center_crop(img):
    """Grayscale PIL image -> one (1, 1, 512, 512) float32 array in [0, 1]."""
    img = _resize_short_side(img, CENTER_RESIZE)
    w, h = img.size
    left, top = round((w - INPUT_SIZE) / 2), round((h - INPUT_SIZE) / 2)
    crop = img.crop((left, top, left + INPUT_SIZE, top + INPUT_SIZE))
    return [np.asarray(crop, np.float32)[None, None] / 255]


def _mulberry32(seed):
    """mulberry32 PRNG; yields floats in [0, 1). Identical to the generator in web/site/js/preprocess.js."""
    a = seed & 0xFFFFFFFF
    while True:
        a = (a + 0x6D2B79F5) & 0xFFFFFFFF
        t = ((a ^ (a >> 15)) * (1 | a)) & 0xFFFFFFFF
        t = ((t + (((t ^ (t >> 7)) * (61 | t)) & 0xFFFFFFFF)) & 0xFFFFFFFF) ^ t
        yield (t ^ (t >> 14)) / 4294967296


def multi_crop_offsets(width, height, count=MULTI_CROP_COUNT, seed=MULTI_CROP_SEED):
    """(top, left) of each crop in the zero-padded resized image, as torchvision RandomCrop draws them."""
    rng = _mulberry32(seed)
    pad = MULTI_CROP_PADDING
    return [(int(next(rng) * (height + 2 * pad - INPUT_SIZE + 1)), int(next(rng) * (width + 2 * pad - INPUT_SIZE + 1)))
            for _ in range(count)]


def multi_crop(img, count=MULTI_CROP_COUNT, seed=MULTI_CROP_SEED):
    """Grayscale PIL image -> `count` (1, 1, 512, 512) float32 arrays in [0, 1]."""
    img = _resize_short_side(img, MULTI_CROP_RESIZE)
    pad = MULTI_CROP_PADDING
    padded = np.zeros((img.height + 2 * pad, img.width + 2 * pad), np.float32)
    padded[pad:-pad, pad:-pad] = np.asarray(img, np.float32) / 255
    return [padded[None, None, top:top + INPUT_SIZE, left:left + INPUT_SIZE]
            for top, left in multi_crop_offsets(img.width, img.height, count, seed)]


def predict(image, male, multi_crop_test=False, session=None):
    """Bone age in months.

    image: path or PIL image of a hand radiograph (bone bright). male: True/False.
    multi_crop_test: False for one center crop, True for the median of 10 random crops.
    """
    session = session or load_session()
    img = (image if isinstance(image, Image.Image) else Image.open(image)).convert("L")
    sex = np.array([1 if male else 0], np.int64)
    outputs = sorted(float(session.run(None, {"image": x, "male": sex})[0][0])
                     for x in (multi_crop(img) if multi_crop_test else center_crop(img)))
    return outputs[(len(outputs) - 1) // 2]  # torch.median(): the lower middle value for an even count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="BAE-ViT bone age estimation (research use only).")
    parser.add_argument("image", help="hand radiograph, PNG or JPEG, bone bright")
    parser.add_argument("--sex", required=True, choices=["male", "female"])
    parser.add_argument("--multi-crop", action="store_true", help="median of 10 random crops instead of one center crop")
    parser.add_argument("--model", help="path to a local onnx/baevit.onnx (default: download from Hugging Face)")
    args = parser.parse_args()
    months = predict(args.image, args.sex == "male", args.multi_crop, load_session(args.model))
    years, rem = divmod(round(max(months, 0)), 12)
    print(f"{months:.1f} months ({years} y {rem} mo), {args.sex}, {'multi-crop' if args.multi_crop else 'center crop'}")
