#!/usr/bin/env python3
"""Generate reference values from the upstream Python implementation.

Run with:  .venv/bin/python tools/reference.py
Writes tests/data/reference.json (used by tests/test_parity.nim).
"""

import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "upstream"))

from sift import SIFT, SIFTConfig  # noqa: E402
from sift.preprocessing import preprocess, compute_image_stats  # noqa: E402
from sift.gaussian import build_gaussian_pyramid  # noqa: E402
from sift.dog import build_dog_pyramid  # noqa: E402
from sift.keypoints import detect_keypoints  # noqa: E402
from sift.orientation import assign_orientations  # noqa: E402
from sift.descriptors import compute_descriptors  # noqa: E402
from sift.matching import match_descriptors  # noqa: E402


def blob_image(size=128):
    image = np.zeros((size, size), dtype=np.float64)
    y, x = np.ogrid[:size, :size]
    for cx, cy, sigma in [(32, 32, 10), (96, 32, 8), (64, 96, 12)]:
        image += np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * sigma ** 2))
    image = (image - image.min()) / (image.max() - image.min() + 1e-10)
    return image


def f(v):
    return round(float(v), 9)


def rnd(v):
    return [round(float(x), 9) for x in np.ravel(v)]


def main():
    image = blob_image()
    config = SIFTConfig()

    pre = preprocess(image)
    stats = compute_image_stats(pre)

    gaussian, sigmas = build_gaussian_pyramid(pre, config)
    dog = build_dog_pyramid(gaussian)

    kps = detect_keypoints(dog, gaussian, sigmas, config, image_std=stats["std"])
    oriented = assign_orientations(kps, gaussian, config)
    desc = compute_descriptors(oriented, gaussian, config)

    yGrid, xGrid = np.ogrid[:image.shape[0], :image.shape[1]]
    noisy = np.clip(
        image + 0.05 * np.sin(xGrid * 0.7) * np.cos(yGrid * 0.5), 0, 1)
    sift = SIFT()
    kps2, desc2 = sift.detect_and_compute(noisy)
    matches = match_descriptors(desc, desc2, ratio_threshold=0.75)

    data = {
        "image": {
            "size": int(image.shape[0]),
            "samples": [
                f(image[0, 0]), f(image[10, 20]), f(image[64, 64]),
                f(image[127, 127]), f(image[32, 32]),
            ],
        },
        "stats": {k: float(v) for k, v in stats.items()},
        "pyramid": {
            "num_octaves": len(gaussian),
            "num_scales": len(gaussian[0]),
            "shapes": [[list(map(int, im.shape)) for im in octave] for octave in gaussian],
            "sigmas": rnd(sigmas[0]),
            "octave0_level0_samples": [
                f(gaussian[0][0][0, 0]),
                f(gaussian[0][0][10, 20]),
                f(gaussian[0][0][64, 64]),
                f(gaussian[0][0][127, 127]),
            ],
            "octave0_level3_samples": [
                f(gaussian[0][3][0, 0]),
                f(gaussian[0][3][10, 20]),
                f(gaussian[0][3][64, 64]),
                f(gaussian[0][3][127, 127]),
            ],
        },
        "dog": {
            "num_octaves": len(dog),
            "num_scales": len(dog[0]),
            "octave0_level0_samples": [
                f(dog[0][0][0, 0]),
                f(dog[0][0][10, 20]),
                f(dog[0][0][64, 64]),
                f(dog[0][0][127, 127]),
            ],
            "sums": [float(np.sum(dog[0][i])) for i in range(len(dog[0]))],
        },
        "keypoints": {
            "count_before_orientation": len(kps),
            "count": len(oriented),
            "items": [
                {
                    "x": round(kp.x, 9),
                    "y": round(kp.y, 9),
                    "octave": int(kp.octave),
                    "scale": round(kp.scale, 9),
                    "orientation": round(kp.orientation, 9),
                    "response": round(kp.response, 9),
                }
                for kp in oriented
            ],
        },
        "descriptors": {
            "shape": list(desc.shape),
            "norms": rnd(np.linalg.norm(desc, axis=1)),
            "sums": rnd(np.sum(desc, axis=1)),
            "first3": rnd(desc[:3]),
        },
        "matches": {
            "count": len(matches),
            "first10": [
                [int(m.query_idx), int(m.train_idx), round(float(m.distance), 9)]
                for m in matches[:10]
            ],
        },
    }

    out_dir = os.path.join(ROOT, "tests", "data")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, "reference.json")
    with open(out, "w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=1)
    print(f"wrote {out}")
    print(
        f"keypoints={len(oriented)} descriptors={desc.shape} "
        f"matches={len(matches)} octaves={len(gaussian)}"
    )


if __name__ == "__main__":
    main()
