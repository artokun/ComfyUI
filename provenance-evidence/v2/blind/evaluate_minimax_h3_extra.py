"""Independent MiniMax H3 Image follow-up with ten paired edits and public reads only."""

from __future__ import annotations

import json
import platform
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import PIL
from PIL import Image, ImageFilter, ImageOps

from read_public import inspect_image

HERE = Path(__file__).resolve().parent
MODES = ("default", "recover")
FLAGS = ("on", "off")
LEGEND = {
    "E": "exact full claim",
    "M": "missing",
    "W": "wrong",
    "N": "negative remained null",
    "F": "non-null negative",
}


def as_rgb(values):
    return Image.fromarray(np.clip(np.rint(values), 0, 255).astype(np.uint8))


def edits(im):
    width, height = im.size
    rgb = np.asarray(im, dtype=np.float64)
    yield "Horizontal flip", ImageOps.mirror(im)
    yield (
        "Rotate 0.5 degrees CCW, bicubic, fixed canvas, black fill",
        im.rotate(
            0.5, resample=Image.Resampling.BICUBIC, expand=False, fillcolor=(0, 0, 0)
        ),
    )
    shifted = np.pad(rgb, ((5, 0), (3, 0), (0, 0)), mode="edge")
    yield (
        "Shift right 3 px and down 5 px, repeat edges",
        as_rgb(shifted[:height, :width]),
    )
    yield (
        "Resize width to 90%, unchanged height, bicubic",
        im.resize((round(width * 0.9), height), Image.Resampling.BICUBIC),
    )
    hue, saturation, value = im.convert("HSV").split()
    hue = hue.point([(h + 8) % 256 for h in range(256)])
    yield (
        "Pillow HSV hue +8 modulo 256",
        Image.merge("HSV", (hue, saturation, value)).convert("RGB"),
    )
    y = np.linspace(-1, 1, height)[:, None]
    x = np.linspace(-1, 1, width)[None, :]
    gain = 1 - 0.15 * (x * x + y * y)
    yield (
        "Vignette RGB gain 1 - 0.15*(x^2+y^2), axes [-1,1]",
        as_rgb(rgb * gain[..., None]),
    )
    yield (
        "128 colors, median cut, no dithering",
        im.quantize(
            colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE
        ).convert("RGB"),
    )
    yield "3x3 median filter", im.filter(ImageFilter.MedianFilter(3))
    rng = np.random.Generator(np.random.PCG64(20261230))
    noise = rng.poisson(4, size=rgb.shape) - 4
    yield (
        "Add Poisson(4) minus 4 per RGB channel, PCG64 seed 20261230",
        as_rgb(rgb + noise),
    )
    band = rgb.copy()
    band[-(height // 8) :] *= 0.5
    yield "Bottom eighth, RGB gain 0.5", as_rgb(band)


def inspect(path, mode):
    claim = inspect_image(str(path), mode == "recover")
    if claim is None:
        return None
    if not isinstance(claim, dict):
        raise TypeError("Expected a claim dictionary or None")
    return json.dumps(claim, sort_keys=True, separators=(",", ":"), allow_nan=False)


def classify(actual, expected):
    if expected is None:
        return "N" if actual is None else "F"
    return "M" if actual is None else "E" if actual == expected else "W"


def main():
    sources, expected = {}, {}
    for flag in FLAGS:
        path = HERE.parent / "output" / "images" / f"minimax-h3-{flag}.png"
        with Image.open(path) as original:
            if original.mode != "RGB" or original.size != (2048, 2048):
                raise ValueError(f"Expected 2048 px square RGB input at {path}")
            sources[flag] = Image.fromarray(np.array(original))
        control = [inspect(path, mode) for mode in MODES]
        if control[0] != control[1] or (control[0] is None) != (flag == "off"):
            raise ValueError(f"Unexpected control read for {path.name}")
        expected[flag] = control[0]
    rows = []
    with tempfile.TemporaryDirectory(dir=HERE) as temp:
        pairs = zip(edits(sources["on"]), edits(sources["off"]), strict=True)
        for index, ((label, positive), (other_label, negative)) in enumerate(pairs):
            if label != other_label or positive.size != negative.size:
                raise ValueError("Edit mismatch between paired controls")
            row = {"edit": label, "size_px": positive.size, **{m: {} for m in MODES}}
            for member, (image, flag) in enumerate(
                ((positive, "on"), (negative, "off"))
            ):
                path = Path(temp) / f"sample-{2 * index + member}.png"
                Image.fromarray(np.array(image)).save(path, compress_level=1)
                for mode in MODES:
                    row[mode][flag] = classify(inspect(path, mode), expected[flag])
                path.unlink()
            rows.append(row)
        if len(rows) != 10:
            raise ValueError("Expected ten edits")
        counts = {}
        for mode in MODES:
            tally = Counter(r[mode][f] for r in rows for f in FLAGS)
            counts[mode] = {c: tally[c] for c in LEGEND}
        report = {
            "versions": {
                "python": platform.python_version(),
                "Pillow": PIL.__version__,
                "numpy": np.__version__,
            },
            "source": "minimax-h3",
            "size_px": 2048,
            "legend": LEGEND,
            "controls": "Both modes agreed on the original on claim and returned null on off.",
            "method": "Each edit starts from original RGB pixels. Save fresh PNG. "
            "Match full canonical JSON against each unedited control. "
            "Float RGB operations use nearest-even rounding and clip to [0,255].",
            "counts_excluding_originals": counts,
            "rows": rows,
        }
        staged = Path(temp) / "minimax-h3-extra-results.json"
        staged.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        staged.replace(HERE / staged.name)
    print(counts)
    return 1 if any(c["W"] or c["F"] for c in counts.values()) else 0


if __name__ == "__main__":
    raise SystemExit(main())
