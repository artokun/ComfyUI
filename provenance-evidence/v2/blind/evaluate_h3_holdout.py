"""MiniMax H3 Image holdout with nine independent paired edits and public reads only."""

from __future__ import annotations

import io
import json
import platform
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import PIL
from PIL import Image, ImageDraw, ImageOps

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


def jpeg(im, quality):
    with io.BytesIO() as stream:
        im.save(stream, "JPEG", quality=quality, subsampling=2)
        stream.seek(0)
        with Image.open(stream) as decoded:
            return decoded.convert("RGB")


def edits(im):
    lanczos = Image.Resampling.LANCZOS
    yield (
        "Rotate 90 degrees clockwise, lossless transpose",
        im.transpose(Image.Transpose.ROTATE_270),
    )
    yield (
        "Square share, Lanczos 1080x1080, JPEG 4:2:0 Q82",
        jpeg(im.resize((1080, 1080), lanczos), 82),
    )
    portrait = ImageOps.fit(im, (1080, 1350), method=lanczos, centering=(0.5, 0.5))
    yield (
        "Centered portrait feed, Lanczos fit 1080x1350, JPEG 4:2:0 Q85",
        jpeg(portrait, 85),
    )
    yield (
        "White print border, 48 px on each side",
        ImageOps.expand(im, border=48, fill="white"),
    )
    slide = Image.new("RGB", (1920, 1080), "black")
    slide.paste(im.resize((1080, 1080), lanczos), (420, 0))
    yield "Widescreen slide, centered 1080x1080 Lanczos on black 1920x1080", slide
    caption = im.copy()
    draw = ImageDraw.Draw(caption, "RGBA")
    draw.rectangle((0, 1856, 2047, 2047), fill=(0, 0, 0, 160))
    draw.text((1024, 1952), "Sample caption", anchor="mm", fill="white", font_size=64)
    yield "Bottom 192 px black band alpha 160/255, white 64 px Sample caption", caption
    yield (
        "Video levels, RGB full range to 16 through 235",
        im.point([round(16 + i * 219 / 255) for i in range(256)] * 3),
    )
    y, cb, cr = im.convert("YCbCr").split()

    def subsample(channel):
        reduced = channel.resize((1024, 1024), Image.Resampling.BOX)
        return reduced.resize(im.size, Image.Resampling.BILINEAR)

    yield (
        "YCbCr 4:2:0, box chroma reduction then bilinear restoration",
        Image.merge("YCbCr", (y, subsample(cb), subsample(cr))).convert("RGB"),
    )
    first = jpeg(im.resize((1600, 1600), lanczos), 82)
    second = jpeg(first.resize((1024, 1024), lanczos), 75)
    yield "Two shares, Lanczos 1600 then 1024 square, JPEG 4:2:0 Q82 then Q75", second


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
        if len(rows) != 9:
            raise ValueError("Expected nine edits")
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
            "Each JPEG step includes a full lossy encode and decode before PNG storage.",
            "counts_excluding_originals": counts,
            "rows": rows,
        }
        staged = Path(temp) / "h3-holdout.json"
        staged.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        staged.replace(HERE / staged.name)
    print(counts)
    return 1 if any(c["W"] or c["F"] for c in counts.values()) else 0


if __name__ == "__main__":
    raise SystemExit(main())
