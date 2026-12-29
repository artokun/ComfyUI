"""Blind paired 500 x 500 crop tests. The public reader receives the JPEG itself."""
from __future__ import annotations

import argparse
import platform
import tempfile
from pathlib import Path

import PIL
from PIL import Image, JpegImagePlugin, features

from evaluate import FLAGS, LEGEND, MODELS, MODES, classify, counts, read_image, save

HERE = Path(__file__).resolve().parent
SIDE = 500
QUALITIES = (90, 95, 85)
HOLDOUT_PERCENT = ((13, 21), (79, 34), (61, 82), (39, 9))


def positions(width, height):
    dx, dy = width - SIDE, height - SIDE
    if min(dx, dy) < 1:
        raise ValueError("Need images larger than 500 px on both axes")
    named = [
        ("top-left", 0, 0),
        ("top-right", dx, 0),
        ("bottom-left", 0, dy),
        ("bottom-right", dx, dy),
        ("center", dx // 2, dy // 2),
        ("offset-27-61", dx * 27 // 100, dy * 61 // 100),
    ]
    for name, x, y in named:
        yield "requested", name, x, y
    # Map each selected fraction of the available travel to the odd pixel
    # in its two-pixel interval. Neither axis aligns to an 8 px block.
    for px, py in HOLDOUT_PERCENT:
        x = 2 * (dx * px // 200) + 1
        y = 2 * (dy * py // 200) + 1
        yield "holdout", f"odd-{px}-{py}", x, y


def load_pair(model, modes):
    sources, expected = {}, {}
    for flag in FLAGS:
        path = HERE.parent / "output" / "images" / f"{model}-{flag}.png"
        with Image.open(path) as original:
            if original.mode != "RGB" or original.format != "PNG":
                raise ValueError(f"Expected an RGB PNG at {path}")
            # New RGB storage discards all original metadata.
            sources[flag] = Image.frombytes("RGB", original.size, original.tobytes())
        reads = [read_image(path, mode) for mode in modes]
        if len(set(reads)) != 1 or (reads[0] is None) != (flag == "off"):
            raise ValueError(f"Unexpected original control for {path.name}")
        expected[flag] = reads[0]
    if sources["on"].size != sources["off"].size:
        raise ValueError(f"Mismatched input pair for {model}")
    return sources, expected


def save_crop(source, path, box, quality):
    source.crop(box).save(path, "JPEG", quality=quality, subsampling=2)
    with Image.open(path) as encoded:
        if (encoded.format != "JPEG" or encoded.mode != "RGB" or
                encoded.size != (SIDE, SIDE) or JpegImagePlugin.get_sampling(encoded) != 2):
            raise ValueError("Expected a 500 x 500 RGB JPEG at 4:2:0")
        encoded.load()


def batch(model, quality, modes, sources, expected):
    size = sources["on"].size
    specs = list(positions(*size))
    if len({(x, y) for _, _, x, y in specs}) != 10:
        raise ValueError("Expected ten different crop positions")
    rows = []
    with tempfile.TemporaryDirectory(dir=HERE) as folder:
        for index, (group, name, x, y) in enumerate(specs):
            box = x, y, x + SIDE, y + SIDE
            if x < 0 or y < 0 or box[2] > size[0] or box[3] > size[1]:
                raise ValueError(f"Crop outside the source at {name}")
            row = {"group": group, "position": name, "xy": [x, y], **{m: {} for m in modes}}
            for member, flag in enumerate(FLAGS):
                path = Path(folder) / f"sample-{2*index + member}.jpg"
                save_crop(sources[flag], path, box, quality)
                for mode in modes:
                    row[mode][flag] = classify(read_image(path, mode), expected[flag])
                path.unlink()
            rows.append(row)
    summary = {
        g: {m: counts(row[m][flag] for row in rows if row["group"] == g for flag in FLAGS)
            for m in modes}
        for g in ("requested", "holdout")
    }
    suffix = "" if "recover" in modes else "-default"
    save(f"crops-{model}-q{quality}{suffix}.json", {
        "versions": {"python": platform.python_version(), "Pillow": PIL.__version__,
                     "jpeg": features.version("jpg")},
        "source": model, "source_size_px": size, "crop_size_px": [SIDE, SIDE],
        "jpeg_quality": quality, "subsampling": "4:2:0", "modes": modes,
        "controls": "Original on claim present and consistent in selected modes. Original off null.",
        "method": "Each zero-based (x,y) denotes the top-left of a 500 x 500 crop taken "
                  "directly from the original RGB source. No resizing. Encode once and "
                  "pass the actual JPEG to the reader. Q90 requested positions are primary. "
                  "Count holdouts separately. Exact matches compare full JSON objects.",
        "legend": LEGEND, "counts_by_group": summary, "rows": rows,
    })
    print(model, quality, summary, flush=True)
    return not any(t["W"] or t["F"] for group in summary.values() for t in group.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, help="Restrict to one original pair")
    parser.add_argument("--quality", type=int, nargs="+", choices=QUALITIES + (80, 75, 70), default=QUALITIES,
                        help="JPEG qualities to run in order. Default 90, 95, 85")
    parser.add_argument("--recover", action="store_true", help="Test recovery as well as default")
    args = parser.parse_args()
    modes = MODES if args.recover else ("default",)
    models = (args.model,) if args.model else MODELS
    pairs = {model: load_pair(model, modes) for model in models}
    passed = True
    for quality in dict.fromkeys(args.quality):
        for model in models:
            passed = batch(model, quality, modes, *pairs[model]) and passed
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
