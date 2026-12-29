"""Additional tilt angles fixed after the initial orientation test and before this run."""
from __future__ import annotations

import argparse
import platform
import tempfile
from pathlib import Path

import PIL
from PIL import Image, JpegImagePlugin, features

from crops import SIDE, load_pair
from evaluate import HERE, FLAGS, LEGEND, MODELS, MODES, classify, counts, read_image, save

ANGLES = (-1.4, -0.8, 0.37, 2.35)


def run(model):
    sources, expected = load_pair(model, MODES)
    w, h = sources["on"].size
    x, y = 2 * ((w - SIDE) * 57 // 200) + 1, 2 * ((h - SIDE) * 43 // 200) + 1
    box = (x, y, x + SIDE, y + SIDE)
    if box[2] > w or box[3] > h:
        raise ValueError("Crop outside the source")
    tests = {}
    for name, suffix in (("full_png", "png"), ("crop_jpeg", "jpg")):
        rows = []
        with tempfile.TemporaryDirectory(dir=HERE) as folder:
            for idx, angle in enumerate(ANGLES):
                row = {"angle_degrees_ccw": angle, **{mode: {} for mode in MODES}}
                for member, flag in enumerate(FLAGS):
                    source = sources[flag] if suffix == "png" else sources[flag].crop(box)
                    tilted = source.rotate(angle, resample=Image.Resampling.BICUBIC,
                                           expand=False, fillcolor=(0, 0, 0))
                    path = Path(folder) / f"item-{2*idx + member}.{suffix}"
                    if suffix == "png":
                        tilted.save(path, "PNG", compress_level=1)
                    else:
                        tilted.save(path, "JPEG", quality=90, subsampling=2)
                        with Image.open(path) as encoded:
                            if encoded.size != (SIDE, SIDE) or JpegImagePlugin.get_sampling(encoded) != 2:
                                raise ValueError("Expected a 500 px JPEG with 4:2:0 sampling")
                    for mode in MODES:
                        row[mode][flag] = classify(read_image(path, mode), expected[flag])
                    path.unlink()
                rows.append(row)
        tally = {m: counts(r[m][f] for r in rows for f in FLAGS) for m in MODES}
        tests[name] = {"rows": rows, "counts": tally}
        print(model, name, rows, tally, flush=True)
    save(f"geometry-tilt-holdout-{model}.json", {
        "source": model, "size_px": [w, h], "crop_xy": [x, y], "crop_side_px": SIDE,
        "versions": {"python": platform.python_version(), "Pillow": PIL.__version__,
                     "jpeg": features.version("jpg")},
        "legend": LEGEND, "method": "Four held-out angles on the same full RGB images and "
                  "500 px off-grid crops as the orientation test. Apply one bicubic rotation "
                  "to the source or crop with fixed canvas and black fill. Save full inputs "
                  "as PNG, cropped inputs as Q90 4:2:0 JPEG. Compare full claims with original "
                  "controls in both modes. Positive angles rotate counterclockwise.",
        "tests": tests,
    })
    return not any(t["W"] or t["F"] for r in tests.values() for t in r["counts"].values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS)
    args = parser.parse_args()
    outcomes = [run(model) for model in ((args.model,) if args.model else MODELS)]
    return 0 if all(outcomes) else 1


if __name__ == "__main__":
    raise SystemExit(main())
