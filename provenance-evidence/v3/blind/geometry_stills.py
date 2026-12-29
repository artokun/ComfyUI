"""Independent orientation and tilt tests with matched full and cropped controls."""
from __future__ import annotations

import argparse
import platform
import tempfile
from pathlib import Path

import PIL
from PIL import Image, JpegImagePlugin, features

from crops import SIDE, load_pair
from evaluate import HERE, FLAGS, LEGEND, MODELS, MODES, classify, counts, read_image, save

ORIENTATIONS = {
    "mirror_left_right": Image.Transpose.FLIP_LEFT_RIGHT,
    "mirror_top_bottom": Image.Transpose.FLIP_TOP_BOTTOM,
    "rotate_90_ccw": Image.Transpose.ROTATE_90,
    "rotate_180": Image.Transpose.ROTATE_180,
    "rotate_270_ccw": Image.Transpose.ROTATE_270,
    "reflect_main_diagonal": Image.Transpose.TRANSPOSE,
    "reflect_anti_diagonal": Image.Transpose.TRANSVERSE,
}
TILTS = (-1, 0.25, 1, 2)


def variants(source):
    yield "identity", "identity", source
    for label, op in ORIENTATIONS.items():
        yield "orientation", label, source.transpose(op)
    for angle in TILTS:
        yield "tilt", f"rotate_{angle}_degrees_ccw", source.rotate(
            angle, resample=Image.Resampling.BICUBIC, expand=False, fillcolor=(0, 0, 0))


def batch(sources, expected, cropped):
    suffix = "jpg" if cropped else "png"
    rows = []
    with tempfile.TemporaryDirectory(dir=HERE) as folder:
        for idx, pair in enumerate(zip(*(variants(sources[f]) for f in FLAGS), strict=True)):
            group, label = pair[0][:2]
            row = {"group": group, "edit": label, **{mode: {} for mode in MODES}}
            for member, (flag, (kind, name, im)) in enumerate(zip(FLAGS, pair, strict=True)):
                if (kind, name) != (group, label) or im.size != sources[flag].size:
                    raise ValueError("Mismatched edit parameters or dimensions")
                path = Path(folder) / f"item-{idx * 2 + member}.{suffix}"
                if cropped:
                    im.save(path, "JPEG", quality=90, subsampling=2)
                    with Image.open(path) as test:
                        if test.size != (500, 500) or JpegImagePlugin.get_sampling(test) != 2:
                            raise ValueError("Expected a 500 x 500 JPEG with 4:2:0 subsampling")
                else:
                    im.save(path, "PNG", compress_level=1)
                for mode in MODES:
                    row[mode][flag] = classify(read_image(path, mode), expected[flag])
                path.unlink()
            rows.append(row)
    summary = {group: {m: counts(r[m][f] for r in rows if r["group"] == group for f in FLAGS)
                       for m in MODES} for group in ("identity", "orientation", "tilt")}
    return {"counts_by_group": summary, "rows": rows}


def run(model):
    sources, expected = load_pair(model, MODES)
    w, h = sources["on"].size
    x, y = 2 * ((w - SIDE) * 57 // 200) + 1, 2 * ((h - SIDE) * 43 // 200) + 1
    box = (x, y, x+SIDE, y+SIDE)
    if box[2] > w or box[3] > h:
        raise ValueError("Crop outside source")
    crop = {flag: im.crop(box) for flag, im in sources.items()}
    tests = {"full_png": batch(sources, expected, False),
             "crop_jpeg": batch(crop, expected, True)}
    report = {
        "source": model, "size_px": [w, h], "crop_xy": [x, y], "crop_side_px": SIDE,
        "versions": {"python": platform.python_version(), "Pillow": PIL.__version__,
                     "jpeg": features.version("jpg")},
        "legend": LEGEND, "tilts_ccw_degrees": TILTS,
        "method": "Start each transform from original RGB or a fixed 500 px off-grid square. "
                  "Apply one exact orientation by transposition or one tilt by bicubic rotation "
                  "with a fixed canvas and black fill. Encode the full image as a metadata-free "
                  "PNG or the transformed crop once as a Q90 JPEG with 4:2:0 sampling. "
                  "Read each file twice and compare to its original on or off claim. "
                  "Identity re-exports are counted separately.",
        "tests": tests,
    }
    save(f"geometry-{model}.json", report)
    for key, test in tests.items():
        print(model, key, test["counts_by_group"], flush=True)
    return not any(t["W"] or t["F"] or (group == "identity" and t["M"])
                   for test in tests.values() for group, modes in test["counts_by_group"].items()
                   for t in modes.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS)
    args = parser.parse_args()
    outcomes = [run(m) for m in ((args.model,) if args.model else MODELS)]
    return 0 if all(outcomes) else 1


if __name__ == "__main__":
    raise SystemExit(main())
