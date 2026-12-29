"""Local Nano Banana 3 paired BP1 replay. No claim objects or image data in reports."""
from __future__ import annotations

import argparse
import json
import platform
import sys
import tempfile
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import PIL
from PIL import Image, JpegImagePlugin, features

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "blind"))

from crops import SIDE, positions
from evaluate import EDITS, LEGEND, MODES, classify, counts, edit, read_image
from evaluate_krea2_extra import edits as extra_edits
from geometry_stills import variants as geometry_variants
from geometry_tilt_holdout import ANGLES

FILES = {"on": HERE / "local" / "vae-on.png", "off": HERE / "local" / "vae-off.png",
         "original": HERE / "original.png"}
QUALITIES = (90, 95, 85, 80, 75, 70)
PAIR = ("on", "off")
SHEARS = (-0.01, -0.005, 0.005, 0.01)
SUITES = ("standard", "extra", "crops", "geometry", "tilts", "shear")


def save(name, data):
    with tempfile.TemporaryDirectory(dir=HERE / "local") as tmp:
        dest = Path(tmp) / f"nano-{name}.json"
        dest.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
        dest.replace(HERE / dest.name)


def controls():
    inputs, info, claims = {}, {}, {}
    for label, path in FILES.items():
        with Image.open(path) as original:
            rgb = original.convert("RGB")
            inputs[label] = Image.frombytes("RGB", rgb.size, rgb.tobytes())
            info[label] = {"format": original.format, "size_px": original.size,
                           "mode": original.mode}
        claims[label] = {mode: read_image(path, mode) for mode in MODES}
    if inputs["on"].size != inputs["off"].size:
        raise ValueError("The two VAE images must have the same dimensions")
    if inputs["on"].width != inputs["on"].height or inputs["on"].width <= SIDE:
        raise ValueError("The VAE images must be square and larger than 500 px")
    reference = claims["on"]["default"]
    if reference is None or claims["on"]["recover"] != reference:
        raise ValueError("The VAE-on control must return the same complete claim in both modes")
    expected = {"on": reference, "off": None, "original": None}
    codes = {m: {label: classify(claims[label][m], expected[label]) for label in FILES}
             for m in MODES}
    print("Original controls", info, codes, flush=True)
    save("controls", {
        "versions": {"python": platform.python_version(), "Pillow": PIL.__version__,
                     "numpy": np.__version__, "jpeg": features.version("jpg"),
                     "webp": features.version("webp")},
        "inputs": info, "legend": LEGEND, "reads": codes,
        "method": "Read the three untouched files directly. Use the complete VAE-on claim as "
                  "the reference for its derivatives. Require null on the VAE-off image and its edits. The unedited original is an additional negative. "
                  "E on the VAE-on control denotes agreement between default and recovery.",
    })
    return inputs, expected, not any("F" in row.values() for row in codes.values())


def shear(im, axis, coefficient):
    w, h = im.size
    if axis == "horizontal":
        inverse = (1, -coefficient, coefficient*h/2, 0, 1, 0)
    else:
        inverse = (1, 0, 0, -coefficient, 1, coefficient*w/2)
    return im.transform(im.size, Image.Transform.AFFINE, inverse,
                        resample=Image.Resampling.BICUBIC, fillcolor=(0, 0, 0))


def samples(suite, source):
    w, h = source.size
    if suite == "standard":
        for name, value in EDITS:
            yield "standard", name, value, None, None, edit(source, name, value)
        return
    if suite == "extra":
        for name, image in extra_edits(source):
            yield "extra", name, None, None, None, image
        return
    if suite == "crops":
        for quality in QUALITIES:
            for group, label, x, y in positions(w, h):
                box = x, y, x + SIDE, y + SIDE
                if box[2] > w or box[3] > h:
                    raise ValueError("Crop exceeds input dimensions")
                yield f"q{quality}-{group}", label, quality, quality, (x,y), source.crop(box)
        return
    x, y = 2*((w-SIDE)*57//200)+1, 2*((h-SIDE)*43//200)+1
    if x + SIDE > w or y + SIDE > h:
        raise ValueError("Geometry crop exceeds input dimensions")
    for fmt, im, quality, xy in (("full", source, None, None),
                                 ("crop", source.crop((x,y,x+SIDE,y+SIDE)), 90, (x,y))):
        if suite == "geometry":
            for group, label, result in geometry_variants(im):
                if group != "identity":
                    yield f"{fmt}-{group}", label, None, quality, xy, result
        elif suite == "tilts":
            for angle in ANGLES:
                rotated = im.rotate(angle, resample=Image.Resampling.BICUBIC,
                                    expand=False, fillcolor=(0,0,0))
                yield fmt, "tilt-degrees-ccw", angle, quality, xy, rotated
        elif suite == "shear":
            for axis in ("horizontal", "vertical"):
                for coefficient in SHEARS:
                    yield fmt, axis, coefficient, quality, xy, shear(im, axis, coefficient)


def read_sample(image, path, quality, expected):
    if quality is None:
        image.save(path, "PNG", compress_level=1)
    else:
        image.save(path, "JPEG", quality=quality, subsampling=2)
        with Image.open(path) as encoded:
            if encoded.size != (SIDE, SIDE) or JpegImagePlugin.get_sampling(encoded) != 2:
                raise ValueError("Unexpected JPEG format or dimensions")
    result = {mode: classify(read_image(path, mode), expected) for mode in MODES}
    path.unlink()
    return result


def summarize(rows):
    return {mode: {label: counts(r[mode][label] for r in rows) for label in PAIR}
            for mode in MODES}


def run_suite(suite, inputs, expected, workers):
    rows, pending = [], deque()

    def collect():
        target, label, job = pending.popleft()
        for mode, code in job.result().items():
            target[mode][label] = code

    with tempfile.TemporaryDirectory(dir=HERE / "local") as tmp:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for index, pair in enumerate(zip(*(samples(suite, inputs[l]) for l in PAIR), strict=True)):
                group, name, value, quality = pair[0][:4]
                row = {"group": group, "edit": name, "value": value, "size_px": {},
                       **{m: {} for m in MODES}}
                if quality is not None:
                    row.update(jpeg_quality=quality, xy={})
                for member, (label, sample) in enumerate(zip(PAIR, pair, strict=True)):
                    if sample[:4] != (group, name, value, quality):
                        raise ValueError("Unmatched transformations")
                    xy, im = sample[4:]
                    if quality is not None:
                        row["xy"][label] = xy
                    row["size_px"][label] = im.size
                    suffix = "jpg" if quality is not None else "png"
                    path = Path(tmp) / f"sample-{2*index+member}.{suffix}"
                    job = pool.submit(read_sample, im, path, quality, expected[label])
                    pending.append((row, label, job))
                    if len(pending) >= workers + 2:
                        collect()
                rows.append(row)
            while pending:
                collect()
    required = {"standard":34, "extra":10, "crops":60, "geometry":22, "tilts":8, "shear":16}
    if len(rows) != required[suite]:
        raise ValueError(f"Unexpected row count for {suite}")
    totals = summarize(rows)
    groups = {g: summarize([r for r in rows if r["group"] == g])
              for g in dict.fromkeys(r["group"] for r in rows)}
    save(suite, {"suite": suite, "legend": LEGEND, "counts": totals,
                 "counts_by_group": groups, "rows": rows})
    print(suite, totals, flush=True)
    return not any(record["W"] or record["F"] for mode in totals.values() for record in mode.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suites", nargs="+", choices=SUITES, default=SUITES)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    inputs, expected, passed = controls()
    for suite in dict.fromkeys(args.suites):
        passed = run_suite(suite, inputs, expected, args.workers) and passed
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
