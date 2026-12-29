"""Reproduce the blind, paired disclosure test with the ComfyUI branch reader."""
from __future__ import annotations

import io
import json
import platform
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import PIL
from PIL import Image, ImageEnhance, ImageFilter, ImageOps, features

from comfy_extras.image_provenance import watermark

HERE = Path(__file__).resolve().parent
INPUT = HERE.parent / "output" / "images"
SIZES = (704, 1000, 1416)
MODES = ("default", "recover")
EDITS = [
    ("PNG re-export", None),
    *(("Mono grain sigma", k) for k in (1, 3, 6, 12, 24)),
    *(("Saturation factor", k) for k in (0, 0.6, 1.3, 2)),
    ("Warm RGB gains", (1.06, 1, 0.92)),
    ("Cool RGB gains", (0.91, 1, 1.08)),
    ("Duotone", ("#152943", "#ffdfa2")),
    ("Autocontrast cutoff %", 1),
    ("Brightness factor", 1.15),
    ("Contrast factor", 1.25),
    ("Power curve exponent", 0.8),
    *(("Unsharp mask (radius, %, threshold)", x)
      for x in ((1, 80, 2), (1.5, 150, 3), (2, 200, 0))),
    *(("Gaussian blur radius", x) for x in (0.5, 1, 2)),
    *(("Lanczos down then up %", x) for x in (90, 75, 50, 25)),
    ("Lanczos down only %", 75),
    ("Center crop retained %, restored", 95),
    *(("JPEG 4:2:0 quality", x) for x in (95, 85, 75)),
    ("WebP quality", 90),
    ("Mixed export", None),
]


def inspect(path, mode):
    with Image.open(path) as image:
        pixels = np.asarray(image)
        claim = watermark.recover(pixels)[0] if mode == "recover" else watermark.extract(pixels)
    if claim is None:
        return None
    return json.dumps(claim, sort_keys=True, separators=(",", ":"), allow_nan=False)


def as_rgb(values):
    return Image.fromarray(np.clip(np.rint(values), 0, 255).astype(np.uint8))


def compressed(im, codec, **options):
    with io.BytesIO() as stream:
        im.save(stream, codec, **options)
        stream.seek(0)
        with Image.open(stream) as decoded:
            return decoded.convert("RGB")


def edit(im, name, k):
    n = im.width
    if name == "PNG re-export":
        return im
    if name == "Mono grain sigma":
        # The same standardized, channel-shared noise field for each pair and level.
        rng = np.random.Generator(np.random.PCG64(20261229 + n))
        return as_rgb(np.asarray(im) + k * rng.standard_normal((n, n, 1)))
    if name == "Saturation factor":
        return ImageEnhance.Color(im).enhance(k)
    if name.endswith("RGB gains"):
        return as_rgb(np.asarray(im) * np.array(k))
    if name == "Duotone":
        return ImageOps.colorize(im.convert("L"), *k)
    if name == "Autocontrast cutoff %":
        return ImageOps.autocontrast(im, cutoff=k)
    if name == "Brightness factor":
        return ImageEnhance.Brightness(im).enhance(k)
    if name == "Contrast factor":
        return ImageEnhance.Contrast(im).enhance(k)
    if name == "Power curve exponent":
        return as_rgb(255 * (np.asarray(im) / 255) ** k)
    if name.startswith("Unsharp mask"):
        return im.filter(ImageFilter.UnsharpMask(*k))
    if name == "Gaussian blur radius":
        return im.filter(ImageFilter.GaussianBlur(k))
    if name.startswith("Lanczos"):
        m = round(n * k / 100)
        small = im.resize((m, m), Image.Resampling.LANCZOS)
        return small if "only" in name else small.resize(im.size, Image.Resampling.LANCZOS)
    if name.startswith("Center crop"):
        m = round(n * k / 100)
        left = (n - m) // 2
        return im.crop((left, left, left + m, left + m)).resize(im.size, Image.Resampling.LANCZOS)
    if name.startswith("JPEG"):
        return compressed(im, "JPEG", quality=k, subsampling=2)
    if name.startswith("WebP"):
        return compressed(im, "WEBP", quality=k, method=4)
    if name == "Mixed export":
        im = ImageEnhance.Color(im).enhance(1.15)
        im = ImageEnhance.Contrast(im).enhance(1.1)
        im = im.filter(ImageFilter.UnsharpMask(1, 80, 2))
        return compressed(im, "JPEG", quality=85, subsampling=2)
    raise ValueError(name)


def run_pair_member(key):
    n, flag = key
    path = INPUT / f"{n}-{flag}.png"
    claims = [inspect(path, mode) for mode in MODES]
    if claims[0] != claims[1] or (claims[0] is None) != (flag == "off"):
        raise ValueError(f"Unexpected control read for {n}-{flag}")
    with Image.open(path) as original:
        if original.mode != "RGB" or original.size != (n, n):
            raise ValueError("Expected a square RGB source of the declared size")
        source = Image.fromarray(np.array(original))
    readings = []
    with tempfile.TemporaryDirectory(dir=HERE) as temp:
        png = Path(temp) / "sample.png"
        for name, k in EDITS:
            changed = edit(source, name, k)
            Image.fromarray(np.array(changed)).save(png, compress_level=1)
            row = {}
            for mode in MODES:
                actual = inspect(png, mode)
                if flag == "on":
                    row[mode] = "M" if actual is None else "E" if actual == claims[0] else "W"
                else:
                    row[mode] = "N" if actual is None else "F"
            readings.append(row)
    print(f"Done {n}-{flag}", flush=True)
    return key, readings


def main():
    with ThreadPoolExecutor(max_workers=3) as pool:
        data = dict(pool.map(run_pair_member, [(n, f) for n in SIZES for f in ("on", "off")]))
    rows = []
    for idx, (name, k) in enumerate(EDITS):
        row = {"edit": name, "value": k}
        for mode in MODES:
            row[mode] = {flag: "".join(data[n, flag][idx][mode] for n in SIZES)
                         for flag in ("on", "off")}
        rows.append(row)
    counts = {}
    for mode in MODES:
        tally = Counter("".join(r[mode][f] for r in rows for f in ("on", "off")))
        counts[mode] = {c: tally[c] for c in "EMWNF"}
    result = {
        "versions": {"python": platform.python_version(), "Pillow": PIL.__version__,
                     "numpy": np.__version__, "jpeg": features.version("jpg"),
                     "webp": features.version("webp")},
        "size_order_px": SIZES,
        "legend": {"E": "exact full pixel_claim", "M": "missing", "W": "wrong",
                   "N": "negative remained null", "F": "non-null negative"},
        "controls": "Original on claims present and equal across modes. All original off claims null.",
        "grain": "Monochrome Gaussian, sigma in 8-bit levels, PCG64 seed 20261229 + input width.",
        "mixed_export": "Saturation 1.15, contrast 1.1, unsharp (1, 80, 2), JPEG 4:2:0 quality 85.",
        "counts_excluding_originals": counts,
        "rows": rows,
    }
    lines = json.dumps(result, indent=2).split('  "rows":')[0]
    compact = ",\n".join("    " + json.dumps(row) for row in rows)
    observed = json.loads(lines + '  "rows": [\n' + compact + "\n  ]\n}\n")
    expected = json.loads((HERE / "results.json").read_text())
    assert observed["rows"] == expected["rows"] and observed["counts_excluding_originals"] == expected["counts_excluding_originals"]
    print(counts)


if __name__ == "__main__":
    main()
