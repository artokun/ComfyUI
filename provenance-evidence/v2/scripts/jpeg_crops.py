"""Measure how compression interacts with cropping. This is a directed test."""

import io
import json
from pathlib import Path
import sys

import numpy as np
import PIL
from PIL import Image, features

from comfy_extras.image_provenance import watermark

OUT = Path(__file__).resolve().parents[1] / "output"


def inspect(pixels, reference):
    buf = io.BytesIO()
    Image.fromarray(pixels).save(buf, "JPEG", quality=90, subsampling=2)
    buf.seek(0)
    with Image.open(buf) as decoded:
        rgb = np.array(decoded.convert("RGB"))
    direct = watermark.extract(rgb)
    recovered = watermark.recover(rgb)[0]
    assert all(v is None or v == reference for v in (direct, recovered))
    return {"direct": direct is not None, "recovery": recovered is not None}


def study(slug):
    data = json.loads((OUT / "data" / f"{slug}.json").read_text())
    images = {}
    for mode in ("off", "v1", "on"):
        with Image.open(OUT / "images" / f"{slug}-{mode}.png") as img:
            images[mode] = np.array(img.convert("RGB"))
        assert watermark.extract(images[mode]) == (
            None if mode == "off" else data["record"]
        )
    rows = []
    for crop in data["crops"]:
        x, y, n = crop["x"], crop["y"], crop["side"]
        record = dict(x=x, y=y, side=n)
        for mode, pixels in images.items():
            area = pixels[y : y + n, x : x + n]
            claim = None if mode == "off" else data["record"]
            assert watermark.extract(area) == claim
            record[mode] = inspect(area, claim)
        rows.append(record)
    totals = {
        key: {
            method: sum(row[key][method] for row in rows)
            for method in ("direct", "recovery")
        }
        for key in images
    }
    report = dict(
        model=slug,
        pillow=PIL.__version__,
        jpeg=features.version("jpg"),
        method="Six original 500 by 500 crops, independently encoded once as JPEG 4:2:0 at quality 90. Unscaled. Compare every field with the original claim. All source crops recovered their expected claim or null before compression. Counts are non-null reads, including for the unmarked control. No wrong or unexpected records.",
        counts=totals,
        rows=rows,
    )
    print(slug, totals, flush=True)
    (OUT / "data" / f"{slug}-jpeg-crops.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )


if __name__ == "__main__":
    for name in sys.argv[1:]:
        study(name)
