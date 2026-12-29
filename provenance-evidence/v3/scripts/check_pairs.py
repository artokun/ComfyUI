"""Verify frozen records, original PNG crops, and the 0.25 MP SD JPEG extension."""

import hashlib
import io
import json
import sys

import numpy as np
from PIL import Image
from comfy_extras.image_provenance import watermark
from stills import PREV, OUT, load


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(name):
    record = json.loads((OUT / "data" / f"{name}.json").read_text())["record"]
    if name.isdigit():
        refs = json.loads((PREV / "data/replay.json").read_text())
        ref = next(r for r in refs if r["size"] == int(name))
    else:
        ref = json.loads((PREV / "data" / f"{name}.json").read_text())
    assert record == ref["record"]
    report = dict(images={}, crops=[])
    for flag, expected in [("on", record), ("off", None)]:
        path = OUT / "images" / f"{name}-{flag}.png"
        pixels = load(path)
        assert watermark.extract(pixels) == expected
        if flag == "on":
            assert np.array_equal(
                watermark.embed(load(OUT / "images" / f"{name}-off.png"), record), pixels
            )
        else:
            assert digest(path) == digest(PREV / "images" / path.name)
        report["images"][flag] = digest(path)
        for crop in ref["crops"]:
            x, y, n = crop["x"], crop["y"], crop["side"]
            region = pixels[y : y + n, x : x + n]
            assert region.shape == (n, n, 3)
            for q in [None, 85, 90, 95] if n == 500 and name.isdigit() else [None]:
                if q:
                    buf = io.BytesIO()
                    Image.fromarray(region).save(buf, "JPEG", quality=q, subsampling=2)
                    buf.seek(0)
                    with Image.open(buf) as jpeg:
                        sample = np.array(jpeg)
                else:
                    sample = region
                actual = watermark.extract(sample)
                assert actual is None or actual == expected
                report["crops"].append(
                    dict(flag=flag, x=x, y=y, side=n, jpeg_quality=q, match=actual == expected)
                )
    (OUT / "data" / f"{name}-pairs.json").write_text(json.dumps(report, indent=2) + "\n")
    for q in [None, 85, 90, 95]:
        cases = [r for r in report["crops"] if r["flag"] == "on" and r["jpeg_quality"] == q]
        if cases:
            print(name, q, sum(r["match"] for r in cases), len(cases), flush=True)


if __name__ == "__main__":
    for name in sys.argv[1:]:
        check(name)
