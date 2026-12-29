"""Write v2 image pairs from the original controls with identical payloads. No new generation."""

from pathlib import Path
import json
import shutil

import numpy as np
from PIL import Image
from comfy_extras.image_provenance import watermark

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output"
OLD = ROOT.parent / "output"


def read(p):
    with Image.open(p) as img:
        assert not img.info
        return np.asarray(img)


def run():
    results = []
    for row in json.loads((OLD / "data/benchmark.json").read_text())["results"]:
        size = row["size"]
        original = OLD / "images" / f"{size}-off.png"
        shutil.copyfile(original, OUT / "images" / original.name)
        old = read(OLD / "images" / f"{size}-on.png")
        off = read(original)
        claim = row["on_claim"]
        assert watermark.extract(old) == claim and watermark.extract(off) is None
        marked = watermark.embed(off, claim)
        path = OUT / "images" / f"{size}-on.png"
        Image.fromarray(marked).save(path, compress_level=4)
        assert watermark.extract(read(path)) == claim
        result = dict(size=size, record=claim, crops=[])
        for crop in row["crops"]:
            x, y, n = crop["x"], crop["y"], crop["side"]
            region = np.s_[y : y + n, x : x + n]
            exact = watermark.extract(marked[region]) == claim
            clear = watermark.extract(off[region]) is None
            result["crops"].append(
                dict(x=x, y=y, side=n, exact=exact, control_clear=clear)
            )
        print(
            size,
            "exact",
            sum(r["exact"] for r in result["crops"]),
            len(result["crops"]),
            flush=True,
        )
        results.append(result)
    (OUT / "data/replay.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    run()
