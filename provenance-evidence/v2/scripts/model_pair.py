"""Compare exactly the same source and pixel claim under both still-image profiles."""

import hashlib
import json
import sys
from pathlib import Path
import shutil

import numpy as np
from PIL import Image
import torch

from comfy_extras.image_provenance import portable, watermark
from comfy_extras.nodes_image_provenance import EmbedImageProvenance
from quality import measure

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output"
MODELS = {
    "krea2": ("Krea", "Krea", "2 Turbo"),
    "minimax-h3": ("MiniMax", "MiniMax H3 Image", "H3"),
}


def compare(model):
    path = ROOT / "models" / f"{model}-off.png"
    info = json.loads(path.with_suffix(".json").read_text())
    assert hashlib.sha256(path.read_bytes()).hexdigest() == info["png_sha256"]
    with Image.open(path) as im:
        source = np.array(im)
        assert im.mode == "RGB" and not im.info
    assert watermark.extract(source) is None
    shutil.copyfile(path, OUT / "images" / path.name)
    meta = OUT / "data" / f"{model}.json"
    if meta.exists():
        record = json.loads(meta.read_text())["record"]
        marked = watermark.embed(source, record)
    else:
        provider, system, version = MODELS[model]
        settings = dict(
            provider=provider,
            system=system,
            version=version,
            model_id=info["checkpoints"][0]["file"].split("/")[-1],
            action="created",
            assistive=False,
        )
        image = torch.from_numpy(source).float()[None] / 255
        pixels = EmbedImageProvenance.execute(image, settings)[0]
        marked = (pixels[0].numpy() * 255).astype(np.uint8)
        record = watermark.extract(marked)
        assert settings.items() <= record.items()
    legacy = source.copy()
    portable.mark(legacy, watermark._bits(record), portable.LEGACY)
    assert watermark.extract(legacy) == record
    assert watermark.extract(marked) == record
    for key, pixels in (("v1", legacy), ("on", marked)):
        dest = OUT / "images" / f"{model}-{key}.png"
        Image.fromarray(pixels).save(dest, compress_level=4)
        with Image.open(dest) as check:
            assert watermark.extract(np.asarray(check)) == record
    s = len(source)
    d = s - 500
    crops = []
    for x, y in (
        (0, 0),
        (d, 0),
        (0, d),
        (d, d),
        (d // 2, d // 2),
        (int(d * 0.27), int(d * 0.61)),
    ):
        region = np.s_[y : y + 500, x : x + 500]
        crops.append(
            dict(
                side=500,
                x=x,
                y=y,
                exact=watermark.extract(marked[region]) == record,
                control_clear=watermark.extract(source[region]) is None,
            )
        )
    report = dict(
        model=model,
        size=s,
        record=record,
        crops=crops,
        sky_box=[16, 16, 208, 208],
        v1=measure(source, legacy)[0],
        v2=measure(source, marked)[0],
    )
    print(json.dumps(report, indent=2))
    meta.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    for name in sys.argv[1:]:
        compare(name)
