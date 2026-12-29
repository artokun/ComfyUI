"""Isolated SeedVR2 color postprocessing on SD outputs. No SeedVR2 weights used."""

import json
import pathlib
import torch
import numpy as np
from PIL import Image
from comfy.cli_args import args

args.cpu = True
from comfy_extras.nodes_seedvr import SeedVR2PostProcessing
from comfy_extras.image_provenance import read_batch

torch.set_num_threads(4)
root = pathlib.Path(__file__).resolve().parents[1] / "output"


def pixels(file, side=None):
    with Image.open(root / "images" / file) as im:
        if side:
            im = im.resize((side, side), Image.Resampling.LANCZOS)
        return torch.from_numpy(np.array(im)).float().unsqueeze(0) / 255


result = {
    "scope": "SeedVR2PostProcessing only. SD1.5 image pairs with a Lanczos resized 704-off reference. CPU.",
    "trials": [],
}
with torch.inference_mode():
    for n in (704, 1000, 1416):
        ref = pixels("704-off.png", n)
        for arm in ("on", "off"):
            frame = pixels(f"{n}-{arm}.png")
            source = read_batch(frame)[0]
            for mode in ("none", "lab", "adain", "wavelet"):
                out = SeedVR2PostProcessing.execute(frame, ref, mode)[0]
                record = read_batch(out)[0]
                result["trials"].append(
                    dict(
                        size=n,
                        arm=arm,
                        method=mode,
                        matched=source == record,
                        detected=record is not None,
                    )
                )
                assert record is None or record == source
                print(n, arm, mode, source == record)
assert result == json.loads((root / "seedvr-post.json").read_text())
