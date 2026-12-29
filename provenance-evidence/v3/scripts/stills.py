"""Replay the frozen BP1 records on the existing source images; no resampling."""

import json
from pathlib import Path
import shutil
import sys
import numpy as np
from PIL import Image
from comfy_extras.image_provenance import watermark, portable

ROOT = Path(__file__).resolve().parents[1]
PREV = ROOT.parent / "v2" / "output"
OUT = ROOT / "output"


def load(path):
    with Image.open(path) as im:
        assert im.mode == "RGB" and not im.info
        return np.array(im)


def quality(a, b):
    diff = b.astype(float) - a
    sky = diff[16:208, 16:208]
    y = sky @ np.array([0.299, 0.587, 0.114])
    tiles = y.reshape(24, 8, 24, 8)
    assert np.allclose(tiles.mean(axis=1), 0) and np.allclose(tiles.mean(axis=3), 0)
    mse = np.square(diff).mean()
    return dict(
        psnr_db=10 * np.log10(255**2 / mse),
        sky_psnr_db=10 * np.log10(255**2 / np.square(sky).mean()),
        sky_rms=float(np.sqrt(np.square(y).mean())),
        sky_max=int(np.abs(sky).max()),
        sky_unchanged=float(np.all(sky == 0, axis=2).mean()),
        vertical_rms=float(
            np.sqrt(2 * np.mean(abs(np.fft.rfft(tiles.mean(1), axis=-1)[..., 1] / 8) ** 2))
        ),
        max_change=int(np.max(abs(diff))),
    )


def run(name):
    if name.isdigit():
        prev = next(
            i for i in json.loads((PREV / "data/replay.json").read_text()) if i["size"] == int(name)
        )
    else:
        prev = json.loads((PREV / "data" / f"{name}.json").read_text())
    path = PREV / "images" / f"{name}-off.png"
    source = load(path)
    assert watermark.extract(source) is None
    record = prev["record"]
    assert watermark.extract(load(PREV / "images" / f"{name}-on.png")) == record
    after = watermark.embed(source, record)
    dest = OUT / "images" / f"{name}-on.png"
    Image.fromarray(after).save(dest, compress_level=4)
    shutil.copyfile(path, dest.with_name(path.name))
    assert watermark.extract(load(dest)) == record
    metrics = quality(source, after)
    print(name, metrics, flush=True)
    report = dict(
        name=name,
        record=record,
        side=len(source),
        profile=portable.still_profile(source),
        sky_box=[16, 16, 208, 208],
        **metrics,
    )
    (OUT / "data" / f"{name}.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    for name in sys.argv[1:]:
        run(name)
