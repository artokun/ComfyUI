import json
from pathlib import Path
import numpy as np
from PIL import Image
from comfy_extras.image_provenance import watermark as w

out = {}
for name in ("704", "1000", "1416", "krea2", "minimax-h3", "nano"):
    if name == "nano":
        raw = Path("../v3/nano/original.png")
        ref = Path("../v3/nano/local/both-before-vae.png")
        record = json.loads(Path("../v3/nano/local/both-manifest.json").read_text())["bp1_record"]
    else:
        raw = Path("../v3/output/images") / (name + "-off.png")
        ref = Path("../v3/output/images") / (name + "-on.png")
        record = json.loads((Path("../v3/output/data") / (name + ".json")).read_text())["record"]
    a = np.asarray(Image.open(raw).convert("RGB"))
    b = np.asarray(Image.open(ref).convert("RGB"))
    c = w.embed(a, record)
    assert np.array_equal(b, c)
    diff = c[16:208, 16:208].astype("f") - a[16:208, 16:208]
    y = diff @ np.array([0.299, 0.587, 0.114])
    out[name] = dict(
        identical=True,
        values_changed=int(np.sum(c != b)),
        vertical_rms=float(
            np.sqrt(
                2
                * np.mean(
                    abs(np.fft.rfft(y.reshape(24, 8, 24, 8).mean(1), axis=-1)[..., 1] / 8) ** 2
                )
            )
        ),
    )
print(json.dumps(out, indent=2))
