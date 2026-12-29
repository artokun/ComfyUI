"""Check the archived, preexisting VAE reconstruction. Only summary data is exported."""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
from PIL import Image
from comfy_extras.image_provenance import portable, watermark

folder = Path(sys.argv[1])
target = folder / "both-after-vae.png"
sha = hashlib.sha256(target.read_bytes()).hexdigest()
assert sha == "f4d549ee7716327ddaa487580599f75364487378de090012214a513cb83217a4"
rgb = np.asarray(Image.open(target))
baseline = watermark.extract(rgb)
observed, method = watermark.recover(rgb)
negative = np.asarray(Image.open(folder / "vae-off.png"))
assert watermark.recover(negative)[0] is None
ref = json.loads((folder / "both-manifest.json").read_text())["bp1_record"]
assert baseline is None and observed == ref and method == "reconstruction"
bits = watermark._bits(ref)
scores, _ = portable.reconstruction_votes(rgb)
raw = watermark._votes(rgb, profile=portable.SOFT)
summary = dict(sha256=sha, default="missing", recovery="exact", control="null", method=method,
               old_errors=int(np.sum((raw.ravel() > 0) != bits)), new_errors=int(np.sum((scores.ravel() > 0) != bits)),
               bits=bits.size)
print(json.dumps(summary, indent=2))
