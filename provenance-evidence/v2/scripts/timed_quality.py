"""Compare the extra still image pairs exported outside the timing window."""

from pathlib import Path
import hashlib
import json
import sys
import numpy as np
from PIL import Image


root = Path(__file__).resolve().parents[1]
for slug in sys.argv[1:]:
    folder = root / "models" / {"minimax-h3": "h3-timing", "krea2": "timing"}[slug]
    benchmark = json.loads((folder / "benchmark.json").read_text())
    images = []
    for flag in ("off", "on"):
        path = folder / f"{slug}-timed-{flag}.png"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == benchmark["sha256"][path.name]
        with Image.open(path) as image:
            assert not image.info and image.mode == "RGB"
            images.append(np.array(image))
    delta = images[1].astype(np.int16) - images[0]
    mse = np.square(delta, dtype=np.float64).mean()
    result = dict(
        mse=float(mse),
        psnr_db=float(10 * np.log10(255**2 / mse)),
        max_change=int(np.max(np.abs(delta))),
        changed_pixels=int(np.any(delta, axis=2).sum()),
    )
    (folder / "quality.json").write_text(json.dumps(result, indent=2) + "\n")
    print(slug, result)
