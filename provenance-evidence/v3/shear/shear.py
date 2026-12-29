"""Blind micro-shear tests. Run once per revision in separate Python processes.

Place ComfyUI and ../scripts on PYTHONPATH. Supply authorized v3 RGB pairs locally.
  python -B shear.py
  python -B shear.py --replay
Only JSON is retained. The held-out slopes were selected independently of the reader.
"""

import argparse
import hashlib
import io
import json
import platform
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import PIL
from PIL import Image, features
from read_public import inspect_image

ROOT = Path(__file__).resolve().parent
SOURCES = ROOT.parent / "output" / "images"
MODELS = ("krea2", "minimax-h3")
PRIMARY = (0.10, 0.25, 0.50, 1.0, 2.0)
HELD = (0.173, 0.413, 0.781)
LEGEND = {
    "E": "exact full claim",
    "M": "missing",
    "N": "no claim in control",
    "W": "different claim",
    "F": "claim in control",
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def canonical(rec):
    return json.dumps(rec, sort_keys=True, allow_nan=False, separators=(",", ":"))


def encode(arr, axis, pct, jpeg):
    """Forward transform x += s(y - h/2) or y += s(x - w/2), fixed canvas."""
    h, width = arr.shape[:2]
    s = pct / 100
    pad = int(np.ceil(max(h, width) * abs(s) / 2)) + 4
    if axis == "x":
        padded = np.pad(arr, ((0, 0), (pad, pad), (0, 0)), mode="edge")
        matrix = (1, -s, pad + s * h / 2, 0, 1, 0)
    else:
        padded = np.pad(arr, ((pad, pad), (0, 0), (0, 0)), mode="edge")
        matrix = (1, 0, 0, -s, 1, pad + s * width / 2)
    image = Image.fromarray(padded).transform(
        (width, h), Image.Transform.AFFINE, matrix, resample=Image.Resampling.BICUBIC
    )
    if not pct:
        assert np.array_equal(np.asarray(image), arr)
    buf = io.BytesIO()
    if jpeg:
        image.save(buf, "JPEG", quality=90, subsampling=2)
    else:
        image.save(buf, "PNG", compress_level=1)
    return buf.getvalue()


def inputs():
    pairs = {}
    expected = {}
    hashes = {}
    for name in MODELS:
        for flag in ("on", "off"):
            path = SOURCES / f"{name}-{flag}.png"
            with Image.open(path) as im:
                assert im.mode == "RGB"
                pixels = np.array(im)
            pixels.flags.writeable = False
            pairs[name, flag] = pixels
            hashes[path.name] = sha(pixels)
            claim = inspect_image(str(path), False)
            if flag == "on":
                assert isinstance(claim, dict)
                expected[name] = canonical(claim)
            else:
                assert claim is None
    return pairs, expected, hashes


def tests():
    for group, slopes in [
        ("identity", (0.0,)),
        ("primary", PRIMARY),
        ("held", HELD),
        ("jpeg_identity", (0.0,)),
        ("jpeg_crop", (0.25, 1.0)),
    ]:
        for magnitude in slopes:
            for model in MODELS:
                for axis in ("x", "y") if magnitude else ("x",):
                    for sign in (1, -1) if magnitude else (1,):
                        yield group, model, axis, magnitude * sign


def classify(claim, truth):
    if truth is None:
        return "N" if claim is None else "F"
    if claim is None:
        return "M"
    return "E" if canonical(claim) == truth else "W"


def trial(case, pairs, refs, folder):
    group, model, axis, pct = case
    jpeg = group.startswith("jpeg")
    row = dict(group=group, model=model, axis=axis, percent=pct)
    for flag in ("on", "off"):
        data = pairs[model, flag]
        if jpeg:
            extent = data.shape[0] - 500
            x = 2 * (extent * 31 // 200) + 1
            y = 2 * (extent * 47 // 200) + 1
            row["crop_xy"] = [x, y]
            data = data[y : y + 500, x : x + 500]
        stream = encode(data, axis, pct, jpeg)
        # Random file names convey no flags, slope, crop origin or model.
        with tempfile.NamedTemporaryFile(
            dir=folder, suffix=".jpg" if jpeg else ".png", delete=False
        ) as f:
            f.write(stream)
            path = Path(f.name)
        try:
            reads = {
                key: inspect_image(str(path), mode)
                for key, mode in (("default", False), ("recover", True))
            }
        finally:
            path.unlink()
        truth = refs[model] if flag == "on" else None
        row[flag] = dict(
            sha256=sha(stream),
            **{key: classify(val, truth) for key, val in reads.items()},
        )
    return row


def tally(rows):
    return {
        mode: {
            flag: dict(Counter(r[flag][mode] for r in rows)) for flag in ("on", "off")
        }
        for mode in ("default", "recover")
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--replay", action="store_true")
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    pairs, refs, hashes = inputs()
    out = ROOT / ("replay.json" if args.replay else "baseline.json")
    if out.exists():
        raise FileExistsError(out)
    prior = json.loads((ROOT / "baseline.json").read_text()) if args.replay else None
    cases = list(tests())
    rows = [None] * len(cases)
    details = dict(
        source_rgb_sha256=hashes,
        claim_sha256={k: sha(v.encode()) for k, v in refs.items()},
        script_sha256=sha(Path(__file__).read_bytes()),
        reader="Public inspect_image with default and recovery modes. Each call receives only a file path and its read mode.",
        method=[
            "Use the complete JSON from the pristine marked image as the expected record. Its unmarked pair must have no claim.",
            "For horizontal shear, shift x by percent/100 times the distance from the horizontal centerline. For vertical shear, shift y analogously. Keep the canvas size, replicate edge pixels and use Pillow bicubic interpolation.",
            "The primary and held sets use metadata-free PNG with identical marked and unmarked transforms. Zero-slope controls must match the original pixels exactly.",
            "JPEG subset: take a 500x500 odd-offset crop, apply the same center-based shear on that canvas, then encode once at quality 90 with 4:2:0 subsampling.",
            "Replay verifies all encoded file hashes against the baseline. The reader receives no expected record, transform parameters or source pixels.",
        ],
        limits="Two individual source images and a single interpolation kernel. Outcomes are correlated. The independently chosen slopes were withheld during reader development.",
        versions={
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pillow": PIL.__version__,
            "jpeg": features.version("jpg"),
        },
        primary_percent=PRIMARY,
        held_percent=HELD,
        legend=LEGEND,
    )
    if prior:
        for key in ("script_sha256", "source_rgb_sha256", "claim_sha256"):
            assert details[key] == prior[key], key
    with (
        tempfile.TemporaryDirectory(dir=ROOT) as folder,
        ThreadPoolExecutor(max_workers=args.workers) as pool,
    ):
        jobs = {
            pool.submit(trial, case, pairs, refs, folder): i
            for i, case in enumerate(cases)
        }
        for completed, future in enumerate(as_completed(jobs), 1):
            i = jobs[future]
            rows[i] = future.result()
            if prior:
                for flag in ("on", "off"):
                    assert rows[i][flag]["sha256"] == prior["rows"][i][flag]["sha256"]
            if completed % 8 == 0 or completed == len(rows):
                print(
                    completed,
                    len(rows),
                    tally([row for row in rows if row and row["group"] == "primary"]),
                    flush=True,
                )
    for key, x in pairs.items():
        assert hashes["-".join(key) + ".png"] == sha(x)
    summary = {
        g: tally([r for r in rows if r["group"] == g])
        for g in dict.fromkeys(r["group"] for r in rows)
    }
    print(summary, flush=True)
    details.update(summary=summary, rows=rows)
    if prior:
        details.update(
            matched_files=2 * len(rows),
            baseline_sha256=sha((ROOT / "baseline.json").read_bytes()),
        )
    out.write_text(json.dumps(details, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
