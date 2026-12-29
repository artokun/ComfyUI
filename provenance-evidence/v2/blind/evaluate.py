"""Blind paired image and video checks using only the public reader adapter."""

from __future__ import annotations

import argparse
import io
import json
import platform
import subprocess
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import PIL
from PIL import Image, ImageEnhance, ImageFilter, ImageOps, features

from read_public import inspect_image, inspect_video

HERE = Path(__file__).resolve().parent
OUTPUT = HERE.parent / "output"
FLAGS = ("on", "off")
LEGEND = {
    "E": "exact full claim",
    "M": "missing",
    "W": "wrong",
    "N": "negative remained null",
    "F": "non-null negative",
}

SIZES = (704, 1000, 1416)
MODELS = ("krea2", "minimax-h3")
MODES = ("default", "recover")
EDITS = [
    ("PNG re-export", None),
    *(("Mono grain sigma", k) for k in (1, 3, 6, 12, 24)),
    *(("Saturation factor", k) for k in (0, 0.6, 1.3, 2)),
    ("Warm RGB gains", (1.06, 1, 0.92)),
    ("Cool RGB gains", (0.91, 1, 1.08)),
    ("Duotone", ("#152943", "#ffdfa2")),
    ("Autocontrast cutoff %", 1),
    ("Brightness factor", 1.15),
    ("Contrast factor", 1.25),
    ("Power curve exponent", 0.8),
    *(
        ("Unsharp mask (radius, %, threshold)", x)
        for x in ((1, 80, 2), (1.5, 150, 3), (2, 200, 0))
    ),
    *(("Gaussian blur radius", x) for x in (0.5, 1, 2)),
    *(("Lanczos down then up %", x) for x in (90, 75, 50, 25)),
    ("Lanczos down only %", 75),
    ("Center crop retained %, restored", 95),
    *(("JPEG 4:2:0 quality", x) for x in (95, 85, 75)),
    ("WebP quality", 90),
    ("Mixed export", None),
]


def as_rgb(values):
    return Image.fromarray(np.clip(np.rint(values), 0, 255).astype(np.uint8))


def compressed(im, codec, **options):
    with io.BytesIO() as stream:
        im.save(stream, codec, **options)
        stream.seek(0)
        with Image.open(stream) as decoded:
            return decoded.convert("RGB")


def edit(im, name, k):
    n = im.width
    if name == "PNG re-export":
        return im
    if name == "Mono grain sigma":
        # The same standardized, channel-shared noise field for each pair and level.
        rng = np.random.Generator(np.random.PCG64(20261229 + n))
        return as_rgb(np.asarray(im) + k * rng.standard_normal((n, n, 1)))
    if name == "Saturation factor":
        return ImageEnhance.Color(im).enhance(k)
    if name.endswith("RGB gains"):
        return as_rgb(np.asarray(im) * np.array(k))
    if name == "Duotone":
        return ImageOps.colorize(im.convert("L"), *k)
    if name == "Autocontrast cutoff %":
        return ImageOps.autocontrast(im, cutoff=k)
    if name == "Brightness factor":
        return ImageEnhance.Brightness(im).enhance(k)
    if name == "Contrast factor":
        return ImageEnhance.Contrast(im).enhance(k)
    if name == "Power curve exponent":
        return as_rgb(255 * (np.asarray(im) / 255) ** k)
    if name.startswith("Unsharp mask"):
        return im.filter(ImageFilter.UnsharpMask(*k))
    if name == "Gaussian blur radius":
        return im.filter(ImageFilter.GaussianBlur(k))
    if name.startswith("Lanczos"):
        m = round(n * k / 100)
        small = im.resize((m, m), Image.Resampling.LANCZOS)
        return (
            small if "only" in name else small.resize(im.size, Image.Resampling.LANCZOS)
        )
    if name.startswith("Center crop"):
        m = round(n * k / 100)
        left = (n - m) // 2
        return im.crop((left, left, left + m, left + m)).resize(
            im.size, Image.Resampling.LANCZOS
        )
    if name.startswith("JPEG"):
        return compressed(im, "JPEG", quality=k, subsampling=2)
    if name.startswith("WebP"):
        return compressed(im, "WEBP", quality=k, method=4)
    if name == "Mixed export":
        im = ImageEnhance.Color(im).enhance(1.15)
        im = ImageEnhance.Contrast(im).enhance(1.1)
        im = im.filter(ImageFilter.UnsharpMask(1, 80, 2))
        return compressed(im, "JPEG", quality=85, subsampling=2)
    raise ValueError(name)


def canonical(claim):
    if claim is None:
        return None
    if not isinstance(claim, dict):
        raise TypeError("Expected a claim dictionary or None")
    return json.dumps(claim, sort_keys=True, separators=(",", ":"), allow_nan=False)


def classify(actual, expected):
    if expected is None:
        return "N" if actual is None else "F"
    return "M" if actual is None else "E" if actual == expected else "W"


def counts(codes):
    tally = Counter(codes)
    return {c: tally[c] for c in LEGEND}


def save(filename, report):
    path = HERE / filename
    with tempfile.TemporaryDirectory(dir=HERE) as temp:
        staged = Path(temp) / filename
        staged.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        staged.replace(path)
    print(path, flush=True)


def read_image(path, mode):
    return canonical(inspect_image(str(path), mode == "recover"))


def model_sizes(models):
    sizes = {}
    for model in models:
        for flag in FLAGS:
            path = OUTPUT / "images" / f"{model}-{flag}.png"
            with Image.open(path) as source:
                n = source.width
                if source.mode != "RGB" or source.height != n or n not in (1024, 2048):
                    raise ValueError(
                        f"Expected a 1024 or 2048 px square RGB image at {path}"
                    )
                if sizes.setdefault(model, n) != n:
                    raise ValueError(f"On and off image sizes differ for {model}")
    return sizes


def run_pair_member(task):
    prefix, n, flag = task
    path = OUTPUT / "images" / f"{prefix}-{flag}.png"
    claims = [read_image(path, mode) for mode in MODES]
    if claims[0] != claims[1] or (claims[0] is None) != (flag == "off"):
        raise ValueError(f"Unexpected control read for {prefix}-{flag}")
    with Image.open(path) as original:
        if original.mode != "RGB" or original.size != (n, n):
            raise ValueError("Expected a square RGB source of the declared size")
        source = Image.fromarray(np.array(original))
    readings = []
    with tempfile.TemporaryDirectory(dir=HERE) as temp:
        for idx, (name, k) in enumerate(EDITS):
            png = Path(temp) / f"sample-{idx}.png"
            changed = edit(source, name, k)
            Image.fromarray(np.array(changed)).save(png, compress_level=1)
            readings.append(
                {mode: classify(read_image(png, mode), claims[0]) for mode in MODES}
            )
            png.unlink()
    print(f"Done {prefix}-{flag}", flush=True)
    return (prefix, flag), readings


def images(workers, *, models=()):
    if len(EDITS) != 34:
        raise ValueError("Expected 34 edits")
    sizes = model_sizes(models) if models else {n: n for n in SIZES}
    tasks = [(prefix, n, f) for prefix, n in sizes.items() for f in FLAGS]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        data = dict(pool.map(run_pair_member, tasks))
    rows = []
    for idx, (name, k) in enumerate(EDITS):
        row = {"edit": name, "value": k}
        for mode in MODES:
            row[mode] = {
                f: "".join(data[p, f][idx][mode] for p in sizes) for f in FLAGS
            }
        rows.append(row)
    totals = {m: counts(c for r in rows for f in FLAGS for c in r[m][f]) for m in MODES}
    by_pair = {
        p: {m: counts(r[m][f][i] for r in rows for f in FLAGS) for m in MODES}
        for i, p in enumerate(sizes)
    }
    order = (
        {"model_order": models, "model_sizes_px": sizes}
        if models
        else {"size_order_px": SIZES}
    )
    filename = "model-results.json" if models else "results.json"
    if len(models) == 1:
        filename = f"{models[0]}-results.json"
    save(
        filename,
        {
            "versions": {
                "python": platform.python_version(),
                "Pillow": PIL.__version__,
                "numpy": np.__version__,
                "jpeg": features.version("jpg"),
                "webp": features.version("webp"),
            },
            **order,
            "legend": LEGEND,
            "controls": "Original on claims present and equal across modes. All original off claims null.",
            "grain": "Monochrome Gaussian, sigma in 8-bit levels, PCG64 seed 20261229 + input width.",
            "mixed_export": "Saturation 1.15, contrast 1.1, unsharp (1, 80, 2), JPEG 4:2:0 quality 85.",
            "counts_excluding_originals": totals,
            ("counts_by_model" if models else "counts_by_size"): by_pair,
            "rows": rows,
        },
    )
    print(totals, flush=True)
    return not any(t["W"] or t["F"] for t in totals.values())


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate reference key {key!r}")
        result[key] = value
    return result


def video_references():
    path = OUTPUT / "data" / "expected.json"
    manifest = json.loads(path.read_text(), object_pairs_hook=unique_object)
    if not isinstance(manifest, dict):
        raise ValueError("Expected a filename-to-claim mapping")
    expected = {
        name: canonical(value)
        for name, value in manifest.items()
        if name.endswith(".mp4")
    }
    files = {p.name: p for p in (OUTPUT / "video").glob("*.mp4") if p.is_file()}
    if not expected or files.keys() != expected.keys():
        raise ValueError(
            f"Require a nonempty, exact MP4 file set. "
            f"Missing clips {sorted(expected.keys() - files.keys())}, "
            f"unreferenced clips {sorted(files.keys() - expected.keys())}"
        )
    return [(files[name], expected[name]) for name in sorted(files)]


def video_read(path, expected):
    return classify(canonical(inspect_video(str(path))), expected)


def videos(ffmpeg):
    references = video_references()
    rows = {path.name: video_read(path, expected) for path, expected in references}
    totals = counts(rows.values())
    save("video-results.json", {"legend": LEGEND, "counts": totals, "rows": rows})
    print("Video controls", totals, flush=True)
    passed = not (totals["M"] or totals["W"] or totals["F"])
    if ffmpeg:
        passed = video_edits(references, ffmpeg) and passed
    return passed


def video_edits(references, ffmpeg):
    version = subprocess.check_output([ffmpeg, "-version"], text=True).splitlines()[0]
    common = ["-map", "0:v:0", "-map_metadata", "-1", "-map_chapters", "-1"]
    edits = {
        "remux": ["-c:v", "copy"],
        "h264": [
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "23",
            "-pix_fmt",
            "yuv420p",
        ],
    }
    rows = {}
    for path, expected in references:
        rows[path.name] = {}
        with tempfile.TemporaryDirectory(dir=HERE) as temp:
            for name, args in edits.items():
                edited = Path(temp) / f"{name}.mp4"
                subprocess.run(
                    [
                        ffmpeg,
                        "-v",
                        "error",
                        "-nostdin",
                        "-i",
                        str(path),
                        *common,
                        *args,
                        str(edited),
                    ],
                    check=True,
                )
                rows[path.name][name] = video_read(edited, expected)
    totals = {name: counts(r[name] for r in rows.values()) for name in edits}
    save(
        "video-edits.json",
        {
            "ffmpeg": version,
            "common_args": common,
            "edits": edits,
            "legend": LEGEND,
            "counts": totals,
            "rows": rows,
        },
    )
    print("Video edits", totals, flush=True)
    return not any(t["W"] or t["F"] for t in totals.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "suite", choices=("images", "models", "video", "all"), nargs="?"
    )
    parser.add_argument(
        "--model", choices=MODELS, help="Run only this model pair in the models suite"
    )
    parser.add_argument(
        "--workers", type=int, default=3, help="Concurrent image pair members"
    )
    parser.add_argument(
        "--video-edits", metavar="FFMPEG", help="Also run remux and H.264 tests"
    )
    args = parser.parse_args()
    if args.suite is None:
        args.suite = "models" if args.model else "images"
    if args.model and args.suite not in ("models", "all"):
        parser.error("--model requires models or all")
    if args.video_edits and args.suite not in ("video", "all"):
        parser.error("--video-edits requires video or all")
    passed = True
    if args.suite in ("images", "all"):
        passed = images(args.workers)
    if args.suite in ("models", "all"):
        passed = (
            images(args.workers, models=(args.model,) if args.model else ("krea2",))
            and passed
        )
    if args.suite in ("video", "all"):
        passed = videos(args.video_edits) and passed
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
