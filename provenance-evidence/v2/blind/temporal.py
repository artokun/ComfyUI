"""Blind temporal edit test on decoded RGB frames, without further quantization."""

from __future__ import annotations

import json
import platform
import subprocess
import tempfile
from collections import Counter
from pathlib import Path

from read_public import inspect_video

HERE = Path(__file__).resolve().parent
OUTPUT = HERE.parent / "output"
LEGEND = {
    "E": "exact full claim",
    "M": "missing",
    "W": "wrong",
    "N": "negative remained null",
    "F": "non-null negative",
}
FFMPEG = ["ffmpeg", "-v", "error", "-nostdin", "-xerror"]


def canonical(claim):
    if claim is None:
        return None
    if not isinstance(claim, dict):
        raise TypeError("Expected a claim dictionary or None")
    return json.dumps(claim, sort_keys=True, separators=(",", ":"), allow_nan=False)


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate key {key!r}")
        result[key] = value
    return result


def read(path, expected):
    claim = canonical(inspect_video(str(path)))
    if expected is None:
        return "N" if claim is None else "F"
    return "M" if claim is None else "E" if claim == expected else "W"


def probe(path):
    raw = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,avg_frame_rate,nb_frames,codec_name,pix_fmt",
            "-of",
            "json",
            str(path),
        ]
    )
    return json.loads(raw)["streams"][0]


def decode(path):
    return subprocess.check_output(
        [
            *FFMPEG,
            "-i",
            str(path),
            "-map",
            "0:v:0",
            "-fps_mode",
            "passthrough",
            "-pix_fmt",
            "rgb24",
            "-f",
            "rawvideo",
            "pipe:1",
        ]
    )


def encode_and_verify(path, pixels, width, height, rate):
    subprocess.run(
        [
            *FFMPEG,
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s:v",
            f"{width}x{height}",
            "-framerate",
            rate,
            "-i",
            "pipe:0",
            "-map",
            "0:v:0",
            "-fps_mode",
            "passthrough",
            "-c:v",
            "ffv1",
            "-pix_fmt",
            "bgr0",
            str(path),
        ],
        input=pixels,
        check=True,
    )
    encoded = probe(path)
    if (
        encoded["codec_name"],
        encoded["pix_fmt"],
        encoded["width"],
        encoded["height"],
        encoded["avg_frame_rate"],
    ) != ("ffv1", "bgr0", width, height, rate):
        raise ValueError(f"Unexpected intermediate format {encoded}")
    if decode(path) != pixels:
        raise ValueError(f"RGB24 round trip changed pixels in {path.name}")


def selections(n):
    if n < 8:
        raise ValueError("The centered excerpt requires eight frames")
    start = (n - 8) // 2
    return {
        "full_ffv1": list(range(n)),
        "drop_first_quarter": list(range(n // 4, n)),
        "center_eight": list(range(start, start + 8)),
        "every_other": list(range(0, n, 2)),
        "every_other_from_one": list(range(1, n, 2)),
    }


def test_clip(path, expected):
    meta = probe(path)
    width, height = meta["width"], meta["height"]
    stride = 3 * width * height
    raw = memoryview(decode(path))
    n, remainder = divmod(len(raw), stride)
    if remainder or n != int(meta["nb_frames"]):
        raise ValueError(f"Unexpected decoded length for {path.name}")
    indices = selections(n)
    results = {"original": read(path, expected)}
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        for index, (name, frames) in enumerate(indices.items()):
            dest = Path(tmp) / f"clip-{index}.mkv"
            pixels = b"".join(raw[i * stride : (i + 1) * stride] for i in frames)
            encode_and_verify(dest, pixels, width, height, meta["avg_frame_rate"])
            results[name] = read(dest, expected)
            dest.unlink()
    print(path.name, results, flush=True)
    return {
        "source_crf": int(path.stem.rsplit("-", 1)[1]),
        "frame_count": n,
        "size_px": [width, height],
        "fps": meta["avg_frame_rate"],
        "reads": results,
    }


def counts(rows):
    result = {}
    for key in next(iter(rows.values()))["reads"]:
        tally = Counter(row["reads"][key] for row in rows.values())
        result[key] = {c: tally[c] for c in LEGEND}
    return result


def main():
    refs = json.loads(
        (OUTPUT / "data" / "expected.json").read_text(), object_pairs_hook=unique_object
    )
    expected = {
        name: canonical(value) for name, value in refs.items() if name.endswith(".mp4")
    }
    files = {p.name: p for p in (OUTPUT / "video").glob("*.mp4") if p.is_file()}
    if len(files) != 22 or files.keys() != expected.keys():
        raise ValueError(
            "Expected exactly the same 22 MP4s in the manifest and video directory"
        )
    rows = {name: test_clip(files[name], expected[name]) for name in sorted(files)}
    crfs = sorted({row["source_crf"] for row in rows.values()})
    lengths = sorted({row["frame_count"] for row in rows.values()})
    totals = counts(rows)
    by_crf = {
        crf: counts({k: r for k, r in rows.items() if r["source_crf"] == crf})
        for crf in crfs
    }
    report = {
        "versions": {
            "python": platform.python_version(),
            "ffmpeg": subprocess.check_output(
                ["ffmpeg", "-version"], text=True
            ).splitlines()[0],
        },
        "legend": LEGEND,
        "method": "Every selection starts from the source MP4 decoded as RGB24. "
        "Use zero-based indices and keep source FPS. Drop floor(n/4) frames. "
        "Center eight starting at floor((n-8)/2). Every other starts at index 0, "
        "with an additional selection starting at index 1. "
        "Use FFV1 bgr0 in Matroska. Verify each decoded RGB24 byte before inspection. "
        "Compare the complete canonical JSON object with expected.json or require null.",
        "controls": ["original", "full_ffv1"],
        "frame_indices_by_source_length": {n: selections(n) for n in lengths},
        "verified_round_trips": sum(len(row["reads"]) - 1 for row in rows.values()),
        "counts": totals,
        "counts_by_source_crf": by_crf,
        "rows": rows,
    }
    with tempfile.TemporaryDirectory(dir=HERE) as temp:
        staged = Path(temp) / "temporal-results.json"
        staged.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        staged.replace(HERE / staged.name)
    print("Totals", totals)
    print("By source CRF", by_crf)
    failed = any(
        t["W"] or t["F"] or (k in report["controls"] and t["M"])
        for k, t in totals.items()
    )
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
