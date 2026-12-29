"""Lossless video orientation tests using only public reader results."""
from __future__ import annotations

import platform
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from evaluate import HERE, LEGEND, MODES, canonical, counts, save, score_videos, video_files
from read_public import inspect_video
from temporal import decode, encode_and_verify, probe

SELECTED = {f"{source}-{flag}-{crf}.mp4" for source in ("pan", "wan")
            for flag in ("on1", "off") for crf in (23, 28)}


def variants(frames):
    yield "mirror_left_right", np.flip(frames, axis=2)
    yield "mirror_top_bottom", np.flip(frames, axis=1)
    for k in (1, 2, 3):
        name = "rotate_180" if k == 2 else f"rotate_{90*k}_ccw"
        yield name, np.rot90(frames, k=k, axes=(1, 2))
    diagonal = np.swapaxes(frames, 1, 2)
    yield "reflect_main_diagonal", diagonal
    yield "reflect_anti_diagonal", np.flip(diagonal, axis=(1, 2))


def inspect(path):
    return {m: canonical(inspect_video(str(path), recover=(m == "recover"))) for m in MODES}


def collect(path):
    meta = probe(path)
    w, h, rate, n = meta["width"], meta["height"], meta["avg_frame_rate"], int(meta["nb_frames"])
    rgb = np.frombuffer(decode(path), np.uint8).reshape(n, h, w, 3)
    raw = {}
    with tempfile.TemporaryDirectory(dir=HERE) as folder:
        for index, (name, transformed) in enumerate(variants(rgb)):
            dest = Path(folder) / f"sample-{index}.mkv"
            count, height, width, channels = transformed.shape
            if count != n or channels != 3 or sorted((width, height)) != sorted((w, h)):
                raise ValueError(f"Unexpected dimensions in {name}")
            encode_and_verify(dest, transformed.tobytes(), width, height, rate)
            raw[name] = inspect(dest)
            dest.unlink()
    print("Read", path.name, flush=True)
    return raw


def main():
    paths = video_files()
    selected = [p for p in paths if p.name in SELECTED]
    if len(selected) != len(SELECTED):
        raise ValueError("The eight orientation sources are required")
    originals = {path.name: inspect(path) for path in paths}
    transformed = {path.name: collect(path) for path in selected}
    # Flatten without persisting claims. Only open the reference file after all reads.
    raw = {name: {f"original/{mode}": value for mode, value in reads.items()}
           for name, reads in originals.items()}
    for name, edits in transformed.items():
        for edit, reads in edits.items():
            raw[name].update({f"{edit}/{mode}": value for mode, value in reads.items()})
    coded = score_videos(raw)
    controls = {m: counts(r[f"original/{m}"] for r in coded.values()) for m in MODES}
    labels = list(next(iter(transformed.values())))
    rows = {name: {edit: {m: coded[name][f"{edit}/{m}"] for m in MODES} for edit in labels}
            for name in sorted(SELECTED)}
    by_edit = {edit: {m: counts(row[edit][m] for row in rows.values()) for m in MODES}
               for edit in labels}
    totals = {m: counts(r[e][m] for r in rows.values() for e in labels) for m in MODES}
    save("geometry-video.json", {
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "ffmpeg": subprocess.check_output(["ffmpeg", "-version"], text=True).splitlines()[0]},
        "method": "Read all originals with default and recovery. For pan and Wan on1 and off "
                  "at source CRF 23 and 28, decode once as RGB24 and apply one exact spatial "
                  "permutation per case. No resizing or time edits. Swap width and height when "
                  "required. Encode FFV1 bgr0 with original frame rate and verify all decoded RGB "
                  "bytes before both reads. Check complete reference claims after all reads.",
        "legend": LEGEND, "original_controls": controls, "verified_lossless_clips": len(rows)*len(labels),
        "counts_excluding_originals": totals, "counts_by_edit": by_edit, "rows": rows,
    })
    print("Controls", controls, "Totals", totals, "By edit", by_edit, flush=True)
    return int(any(t["M"] or t["W"] or t["F"] for t in controls.values()) or
               any(t["W"] or t["F"] for t in totals.values()))


if __name__ == "__main__":
    raise SystemExit(main())
