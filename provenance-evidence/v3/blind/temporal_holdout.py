"""New V3 video selections fixed before reading the final replay results."""
from __future__ import annotations

import platform
import subprocess
import tempfile
from pathlib import Path

from evaluate import HERE, LEGEND, save, video_read
from temporal import FFMPEG, collect, counts, decode, encode_and_verify, probe


def selections(n):
    irregular = [i for i in range(2, n - 1) if i not in (5, 9, 14)]
    return {
        "drop_tail_ffv1": list(range(n - (3 * n // 10))),
        "irregular_ffv1": irregular,
        "irregular_crf28": irregular,
    }


def select(raw, stride, n, indices):
    if len(raw) != n * stride:
        raise ValueError("Unexpected decoded byte count")
    return b"".join(raw[i*stride:(i+1)*stride] for i in indices)


def test_clip(path):
    meta = probe(path)
    w, h, fps = meta["width"], meta["height"], meta["avg_frame_rate"]
    n = int(meta["nb_frames"])
    if meta["pix_fmt"] != "yuv420p" or w % 2 or h % 2:
        raise ValueError("Expected even dimensions and planar YUV 4:2:0")
    reads = {"original": video_read(path)}
    indices = selections(n)
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        rgb = memoryview(decode(path))
        for name in ("drop_tail_ffv1", "irregular_ffv1"):
            dest = Path(tmp) / f"{name}.mkv"
            pixels = select(rgb, w*h*3, n, indices[name])
            encode_and_verify(dest, pixels, w, h, fps)
            reads[name] = video_read(dest)
            dest.unlink()
        raw = memoryview(subprocess.check_output([
            *FFMPEG, "-i", str(path), "-map", "0:v:0", "-fps_mode", "passthrough",
            "-pix_fmt", "yuv420p", "-f", "rawvideo", "pipe:1"]))
        frames = select(raw, w*h*3//2, n, indices["irregular_crf28"])
        dest = Path(tmp) / "irregular.mp4"
        subprocess.run([
            *FFMPEG, "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s:v", f"{w}x{h}",
            "-framerate", fps, "-i", "pipe:0", "-map", "0:v:0", "-fps_mode", "passthrough",
            "-c:v", "libx264", "-preset", "medium", "-pix_fmt", "yuv420p",
            "-crf", "28", str(dest)], input=frames, check=True)
        result = probe(dest)
        if (result["codec_name"], result["pix_fmt"], result["width"], result["height"],
            result["avg_frame_rate"], int(result["nb_frames"])) != (
                "h264", "yuv420p", w, h, fps, len(indices["irregular_crf28"])):
            raise ValueError(f"Unexpected encoded clip properties {result}")
        reads["irregular_crf28"] = video_read(dest)
    print("Read", path.name, flush=True)
    return {"source_crf": int(path.stem.rsplit("-", 1)[1]),
            "frame_count": n, "size_px": [w, h], "fps": fps, "reads": reads}


def main():
    rows = collect(test_clip)
    totals = counts(rows)
    crfs = sorted({row["source_crf"] for row in rows.values()})
    lengths = sorted({row["frame_count"] for row in rows.values()})
    by_crf = {c: counts({k: r for k, r in rows.items() if r["source_crf"] == c}) for c in crfs}
    report = {
        "versions": {"python": platform.python_version(),
                     "ffmpeg": subprocess.check_output(["ffmpeg", "-version"], text=True).splitlines()[0]},
        "legend": LEGEND,
        "method": "Zero-based source indices, original fps. Drop the last floor(0.30*n) frames. "
                  "Separately trim two leading and one trailing frame and remove original indices "
                  "5, 9 and 14. Verify both RGB24 selections after FFV1 bgr0 round trips. "
                  "Also take that irregular selection directly from the source yuv420p frames "
                  "and encode once to libx264 medium CRF 28. Check stream properties and count. "
                  "Compare with the reference only after all public reads.",
        "frame_indices_by_source_length": {n: selections(n) for n in lengths},
        "verified_ffv1_round_trips": 2 * len(rows),
        "verified_h264_encodes": len(rows),
        "counts": totals, "counts_by_source_crf": by_crf, "rows": rows,
    }
    save("temporal-holdout-results.json", report)
    print("Totals", totals)
    print("By source CRF", by_crf)
    return int(any(t["W"] or t["F"] or (k == "original" and t["M"]) for k, t in totals.items()))


if __name__ == "__main__":
    raise SystemExit(main())
