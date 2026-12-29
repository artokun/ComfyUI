"""Select each parity separately in decoded YUV420P before a fresh H.264 encode."""
from __future__ import annotations

import platform
import subprocess
import tempfile
from pathlib import Path

from evaluate import HERE, LEGEND, save, video_read
from temporal import FFMPEG, collect, counts, probe

OUTPUT_CRFS = (23, 28)


def test_clip(path):
    meta = probe(path)
    w, h, fps = meta["width"], meta["height"], meta["avg_frame_rate"]
    n = int(meta["nb_frames"])
    if meta["pix_fmt"] != "yuv420p" or w % 2 or h % 2:
        raise ValueError("Expected even dimensions and planar YUV 4:2:0")
    stride = w * h * 3 // 2
    source = memoryview(subprocess.check_output([
        *FFMPEG, "-i", str(path), "-map", "0:v:0", "-fps_mode", "passthrough",
        "-pix_fmt", "yuv420p", "-f", "rawvideo", "pipe:1"]))
    if len(source) != n * stride:
        raise ValueError(f"Unexpected raw byte count for {path.name}")
    reads = {"original": video_read(path)}
    with tempfile.TemporaryDirectory(dir=HERE) as folder:
        for start, label in enumerate(("even", "odd")):
            indices = list(range(start, n, 2))
            frames = b"".join(source[i*stride:(i+1)*stride] for i in indices)
            for crf in OUTPUT_CRFS:
                name = f"{label}_to_crf{crf}"
                dest = Path(folder) / f"{name}.mp4"
                subprocess.run([
                    *FFMPEG, "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s:v", f"{w}x{h}",
                    "-framerate", fps, "-i", "pipe:0", "-map", "0:v:0", "-fps_mode", "passthrough",
                    "-c:v", "libx264", "-preset", "medium", "-pix_fmt", "yuv420p",
                    "-crf", str(crf), str(dest)], input=frames, check=True)
                result = probe(dest)
                if (result["codec_name"], result["pix_fmt"], result["width"], result["height"],
                    result["avg_frame_rate"], int(result["nb_frames"])) != (
                        "h264", "yuv420p", w, h, fps, len(indices)):
                    raise ValueError(f"Unexpected encoded clip properties {result}")
                reads[name] = video_read(dest)
                dest.unlink()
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
        "method": "Decode original MP4 as native yuv420p. Select either even or odd zero-based "
                  "frame indices. Encode each selection independently at CRF 23 and 28 with "
                  "libx264 medium, yuv420p and original FPS. Verify codec, size, pixel format, "
                  "frame count and frame rate. Compare all reads with the original reference "
                  "after every read has been collected.",
        "frame_indices_by_source_length": {
            n: {"even": list(range(0, n, 2)), "odd": list(range(1, n, 2))} for n in lengths},
        "verified_encoded_clips": sum(len(r["reads"]) - 1 for r in rows.values()),
        "counts": totals, "counts_by_source_crf": by_crf, "rows": rows,
    }
    save("temporal-h264-results.json", report)
    print("Totals", totals)
    print("By source CRF", by_crf)
    return int(any(t["W"] or t["F"] or (k == "original" and t["M"]) for k, t in totals.items()))


if __name__ == "__main__":
    raise SystemExit(main())
