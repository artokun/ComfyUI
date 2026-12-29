"""Fresh-claim parity stress test. Run with PyAV 19.1.0, FFmpeg, NumPy and the test build of ComfyUI on PYTHONPATH.

The two .npy files are produced by controls.py. Example commands in this directory:
    python -B stress_extended.py
    python -B stress_extended.py --replay stress.json --out replay-stress.json
The reader is a new Python process. It gets dimensions and RGB bytes only.
"""

import argparse
import hashlib
import inspect
import json
import platform
import struct
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

import av
import numpy as np
from comfy_extras.image_provenance import chroma, payload, portable
from comfy_extras.image_provenance import watermark as w

ROOT = Path(__file__).resolve().parent
FFMPEG = ["ffmpeg", "-v", "error", "-nostdin", "-xerror"]
LEGEND = {
    "E": "exact full JSON",
    "M": "missing",
    "W": "wrong claim",
    "N": "control null",
    "F": "non-null control",
}
LAYOUT = struct.Struct("<III")


def reader():
    stream = sys.stdin.buffer
    while head := stream.read(LAYOUT.size):
        frames, h, width = LAYOUT.unpack(head)
        pixels = stream.read(frames * h * width * 3)
        video = np.frombuffer(pixels, dtype=np.uint8).reshape(frames, h, width, 3)
        print(json.dumps(w.extract_video(iter(video)), sort_keys=True, allow_nan=False), flush=True)


if __name__ == "__main__" and sys.argv[1:] == ["--reader"]:
    reader()
    raise SystemExit(0)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def ask(child, pixels):
    packed = np.ascontiguousarray(pixels)
    assert packed.ndim == 4 and packed.shape[-1] == 3 and packed.dtype == np.uint8
    child.stdin.write(LAYOUT.pack(*packed.shape[:3]))
    child.stdin.write(memoryview(packed).cast("B"))
    child.stdin.flush()
    return json.loads(child.stdout.readline())


def pattern():
    """A separate 20-frame procedural source with moving fabric, ramps and a solid disk."""
    y, x = np.indices((384, 640), dtype=np.int32)
    frames = []
    for t in range(20):
        weave = ((x * 5 + y * 7 + 13 * t) % 29 - 14) + ((x * 11 - y * 2 - 9 * t) % 17 - 8)
        bars = (x + 8 * t) // 29 % 2
        coarse = (y - 4 * t) // 19 % 2
        r = 54 + 95 * bars + 41 * coarse + weave
        g = 67 + 36 * bars + 94 * coarse - weave
        b = 208 - 99 * bars + 15 * coarse + weave // 2
        ramp = y < 112
        disk = (x - 84 - 24 * t) ** 2 + (y - 195 - 3 * t) ** 2 < 82**2
        rgb = np.stack(
            [
                np.where(ramp, 65 + x // 6, r),
                np.where(ramp, 98 + y // 2, g),
                np.where(ramp, 178 + x // 12, b),
            ],
            axis=-1,
        )
        rgb[disk] = [41, 159, 121]
        frames.append(rgb.astype(np.uint8))
    return np.stack(frames)


def video(name):
    if name == "weave":
        return pattern()
    a = np.load(ROOT / (name + ".npy"), mmap_mode="r", allow_pickle=False)
    hashes = {
        "wan": "85dbc60aab86b216fca2538fbc929e21c53f0b2a0d601a2362a17f917c8bdcc7",
        "pan": "060a722de1c68785be3e62bc353c62e7fb3ec5ab968d8fd7d23efcfe631c1df6",
    }
    assert sha(a) == hashes[name]
    return a


def new(name):
    provider, system, version, model, action = {
        "wan": ("Local ComfyUI test", "Wan VAE", "2.1", "wan_2.1_vae.safetensors", "altered"),
        "pan": (
            "Local ComfyUI test",
            "Stable Diffusion",
            "1.5",
            "v1-5-pruned-emaonly-fp16.safetensors",
            "created",
        ),
        "weave": (
            "Local codec test",
            "Procedural weave",
            "1",
            "synthetic-motion-pattern",
            "created",
        ),
    }[name]
    return payload.new_record(
        provider=provider,
        system=system,
        version=version,
        model_id=model,
        action=action,
        assistive=False,
    )


def colors(ctx):
    ctx.color_primaries = 1
    ctx.color_trc = 13
    ctx.colorspace = 1
    ctx.color_range = 1


def first(path, clip, crf):
    with av.open(
        str(path), "w", format="mp4", options={"movflags": "use_metadata_tags+faststart"}
    ) as output:
        s = output.add_stream("libx264", rate=12)
        ctx = s.codec_context
        ctx.width, ctx.height = clip.shape[2], clip.shape[1]
        ctx.pix_fmt = "yuv420p"
        ctx.options = {"crf": str(crf)}
        ctx.thread_count = 16
        colors(ctx)
        for x in clip:
            f = av.VideoFrame.from_ndarray(x, format="rgb24").reformat(
                format="yuv420p", dst_colorspace=1
            )
            colors(f)
            output.mux(s.encode(f))
        output.mux(s.encode(None))


def rgb(path):
    with av.open(str(path)) as inp:
        return np.stack([f.to_ndarray(format="rgb24") for f in inp.decode(video=0)])


def edits(path, shape):
    n, h, width, _ = shape
    original = rgb(path)
    assert original.shape == shape
    yield "full", original

    def decode(fmt):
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
                fmt,
                "-f",
                "rawvideo",
                "pipe:1",
            ]
        )

    plain = np.frombuffer(decode("rgb24"), np.uint8).reshape(shape)
    yuv = np.frombuffer(decode("yuv420p"), np.uint8).reshape(n, h * width * 3 // 2)
    for index, key in enumerate(["even", "odd"]):
        yield key + "_direct", plain[index::2]
        dest = path.with_name(key + ".mp4")
        subprocess.run(
            [
                *FFMPEG,
                "-y",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "yuv420p",
                "-s:v",
                f"{width}x{h}",
                "-framerate",
                "12/1",
                "-i",
                "pipe:0",
                "-map",
                "0:v:0",
                "-fps_mode",
                "passthrough",
                "-c:v",
                "libx264",
                "-preset",
                "medium",
                "-pix_fmt",
                "yuv420p",
                "-crf",
                "28",
                str(dest),
            ],
            input=yuv[index::2].tobytes(),
            check=True,
        )
        pixels = rgb(dest)
        assert pixels.shape == plain[index::2].shape
        yield key + "_crf28", pixels


def score(observed, truth):
    if truth is None:
        return "N" if observed is None else "F"
    if observed is None:
        return "M"
    return "E" if json.dumps(observed, sort_keys=True) == json.dumps(truth, sort_keys=True) else "W"


def tally(rows):
    return {kind: dict(Counter(row["reads"][kind] for row in rows)) for kind in rows[0]["reads"]}


def run():
    parser = argparse.ArgumentParser()
    parser.add_argument("--replay", type=Path)
    parser.add_argument("--out", type=Path, default=ROOT / "stress-new.json")
    args = parser.parse_args()
    assert "extended=True" in inspect.getsource(w.extract_video)
    names = ["wan", "pan", "weave"]
    records = (
        json.loads(args.replay.read_text())["records"]
        if args.replay
        else {k: [new(k) for _ in range(6)] for k in names}
    )
    assert len({r["uid"] for batch in records.values() for r in batch}) == 18
    hashes = {
        Path(m.__file__).name: sha(Path(m.__file__).read_bytes())
        for m in (w, chroma, portable, payload)
    }
    lib = w._library()
    report = dict(
        method=[
            "First export mirrors ComfyUI 8-bit 12 fps PyAV H.264 with 16 encoder threads, BT.709 limited-range 4:2:0 and sRGB transfer. Each fresh claim is reused at source CRFs 23 and 28.",
            "Full is the original PyAV RGB decode. Direct selects alternate frames (indices 0 or 1 first) from an FFmpeg RGB24 decode without re-encoding.",
            "For the second encode, select alternate frames from the FFmpeg YUV420P decode. Feed raw planes at 12 fps to libx264 medium CRF 28 with no color tags supplied and decode using PyAV.",
            "The reader process receives only RGB arrays and their dimensions. Score all fields of each returned JSON object in the parent.",
        ],
        limitations=[
            "Two of the sources show the same lighthouse scene. The third is a procedural pattern, not a camera recording.",
            "The Mac encoder consumes verified RGB controls from the 4090. PyAV build, CPU and conversion differences can change compressed bytes compared with Windows.",
            "Repeated claims exercise the same scene pixels. Trials and edits are correlated. Six claims per source cannot establish a general failure rate.",
            "Two parities retain the source frame rate and shorten playback duration. These results do not test scaling, cropping or deliberate watermark removal.",
        ],
        versions=dict(
            machine=platform.machine(),
            platform=sys.platform,
            python=platform.python_version(),
            pyav=av.__version__,
            numpy=np.__version__,
            ffmpeg=subprocess.check_output(["ffmpeg", "-version"], text=True).splitlines()[0],
            libavcodec=av.library_versions["libavcodec"],
        ),
        code_sha256=hashes,
        binary_sha256=sha(Path(lib._name).read_bytes()) if lib else None,
        script_sha256=sha(Path(__file__).read_bytes()),
        legend=LEGEND,
        records=records,
        sources={},
        rows=[],
    )
    with (
        tempfile.TemporaryDirectory(dir=ROOT) as temp,
        subprocess.Popen(
            [sys.executable, "-B", str(Path(__file__).resolve()), "--reader"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        ) as worker,
    ):
        path = Path(temp) / "clip.mp4"
        for name in names:
            raw = video(name)
            report["sources"][name] = dict(shape=list(raw.shape), rgb_sha256=sha(raw))
            for i, rec in enumerate([None, *records[name]]):
                marked = (
                    raw
                    if rec is None
                    else np.stack(
                        [
                            w.embed(x, rec, frame_index=t, frame_count=len(raw))
                            for t, x in enumerate(raw)
                        ]
                    )
                )
                for crf in (28, 23):
                    first(path, marked, crf)
                    observed = {k: ask(worker, v) for k, v in edits(path, raw.shape)}
                    scores = {k: score(r, rec) for k, r in observed.items()}
                    row = dict(
                        source=name,
                        record_index=i - 1 if i else None,
                        source_crf=crf,
                        bytes=path.stat().st_size,
                        mp4_sha256=sha(path.read_bytes()),
                        reads=scores,
                    )
                    bad = {k: observed[k] for k, v in scores.items() if v in ("W", "F")}
                    if bad:
                        row["unexpected"] = bad
                    report["rows"].append(row)
                    print(name, i, crf, scores, flush=True)
        worker.stdin.close()
        assert worker.wait() == 0
    rows = report["rows"]
    report["summary"] = tally(rows)
    report["by_source"] = {
        name: {
            str(c): tally([row for row in rows if row["source"] == name and row["source_crf"] == c])
            for c in [23, 28]
        }
        for name in names
    }
    print(report["summary"])
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    run()
