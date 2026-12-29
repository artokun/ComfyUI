"""Offline BP1 comparison. No image outputs. Requires ComfyUI on PYTHONPATH.
Run python -B compare.py [krea2 minimax-h3]. Use only locally authorized inputs.
Use --video to include the optional Wan clip test (requires PyAV).
"""

import argparse
import hashlib
import hmac
import io
import json
import platform
from collections import Counter
from pathlib import Path

import numpy as np
import PIL
from comfy_extras.image_provenance import payload
from comfy_extras.image_provenance import watermark as w
from PIL import Image, features

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "output"
SEED = b"BP1 placement lab public seed v1"
TILE = 320
CELL = np.arange(1600)


def layout():
    # Sample an in-block pixel and RGB channel per cell in the repeating tile.
    digests = [hmac.digest(SEED, b"cell" + i.to_bytes(2, "big"), "sha256") for i in range(1600)]
    y = CELL // 40 * 8 + [d[0] & 7 for d in digests]
    x = CELL % 40 * 8 + [d[1] & 7 for d in digests]
    c = np.array([next(b for b in d[2:] if b < 255) % 3 for d in digests])
    pilot = np.zeros((TILE, TILE, 3))
    pilot[y, x, c] = w._PILOT
    return y, x, c, np.fft.rfft2(pilot, axes=(0, 1)).conj()


Y, X, C, PILOT = layout()


def embed(pixels, rec):
    out = pixels.copy()
    rows, cols = (v // 8 for v in out.shape[:2])
    i, j = np.indices((rows, cols))
    idx = (i % 40) * 40 + j % 40
    loc = (Y[idx] + i // 40 * TILE, X[idx] + j // 40 * TILE, C[idx])
    out[loc] = (out[loc] & 254) | w._bits(rec)[idx]
    return out


def fold(pixels):
    votes = np.zeros((TILE, TILE, 3), np.int32)
    for y in range(0, len(pixels), TILE):
        for x in range(0, pixels.shape[1], TILE):
            sub = pixels[y : y + TILE, x : x + TILE, :3]
            votes[: sub.shape[0], : sub.shape[1]] += (sub & 1).astype(np.int16) * 2 - 1
    return votes


def extract(pixels):
    # A blind crop search over translations of the known pilot, without coordinates.
    votes = fold(pixels)
    direct = w._unpack(votes[Y, X, C])
    if direct:
        return direct
    fft = np.fft.rfft2(np.sign(votes), axes=(0, 1)) * PILOT
    corr = np.fft.irfft2(fft.sum(2))
    for idx in np.argpartition(corr.ravel(), -8)[-8:]:
        dy, dx = divmod(idx, TILE)
        if corr[dy, dx] < 66.5:
            continue
        rec = w._unpack(votes[(Y + dy) % TILE, (X + dx) % TILE, C])
        if rec:
            return rec
    return None


def codec(rgb, quality):
    buf = io.BytesIO()
    image = Image.fromarray(rgb)
    if quality:
        image.save(buf, format="JPEG", quality=quality, subsampling=2)
    else:
        image.save(buf, format="PNG", compress_level=4)
    with Image.open(buf) as result:
        decoded = np.array(result)
    if not quality:
        assert np.array_equal(decoded, rgb)
    return decoded, len(buf.getvalue())


def positions(x):
    d = len(x) - 500
    points = [(0, 0), (d, 0), (0, d), (d, d), (d // 2, d // 2), (d * 27 // 100, d * 61 // 100)]
    points += [
        (2 * (d * i // 200) + 1, 2 * (d * j // 200) + 1)
        for i, j in ((13, 21), (79, 34), (61, 82), (39, 9))
    ]
    return points


def score(result, truth):
    if truth is None:
        return "N" if result is None else "F"
    return "E" if result == truth else "M" if result is None else "W"


def metrics(source, pixels, base):
    delta = pixels.astype(np.int16) - source
    mse = float(np.square(delta.astype(np.float64)).mean())
    size = codec(pixels, None)[1]
    return dict(
        psnr_db=round(float(10 * np.log10(255**2 / mse)), 4),
        max_change=int(abs(delta).max()),
        changed_pixels=int(np.any(delta, axis=2).sum()),
        png_bytes=size,
        png_delta=size - base,
        growth_pct=round(100 * (size / base - 1), 5),
    )


def still(name):
    path = DATA / "images" / f"{name}-off.png"
    source = np.array(Image.open(path))
    assert source.ndim == 3 and source.shape[2] == 3 and len(source) == source.shape[1]
    rec = json.loads((DATA / "data" / f"{name}.json").read_text())["record"]
    assert len(payload.encode(rec)) == 184
    v3 = w.embed(source, rec)
    assert np.array_equal(v3, np.array(Image.open(DATA / "images" / f"{name}-on.png")))
    keyed = embed(source, rec)
    base = codec(source, None)[1]
    points = positions(source)
    cases = {}
    for label, q in [("png", None), ("jpeg95", 95), ("jpeg90", 90), ("jpeg85", 85)]:
        counts = {}
        for kind, images in [("full", [source]), ("crop500", points)]:
            tests = {k: Counter() for k in ("lsb", "v3", "lsb_control", "v3_control")}
            for point in images:
                if kind == "full":
                    roi = np.s_[:, :]
                else:
                    x, y = point
                    roi = np.s_[y : y + 500, x : x + 500]
                negative = codec(source[roi], q)[0]
                for method, marked, reader in [("lsb", keyed, extract), ("v3", v3, w.extract)]:
                    sample = codec(marked[roi], q)[0]
                    tests[method][score(reader(sample), rec)] += 1
                    tests[method + "_control"][score(reader(negative), None)] += 1
            counts[kind] = tests
        print(name, label, counts, flush=True)
        cases[label] = counts
    assert np.array_equal(source, np.array(Image.open(path)))
    return dict(
        source_rgb_sha256=hashlib.sha256(source).hexdigest(),
        side=len(source),
        packet_sha256=hashlib.sha256(payload.encode(rec)).hexdigest(),
        crop_xy=points,
        original_png_bytes=base,
        lsb=metrics(source, keyed, base),
        v3=metrics(source, v3, base),
        tests=cases,
    )


def alpha():
    y, x = np.indices((512, 512))
    source = np.stack((x, y, x + y, 3 * x + y), axis=2).astype(np.uint8)
    rec = dict(
        provider="Lab",
        system="Ramp",
        version="1",
        model_id="rgba",
        action="created",
        assistive=False,
    )
    rec.update(uid="0477d9a7-299f-49c7-a70c-6659850226c8", timestamp="2026-12-29T00:00:00Z")
    for marker, reader in [(embed, extract), (w.embed, w.extract)]:
        marked = codec(marker(source, rec), None)[0]
        assert np.array_equal(marked[:, :, 3], source[:, :, 3]) and reader(marked) == rec
    return "Both readers recovered the complete record after a 512x512 RGBA PNG round trip. All alpha bytes matched."


def video():
    import av

    path = DATA / "video" / "wan-off-23.mp4"
    rec = json.loads((DATA / "data" / "expected.json").read_text())["wan-on1-23.mp4"]

    def decode(file):
        with av.open(file) as inp:
            return np.stack([x.to_ndarray(format="rgb24") for x in inp.decode(video=0)])

    frames = decode(str(path))
    clips = {
        "control": frames,
        "lsb": np.stack([embed(f, rec) for f in frames]),
        "v3": np.stack(
            [w.embed(f, rec, frame_index=t, frame_count=len(frames)) for t, f in enumerate(frames)]
        ),
    }

    def combined(seq):
        return w._unpack(sum(fold(f)[Y, X, C] for f in seq))

    rows = {}
    for case, seq in clips.items():
        readers = {"lsb": combined, "v3": w.extract_video}
        if case != "control":
            readers = {case: readers[case]}
        truth = None if case == "control" else rec
        rows[case] = {"raw": {method: score(read(seq), truth) for method, read in readers.items()}}
        buf = io.BytesIO()
        with av.open(buf, "w", format="mp4") as out:
            stream = out.add_stream("libx264", rate=12)
            ctx = stream.codec_context
            ctx.width, ctx.height = seq.shape[2], seq.shape[1]
            ctx.pix_fmt = "yuv420p"
            ctx.options = {"crf": "23"}
            ctx.color_primaries, ctx.color_trc, ctx.colorspace, ctx.color_range = 1, 13, 1, 1
            for f in seq:
                frame = av.VideoFrame.from_ndarray(f, format="rgb24").reformat(
                    format="yuv420p", dst_colorspace=1
                )
                out.mux(stream.encode(frame))
            out.mux(stream.encode(None))
        decoded = decode(io.BytesIO(buf.getvalue()))
        rows[case]["h264"] = {
            method: score(read(decoded), truth) for method, read in readers.items()
        }
    return dict(
        method="One decoded Wan H.264 control, 17 frames at 704x400, re-encoded at 12 fps, 4:2:0, CRF 23. LSB sums aligned votes over frames. v3 uses the production clip reader.",
        pyav=av.__version__,
        results=rows,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="*")
    parser.add_argument("--video", action="store_true")
    args = parser.parse_args()
    models = args.models or ["krea2", "minimax-h3"]
    assert set(models) <= {"krea2", "minimax-h3"}
    report = dict(
        seed=SEED.decode(),
        method=[
            "Both methods carry the same unsigned BP1 record per image, with the same pilot, shuffle, error correction and decoder. The lab HMAC-SHA256 maps each of 1600 tile cells to one pixel and one RGB channel. One LSB per complete 8x8 block, repeated every 320 pixels.",
            "The LSB reader finds crop offsets by pilot correlation. v3 uses the production default reader with crop search. Neither receives a crop hint or expected record.",
            "Measure RGB PSNR against original pixels and compare fresh metadata-free PNGs at compression level 4. JPEG uses 4:2:0. Take ten distinct 500px crops from each image before encoding each crop once.",
            "The first six positions are four corners, center and an offset. Four more start on odd pixel coordinates. All scores require the complete JSON object.",
        ],
        limits=[
            "Two individual stills, one fixed public seed, one record each. Crops are correlated. Lossy recovery depends on image content, carrier design and codec settings.",
            "HMAC acts only on cell numbers. The public seed permits anyone to reproduce placement. No secret message tag, content binding or digital signature is included.",
            "Authenticating the issuer and file would require separate verification, such as a signed manifest that binds the claim to the media and validates against a trusted credential.",
        ],
        references=[
            "https://csrc.nist.gov/pubs/fips/198-1/final",
            "https://csrc.nist.gov/pubs/fips/186-5/final",
        ],
        legend=dict(
            E="exact record", M="missing", W="wrong record", N="control null", F="control non-null"
        ),
        versions=dict(
            python=platform.python_version(),
            numpy=np.__version__,
            pillow=PIL.__version__,
            jpeg=features.version("jpg"),
        ),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        alpha=alpha(),
        images={name: still(name) for name in models},
    )
    if args.video:
        report["video"] = video()
    (ROOT / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
