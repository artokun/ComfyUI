"""Check the supplied assets and results without loading model weights. Run without -O."""

import hashlib
import json
from pathlib import Path
from statistics import median

import av
import numpy as np
from PIL import Image
from safetensors.numpy import load_file

from comfy_extras.image_provenance import watermark

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output"
ORIGINAL = ROOT.parent / "output"


def data(name):
    return json.loads((OUT / "data" / name).read_text())


def image(path):
    with Image.open(path) as im:
        assert im.mode == "RGB" and not im.info
        return np.array(im)


def check_pair(before, after, record, crops, psnr):
    assert record and watermark.extract(before) is None
    assert watermark.extract(after) == record
    assert np.array_equal(watermark.embed(before, record), after)
    mse = np.square(before.astype(np.float64) - after).mean()
    assert abs(10 * np.log10(255**2 / mse) - psnr) < 1e-8
    for crop in crops:
        x, y, n = crop["x"], crop["y"], crop["side"]
        area = np.s_[y : y + n, x : x + n]
        assert before[area].shape == (n, n, 3)
        assert crop["control_clear"] and watermark.extract(before[area]) is None
        assert crop["exact"] and watermark.extract(after[area]) == record
    return len(crops)


def check_times(row):
    off, on = row["off_ms"], row["on_ms"]
    assert len(off) == len(on) == 20
    assert median(off) == row["off_median"] and median(on) == row["on_median"]
    assert median(b - a for a, b in zip(off, on)) == row["paired_delta_median"]


def check_images():
    benchmark = data("benchmark.json")
    assert benchmark["source"] == data("generation.json")
    replay = data("replay.json")
    quality = data("quality.json")["results"]
    checked = 0
    for row, paired, metrics in zip(benchmark["results"], replay, quality, strict=True):
        size = row["size"]
        assert size == paired["size"] == metrics["size"]
        tensor = load_file(ORIGINAL / "latents" / f"{size}.safetensors")["samples"]
        sha = benchmark["source"]["latents"][str(size)]["sha256"]
        assert hashlib.sha256(tensor.tobytes()).hexdigest() == sha
        before = image(ORIGINAL / "images" / f"{size}-off.png")
        old = image(ORIGINAL / "images" / f"{size}-on.png")
        assert watermark.extract(old) == paired["record"]
        for folder in ("images", "timing"):
            assert np.array_equal(before, image(OUT / folder / f"{size}-off.png"))
        checked += check_pair(
            before,
            image(OUT / "images" / f"{size}-on.png"),
            paired["record"],
            paired["crops"],
            metrics["v2"]["psnr_db"],
        )
        checked += check_pair(
            before,
            image(OUT / "timing" / f"{size}-on.png"),
            row["on_claim"],
            row["crops"],
            row["psnr_db"],
        )
        check_times(row)
    assert checked == 72
    model = data("krea2.json")
    info = json.loads((ROOT / "models/krea2-off.json").read_text())
    src = OUT / "images/krea2-off.png"
    assert hashlib.sha256(src.read_bytes()).hexdigest() == info["png_sha256"]
    assert watermark.extract(image(OUT / "images/krea2-v1.png")) == model["record"]
    assert (
        check_pair(
            image(src),
            image(OUT / "images/krea2-on.png"),
            model["record"],
            model["crops"],
            model["v2"]["psnr_db"],
        )
        == 6
    )
    print(
        "Matched source pixels, v1 claims, v2 pixels, timing medians and 78 crop pairs"
    )


def check_krea_timing():
    folder = ROOT / "models/timing"
    row = json.loads((folder / "benchmark.json").read_text())
    for name, sha in row["sha256"].items():
        assert hashlib.sha256((folder / name).read_bytes()).hexdigest() == sha
    check_times(row)
    before, after = (image(folder / f"krea2-timed-{arm}.png") for arm in ("off", "on"))
    assert np.array_equal(before, image(OUT / "images/krea2-off.png"))
    mse = np.square(before.astype(np.float64) - after).mean()
    psnr = 10 * np.log10(255**2 / mse)
    assert (
        abs(psnr - json.loads((folder / "quality.json").read_text())["psnr_db"]) < 1e-8
    )
    check_pair(before, after, row["on_claim"], [], psnr)
    print(
        f"Krea 2 timed pair matches control and embedded claim. RGB PSNR {psnr:.4f} dB"
    )


def check_h3_reports():
    """Check report consistency without the restricted source pixels or weights."""
    models = ROOT / "models"
    m = json.loads((models / "minimax-h3-off.json").read_text())
    timing = json.loads((models / "h3-timing/benchmark.json").read_text())
    original = data("minimax-h3.json")
    check_times(timing)
    quality = json.loads((models / "h3-timing/quality.json").read_text())
    assert abs(10 * np.log10(255**2 / quality["mse"]) - quality["psnr_db"]) < 1e-8
    assert original["size"] == timing["size"] == m["scene"]["size"] == 2048
    assert m["params"] == timing["params"]
    assert timing["seed"] == m["scene"]["seed"] == 910311
    assert m["rgb_sha256"] == timing["original_rgb_sha256"] == timing["off_rgb_sha256"]
    assert timing["identical_to_original"] and timing["off_claim"] is None
    assert timing["sha256_binary"] == data("benchmark.json")["sha256_binary"]
    assert original["record"]["uid"] != timing["on_claim"]["uid"]
    for key in ("provider", "system", "version", "action", "assistive", "model_id"):
        assert original["record"][key] == timing["on_claim"][key]
    assert original["record"]["model_id"] == m["checkpoints"][0]["file"].split("/")[-1]
    for key in ("v1", "v2"):
        metrics = original[key]
        assert abs(10 * np.log10(255**2 / metrics["mse"]) - metrics["psnr_db"]) < 1e-8
    assert len(original["crops"]) == 6 and all(
        c["control_clear"] for c in original["crops"]
    )
    print(
        "H3 Image report consistency checked. Independent pixel replay requires the source files."
    )


def check_exports():
    for name in ("export.json", "upscale.json"):
        evidence = data(name)
        assert evidence["disable_metadata"]
        assert (
            evidence["latent_sha256"]
            == data("benchmark.json")["source"]["latents"]["1000"]["sha256"]
        )
        ids = set()
        for run in evidence["runs"]:
            for arm in ["on", "off"]:
                result = run[arm]
                expected = result["original"]
                assert bool(expected) == (arm == "on")
                assert (
                    result["after_resize"] is None and result["export_pixels_identical"]
                )
                assert expected == result["save"] == result["preview"]
                if expected:
                    ids.add(expected["uid"])
        assert len(ids) == len(evidence["runs"]) == 2


def check_video():
    expected = data("expected.json")
    server = data("server.json")
    assert server["exact"] and server["records"] == expected
    assert {p.name for p in (OUT / "video").glob("*.mp4")} == set(expected)
    seen = set()
    for clip in data("clips.json")["sources"].values():
        for trial in clip["trials"]:
            name = trial["file"]
            path = OUT / "video" / name
            assert name not in seen
            seen.add(name)
            assert trial["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
            with av.open(str(path)) as container:
                frames = [
                    frame.to_ndarray(format="rgb24")
                    for frame in container.decode(video=0)
                ]
            assert [len(frames), *frames[0].shape] == clip["shape"]
            assert watermark.extract_video(frames) == expected[name] == trial["record"]
            singles = [watermark.extract(frame, search_crop=False) for frame in frames]
            n = sum(s == expected[name] for s in singles)
            if n != trial["frame_exact"]:
                print(name, "frame matches", n, "Windows", trial["frame_exact"])
            assert all(s is None or s == expected[name] for s in singles)
    assert seen == set(expected) and len(seen) == 22
    print("All 22 video files match the Windows in-graph clip reads")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Verification requires Python assertions")
    check_images()
    check_krea_timing()
    check_h3_reports()
    check_exports()
    check_video()
