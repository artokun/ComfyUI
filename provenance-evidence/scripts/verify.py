"""Verify the supplied files using a ComfyUI checkout on PYTHONPATH. No model required."""

import hashlib
import json
from pathlib import Path

import av
import numpy as np
from PIL import Image
from safetensors.numpy import load_file

from comfy_extras.image_provenance import watermark

ROOT = Path(__file__).resolve().parents[1] / "output"


def data(name):
    return json.loads((ROOT / "data" / name).read_text())


def pixels(path):
    with Image.open(ROOT / "images" / path) as image:
        assert image.mode == "RGB" and not image.info
        return np.asarray(image)


def check_images():
    benchmark = data("benchmark.json")
    assert benchmark["source"] == json.loads(
        (ROOT / "latents" / "generation.json").read_text()
    )
    crops = 0
    for row in benchmark["results"]:
        size = row["size"]
        tensor = load_file(ROOT / "latents" / f"{size}.safetensors")["samples"]
        signature = benchmark["source"]["latents"][str(size)]["sha256"]
        assert hashlib.sha256(tensor.tobytes()).hexdigest() == signature
        before, after = (pixels(f"{size}-{arm}.png") for arm in ("off", "on"))
        assert watermark.extract(before) is None
        record = watermark.extract(after)
        assert record and record == row["on_claim"]
        assert np.array_equal(watermark.embed(before, record), after)
        mse = np.square(before.astype(np.float64) - after).mean()
        assert abs(10 * np.log10(255**2 / mse) - row["psnr_db"]) < 1e-8
        for crop in row["crops"]:
            x, y, side = crop["x"], crop["y"], crop["side"]
            assert watermark.extract(before[y : y + side, x : x + side]) is None
            assert watermark.extract(after[y : y + side, x : x + side]) == record
            crops += 1
        print(size, record)
    print(crops, "positive crops and paired negative controls passed")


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


def check_server():
    folder = ROOT / "loopback"
    assert (folder / "off_00001_.png").read_bytes() == (
        ROOT / "images" / "704-off.png"
    ).read_bytes()
    result = json.loads((folder / "results.json").read_text())
    with Image.open(folder / "on_00001_.png") as marked:
        assert not marked.info
        assert watermark.extract(np.asarray(marked)) == result["record"]
        assert np.array_equal(
            watermark.embed(pixels("704-off.png"), result["record"]), np.asarray(marked)
        )
    print("Server output matched the graph record and decoder replay")


def check_video(name):
    evidence = data(name)
    for trial in evidence["trials"]:
        path = ROOT / "video" / trial["name"]
        assert path.stat().st_size == trial["bytes"]
        with av.open(str(path)) as asset:
            actual = [
                watermark.extract(frame.to_ndarray(format="rgb24"))
                for frame in asset.decode(video=0)
            ]
        assert len(actual) == evidence["frames"]
        assert [r["uid"] if r else None for r in actual] == trial["decoded_ids"]
        control = "off-" in path.name
        for claim, expected in zip(actual, evidence["records"]):
            assert claim is None or (not control and claim == expected)
        print(
            path.name,
            sum(r is not None for r in actual),
            "records from",
            len(actual),
            "frames",
        )


if __name__ == "__main__":
    check_images()
    check_exports()
    check_server()
    check_video("video.json")
    check_video("wan-video.json")
