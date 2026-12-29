"""Replay timings without resampling. Run with the tested ComfyUI environment.

python -B benchmark_saved.py minimax-h3 COMFYUI_PATH V2_MODELS_PATH SHARED_VAE_DIR
python -B benchmark_saved.py krea2 COMFYUI_PATH V2_MODELS_PATH SHARED_VAE_DIR

The input folder is read-only. Point it at the v2 original PNG, generation JSON,
and sampled latent directories. VAEs must be present in the script folder's vae/
subdirectory or the shared VAE directory. The script verifies all three SHA-256
hashes for each model, then saves fresh timed on/off images and a JSON report.
"""

# ruff: noqa: E402
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

# Preserve both original samples and the scene-specific model labels.
presets = {
    "minimax-h3": (
        "h3-timing",
        910311,
        2048,
        24,
        "MiniMax",
        "MiniMax H3 Image",
        "H3",
        "c30ec7737e451924b6cd3389d802cb588e27546a7404dfc682535c76062cfef9",
    ),
    "krea2": (
        "timing",
        126959,
        1024,
        16,
        "Krea",
        "Krea",
        "2 Turbo",
        "024da6254e76a667912ccbe81429b2910a19e2b7e2d409c5dc89c5580b85295d",
    ),
}
slug = sys.argv[1]
folder, seed, size, channels, provider, system, version, latent_hash = presets[slug]
lab = Path(__file__).resolve().parent
root = Path(sys.argv[3]).resolve()
shared = Path(sys.argv[4]).resolve()
out = lab / folder
out.mkdir(parents=True, exist_ok=True)
ui = Path(sys.argv[2]).resolve()
sys.path.insert(0, str(ui))
os.chdir(lab)
os.environ.update(
    HF_HUB_OFFLINE="1", HF_HOME=str(lab / "hf"), TORCH_HOME=str(lab / "torch"), DO_NOT_TRACK="1"
)
sys.argv = [
    sys.argv[0],
    "--base-directory",
    str(lab),
    "--models-directory",
    str(lab),
    "--disable-dynamic-vram",
    "--offline",
    "--disable-all-custom-nodes",
    "--disable-metadata",
]

import comfy.options

comfy.options.enable_args_parsing()
import comfy.cli_args
import comfyui_version
import folder_paths
import nodes
import numpy as np
import torch
from comfy_extras.image_provenance import read_batch, watermark
from comfy_extras.nodes_image_provenance import ImageProvenanceSettings
from PIL import Image
from safetensors.torch import load_file


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


source = root / f"{slug}-off.json"
baseline = json.loads(source.read_text())
scene = baseline["scene"]
assert scene["seed"] == baseline["params"]["seed"] == seed and scene["size"] == size
assert baseline["embed_provenance"] is False
weights = {Path(w["file"]).parent.name: w for w in baseline["checkpoints"]}
settings = ImageProvenanceSettings.execute(
    provider, system, version, Path(weights["diffusion_models"]["file"]).name, "created", False
)[0]
latent_path = root / folder / f"{slug}-sampled.safetensors"
original_png = root / f"{slug}-off.png"
timed_off = out / f"{slug}-timed-off.png"
timed_on = out / f"{slug}-timed-on.png"


def export(frame, dest):
    saver = nodes.SaveImage()
    saver.output_dir = str(dest.parent)
    result = saver.save_images(frame, dest.stem)
    (dest.parent / result["ui"]["images"][0]["filename"]).replace(dest)
    with Image.open(dest) as im:
        assert im.mode == "RGB" and im.size == (size, size) and not im.info
        return np.array(im)


@torch.inference_mode()
def run(tmp):
    lib = watermark._library()
    assert lib is not None
    assert digest(original_png) == baseline["png_sha256"]
    assert digest(latent_path) == latent_hash
    vae_path = lab / weights["vae"]["file"]
    if not vae_path.is_file():
        vae_path = shared / Path(weights["vae"]["file"]).name
        folder_paths.add_model_folder_path("vae", str(shared), is_default=True)
    assert digest(vae_path) == weights["vae"]["sha256"]
    (vae,) = nodes.VAELoader().load_vae(vae_path.name)
    samples = load_file(str(latent_path))
    assert tuple(samples["samples"].shape) == (1, channels, 1, 128, 128)
    decoder = nodes.VAEDecode()

    def decode(enabled):
        torch.cuda.synchronize()
        start = time.perf_counter_ns()
        image = decoder.decode(vae, samples, embed_provenance=enabled, provenance=settings)[0]
        torch.cuda.synchronize()
        return image, (time.perf_counter_ns() - start) / 1e6

    for _ in range(3):
        decode(False)
        decode(True)
    off, on = [], []
    for i in range(20):
        for enabled in (False, True) if i % 2 == 0 else (True, False):
            image, dt = decode(enabled)
            (on if enabled else off).append(dt)
    original, extra_off = decode(False)
    marked, extra_on = decode(True)
    assert torch.equal(samples["samples"], load_file(str(latent_path))["samples"])
    a = export(original, tmp / timed_off.name)
    b = export(marked, tmp / timed_on.name)
    claim = watermark.extract(b)
    assert watermark.extract(a) is None and claim and settings.items() <= claim.items()
    assert read_batch(marked) == [claim] and np.array_equal(watermark.embed(a, claim), b)
    with Image.open(original_png) as ref:
        reference = np.array(ref)
    source_rgb = hashlib.sha256(reference.tobytes()).hexdigest()
    assert source_rgb == baseline["rgb_sha256"]
    diff = np.abs(reference.astype(np.int16) - a)
    assert not np.any(diff)
    assert digest(tmp / timed_off.name) == digest(original_png) == baseline["png_sha256"]
    assert digest(latent_path) == latent_hash
    deltas = [right - left for left, right in zip(off, on)]
    report = dict(
        model=scene["label"],
        seed=scene["seed"],
        size=scene["size"],
        source=source.name,
        params=baseline["params"],
        gpu=torch.cuda.get_device_name(),
        python=platform.python_version(),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        comfyui=comfyui_version.__version__,
        vae_dtype=str(vae.vae_dtype),
        sha256_binary=digest(Path(lib._name)),
        code_sha256_lf={
            name: hashlib.sha256((ui / name).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for name in [
                "nodes.py",
                "comfy_extras/image_provenance/watermark.py",
                "comfy_extras/image_provenance/portable.py",
                "comfy_extras/image_provenance/__init__.py",
            ]
        },
        method="CUDA-synchronized wall time for VAEDecode.decode only, alternating AB then BA, A is off. Saved latent, VAE only. Extra saved pair excluded.",
        warmups_each=3,
        trials=20,
        off_ms=off,
        on_ms=on,
        off_median=median(off),
        on_median=median(on),
        paired_delta_median=median(deltas),
        paired_delta_mean=sum(deltas) / len(deltas),
        extra_pair_ms={"off": extra_off, "on": extra_on},
        off_claim=None,
        on_claim=claim,
        original_rgb_sha256=source_rgb,
        off_rgb_sha256=hashlib.sha256(a.tobytes()).hexdigest(),
        identical_to_original=bool(np.array_equal(reference, a)),
        different_pixels_from_original=int(np.any(diff != 0, axis=2).sum()),
        max_difference_from_original=int(diff.max()),
        latent_shape=list(samples["samples"].shape),
        sha256={
            p.name: digest(p) for p in (latent_path, tmp / timed_off.name, tmp / timed_on.name)
        },
    )
    (tmp / "benchmark.json").write_text(json.dumps(report, indent=2) + "\n")
    (tmp / timed_off.name).replace(timed_off)
    (tmp / timed_on.name).replace(timed_on)
    (tmp / "benchmark.json").replace(out / "benchmark.json")
    print(
        slug,
        "off, on, paired median (ms), RGB identical",
        median(off),
        median(on),
        median(deltas),
        report["identical_to_original"],
    )


if __name__ == "__main__":
    with TemporaryDirectory(dir=out) as workdir:
        run(Path(workdir))
