"""Run from a scratch copy of models/ using the ComfyUI Python environment.

python -B timing/benchmark_krea2.py /path/to/ComfyUI
The reporting folder receives a new latent, a matched PNG pair and timing data.
"""

# ruff: noqa: E402
import gc
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path
from statistics import median

out = Path(__file__).resolve().parent
root = out.parent
ui = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(ui))
os.chdir(root)
os.environ.update(
    HF_HUB_OFFLINE="1",
    HF_HOME=str(root / "hf"),
    TORCH_HOME=str(root / "torch"),
    DO_NOT_TRACK="1",
)
sys.argv = [
    sys.argv[0],
    "--base-directory",
    str(root),
    "--models-directory",
    str(root),
    "--disable-dynamic-vram",
    "--offline",
    "--disable-all-custom-nodes",
    "--disable-metadata",
]

import comfy.options

comfy.options.enable_args_parsing()
import comfy.cli_args
import comfy.model_management as mm
import comfyui_version
import nodes
import numpy as np
import torch
from comfy_extras.image_provenance import read_batch, watermark
from comfy_extras.nodes_image_provenance import ImageProvenanceSettings
from PIL import Image
from safetensors.torch import load_file, save_file


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


baseline = json.loads((root / "krea2-off.json").read_text())
scene = baseline["scene"]
assert scene["seed"] == 126959 and scene["size"] == 1024
models = {
    Path(w["file"]).parent.name: Path(w["file"]).name for w in baseline["checkpoints"]
}
settings = ImageProvenanceSettings.execute(
    "Krea", "Krea", "2 Turbo", models["diffusion_models"], "created", False
)[0]
latent_path = out / "krea2-sampled.safetensors"


def unload():
    mm.unload_all_models()
    gc.collect()
    mm.soft_empty_cache()


def sample():
    (clip,) = nodes.CLIPLoader().load_clip(models["text_encoders"], "krea2", "default")
    (positive,) = nodes.CLIPTextEncode().encode(clip, scene["prompt"])
    (latent,) = nodes.EmptyLatentImage().generate(1024, 1024, 1)
    (negative,) = nodes.ConditioningZeroOut().zero_out(positive)
    del clip
    unload()
    (model,) = nodes.UNETLoader().load_unet(models["diffusion_models"], "default")
    (result,) = nodes.KSampler().sample(
        model=model,
        positive=positive,
        negative=negative,
        latent_image=latent,
        **baseline["params"],
    )
    save_file({"samples": result["samples"].cpu().contiguous()}, str(latent_path))


def export(frame, suffix):
    name = "krea2-timed-" + suffix
    saver = nodes.SaveImage()
    saver.output_dir = str(out)
    result = saver.save_images(frame, name)
    path = out / (name + ".png")
    (out / result["ui"]["images"][0]["filename"]).replace(path)
    with Image.open(path) as im:
        assert im.mode == "RGB" and im.size == (1024, 1024) and not im.info
        return np.array(im)


@torch.inference_mode()
def run():
    lib = watermark._library()
    assert lib is not None
    refpath = root / baseline["png"]
    assert digest(refpath) == baseline["png_sha256"]
    for weight in baseline["checkpoints"]:
        assert digest(root / weight["file"]) == weight["sha256"]
    print("Checkpoint hashes verified.", flush=True)
    (vae,) = nodes.VAELoader().load_vae(models["vae"])
    sample()
    unload()
    samples = load_file(str(latent_path))
    decoder = nodes.VAEDecode()

    def decode(enabled):
        torch.cuda.synchronize()
        start = time.perf_counter_ns()
        image = decoder.decode(
            vae, samples, embed_provenance=enabled, provenance=settings
        )[0]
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
    a = export(original, "off")
    b = export(marked, "on")
    claim = watermark.extract(b)
    assert watermark.extract(a) is None and claim and settings.items() <= claim.items()
    assert read_batch(marked) == [claim] and np.array_equal(
        watermark.embed(a, claim), b
    )
    with Image.open(refpath) as ref:
        reference = np.array(ref)
    source_rgb = hashlib.sha256(reference.tobytes()).hexdigest()
    assert source_rgb == baseline["rgb_sha256"]
    diff = np.abs(reference.astype(np.int16) - a)
    deltas = [right - left for left, right in zip(off, on)]
    report = dict(
        model=scene["label"],
        seed=scene["seed"],
        size=scene["size"],
        source="krea2-off.json",
        params=baseline["params"],
        gpu=torch.cuda.get_device_name(),
        python=platform.python_version(),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        comfyui=comfyui_version.__version__,
        vae_dtype=str(vae.vae_dtype),
        sha256_binary=digest(Path(lib._name)),
        code_sha256_lf={
            name: hashlib.sha256(
                (ui / name).read_bytes().replace(b"\r\n", b"\n")
            ).hexdigest()
            for name in [
                "nodes.py",
                "comfy_extras/image_provenance/watermark.py",
                "comfy_extras/image_provenance/__init__.py",
            ]
        },
        method="CUDA-synchronized wall time for VAEDecode.decode only, alternating AB then BA, A is off. Extra saved pair excluded.",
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
            p.name: digest(p)
            for p in (
                latent_path,
                out / "krea2-timed-off.png",
                out / "krea2-timed-on.png",
            )
        },
    )
    (out / "benchmark.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        "off, on, paired median (ms), RGB identical",
        median(off),
        median(on),
        median(deltas),
        report["identical_to_original"],
    )


if __name__ == "__main__":
    run()
