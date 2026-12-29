"""Run in a separate scratch folder with pinned checkpoints, using a ComfyUI virtual environment."""

# The CLI, import path and ComfyUI boot flags must be set before importing its node modules.
# ruff: noqa: E402
import argparse
import datetime
import gc
import hashlib
import inspect
import json
import logging
import os
import sys
import time
from pathlib import Path

root = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument("scene", choices=["krea2", "minimax-h3"])
parser.add_argument("comfyui", type=Path)
parser.add_argument("--check", action="store_true")
args = parser.parse_args()
scene = json.loads((root / "scenes.json").read_text())[args.scene]
weights = [
    x
    for x in json.loads((root / "checkpoints.json").read_text())
    if x["repo"] == scene["repo"]
]
weights_by_kind = {x["file"].split("/")[0]: x["file"].split("/")[1] for x in weights}
model_dir = args.comfyui.resolve()
sys.path.insert(0, str(model_dir))
os.chdir(root)
sys.dont_write_bytecode = True
os.environ.update(
    HF_HUB_DISABLE_TELEMETRY="1",
    DO_NOT_TRACK="1",
    HF_HUB_OFFLINE="1",
    HF_HOME=str(root / "hf"),
    TORCH_HOME=str(root / "torch"),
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

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
# isort: off
import torch
import numpy as np
from PIL import Image
import comfyui_version
import nodes
from comfy_extras.nodes_minimax_h3 import MiniMaxH3ImageConditioning
import comfy.model_management as mm
import folder_paths
# isort: on

assert "embed_provenance" in inspect.signature(nodes.VAEDecode.decode).parameters
assert Path(folder_paths.models_dir).resolve() == root
print(
    "ComfyUI",
    comfyui_version.__version__,
    torch.__version__,
    torch.cuda.get_device_name(),
    flush=True,
)
if args.check:
    print("imports complete", flush=True)
    sys.exit()
started = time.monotonic()


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def progress(stage):
    print(stage, round(time.monotonic() - started, 1), "s", flush=True)


def release():
    mm.unload_all_models()
    gc.collect()
    mm.soft_empty_cache()


for weight in weights:
    target = root / weight["file"]
    assert (
        target.stat().st_size == weight["size"] and digest(target) == weight["sha256"]
    ), weight["file"]
progress("verified checkpoints")
size = scene["size"]
with torch.inference_mode():
    (vae,) = nodes.VAELoader().load_vae(weights_by_kind["vae"])
    progress("loaded VAE")
    (clip,) = nodes.CLIPLoader().load_clip(
        weights_by_kind["text_encoders"], scene["type"], "default"
    )
    progress("loaded text encoder")
    if scene["type"] == "minimax":
        encoded = MiniMaxH3ImageConditioning.execute(
            clip=clip, prompt=scene["prompt"], width=size, height=size, vae=vae
        )
        cond, latent = encoded[0], encoded[1]
        del encoded
    else:
        (cond,) = nodes.CLIPTextEncode().encode(clip, scene["prompt"])
        (latent,) = nodes.EmptyLatentImage().generate(size, size, 1)
    (negative,) = nodes.ConditioningZeroOut().zero_out(cond)
    del clip
    release()
    progress("encoded prompt")
    (model,) = nodes.UNETLoader().load_unet(
        weights_by_kind["diffusion_models"], "default"
    )
    progress("loaded diffusion model")
    params = dict(
        seed=scene["seed"],
        steps=scene["steps"],
        cfg=1.0,
        sampler_name="euler",
        scheduler="simple",
        denoise=1.0,
    )
    (samples,) = nodes.KSampler().sample(
        model=model, positive=cond, negative=negative, latent_image=latent, **params
    )
    del model
    release()
    progress("finished sampling")
    (image,) = nodes.VAEDecode().decode(
        vae=vae, samples=samples, embed_provenance=False
    )
    assert list(image.shape) == [1, size, size, 3] and torch.isfinite(image).all()
    pixels = np.clip(255.0 * image[0].cpu().numpy(), 0, 255).astype(np.uint8)
    assert pixels.std() > 3
    png = root / (args.scene + "-off.png")
    Image.fromarray(pixels).save(png, compress_level=4)
    progress("wrote " + png.name)
report = dict(
    scene=scene,
    workflow_reference="https://github.com/Comfy-Org/workflow_templates/blob/0b7d926a3ea5e40a26e930dae06813d79c572b45/templates/"
    + scene["template"],
    checkpoints=weights,
    params=params,
    embed_provenance=False,
    prompt_expansion=False,
    loras=[],
    negative="ConditioningZeroOut",
    device=torch.cuda.get_device_name(),
    torch=torch.__version__,
    cuda=torch.version.cuda,
    comfyui=comfyui_version.__version__,
    nodes_py_sha256=digest(model_dir / "nodes.py"),
    png=png.name,
    png_sha256=digest(png),
    rgb_sha256=hashlib.sha256(pixels.tobytes()).hexdigest(),
    ended_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
    elapsed_seconds=round(time.monotonic() - started, 2),
)
(root / (args.scene + "-off.json")).write_text(json.dumps(report, indent=2) + "\n")
