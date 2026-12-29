"""Local VAE reconstruction experiment. Use an empty scratch folder on the GPU host.

Place the PNG or JPEG input at original.png beside this script, then run
python -B roundtrip.py COMFYUI_DIR CHECKPOINT_DIR
with the tested ComfyUI environment. Only metrics.json is intended for distribution.
Restrict access to the source, local/ folder, and any runtime logs. The latent can
reconstruct the image. The BP1 label identifies the supplied source model.
"""

# ruff: noqa: E402
import argparse
import hashlib
import json
import os
import platform
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOCAL = HERE / "local"
INPUT = HERE / "original.png"
CHECKPOINT = "v1-5-pruned-emaonly-fp16.safetensors"
SHA = "e9476a13728cd75d8279f6ec8bad753a66a1957ca375a1464dc63b37db6e3916"
SEED = 431220
cli = argparse.ArgumentParser()
cli.add_argument("comfyui", type=Path)
cli.add_argument("checkpoints", type=Path)
cli.add_argument(
    "--source-model", default="Nano Banana 3", help="Public label supplied by the operator"
)
cli.add_argument("--check", action="store_true")
args = cli.parse_args()
ui = args.comfyui.resolve()
weights = args.checkpoints.resolve()
sys.path.insert(0, str(ui))
os.chdir(HERE)
os.environ.update(
    HF_HUB_OFFLINE="1", HF_HOME=str(HERE / "hf"), TORCH_HOME=str(HERE / "torch"), DO_NOT_TRACK="1"
)
sys.argv = [
    sys.argv[0],
    "--base-directory",
    str(HERE),
    "--models-directory",
    str(HERE),
    "--disable-dynamic-vram",
    "--disable-all-custom-nodes",
    "--disable-metadata",
    "--offline",
]

import comfy.options

comfy.options.enable_args_parsing()
import comfy.cli_args
import comfyui_version
import folder_paths
import nodes
import numpy as np
import PIL
import torch
from comfy_extras.image_provenance import read_batch, watermark
from comfy_extras.nodes_image_provenance import ImageProvenanceSettings
from PIL import Image, ImageOps
from safetensors.torch import load_file, save_file

folder_paths.add_model_folder_path("checkpoints", str(weights), is_default=True)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def orient(path):
    with Image.open(path) as im:
        if im.format not in {"JPEG", "PNG"}:
            raise ValueError("Expected a PNG or JPEG source")
        rgb = np.array(ImageOps.exif_transpose(im).convert("RGB"))
        return rgb, im.format


def byte_pixels(frame):
    return np.clip(frame[0].detach().cpu().numpy() * 255, 0, 255).astype(np.uint8)


def export(frame, flag):
    name = f"vae-{flag}"
    saver = nodes.SaveImage()
    saver.output_dir = str(LOCAL)
    index = saver.save_images(frame, name)["ui"]["images"][0]
    path = LOCAL / (name + ".png")
    (LOCAL / index["filename"]).replace(path)
    with Image.open(path) as im:
        assert im.format == "PNG" and im.mode == "RGB" and not im.info
        pixels = np.array(im)
    assert np.array_equal(pixels, byte_pixels(frame))
    return path, pixels


def compare(a, b):
    assert a.shape == b.shape
    d = b.astype(np.int16) - a
    mse = float(np.square(d.astype(np.float64)).mean())
    return dict(
        psnr_db=round(float(10 * np.log10(255**2 / mse)), 4) if mse else None,
        rmse=round(float(np.sqrt(mse)), 5),
        mae=round(float(np.abs(d).mean()), 5),
        max_abs_change=int(np.abs(d).max()),
        changed_pixels=int(np.any(d, axis=2).sum()),
        changed_pixel_pct=round(float(np.any(d, axis=2).mean() * 100), 5),
    )


@torch.inference_mode()
def run():
    settings = ImageProvenanceSettings.execute(
        "Local ComfyUI test",
        "ComfyUI VAE Decode",
        comfyui_version.__version__,
        args.source_model,
        "altered",
        False,
    )[0]
    path = Path(folder_paths.get_full_path_or_raise("checkpoints", CHECKPOINT))
    assert path.resolve() == (weights / CHECKPOINT).resolve() and sha(path) == SHA
    lib = watermark._library()
    if args.check:
        print("VAE checkpoint and core imports verified.", flush=True)
        return
    if LOCAL.exists() or (HERE / "metrics.json").exists():
        raise FileExistsError("Use a new scratch directory to preserve earlier controls.")
    before = sha(INPUT)
    rgb, kind = orient(INPUT)
    h, width = rgb.shape[:2]
    if min(h, width) < 320:
        raise ValueError("Both dimensions must be at least 320 pixels.")
    source_claim = watermark.extract(rgb)
    vae = nodes.CheckpointLoaderSimple().load_checkpoint(CHECKPOINT)[2]
    image = torch.from_numpy(rgb).float().div_(255).unsqueeze(0)
    torch.manual_seed(SEED)
    latent = nodes.VAEEncode().encode(vae, image)[0]["samples"].cpu().contiguous()
    LOCAL.mkdir()
    path = LOCAL / "latent.safetensors"
    save_file({"samples": latent}, str(path))
    latent_hash = sha(path)
    print("Encoded one source. Replaying the saved latent twice.", flush=True)

    def decode(enabled):
        saved = load_file(str(path))
        assert torch.equal(saved["samples"], latent)
        img = nodes.VAEDecode().decode(vae, saved, embed_provenance=enabled, provenance=settings)[0]
        assert torch.isfinite(img).all() and torch.equal(saved["samples"], latent)
        return img

    plain = decode(False)
    marked = decode(True)
    file_a, a = export(plain, "off")
    file_b, b = export(marked, "on")
    assert before == sha(INPUT) and sha(path) == latent_hash
    off_claim = watermark.extract(a)
    claim = watermark.extract(b)
    assert off_claim is None and claim is not None and settings.items() <= claim.items()
    assert read_batch(marked) == [claim] and np.array_equal(watermark.embed(a, claim), b)
    rh, rw = a.shape[:2]
    assert (rh, rw) == (h // 8 * 8, width // 8 * 8)
    top, left = (h - rh) // 2, (width - rw) // 2
    aligned = rgb[top : top + rh, left : left + rw]
    metadata = dict(
        source_format=kind,
        oriented_size_wh=[width, h],
        output_size_wh=[rw, rh],
        center_crop_ltrb=[left, top, left + rw, top + rh],
        origin_label=settings["model_id"],
        processor=settings["system"],
        action=settings["action"],
        vae_checkpoint=CHECKPOINT,
        vae_sha256=SHA,
        seed=SEED,
        latent_shape=list(latent.shape),
        python=platform.python_version(),
        pillow=PIL.__version__,
        torch=torch.__version__,
        cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(),
        comfyui=comfyui_version.__version__,
        vae_dtype=str(vae.vae_dtype),
        script_sha256=sha(Path(__file__)),
        binary_sha256=sha(Path(lib._name)) if lib else None,
        code_sha256_lf={
            name: hashlib.sha256((ui / name).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for name in (
                "nodes.py",
                "comfy_extras/image_provenance/watermark.py",
                "comfy_extras/image_provenance/portable.py",
            )
        },
    )
    report = dict(
        setup=metadata,
        method=[
            "Apply EXIF orientation, convert to RGB and encode once with core VAEEncode. No diffusion sampler or prompt is used.",
            "Reload the identical saved tensor for both VAE Decode calls. Save both through core SaveImage with PNG metadata disabled.",
            "Compare the centered input region to each decode. Only off to on isolates the incremental BP1 pixel change.",
            "The operator supplies the source-model label. The unsigned BP1 record describes the local alteration. This reader cannot evaluate other watermark formats.",
        ],
        bp1=dict(
            source_present=source_claim is not None,
            off_present=False,
            on_exact=True,
            independently_remarked_pixels_identical=True,
            both_png_rgb_exact=True,
        ),
        source_to_off=compare(aligned, a),
        source_to_on=compare(aligned, b),
        off_to_on=compare(a, b),
        png_bytes=dict(
            off=file_a.stat().st_size,
            on=file_b.stat().st_size,
            delta=file_b.stat().st_size - file_a.stat().st_size,
            growth_pct=round((file_b.stat().st_size / file_a.stat().st_size - 1) * 100, 5),
        ),
    )
    private = dict(
        files_sha256={p.name: sha(p) for p in (INPUT, path, file_a, file_b)},
        rgb_sha256={
            k: hashlib.sha256(x.tobytes()).hexdigest()
            for k, x in [("source", rgb), ("off", a), ("on", b)]
        },
        bp1_record=claim,
    )
    (LOCAL / "manifest.json").write_text(json.dumps(private, indent=2) + "\n", encoding="utf-8")
    (HERE / "metrics.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(report["off_to_on"]), flush=True)


if __name__ == "__main__":
    run()
