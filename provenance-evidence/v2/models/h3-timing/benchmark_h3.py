"""Run H3 Image only with the appropriate permission for the model and its outputs. Run in a scratch copy with the ComfyUI Python environment.

python -B h3-timing/benchmark_h3.py /path/to/ComfyUI
Use generate_clean.py once for checkpoint verification, sampling and unmarked output.
Keep the same sample and VAE for all decoder calls. No model loading, file I/O or
sampling happens inside the timer.
"""

# ruff: noqa: E402
import hashlib
import json
import platform
import runpy
import sys
import time
from pathlib import Path
from statistics import median

out = Path(__file__).resolve().parent
root = out.parent
ui = Path(sys.argv[1]).resolve()
sys.argv = [str(root / "generate_clean.py"), "minimax-h3", str(ui)]
job = runpy.run_path(sys.argv[0], run_name="__main__")

import comfyui_version
import nodes
import numpy as np
import torch
from comfy_extras.image_provenance import read_batch, watermark
from comfy_extras.nodes_image_provenance import ImageProvenanceSettings
from PIL import Image
from safetensors.torch import load_file, save_file

digest = job["digest"]
baseline = json.loads((root / "minimax-h3-off.json").read_text())
scene = baseline["scene"]
assert scene["seed"] == 910311 and scene["size"] == 2048
settings = ImageProvenanceSettings.execute(
    "MiniMax",
    "MiniMax H3 Image",
    "H3",
    job["weights_by_kind"]["diffusion_models"],
    "created",
    False,
)[0]
latent_path = out / "minimax-h3-sampled.safetensors"


def export(frame, suffix):
    name = "minimax-h3-timed-" + suffix
    saver = nodes.SaveImage()
    saver.output_dir = str(out)
    result = saver.save_images(frame, name)
    path = out / (name + ".png")
    (out / result["ui"]["images"][0]["filename"]).replace(path)
    with Image.open(path) as im:
        assert im.mode == "RGB" and im.size == (2048, 2048) and not im.info
        return np.array(im)


@torch.inference_mode()
def run():
    lib = watermark._library()
    assert lib is not None
    refpath = root / baseline["png"]
    assert digest(refpath) == baseline["png_sha256"]
    vae = job["vae"]
    samples = job["samples"]
    save_file({"samples": samples["samples"].cpu().contiguous()}, str(latent_path))
    print("Saved original latent. Beginning timed decoder calls.", flush=True)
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
        source="minimax-h3-off.json",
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
                out / "minimax-h3-timed-off.png",
                out / "minimax-h3-timed-on.png",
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
