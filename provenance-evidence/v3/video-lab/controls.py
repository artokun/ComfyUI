"""Rebuild the RGB inputs to stress.py with the original ComfyUI environment.

From a scratch copy, run python -B controls.py COMFYUI_PATH. Set BP_SOURCE to
the original output directory containing latents/1416.safetensors and video/off-18.mp4
or place both files at its root. It defaults to ../../output relative to this file.
Set CHECKPOINT_DIR and VAE_DIR when weights live outside ComfyUI's model folders.
The local .npy arrays can be discarded after the test. Do not distribute them.

Reference hardware and software were RTX 4090, torch 2.14.1+cu130, PyAV 19.1.0.
Different hardware or library builds may not reproduce the exact pixels.
"""

import argparse
import hashlib
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE = Path(os.environ.get("BP_SOURCE", ROOT.parents[1] / "output")).resolve()
CHECKPOINT = "v1-5-pruned-emaonly-fp16.safetensors"
VAE = "wan_2.1_vae.safetensors"
EXPECTED = {
    "wan": (
        (17, 400, 704, 3),
        "217f4e692d892f77aabca5e01c3231ba7872ebd8436e130d3789dd57e920ac08",
        "85dbc60aab86b216fca2538fbc929e21c53f0b2a0d601a2362a17f917c8bdcc7",
    ),
    "pan": (
        (24, 576, 1024, 3),
        "3f1c10d6815fdd688d9ab57d39042e2c8fd5f692c5c57ba42aa6b2cbdf02f058",
        "060a722de1c68785be3e62bc353c62e7fb3ec5ab968d8fd7d23efcfe631c1df6",
    ),
}


def source_file(group, name, sha):
    path = SOURCE / group / name
    if not path.exists():
        path = SOURCE / name
    if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
        raise ValueError(f"Unexpected source hash for {name}")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("comfyui", type=Path)
    location = parser.parse_args().comfyui.resolve()
    sys.path.insert(0, str(location))
    sys.argv = [sys.argv[0]]
    os.environ.update(
        HF_HUB_OFFLINE="1",
        HF_HOME=str(ROOT / "hf"),
        TORCH_HOME=str(ROOT / "torch"),
        DO_NOT_TRACK="1",
    )
    import av
    import numpy as np
    import torch
    from comfy.cli_args import args
    from safetensors.torch import load_file

    args.disable_metadata = True
    import folder_paths
    import nodes

    for name, key in (("vae", "VAE_DIR"), ("checkpoints", "CHECKPOINT_DIR")):
        if os.environ.get(key):
            folder_paths.add_model_folder_path(name, os.environ[key], is_default=True)

    def save(label, latent, decoded):
        shape, latent_hash, rgb_hash = EXPECTED[label]
        actual = hashlib.sha256(latent.cpu().contiguous().numpy().tobytes()).hexdigest()
        if actual != latent_hash:
            raise ValueError(f"{label} latent hash mismatch: {actual}")
        rgb = (decoded.cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
        actual = hashlib.sha256(rgb.tobytes()).hexdigest()
        if tuple(rgb.shape) != shape or actual != rgb_hash:
            raise ValueError(f"{label} RGB mismatch: {actual}")
        np.save(ROOT / f"{label}.npy", rgb, allow_pickle=False)
        print(label, shape, actual, flush=True)

    def wan():
        path = source_file(
            "video",
            "off-18.mp4",
            "f9c35810d520d1c12f1890c6bf33da843be156ddbe18a0e67d446a4fe4f85a17",
        )
        with av.open(str(path)) as stream:
            frames = [f.to_ndarray(format="rgb24") for f in stream.decode(video=0)]
        video = torch.from_numpy(np.stack(frames[:17])).float().div_(255)
        video = nodes.ImageScale().upscale(video, "area", 704, 400, "center")[0]
        torch.manual_seed(431220)
        vae = nodes.VAELoader().load_vae(VAE)[0]
        latent = nodes.VAEEncode().encode(vae, video)[0]
        decoded = nodes.VAEDecode().decode(vae, latent, embed_provenance=False)[0]
        save("wan", latent["samples"], decoded)

    def pan():
        path = source_file(
            "latents",
            "1416.safetensors",
            "cbd28438fa737ec99e811b8cf2bca52daca19a8a50cb9f89b830311479517061",
        )
        latent = load_file(str(path))["samples"]
        vae = nodes.CheckpointLoaderSimple().load_checkpoint(CHECKPOINT)[2]
        sequence = torch.cat([latent[:, :, 65:137, 16 + i : 144 + i] for i in range(24)])
        decoded = torch.cat(
            [
                nodes.VAEDecode().decode(vae, {"samples": chunk}, embed_provenance=False)[0]
                for chunk in sequence.split(3)
            ]
        )
        save("pan", sequence, decoded)

    with torch.inference_mode():
        wan()
        pan()


if __name__ == "__main__":
    main()
