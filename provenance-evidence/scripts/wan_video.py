"""Exercise a temporal VAE on the unmarked video from video.py."""

import hashlib
import json
import os
import subprocess
from pathlib import Path

import av
import torch
from generate import OUT, SEED, digest
from video import encode_and_check
import nodes
import folder_paths
from comfy_extras.image_provenance import read_batch

MODEL = "wan_2.1_vae.safetensors"
LABELS = dict(
    provider="Local ComfyUI test",
    system="Wan VAE",
    version="2.1",
    model_id=MODEL,
    action="altered",
    assistive=False,
)


def main():
    torch.manual_seed(SEED)
    if os.getenv("VAE_DIR"):
        folder_paths.add_model_folder_path("vae", os.environ["VAE_DIR"])
    path = Path(folder_paths.get_full_path_or_raise("vae", MODEL))
    with av.open(str(OUT / "off-18.mp4")) as video:
        frames = [
            torch.from_numpy(f.to_ndarray(format="rgb24"))
            for f in video.decode(video=0)
        ]
    source = torch.stack(frames[:17]).float().div_(255)
    (source,) = nodes.ImageScale().upscale(source, "area", 704, 400, "center")
    (vae,) = nodes.VAELoader().load_vae(MODEL)
    (latent,) = nodes.VAEEncode().encode(vae, source)
    assert latent["samples"].ndim == 5
    result = dict(
        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        model=MODEL,
        model_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        seed=SEED,
        input_video="off-18.mp4",
        frames=17,
        width=704,
        height=400,
        fps=12,
        latent_shape=list(latent["samples"].shape),
        latent_sha256=digest(latent["samples"]),
        trials=[],
    )
    print("Latent", result["latent_shape"], flush=True)
    for enabled in (False, True):
        (images,) = nodes.VAEDecode().decode(
            vae, latent, embed_provenance=enabled, provenance=LABELS
        )
        assert images.shape == source.shape
        records = read_batch(images)
        if enabled:
            assert all(records) and len({r["uid"] for r in records}) == 17
            result["records"] = records
        else:
            assert not any(records)
        for crf in (0, 18, 23, 28) if enabled else (18,):
            label = "wan-on" if enabled else "wan-off"
            result["trials"].append(encode_and_check(images, label, crf, records))
    assert digest(latent["samples"]) == result["latent_sha256"]
    (OUT / "wan-video.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    with torch.inference_mode():
        main()
