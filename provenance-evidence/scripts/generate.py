"""Run from the ComfyUI checkout, with the checkout on PYTHONPATH."""

from pathlib import Path
import os
import hashlib
import json
import time

import torch
import folder_paths
from comfy.cli_args import args

args.disable_metadata = True
import nodes
from safetensors.torch import save_file

OUT = Path(__file__).resolve().parent / "samples"
OUT.mkdir(exist_ok=True)
CKPT = "v1-5-pruned-emaonly-fp16.safetensors"
if os.getenv("CHECKPOINT_DIR"):
    folder_paths.add_model_folder_path("checkpoints", os.environ["CHECKPOINT_DIR"])
SEED = 431220
POS = "a photograph of a single tall white lighthouse with a red lantern room on a dramatic rocky headland, golden late afternoon light, teal ocean waves crashing against dark cliffs, flowering wild grasses, cumulus clouds, distant mist, coastal landscape photography, detailed textures, 35mm film, natural colors"
NEG = "painting, illustration, text, signature, watermark, logo, duplicate tower, blurry, low quality, tilted horizon"


def digest(tensor):
    return hashlib.sha256(tensor.cpu().contiguous().numpy().tobytes()).hexdigest()


def main():
    print(torch.cuda.get_device_name(0), flush=True)
    with torch.inference_mode():
        model, clip, vae = nodes.CheckpointLoaderSimple().load_checkpoint(CKPT)
        positive = nodes.CLIPTextEncode().encode(clip, POS)[0]
        negative = nodes.CLIPTextEncode().encode(clip, NEG)[0]
        latent = nodes.EmptyLatentImage().generate(704, 704, 1)[0]
        details = dict(
            seed=SEED,
            checkpoint=CKPT,
            prompt=POS,
            negative=NEG,
            sampler="dpmpp_2m",
            scheduler="karras",
            cfg=7,
            latents={},
        )
        for size, steps, denoise in [
            (704, 30, 1.0),
            (1000, 18, 0.29),
            (1416, 16, 0.24),
        ]:
            if size != 704:
                latent = nodes.LatentUpscale().upscale(
                    latent, "bislerp", size, size, "disabled"
                )[0]
            t = time.perf_counter()
            latent = nodes.KSampler().sample(
                model,
                SEED,
                steps,
                7.0,
                "dpmpp_2m",
                "karras",
                positive,
                negative,
                latent,
                denoise=denoise,
            )[0]
            data = latent["samples"].detach().cpu().contiguous()
            save_file({"samples": data}, str(OUT / f"{size}.safetensors"))
            details["latents"][size] = dict(
                steps=steps, denoise=denoise, sha256=digest(data)
            )
            print(
                "saved", size, round(time.perf_counter() - t, 2), "seconds", flush=True
            )
            (OUT / "generation.json").write_text(json.dumps(details, indent=2))


if __name__ == "__main__":
    main()
