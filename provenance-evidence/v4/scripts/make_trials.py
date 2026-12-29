"""Run beside roundtrip.py with COMFYUI_DIR CHECKPOINT_DIR. Private images stay in the lab."""
import json
import secrets
from pathlib import Path

import numpy as np
import torch
from PIL import Image

import roundtrip as rt
from comfy_extras.image_provenance import payload

ROOT = Path(__file__).parent
MODELS = {
    "704": ("Local ComfyUI test", "Stable Diffusion", "1.5", rt.CHECKPOINT, "created"),
    "1000": ("Local ComfyUI test", "Stable Diffusion", "1.5", rt.CHECKPOINT, "created"),
    "1416": ("Local ComfyUI test", "Stable Diffusion", "1.5", rt.CHECKPOINT, "created"),
    "krea2": ("Krea", "Krea", "2 Turbo", "krea2_turbo_int8_convrot.safetensors", "created"),
    "minimax-h3": ("MiniMax", "MiniMax H3 Image", "H3", "minimax_h3_image_pruned_int8_convrot.safetensors", "created"),
    "nano": ("Local ComfyUI test", "ComfyUI VAE Decode", "0.50.0", "Nano Banana 3", "altered"),
}


@torch.inference_mode()
def main():
    out = ROOT / "sealed"
    out.mkdir()
    assert rt.sha(rt.weights / rt.CHECKPOINT) == rt.SHA
    vae = rt.nodes.CheckpointLoaderSimple().load_checkpoint(rt.CHECKPOINT)[2]
    rows = []
    for name, labels in MODELS.items():
        source = ROOT / (name + "-off.png")
        pixels, _ = rt.orient(source)
        assert rt.watermark.extract(pixels) is None
        for seed in (157321, 975313, 541901):
            record = payload.new_record(*labels)
            marked = rt.watermark.embed(pixels, record)
            assert rt.watermark.extract(marked) == record
            for expected, rgb in [(record, marked), (None, pixels)]:
                torch.manual_seed(seed)
                before = torch.from_numpy(rgb.copy()).float().div_(255).unsqueeze(0)
                sample = rt.nodes.VAEEncode().encode(vae, before)[0]
                decoded = rt.nodes.VAEDecode().decode(vae, sample, embed_provenance=False)[0]
                after = rt.byte_pixels(decoded)
                assert after.shape == pixels.shape
                file = out / (secrets.token_hex(12) + ".png")
                Image.fromarray(after).save(file, compress_level=2)
                with Image.open(file) as im:
                    assert not im.info and np.array_equal(after, np.asarray(im))
                rows.append(dict(file=file.name, sha256=rt.sha(file), source=name, seed=seed,
                                 before_sha256=rt.sha(source), expected=expected,
                                 rgb_psnr=rt.compare(rgb, after)["psnr_db"]))
            print(name, seed, len(rows), flush=True)
    result = dict(vae=rt.CHECKPOINT, sha256=rt.SHA, gpu=torch.cuda.get_device_name(0),
                  dtype=str(vae.vae_dtype), torch=torch.__version__, embed_on_decode=False, rows=rows)
    (ROOT / "key.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
