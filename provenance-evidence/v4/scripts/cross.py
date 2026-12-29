"""Use the same record, image dimensions and seed for every VAE. See README for required paths."""

import json
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image

import roundtrip as rt
from comfy_extras.image_provenance import payload, portable, watermark

ROOT = Path(__file__).parent
NAMES = ["1000", "krea2", "minimax-h3", "nano"]
VAES = [rt.CHECKPOINT, "qwen_image_vae.safetensors", "minimax_h3_image_vae_fp16.safetensors"]


@torch.inference_mode()
def main():
    rows = []
    meta = {}
    for label in VAES:
        try:
            if label == rt.CHECKPOINT:
                path = rt.weights / label
                vae = rt.nodes.CheckpointLoaderSimple().load_checkpoint(label)[2]
            else:
                path = Path(os.environ["QWEN_VAE" if label == VAES[1] else "H3_VAE"])
                assert path.name == label
                rt.folder_paths.add_model_folder_path("vae", str(path.parent), is_default=True)
                vae = rt.nodes.VAELoader().load_vae(label)[0]
            meta[label] = {"sha256": rt.sha(path), "dtype": str(vae.vae_dtype)}
            for name in NAMES:
                a, _ = rt.orient(ROOT / (name + "-off.png"))
                a = np.array(Image.fromarray(a).resize((1024, 1024), Image.Resampling.LANCZOS))
                for seed in [3367, 19019]:
                    rec = dict(
                        provider="Test",
                        system="ComfyUI",
                        version="0.50.0",
                        model_id="cross-study",
                        action="altered",
                        assistive=False,
                        timestamp="2026-12-29T18:00:00Z",
                        uid=f"580376b7-76ee-47f5-b9a9-{seed:012d}",
                    )
                    payload.validate(rec)
                    for marked in [True, False]:
                        x = watermark.embed(a, rec) if marked else a
                        torch.manual_seed(seed)
                        t = torch.from_numpy(x.copy()).float().div_(255).unsqueeze(0)
                        samples = rt.nodes.VAEEncode().encode(vae, t)[0]
                        y = rt.byte_pixels(
                            rt.nodes.VAEDecode().decode(vae, samples, embed_provenance=False)[0]
                        )
                        assert y.shape == x.shape
                        claim, method = watermark.recover(y)
                        assert claim is None or (marked and claim == rec)
                        v, weight = portable.reconstruction_votes(y)
                        err = (
                            int(np.sum((v.ravel() > 0) != watermark._bits(rec))) if marked else None
                        )
                        rows.append(
                            dict(
                                vae=label,
                                source=name,
                                seed=seed,
                                marked=marked,
                                exact=claim == rec,
                                method=method,
                                psnr=rt.compare(x, y)["psnr_db"],
                                bit_errors=err,
                                median_weight=float(np.median(weight)),
                            )
                        )
                        print(label, name, seed, marked, method, err, flush=True)
                        (ROOT / "cross.json").write_text(
                            json.dumps(dict(meta=meta, rows=rows), indent=2) + "\n"
                        )
        except Exception as exc:
            print(label, type(exc).__name__, str(exc)[:300], flush=True)
    assert len(rows) == 48


if __name__ == "__main__":
    main()
