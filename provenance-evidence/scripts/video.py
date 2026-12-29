"""Check BP1 in a moving sequence with ComfyUI video I/O. No temporal diffusion model is assumed."""

import json
import av
from generate import OUT, CKPT, digest
from measure import LABELS
import torch, nodes, folder_paths
from safetensors.torch import load_file
from comfy_extras.nodes_video import CreateVideo, SaveVideo
from comfy_extras.image_provenance import read_batch

folder_paths.set_output_directory(str(OUT))


def encode_and_check(batch, label, crf, expected):
    clip = CreateVideo.execute(batch, 12, bit_depth=8, chroma_subsampling="420")[0]
    prefix = f"{label}-{crf}"
    SaveVideo.execute(
        clip,
        prefix,
        "mp4",
        {"codec": "h264", "encoding": {"encoding": "re-encode", "crf": crf}},
    )
    newest = max(OUT.glob(prefix + "_*.mp4"), key=lambda p: p.stat().st_mtime_ns)
    name = OUT / (prefix + ".mp4")
    newest.replace(name)
    with av.open(str(name)) as asset:
        fmt = asset.streams.video[0].codec_context.name
        rgb = (
            torch.stack(
                [
                    torch.from_numpy(f.to_ndarray(format="rgb24"))
                    for f in asset.decode(video=0)
                ]
            )
            .float()
            .div_(255)
        )
    assert rgb.shape == batch.shape
    found = read_batch(rgb)
    match = [v == e for v, e in zip(found, expected)]
    print(prefix, fmt, sum(match), len(match), flush=True)
    return dict(
        name=name.name,
        codec=fmt,
        crf=crf,
        bytes=name.stat().st_size,
        exact_matches=sum(match),
        undetected=sum(v is None for v in found),
        incorrect=sum(v is not None and v != e for v, e in zip(found, expected)),
        decoded_ids=[v["uid"] if v else None for v in found],
    )


def main():
    _, _, vae = nodes.CheckpointLoaderSimple().load_checkpoint(CKPT)
    latent = load_file(str(OUT / "1416.safetensors"))["samples"]
    assert (
        digest(latent)
        == json.loads((OUT / "generation.json").read_text())["latents"]["1416"][
            "sha256"
        ]
    )
    # Pan through adjacent windows of the generated latent before real VAE decode.
    samples = torch.cat([latent[:, :, 65:137, 16 + i : 144 + i] for i in range(24)])
    result = dict(width=1024, height=576, frames=24, fps=12, trials=[])
    for enabled in (False, True):
        images = torch.cat(
            [
                nodes.VAEDecode().decode(
                    vae, {"samples": part}, embed_provenance=enabled, provenance=LABELS
                )[0]
                for part in samples.split(3)
            ]
        )
        records = read_batch(images)
        if enabled:
            assert all(records) and len({r["uid"] for r in records}) == 24
            result["records"] = records
        else:
            assert not any(records)
        for crf in (0, 18, 23, 28) if enabled else (18,):
            result["trials"].append(
                encode_and_check(images, "on" if enabled else "off", crf, records)
            )
            (OUT / "video.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    with torch.inference_mode():
        main()
