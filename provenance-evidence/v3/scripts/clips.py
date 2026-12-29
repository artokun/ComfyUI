"""Recreate two matched ComfyUI video sources and read only H.264 RGB output."""

from pathlib import Path
import hashlib
import json
import os
import subprocess
from unittest.mock import patch

import av
import numpy as np
import torch
from safetensors.torch import load_file
from comfy.cli_args import args

args.disable_metadata = True

import nodes
import folder_paths
from comfy_extras.nodes_video import CreateVideo, SaveVideo
from comfy_extras.nodes_image_provenance import EmbedVideoProvenance, ReadVideoProvenance
from comfy_extras.image_provenance import watermark, read_video

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path(os.getenv("BP_SOURCE", ROOT.parent / "output"))
OUT = Path(os.getenv("BP_RESULTS", ROOT / "output"))
for sub in ("data", "video"):
    (OUT / sub).mkdir(parents=True, exist_ok=True)
folder_paths.set_output_directory(str(OUT / "video"))
for name, key in (("vae", "VAE_DIR"), ("checkpoints", "CHECKPOINT_DIR")):
    if os.getenv(key):
        folder_paths.add_model_folder_path(name, os.environ[key])
CKPT = "v1-5-pruned-emaonly-fp16.safetensors"
WAN = "wan_2.1_vae.safetensors"
SEED = 431220
REFERENCE = Path(os.getenv("BP_PREVIOUS", ROOT.parent / "v2" / "output" / "data" / "clips.json"))
previous = json.loads(REFERENCE.read_text())["sources"]
expected = {}
results = dict(
    commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    gpu=torch.cuda.get_device_name(0),
    torch=torch.__version__,
    pyav=av.__version__,
    sources={},
)


def frames(path):
    with av.open(str(path)) as video:
        return [f.to_ndarray(format="rgb24") for f in video.decode(video=0)]


def rgb(images):
    return (images.cpu().numpy() * 255).clip(0, 255).astype(np.uint8)


def digest(tensor):
    return hashlib.sha256(tensor.cpu().contiguous().numpy().tobytes()).hexdigest()


def export(images, name, crf, record):
    clip = CreateVideo.execute(images, 12, bit_depth=8, chroma_subsampling="420")[0]
    prefix = f"{name}-{crf}"
    SaveVideo.execute(
        clip, prefix, "mp4", {"codec": "h264", "encoding": {"encoding": "re-encode", "crf": crf}}
    )
    file = max((OUT / "video").glob(prefix + "_*.mp4"), key=lambda p: p.stat().st_mtime_ns)
    path = OUT / "video" / (prefix + ".mp4")
    file.replace(path)
    decoded = frames(path)
    assert len(decoded) == len(images)
    actual = watermark.extract_video(decoded)
    found = [watermark.extract(frame, search_crop=False) for frame in decoded]
    bad = sum(r is not None and r != record for r in found)
    assert bad == 0 and (actual is None or actual == record)
    expected[path.name] = record
    trials = dict(
        file=path.name,
        crf=crf,
        bytes=path.stat().st_size,
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        record=actual,
        exact=actual == record,
        frame_exact=sum(r == record for r in found),
        frame_records=sum(r is not None for r in found),
        incorrect_frames=bad,
    )
    print(
        path.name,
        "clip match",
        trials["exact"],
        "frame records",
        trials["frame_records"],
        flush=True,
    )
    return trials


def study(label, raw, labels, signature, auto=None):
    source = dict(
        latent_sha256=signature,
        shape=list(raw.shape),
        source_rgb_sha256=hashlib.sha256(rgb(raw).tobytes()).hexdigest(),
        trials=[],
    )
    ref = previous[label]
    for key in ("shape", "latent_sha256", "source_rgb_sha256"):
        assert source[key] == ref[key], key
    results["sources"][label] = source
    assert read_video(raw) is None
    for crf in (18, 23, 28):
        source["trials"].append(export(raw, label + "-off", crf, None))
    source["marks"] = []
    for trial in range(3):
        fixed = ref["marks"][trial]["record"]
        with patch("comfy_extras.image_provenance.payload.new_record", return_value=fixed):
            frames = (
                auto
                if trial == 0 and auto is not None
                else EmbedVideoProvenance.execute(raw, labels)[0]
            )
        rec = json.loads(ReadVideoProvenance.execute(frames)[0])
        assert rec == fixed and labels.items() <= rec.items()
        assert all(watermark.extract(x, search_crop=False) == rec for x in rgb(frames))
        delta = rgb(frames).astype(np.int16) - rgb(raw)
        mse = np.mean(np.square(delta.astype(np.float32)), dtype=np.float64)
        source["marks"].append(
            dict(
                id=rec["uid"],
                record=rec,
                psnr_db=float(10 * np.log10(255**2 / mse)),
                max_change=int(abs(delta).max()),
                peak_luma=float(np.abs(delta @ np.array([0.2126, 0.7152, 0.0722])).max()),
                frame_rms=np.sqrt(np.square(delta.astype(float)).mean((1, 2, 3))).tolist(),
                auto_vae=trial == 0 and auto is not None,
            )
        )
        for crf in (0, 18, 23, 28) if trial == 0 else (23, 28):
            source["trials"].append(export(frames, label + f"-on{trial + 1}", crf, rec))
        (OUT / "data" / "clips.json").write_text(json.dumps(results, indent=2))
        (OUT / "data" / "expected.json").write_text(json.dumps(expected, indent=2))


def pan():
    loc = SOURCE / "latents" if (SOURCE / "latents").is_dir() else SOURCE
    latent = load_file(str(loc / "1416.safetensors"))["samples"]
    assert (
        digest(latent)
        == json.loads((loc / "generation.json").read_text())["latents"]["1416"]["sha256"]
    )
    vae = nodes.CheckpointLoaderSimple().load_checkpoint(CKPT)[2]
    sequence = torch.cat([latent[:, :, 65:137, 16 + i : 144 + i] for i in range(24)])
    images = torch.cat(
        [
            nodes.VAEDecode().decode(vae, {"samples": chunk}, embed_provenance=False)[0]
            for chunk in sequence.split(3)
        ]
    )
    labels = dict(
        provider="Local ComfyUI test",
        system="Stable Diffusion",
        version="1.5",
        model_id=CKPT,
        action="created",
        assistive=False,
    )
    study("pan", images, labels, digest(sequence))


def wan():
    loc = SOURCE / "video" if (SOURCE / "video").is_dir() else SOURCE
    video = torch.from_numpy(np.stack(frames(loc / "off-18.mp4")[:17])).float().div_(255)
    video = nodes.ImageScale().upscale(video, "area", 704, 400, "center")[0]
    torch.manual_seed(SEED)
    vae = nodes.VAELoader().load_vae(WAN)[0]
    latent = nodes.VAEEncode().encode(vae, video)[0]
    assert (
        digest(latent["samples"])
        == "217f4e692d892f77aabca5e01c3231ba7872ebd8436e130d3789dd57e920ac08"
    )
    labels = dict(
        provider="Local ComfyUI test",
        system="Wan VAE",
        version="2.1",
        model_id=WAN,
        action="altered",
        assistive=False,
    )
    raw = nodes.VAEDecode().decode(vae, latent, embed_provenance=False)[0]
    with patch(
        "comfy_extras.image_provenance.payload.new_record",
        return_value=previous["wan"]["marks"][0]["record"],
    ):
        marked = nodes.VAEDecode().decode(vae, latent, provenance=labels)[0]
    assert len({r[0]["uid"] for r in marked._comfy_provenance}) == 1
    study("wan", raw, labels, digest(latent["samples"]), marked)


if __name__ == "__main__":
    with torch.inference_mode():
        wan()
        pan()
