"""Embed a fresh BP1 record BEFORE the VAE and test whether the full record survives.

After running roundtrip.py, run python -B survival.py COMFYUI_DIR CHECKPOINT_DIR
in the same private scratch directory. Only survival.json is for distribution.
The original test files are read-only inputs. New private files begin with both-.
"""

import json
from pathlib import Path

import roundtrip as rt
from comfy_extras.nodes_image_provenance import EmbedImageProvenance


def export(image, name):
    pixels = rt.byte_pixels(image)
    path = rt.LOCAL / name
    rt.Image.fromarray(pixels).save(path, format="PNG", compress_level=4)
    with rt.Image.open(path) as im:
        assert im.mode == "RGB" and not im.info and im.size == (2048, 2048)
        reread = rt.np.array(im)
    assert rt.np.array_equal(pixels, reread)
    return path, reread


def score(pixels, expected):
    def result(observed):
        if observed is None:
            return "missing"
        return "exact" if observed == expected else "different"

    normal = rt.watermark.extract(pixels)
    recovered, method = rt.watermark.recover(pixels)
    return dict(default=result(normal), recovery=result(recovered), recovery_method=method)


@rt.torch.inference_mode()
def run():
    result = rt.HERE / "survival.json"
    if result.exists() or list(rt.LOCAL.glob("both-*")):
        raise FileExistsError("Preserve prior survival outputs before another run.")
    baseline = rt.LOCAL / "manifest.json"
    prior = json.loads(baseline.read_text())
    old_files = [
        rt.INPUT,
        baseline,
        rt.HERE / "metrics.json",
        rt.LOCAL / "latent.safetensors",
        rt.LOCAL / "vae-off.png",
        rt.LOCAL / "vae-on.png",
    ]
    frozen = {p: rt.sha(p) for p in old_files}
    assert all(
        frozen[p] == prior["files_sha256"][p.name]
        for p in old_files
        if p.name in prior["files_sha256"]
    )
    path = Path(rt.folder_paths.get_full_path_or_raise("checkpoints", rt.CHECKPOINT))
    assert rt.sha(path) == rt.SHA
    rgb, _ = rt.orient(rt.INPUT)
    assert rgb.shape == (2048, 2048, 3) and rt.watermark.extract(rgb) is None
    settings = rt.ImageProvenanceSettings.execute(
        "Local ComfyUI test",
        "ComfyUI VAE Decode",
        rt.comfyui_version.__version__,
        rt.args.source_model,
        "altered",
        False,
    )[0]
    assert settings.items() <= prior["bp1_record"].items()
    image = rt.torch.from_numpy(rgb).float().div_(255).unsqueeze(0)
    marked = EmbedImageProvenance.execute(image, settings)[0]
    record = rt.read_batch(marked)[0]
    assert record and settings.items() <= record.items()
    before, a = export(marked, "both-before-vae.png")
    assert rt.np.array_equal(rt.watermark.embed(rgb, record), a)
    pre = score(a, record)
    assert pre["default"] == pre["recovery"] == "exact"
    print("Pre-VAE exact in both modes", flush=True)

    vae = rt.nodes.CheckpointLoaderSimple().load_checkpoint(rt.CHECKPOINT)[2]
    pixels = rt.torch.from_numpy(a).float().div_(255).unsqueeze(0)
    rt.torch.manual_seed(rt.SEED)
    latent = rt.nodes.VAEEncode().encode(vae, pixels)[0]["samples"].cpu().contiguous()
    sample = rt.LOCAL / "both-latent.safetensors"
    rt.save_file({"samples": latent}, str(sample))
    assert not rt.torch.equal(latent, rt.load_file(str(rt.LOCAL / "latent.safetensors"))["samples"])
    saved = rt.load_file(str(sample))
    assert rt.torch.equal(saved["samples"], latent)
    decoded = rt.nodes.VAEDecode().decode(vae, saved, embed_provenance=False)[0]
    assert rt.torch.isfinite(decoded).all() and rt.torch.equal(saved["samples"], latent)
    after, b = export(decoded, "both-after-vae.png")
    print("VAE reconstruction with writer disabled saved", flush=True)
    post = score(b, record)
    original_off, _ = rt.orient(rt.LOCAL / "vae-off.png")
    assert all(rt.sha(p) == val for p, val in frozen.items())
    public = dict(
        method=[
            "Use the original 2048x2048 oriented RGB pixels. Embed one new BP1 record with the same operator-supplied labels as the previous test.",
            "Read the lossless PNG before encoding. Core VAEEncode consumes those marked RGB bytes. The same SD 1.5 VAE and seed produce a distinct saved latent.",
            "Run core VAEDecode once with embed_provenance=False. No diffusion sampling or export repair. Read both saved PNGs in default and recovery modes and compare every field.",
            "The BP1 reader cannot determine whether another watermark exists or survived. This is a single-image test.",
        ],
        setup=dict(
            source_model=settings["model_id"],
            processor=settings["system"],
            action=settings["action"],
            checkpoint=rt.CHECKPOINT,
            checkpoint_sha256=rt.SHA,
            seed=rt.SEED,
            distinct_latent=True,
            writer_on_decode=False,
            script_sha256=rt.sha(Path(__file__)),
            roundtrip_script_sha256=rt.sha(Path(rt.__file__)),
            comfyui=rt.comfyui_version.__version__,
            binary_sha256=rt.sha(Path(rt.watermark._library()._name)),
        ),
        before_vae=pre,
        after_vae=post,
        original_to_before=rt.compare(rgb, a),
        before_to_after=rt.compare(a, b),
        original_to_after=rt.compare(rgb, b),
        unmarked_input_decode_to_marked_input_decode=rt.compare(original_off, b),
        png_bytes=dict(before=before.stat().st_size, after=after.stat().st_size),
    )
    local = dict(
        bp1_record=record,
        files_sha256={p.name: rt.sha(p) for p in (rt.INPUT, before, after, sample)},
    )
    (rt.LOCAL / "both-manifest.json").write_text(json.dumps(local, indent=2) + "\n")
    result.write_text(json.dumps(public, indent=2, allow_nan=False) + "\n")
    print("Post VAE", post, public["before_to_after"], flush=True)


if __name__ == "__main__":
    run()
