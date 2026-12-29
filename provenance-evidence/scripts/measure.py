"""Decode exactly the same generation twice, then benchmark paired toggles within one process."""

from generate import OUT, CKPT, digest
import hashlib, subprocess, json, time, platform
import torch, nodes, numpy as np
from PIL import Image
from safetensors.torch import load_file
from comfy_extras.nodes_image_provenance import (
    ImageProvenanceSettings,
    ReadImageProvenance,
)
from comfy_extras.image_provenance import watermark, read_batch

LABELS = ImageProvenanceSettings.execute(
    "Local ComfyUI test", "Stable Diffusion", "1.5", CKPT, "created", False
)[0]
TRIALS = 20


def save(images, label):
    saver = nodes.SaveImage()
    saver.output_dir = str(OUT)
    result = saver.save_images(images, label)
    p = OUT / result["ui"]["images"][0]["filename"]
    final = OUT / (label + ".png")
    p.replace(final)
    with Image.open(final) as im:
        assert not im.info, im.info.keys()
        return np.asarray(im).copy()


def read(arr):
    return json.loads(
        ReadImageProvenance.execute(
            torch.from_numpy(arr.copy()).float().div_(255).unsqueeze(0)
        )[0]
    )[0]


def run(vae, size, signature):
    samples = load_file(str(OUT / f"{size}.safetensors"))
    assert digest(samples["samples"]) == signature["sha256"]
    decoder = nodes.VAEDecode()

    def decode(enabled):
        torch.cuda.synchronize()
        t = time.perf_counter_ns()
        frame = decoder.decode(
            vae, samples, embed_provenance=enabled, provenance=LABELS
        )[0]
        torch.cuda.synchronize()
        return frame, (time.perf_counter_ns() - t) / 1e6

    for i in range(3):
        decode(False)
        decode(True)
    off = []
    on = []
    for i in range(TRIALS):
        for enabled in (False, True) if i % 2 == 0 else (True, False):
            frame, dt = decode(enabled)
            (on if enabled else off).append(dt)
    original, _ = decode(False)
    repeated, _ = decode(False)
    assert torch.equal(original, repeated), "off path differs across runs"
    marked, _ = decode(True)
    assert digest(samples["samples"]) == signature["sha256"]
    a = save(original, str(size) + "-off")
    b = save(marked, str(size) + "-on")
    assert a.shape == (size, size, 3)
    claim = read(b)
    assert read(a) is None and claim and all(claim[k] == v for k, v in LABELS.items())
    assert read_batch(marked) == [claim]
    assert (watermark.embed(a, claim) == b).all(), (
        "pixel delta includes a non-mark change"
    )
    delta = np.abs(a.astype(np.float64) - b)
    mse = float((delta**2).mean())
    psnr = float(10 * np.log10(255**2 / mse))
    crops = []
    for side in (1000, 704, 500):
        if side >= size:
            continue
        step = size - side
        for x, y in (
            (0, 0),
            (step, 0),
            (step // 2, step // 2),
            (0, step),
            (step, step),
            (int(step * 0.27), int(step * 0.61)),
        ):
            after = read(b[y : y + side, x : x + side])
            before = read(a[y : y + side, x : x + side])
            crops.append(
                dict(
                    x=x,
                    y=y,
                    side=side,
                    exact=claim == after,
                    control_clear=before is None,
                )
            )
    summary = dict(
        size=size,
        off_ms=off,
        on_ms=on,
        off_median=float(np.median(off)),
        on_median=float(np.median(on)),
        paired_delta_median=float(np.median(np.array(on) - off)),
        mse=mse,
        psnr_db=psnr,
        max_delta=int(delta.max()),
        changed_pixels=int(np.any(delta != 0, axis=2).sum()),
        off_claim=None,
        on_claim=claim,
        crops=crops,
    )
    print(
        size,
        summary["off_median"],
        summary["on_median"],
        psnr,
        claim,
        sum(v["exact"] for v in crops),
        len(crops),
        flush=True,
    )
    return summary


if __name__ == "__main__":
    lib = watermark._library()
    assert lib is not None
    data = dict(
        python=platform.python_version(),
        torch=torch.__version__,
        gpu=torch.cuda.get_device_name(0),
        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        sha256_binary=hashlib.sha256(open(lib._name, "rb").read()).hexdigest(),
        source=json.loads((OUT / "generation.json").read_text()),
        trials=TRIALS,
        results=[],
    )
    with torch.inference_mode():
        model, clip, vae = nodes.CheckpointLoaderSimple().load_checkpoint(CKPT)
        print(vae.device, vae.vae_dtype, flush=True)
        for size in [704, 1000, 1416]:
            data["results"].append(run(vae, size, data["source"]["latents"][str(size)]))
            (OUT / "benchmark.json").write_text(json.dumps(data, indent=2))
