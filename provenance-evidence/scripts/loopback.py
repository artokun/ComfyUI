"""Verify the Windows install through an isolated instance of the normal ComfyUI server."""

import json, os, socket, subprocess, sys, time
from pathlib import Path
from urllib.request import Request, urlopen
import numpy as np
from PIL import Image

work = Path(__file__).resolve().parent
root = work / "loopback"
root.mkdir(exist_ok=True)
cfg = root / "models.yaml"
cfg.write_text(
    "test:\n  checkpoints: " + Path(os.environ["CHECKPOINT_DIR"]).as_posix() + "\n"
)
with socket.socket() as s:
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
url = "http://127.0.0.1:" + str(port)
source = json.loads((work / "samples/generation.json").read_text())


def node(kind, **inputs):
    return {"class_type": kind, "inputs": inputs}


graph = {
    "1": node("CheckpointLoaderSimple", ckpt_name=source["checkpoint"]),
    "2": node("CLIPTextEncode", clip=["1", 1], text=source["prompt"]),
    "3": node("CLIPTextEncode", clip=["1", 1], text=source["negative"]),
    "4": node("EmptyLatentImage", width=704, height=704, batch_size=1),
    "5": node(
        "KSampler",
        model=["1", 0],
        positive=["2", 0],
        negative=["3", 0],
        latent_image=["4", 0],
        seed=source["seed"],
        steps=30,
        cfg=7.0,
        sampler_name="dpmpp_2m",
        scheduler="karras",
        denoise=1.0,
    ),
    "6": node(
        "ImageProvenanceSettings",
        provider="Local ComfyUI test",
        system="Stable Diffusion",
        version="1.5",
        model_id=source["checkpoint"],
        action="created",
        assistive=False,
    ),
    "7": node("VAEDecode", vae=["1", 2], samples=["5", 0], provenance=["6", 0]),
    "8": node("VAEDecode", vae=["1", 2], samples=["5", 0], embed_provenance=False),
    "9": node("SaveImage", images=["7", 0], filename_prefix="on"),
    "10": node("SaveImage", images=["8", 0], filename_prefix="off"),
    "11": node("ReadImageProvenance", images=["7", 0], try_recovery=False),
    "12": node("PreviewAny", source=["11", 0]),
}
(root / "prompt.json").write_text(json.dumps(graph, indent=2))


def api(path, payload=None):
    req = Request(
        url + path,
        None if payload is None else json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(req, timeout=15) as response:
        return json.load(response)


with (work / "loopback-server.log").open("w") as log:
    process = subprocess.Popen(
        [
            sys.executable,
            "main.py",
            "--listen",
            "127.0.0.1",
            "--port",
            str(port),
            "--base-directory",
            str(root),
            "--disable-all-custom-nodes",
            "--offline",
            "--disable-auto-launch",
            "--disable-assets",
            "--disable-metadata",
            "--extra-model-paths-config",
            str(cfg),
        ],
        stdout=log,
        stderr=subprocess.STDOUT,
    )
    try:
        for _ in range(60):
            if process.poll() is not None:
                raise RuntimeError("Server exited")
            try:
                api("/system_stats")
                break
            except OSError:
                time.sleep(1)
        for cls in (
            "VAEDecode",
            "VAEDecodeTiled",
            "ImageProvenanceSettings",
            "ReadImageProvenance",
            "EmbedImageProvenance",
        ):
            data = api("/object_info/" + cls)[cls]
            if cls.startswith("VAE"):
                assert (
                    data["input"]["optional"]["embed_provenance"][1]["default"] is True
                )
        print("All nodes registered, default true")
        pid = api("/prompt", {"prompt": graph})["prompt_id"]
        for _ in range(180):
            hist = api("/history/" + pid)
            if pid in hist:
                break
            time.sleep(1)
        item = hist[pid]
        assert item["status"]["status_str"] == "success", str(item["status"])[-700:]
        outputs = item["outputs"]
        expected = json.loads(outputs["12"]["text"][0])[0]

        def load_file(key):
            obj = outputs[key]["images"][0]
            with Image.open(root / "output" / obj["subfolder"] / obj["filename"]) as im:
                assert not im.info
                return np.array(im)

        marked = load_file("9")
        clean = load_file("10")
    finally:
        if process.poll() is None:
            process.terminate()
            process.wait(timeout=15)
from comfy_extras.image_provenance import watermark

actual = watermark.extract(marked)
assert actual and actual == expected and watermark.extract(clean) is None
assert np.array_equal(watermark.embed(clean, actual), marked)
result = dict(
    record=actual,
    unmarked_control=None,
    exact_pixel_replay=True,
    psnr_db=float(
        10 * np.log10(255**2 / np.square(clean.astype(float) - marked).mean())
    ),
)
print(result)
(root / "results.json").write_text(json.dumps(result, indent=2))
