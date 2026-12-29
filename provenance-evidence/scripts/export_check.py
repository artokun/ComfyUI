"""Run from a ComfyUI checkout with the checkout on PYTHONPATH after generate.py."""

import asyncio
import json
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file, save_file

from comfy.cli_args import args

args.cpu = not torch.cuda.is_available()

from generate import OUT, CKPT, digest
import execution
import folder_paths
import nodes
from comfy_extras.image_provenance import watermark
from comfy_extras.nodes_image_provenance import (
    ImageProvenanceSettings,
    ReadImageProvenance,
)
from comfy_extras.nodes_preview_any import PreviewAny


UPSCALER = os.getenv("UPSCALE_MODEL")


class LocalServer:
    def send_sync(self, *args, **kwargs):
        pass


def node(kind, **inputs):
    return {"class_type": kind, "inputs": inputs}


def exercise(directory):
    for setter in [
        folder_paths.set_output_directory,
        folder_paths.set_temp_directory,
        folder_paths.set_input_directory,
    ]:
        setter(str(directory))
    for cls in (ImageProvenanceSettings, ReadImageProvenance, PreviewAny):
        nodes.NODE_CLASS_MAPPINGS[cls.__name__] = cls
    if torch.cuda.is_available():
        latent = load_file(str(OUT / "1000.safetensors"))["samples"]
        signature = json.loads((OUT / "generation.json").read_text())["latents"][
            "1000"
        ]["sha256"]
        assert digest(latent) == signature
        save_file(
            {"latent_tensor": latent, "latent_format_version_0": torch.tensor([])},
            str(directory / "sample.latent"),
        )
        graph = {
            "1": node("LoadLatent", latent="sample.latent"),
            "2": node("CheckpointLoaderSimple", ckpt_name=CKPT),
        }
        vae = ["2", 2]
    else:
        signature = "pixel_space"
        graph = {
            "1": node("VAEEncode", pixels=["30", 0], vae=["2", 0]),
            "2": node("VAELoader", vae_name="pixel_space"),
            "30": node(
                "EmptyImage", width=1000, height=1000, batch_size=1, color=8421504
            ),
        }
        vae = ["2", 0]
    graph.update(
        {
            "3": node(
                "ImageProvenanceSettings",
                provider="Local ComfyUI test",
                system="Stable Diffusion",
                version="1.5",
                model_id=CKPT,
                action="created",
                assistive=False,
            ),
            "4": node("VAEDecode", samples=["1", 0], vae=vae, provenance=["3", 0]),
            "5": node(
                "VAEDecode",
                samples=["1", 0],
                vae=vae,
                provenance=["3", 0],
                embed_provenance=False,
            ),
            "6": node("SaveImage", images=["4", 0], filename_prefix="original"),
            "7": node("SaveImage", images=["5", 0], filename_prefix="off"),
        }
    )
    if UPSCALER:
        from comfy_extras.nodes_upscale_model import (
            UpscaleModelLoader,
            ImageUpscaleWithModel,
        )

        for cls in (UpscaleModelLoader, ImageUpscaleWithModel):
            nodes.NODE_CLASS_MAPPINGS[cls.__name__] = cls
        if os.getenv("UPSCALE_DIR"):
            folder_paths.add_model_folder_path(
                "upscale_models", os.environ["UPSCALE_DIR"]
            )
        graph["31"] = node("UpscaleModelLoader", model_name=UPSCALER)
    arms = []
    for arm, base in enumerate(("4", "5")):
        down, up, read, text, save, preview = (str(10 + arm * 10 + k) for k in range(6))
        graph.update(
            {
                down: node(
                    "ImageScale",
                    image=[base, 0],
                    upscale_method="area",
                    width=250,
                    height=250,
                    crop="disabled",
                ),
                up: node(
                    "ImageScale",
                    image=[down, 0],
                    upscale_method="bicubic",
                    width=1000,
                    height=1000,
                    crop="disabled",
                ),
                read: node("ReadImageProvenance", images=[up, 0], try_recovery=False),
                text: node("PreviewAny", source=[read, 0]),
                save: node(
                    "SaveImage", images=[up, 0], filename_prefix="restored" + base
                ),
                preview: node("PreviewImage", images=[up, 0]),
            }
        )
        if UPSCALER:
            graph[up] = node(
                "ImageUpscaleWithModel", image=[down, 0], upscale_model=["31", 0]
            )
        arms.append((text, save, preview))

    executor = execution.PromptExecutor(
        LocalServer(), cache_args={"ram": 0, "ram_inactive": 0}
    )
    runs = []
    serialized = json.dumps(graph)
    for index in range(2):
        graph = json.loads(serialized)
        ok, error, outputs, invalid = asyncio.run(
            execution.validate_prompt(str(index), graph, None)
        )
        assert ok and not invalid, (error, invalid)
        run = executor.execute(graph, str(index), execute_outputs=outputs)
        assert run.success, run.status_messages
        history = run.history_result["outputs"]

        def pixels(key):
            item = history[key]["images"][0]
            with Image.open(directory / item["subfolder"] / item["filename"]) as png:
                assert not png.info
                return np.asarray(png).copy()

        original = watermark.extract(pixels("6"))
        assert original is not None and watermark.extract(pixels("7")) is None
        results = {}
        for (reader, save, preview), expected in zip(arms, (original, None)):
            before = json.loads(history[reader]["text"][0])[0]
            saved, temp = pixels(save), pixels(preview)
            assert np.array_equal(saved, temp)
            saved_record, preview_record = map(watermark.extract, (saved, temp))
            assert before is None and saved_record == preview_record == expected, (
                before,
                saved_record,
                expected,
            )
            results["on" if expected else "off"] = dict(
                original=expected,
                after_resize=before,
                save=saved_record,
                preview=preview_record,
                export_pixels_identical=True,
            )
        runs.append(results)
    assert runs[0]["on"]["original"]["uid"] != runs[1]["on"]["original"]["uid"]
    return dict(
        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        latent_sha256=signature,
        disable_metadata=args.disable_metadata,
        resample="1000 to 250 area, then 1000 via " + (UPSCALER or "bicubic"),
        runs=runs,
    )


if __name__ == "__main__":
    torch.set_num_threads(4)
    with tempfile.TemporaryDirectory() as tmp:
        evidence = exercise(Path(tmp))
    print(evidence)
    (OUT / ("upscale.json" if UPSCALER else "export.json")).write_text(
        json.dumps(evidence, indent=2)
    )
