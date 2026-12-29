# ComfyUI decoder provenance experiments

This branch holds the test files for the [backend proposal](https://github.com/artokun/ComfyUI/tree/6c22754a4c380a6cb99f9136d3c3ad9268c4dc04). Use a separate checkout of that code for execution. The evidence branch contains the unmodified ComfyUI v0.50.0 base and these artifacts.

[Compliance gap report](output/pdf/compliance-report.pdf) · [Technical whitepaper](output/pdf/technical-whitepaper.pdf) · [Full-resolution comparison](output/pdf/comparison.pdf) · [Upscaler source review](output/data/upscaler-audit.md)

![One megapixel comparison and recovered unsigned record](output/comparison.png)

Use the [unmarked](output/images/1000-off.png) and [marked](output/images/1000-on.png) PNG files for extraction. The comparison image is a scaled illustration. All IDs in this experiment identify test content. Nothing here establishes legal compliance or authenticates a source.

## What was measured

- [Still images](output/data/benchmark.json) cover one Stable Diffusion 1.5 scene, seed 431220, at 704², 1000² and 1416². A progressive latent upscale with denoising makes the three related images. Within each size both arms use the exact [same saved tensor](output/latents). The [decoder measurement revision](https://github.com/artokun/ComfyUI/commit/d4fa1d7c6a0a9b335161e668d74e57381a40f941) predates the export checks. Timing excludes sampling, PNG I/O and subsequent export repair. The saved Windows images were reproduced byte for byte at the RGB level from their unmarked counterparts and decoded records on macOS.
- [Blind edits](blind/README.md) cover 34 transforms per size on both marked and unmarked controls. The evaluator received the paired PNGs and an inspection CLI. Replaying the test against the PR's reader on Apple Silicon reproduced all rows in [the original results](blind/results.json).
- [Pan](output/data/video.json) and [Wan 2.1 VAE](output/data/wan-video.json) tests compare the entire record per frame against the same frame after H.264 export. In off trials the expected value is null. The Wan test re-encodes 17 frames of the generated pan. Neither clip is a text-to-video sample. [All ten MP4s](output/video) are included.
- Two actual PromptExecutor runs each for [bicubic](output/data/export.json) and [Remacri 4×](output/data/upscale.json) use the 1000² latent at [the PNG check revision](https://github.com/artokun/ComfyUI/commit/6c22754a4c380a6cb99f9136d3c3ad9268c4dc04). After area reduction to 250² and restoration to 1000², the pixel reader found no claim. Save Image and Preview Image then produced identical restored RGB pixels with the original claim. Prompt metadata was disabled. The off branches stayed unmarked. This test does not isolate Remacri from the preceding reduction.

## Reproduction

Start in a checkout of the PR code with its Python requirements installed. Set PYTHONPATH to that checkout. The commands below use POSIX shell syntax and an absolute path to this evidence folder. On Windows, set the same variables in PowerShell with the ComfyUI virtual environment active.

```sh
export PYTHONPATH="$PWD"
export EVIDENCE=/path/to/provenance-evidence
python "$EVIDENCE/scripts/verify.py"
python "$EVIDENCE/blind/evaluate.py"
```

The two commands need no checkpoint. The first verifies the supplied image pairs, latent hashes, PSNR, crops, export records and all video frame reads. The second compares the paired edit matrix against the blind results. Run without Python's optimization flag so the assertions execute.

For a new CUDA run, use an empty scripts/samples directory. Configure the usual ComfyUI model directories or set CHECKPOINT_DIR, VAE_DIR and UPSCALE_DIR. The test used these local weights, which are not distributed here.

| File | SHA-256 |
| --- | --- |
| v1-5-pruned-emaonly-fp16.safetensors | `e9476a13728cd75d8279f6ec8bad753a66a1957ca375a1464dc63b37db6e3916` |
| wan_2.1_vae.safetensors | `2fc39d31359a4b0a64f55876d8ff7fa8d780956ae2cb13463b0223e15148976b` |
| 4x_foolhardy_Remacri.pth | `e1a73bd89c2da1ae494774746398689048b5a892bd9653e146713f9df8bca86a` |

```sh
python "$EVIDENCE/scripts/generate.py"
python "$EVIDENCE/scripts/measure.py"
python "$EVIDENCE/scripts/video.py"
python "$EVIDENCE/scripts/wan_video.py"
python "$EVIDENCE/scripts/export_check.py"
UPSCALE_MODEL=4x_foolhardy_Remacri.pth python "$EVIDENCE/scripts/export_check.py"
```

To reuse the exact measured latents, replace the generate.py command with `cp -R "$EVIDENCE/output/latents" "$EVIDENCE/scripts/samples"` when the destination is absent. Results go to scripts/samples. Fresh UUIDs and UTC timestamps change the marks. Expect differences in timings, compressed files and recovery counts. To match the original test environment see the [benchmark](output/data/benchmark.json) and [blind reader versions](blind/results.json). The Windows process logged a ModelPatcher cleanup warning about ON_UNLOAD_RAM at interpreter shutdown after the measurements were saved. The saved pairs and frame results were separately verified on macOS.

The three PDF scripts have inline dependency declarations for uv. Run each with `uv run` from this evidence folder. The comparison generator also needs Poppler's pdftoppm executable. The reports describe this fixed sample and include checks against its measurements.
