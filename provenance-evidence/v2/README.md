# Texture-aware image marking and clip recovery

[Krea 2 and MiniMax H3 Image results](output/pdf/model-study.pdf) · [Proposed ComfyUI backend](https://github.com/artokun/ComfyUI/tree/7305018c32c49391611fb3b62ef815b95b49ec47) · [Technical addendum](output/pdf/v2-whitepaper.pdf) · [Updated compliance gap report](output/pdf/compliance-report.pdf) · [Original experiment](../README.md)

The decoder marks smooth 8 × 8 blocks by setting one blue-channel low bit. Textured blocks also carry a stronger luminance signal. The encoder checks up to 64 × 64 complete blocks. When at least 90% pass the original threshold of 72, the still image uses 288 to keep fine grain from triggering the stronger signal. The reader checks both settings. Video keeps the original threshold. Temporal VAE outputs share one record per clip. The video reader aligns and combines evidence across frames. Public labels are supplied by the test operator. They are unsigned and anyone can copy them.

## One Krea 2 Turbo generation

![Comparison of the unmarked and texture-aware outputs with magnified sky detail](output/krea2-comparison.png)

[Unmarked PNG](output/images/krea2-off.png) · [Original profile](output/images/krea2-v1.png) · [Texture-aware PNG](output/images/krea2-on.png) · [Decoded record and crops](output/data/krea2.json) · [Pair and decoded UID](output/pdf/krea2-pair.pdf) · [Sky detail](output/pdf/krea2-comparison.pdf) · [Generation details](models/README.md)

The comparison uses the same 1024 × 1024 Krea 2 Turbo INT8 generation and the same record in both profiles. Prompt, model hashes, scheduler and seed 126959 are in [the generation log](models/krea2-off.json). The 4090 generated the unmarked control using ComfyUI. The still comparison used those pixels on Apple Silicon. A separate [Windows VAE benchmark](models/timing/benchmark.json) reproduced the original PNG byte for byte and marked the same generation directly at decode. Its fresh content ID differs from the comparison ID. Run the reader on the original PNGs, since the illustrated comparisons have been rescaled.

In the 192 × 192 sky patch starting at (16, 16), the fraction of identical pixels rose from 48.09% to 99.18%. The maximum absolute channel change fell from three levels to one. The RMS amplitude of the vertical eight-pixel pattern fell from 1.605 to 0.00182 luma levels. Whole-image RGB PSNR rose from 44.44 to 47.88 dB. All six 500 × 500 crops returned the exact record, with six clear controls.

In the [separate SD 1.5 study](output/pdf/quality.pdf), the same underlying 1000² image and record improved from 44.67 to 45.87 dB. See the [metric definitions](output/data/quality.json) and [all 36 paired crop checks](output/data/replay.json). These measures do not bound visible artifacts in other material.

## One MiniMax H3 Image generation

[Workflow, seed and model hashes](models/minimax-h3-off.json) · [Final record, metrics and crops](output/data/minimax-h3.json) · [Initial H3 measurements](initial-h3/) · [Timing pairs](models/h3-timing/benchmark.json) · [Extra pair PSNR](models/h3-timing/quality.json)

The RTX 4090 generated a 2048² desert car scene with the pruned INT8 ConvRot model, seed 910311, Euler, six steps and CFG 1. The VAE-only rerun reused the original sample. Its unmarked export was identical to the original PNG. The public study contains numeric H3 results, the operator-supplied record, file hashes and reproduction scripts. The H3 pixels and latent are excluded. See the [model notes](models/README.md#minimax-h3-image).

The original uniform profile measured 1.54017 RMS in the sky. The first texture test measured 1.54015 because fine grain exceeded its threshold. On the same control and record, the revised threshold reduced this to 0.00181 and raised whole-image RGB PSNR from 44.57 to 48.49 dB. The 192 × 192 sky patch retained 99.19% of its pixels and no channel changed by more than one level. This revision traded edit resistance for a cleaner sky.

**Crop and compression trade-off.** Both the original uniform profile and the revised texture profile recovered all six 500² crops on each model as PNG. In an additional directed test, saving each crop at JPEG quality 90 with 4:2:0 subsampling left 6/6 readable under the original profile and 2/6 under the revised profile for each image. See [Krea 2](output/data/krea2-jpeg-crops.json) and [H3](output/data/minimax-h3-jpeg-crops.json). The crops were independent, unscaled and recompressed once. All their unmarked counterparts stayed clear.

## VAE Decode timing on RTX 4090

| Model and output | Median off | Median on | Median paired increase | RGB PSNR |
|---|---:|---:|---:|---:|
| SD 1.5 at 704² | 71.46 ms | 85.02 ms | 13.44 ms | 45.88 dB |
| SD 1.5 at 1000² | 148.96 ms | 175.24 ms | 26.42 ms | 45.83 dB |
| SD 1.5 at 1416² | 367.72 ms | 419.43 ms | 52.23 ms | 45.81 dB |
| Krea 2 Turbo at 1024² | 96.83 ms | 122.36 ms | 25.48 ms | 47.83 dB |
| MiniMax H3 Image at 2048² | 301.41 ms | 405.53 ms | 103.21 ms | 48.46 dB |

Each row uses a fixed latent, three warmups per setting and 20 synchronized pairs in alternating order. The paired column takes the median of the 20 within-pair differences. The timed call includes the VAE and, when enabled, the CPU marking and readback. Sampling, saving and subsequent export checks are excluded. PSNR uses the extra PNG pair from the same benchmark. Fresh records explain small differences from the fixed-record comparisons above. The standalone SD timing process logged a model cleanup exception during Python shutdown after exporting results. Its exit status was zero and the supplied latent hashes, PNGs and recorded metrics passed the separate verification script.

[SD timings and records](output/data/benchmark.json) · [SD timed pairs](output/timing/) · [SD source latents](../output/latents/) · [Krea 2 timings, pair and latent](models/timing/)

The [bicubic](output/data/export.json) and [Remacri](output/data/upscale.json) graph checks first reduced 1000² to 250². Returning to the original size lost the record. Save Image and Preview Image each restored 4/4 from the current run with PNG metadata disabled. All four disabled controls stayed clear. This repair depends on retaining the source in the graph and only covers supported PNG paths.

## Blind edits

An independent evaluator got the files and a public reader without the implementation. Each positive edit had a matching negative. A hit requires equality of the entire JSON object.

| Test | Initial default | Initial recovery | Current default | Current recovery |
|---|---:|---:|---:|---:|
| [SD 1.5, three sizes](blind/results.json) | 73/102 | 79/102 | 73/102 | 84/102 |
| [Krea 2](blind/krea2-results.json) | 20/34 | 22/34 | 22/34 | 26/34 |
| [Krea 2, additional edits](blind/krea2-extra-results.json) | 6/10 | 7/10 | 7/10 | 7/10 |
| [MiniMax H3](blind/minimax-h3-results.json) | 28/34 | 29/34 | 20/34 | 24/34 |
| [MiniMax H3, additional edits](blind/minimax-h3-extra-results.json) | 7/10 | 7/10 | 6/10 | 6/10 |
| [MiniMax H3, nine new edits](blind/h3-holdout.json) | — | — | 4/9 | 4/9 |

The [initial SD and Krea results](blind/first/) informed recovery tuning. Ten additional Krea tests followed that tuning. The [initial H3 study](initial-h3/blind/) used that reader with the first texture threshold. We then revised the encoder in response to H3 sky banding. The first 44 tests per model now reuse those edits and images. The evaluator chose nine new H3 transformations after the last adjustment.

The final reader returned no wrong record and no positive on 199 edited negatives per mode. On the new H3 tests it read a border, a caption, limited-range RGB and chroma subsampling. It missed a 90° rotation, two resized JPEG formats, a letterboxed slide and two successive resized JPEG exports. See the [protocol](blind/README.md). One scene per model at different resolutions cannot isolate the effect of model choice. The correlated edits do not give a population false-positive estimate.

## Video

The [22 H.264 files](output/video/) use two sequences derived from one scene. The pan decodes 24 shifted latent windows at 1024 × 576. The Wan 2.1 VAE re-encodes 17 frames of that pan at 704 × 400. This exercises temporal decode without a separate text-to-video generation. The first Wan record came from the 5D decoder. The other records used Embed Video Provenance. Each sequence has three different records at both target settings.

| H.264 | Pan, clip | Wan, clip | Pan, individual frames | Wan, individual frames |
|---|---:|---:|---:|---:|
| CRF 23 | 3/3 | 3/3 | 72/72 | 0/51 |
| CRF 28 | 3/3 | 3/3 | 18/72 | 0/51 |

Including the CRF 0 and 18 checks, all 16 marked clips returned the exact record and all six controls returned null. [Windows ComfyUI graph](output/data/server.json) and [macOS pixel reader](blind/video-results.json) agreed on all clips. Frame counts in [the encoding report](output/data/clips.json) use Windows RGB decoding. One Wan CRF 0 frame read on Windows only. The two PyAV 19.1.0 decodes differed by up to two RGB levels on that frame. The Mac reader recovered the record from the Windows RGB array.

[Remuxing](blind/video-edits.json) preserved 16/16. A second libx264 pass at CRF 23 preserved 13/16. All three Wan clips originally at CRF 28 failed. File size at CRF 28 averaged 1.64× the control for the pan and 2.78× for Wan. Before encoding, video PSNR was 37.19–38.32 dB. The stronger moving pattern can add noise and flicker. There is no general codec guarantee or automatic video export repair.

### Temporal edits

The [independent frame-selection test](blind/temporal-results.json) used FFV1 to preserve the decoded RGB values. Removing the first quarter, keeping the center eight frames or retaining only even indices each preserved 16/16 marked clips. Retaining only odd indices preserved 10/16. All six CRF 28 clips failed on the odd indices and all six CRF 23 clips survived. Indices are zero-based. All six negative controls remained clear for every selection. A readable short excerpt gives no guarantee for other segments.

## Reproduce

Use a separate checkout of [7305018](https://github.com/artokun/ComfyUI/commit/7305018c32c49391611fb3b62ef815b95b49ec47) with its Python dependencies. The original v2 clip files, SD timing baseline and first blind comparisons used [861d43a](https://github.com/artokun/ComfyUI/commit/861d43a44805b71976435b56bf07032a16b11641). The optional recovery retest and initial H3 check used [1c7c3d8](https://github.com/artokun/ComfyUI/commit/1c7c3d8ff50a7acd5bfa59ae7c9bca76bbb61d2a). The final revision adds the grain check for still images. We repeated the timings, PNG repair checks, image edits and video reads on this revision. The video codec and original MP4s are unchanged. Start in the backend checkout. Use a scratch copy of the evidence for scripts that replace reports or outputs.

```sh
export EVIDENCE=/absolute/path/to/provenance-evidence
export V2="$EVIDENCE/v2"
export PYTHONPATH="$PWD:$V2/scripts"
(cd "$EVIDENCE" && shasum -a 256 -c SHA256SUMS)
python "$V2/scripts/verify.py"
python "$V2/scripts/read_public.py" image "$V2/output/images/krea2-on.png"
python "$V2/scripts/read_public.py" video "$V2/output/video/wan-on1-28.mp4"
python "$V2/scripts/server_check.py"
(cd "$V2/blind" && python evaluate.py all --video-edits ffmpeg && python evaluate_krea2_extra.py && python temporal.py)
```

These checks need no model weights. The verifier inspects the H3 measurements for consistency. Its independent pixel tests apply to the included Krea 2 and SD files. The default blind suite skips H3 because the bundle omits H3 media. Use Python assertions, PyAV, Pillow with JPEG and WebP, and FFmpeg with ffprobe, FFV1 and libx264. The server check launches a loopback ComfyUI process, verifies the default options and reads the included clips through Load Video → Get Video Components → Read Video Provenance → Preview as Text. It replaces output/data/server.json. The blind scripts replace their top-level reports.

Use these commands in a scratch copy for fresh CUDA trials. Configure the [model directories and checkpoint hashes](../README.md#reproduction). The video script verifies the source latent digest. A different GPU, software version or checkpoint may change it. The test does not silently accept a different latent.

```sh
mkdir -p "$EVIDENCE/scripts/samples"
cp "$EVIDENCE"/output/latents/* "$EVIDENCE/scripts/samples/"
python "$EVIDENCE/scripts/measure.py"
python "$EVIDENCE/scripts/export_check.py"
UPSCALE_MODEL=4x_foolhardy_Remacri.pth python "$EVIDENCE/scripts/export_check.py"
python "$V2/scripts/clip_study.py"
python "$V2/scripts/server_check.py"
```

For the additional model and paired timings, use the [Krea 2 instructions](models/README.md). To rebuild the matched images, run `python "$V2/scripts/replay.py"` and `python "$V2/scripts/model_pair.py" krea2` with ReportLab and pypdf installed. Run `python "$V2/scripts/jpeg_crops.py" krea2` to check the additional JPEG crop test. The model script reuses the record in output/data/krea2.json when present. The PDF generators use uv with pinned dependencies and require FFmpeg and Poppler on PATH. Rebuild against the published evidence to preserve the report assertions.

```sh
uv run "$V2/scripts/quality.py"
uv run "$V2/scripts/model_quality.py" krea2
uv run "$V2/scripts/local_pair.py" krea2
uv run "$V2/scripts/model_study.py"
uv run "$V2/scripts/update_paper.py"
uv run "$V2/scripts/compliance_report.py"
```
