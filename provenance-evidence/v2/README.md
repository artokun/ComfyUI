# Texture-aware image marking and clip recovery

[Proposed ComfyUI backend](https://github.com/artokun/ComfyUI/tree/1c7c3d8ff50a7acd5bfa59ae7c9bca76bbb61d2a) · [Technical addendum](output/pdf/v2-whitepaper.pdf) · [Updated compliance gap report](output/pdf/compliance-report.pdf) · [Original experiment](../README.md)

The decoder now marks smooth 8 × 8 blocks by setting one blue-channel low bit. Textured blocks also carry a stronger luminance signal. Temporal VAE outputs share one record per clip. The video reader aligns and combines evidence across frames. Public labels are supplied by the test operator. They are unsigned and anyone can copy them.

## One Krea 2 Turbo generation

![Comparison of the unmarked and texture-aware outputs with magnified sky detail](output/krea2-comparison.png)

[Unmarked PNG](output/images/krea2-off.png) · [Original profile](output/images/krea2-v1.png) · [Texture-aware PNG](output/images/krea2-on.png) · [Decoded record and crops](output/data/krea2.json) · [Comparison PDF](output/pdf/krea2-comparison.pdf) · [Generation details](models/README.md)

The comparison uses the same 1024 × 1024 Krea 2 Turbo INT8 generation and the same record in both profiles. Prompt, model hashes, scheduler and seed 126959 are in [the generation log](models/krea2-off.json). The 4090 generated the unmarked control using ComfyUI. The still comparison used those pixels on Apple Silicon. A separate [Windows VAE benchmark](models/timing/benchmark.json) reproduced the original PNG byte for byte and marked the same generation directly at decode. Its fresh content ID differs from the comparison ID. Run the reader on the original PNGs, since the illustrated comparisons have been rescaled.

In the 192 × 192 sky patch starting at (16, 16), the fraction of identical pixels rose from 48.09% to 99.18%. The maximum absolute channel change fell from three levels to one. The RMS amplitude of the vertical eight-pixel pattern fell from 1.605 to 0.00182 luma levels. Whole-image RGB PSNR rose from 44.44 to 47.88 dB. All six 500 × 500 crops returned the exact record, with six clear controls.

In the [separate SD 1.5 study](output/pdf/quality.pdf), the same underlying 1000² image and record improved from 44.67 to 45.87 dB. See the [metric definitions](output/data/quality.json) and [all 36 paired crop checks](output/data/replay.json). Metrics describe two scenes with smooth skies. They do not bound visible artifacts in other material.

## VAE Decode timing on RTX 4090

| Model and output | Median off | Median on | Median paired increase | RGB PSNR |
|---|---:|---:|---:|---:|
| SD 1.5 at 704² | 70.56 ms | 83.98 ms | 13.00 ms | 45.82 dB |
| SD 1.5 at 1000² | 149.12 ms | 175.66 ms | 25.63 ms | 45.86 dB |
| SD 1.5 at 1416² | 368.87 ms | 415.88 ms | 47.83 ms | 45.72 dB |
| Krea 2 Turbo at 1024² | 96.18 ms | 120.86 ms | 24.23 ms | 47.89 dB |

Each row uses a fixed latent, three warmups per setting and 20 synchronized pairs in alternating order. The paired column takes the median of the 20 within-pair differences. The timed call includes the VAE and, when enabled, the CPU marking and readback. Sampling, saving and subsequent export checks are excluded. PSNR uses the extra PNG pair from the same benchmark. Fresh records explain small differences from the fixed-record comparisons above.

[SD timings and records](output/data/benchmark.json) · [SD timed pairs](output/timing/) · [SD source latents](../output/latents/) · [Krea 2 timings, pair and latent](models/timing/)

The [bicubic](output/data/export.json) and [Remacri](output/data/upscale.json) graph checks first reduced 1000² to 250². Returning to the original size lost the record. Save Image and Preview Image each restored 4/4 from the current run with PNG metadata disabled. All four disabled controls stayed clear. This repair depends on retaining the source in the graph and only covers supported PNG paths.

## Blind edits

An independent evaluator got the files and a public reader without the implementation. Each positive edit had a matching negative. A hit requires equality of the entire JSON object.

| Test | Default | Optional recovery, first run | Optional recovery, after tuning |
|---|---:|---:|---:|
| [SD 1.5, three sizes](blind/results.json) | 73/102 | 79/102 | 84/102 |
| [Krea 2](blind/krea2-results.json) | 20/34 | 22/34 | 26/34 |
| [Krea 2, additional edits](blind/krea2-extra-results.json) | 6/10 | — | 7/10 |

[Initial results](blind/first/) informed six additional recovery settings in the image reader. Only the final ten edits were held back from this tuning. No mode returned a wrong claim or a positive on any of 146 edited negatives. Heavy grain, strong blur, reducing to 25% then restoring and resizing a 95% crop defeated recovery on Krea 2. The follow-up missed horizontal reflection, a 0.5° rotation and width-only shrinkage. See the [protocol](blind/README.md) for parameters. These correlated examples give no population false-positive estimate.

## Video

The [22 H.264 files](output/video/) use two sequences derived from one scene. The pan decodes 24 shifted latent windows at 1024 × 576. The Wan 2.1 VAE re-encodes 17 frames of that pan at 704 × 400. This exercises temporal decode without a separate text-to-video generation. The first Wan record came from the 5D decoder. The other records used Embed Video Provenance. Each sequence has three different records at both target settings.

| H.264 | Pan, clip | Wan, clip | Pan, individual frames | Wan, individual frames |
|---|---:|---:|---:|---:|
| CRF 23 | 3/3 | 3/3 | 72/72 | 0/51 |
| CRF 28 | 3/3 | 3/3 | 18/72 | 0/51 |

Including the CRF 0 and 18 checks, all 16 marked clips returned the exact record and all six controls returned null. [Windows ComfyUI graph](output/data/server.json) and [macOS pixel reader](blind/video-results.json) agreed on all clips. Frame counts in [the encoding report](output/data/clips.json) use Windows RGB decoding. One Wan CRF 0 frame read on Windows only. The two PyAV 19.1.0 decodes differed by up to two RGB levels on that frame. The Mac reader recovered the record from the Windows RGB array.

[Remuxing](blind/video-edits.json) preserved 16/16. A second libx264 pass at CRF 23 preserved 13/16. All three Wan clips originally at CRF 28 failed. File size at CRF 28 averaged 1.64× the control for the pan and 2.78× for Wan. Before encoding, video PSNR was 37.19–38.32 dB. The stronger moving pattern can add noise and flicker. There is no general codec guarantee or automatic video export repair.

## Reproduce

Use a separate checkout of [1c7c3d8](https://github.com/artokun/ComfyUI/commit/1c7c3d8ff50a7acd5bfa59ae7c9bca76bbb61d2a) with its Python dependencies. The marking, SD timings and initial blind study used [861d43a](https://github.com/artokun/ComfyUI/commit/861d43a44805b71976435b56bf07032a16b11641). The later revision only extends optional still recovery. Start in the backend checkout. Use a scratch copy of the evidence for scripts that replace reports or outputs.

```sh
export EVIDENCE=/absolute/path/to/provenance-evidence
export V2="$EVIDENCE/v2"
export PYTHONPATH="$PWD:$V2/scripts"
(cd "$EVIDENCE" && shasum -a 256 -c SHA256SUMS)
python "$V2/scripts/verify.py"
python "$V2/scripts/read_public.py" image "$V2/output/images/krea2-on.png"
python "$V2/scripts/read_public.py" video "$V2/output/video/wan-on1-28.mp4"
python "$V2/scripts/server_check.py"
(cd "$V2/blind" && python evaluate.py all --video-edits ffmpeg && python evaluate_krea2_extra.py)
```

These checks need no model weights. Use Python assertions, PyAV, Pillow with JPEG and WebP, and FFmpeg with libx264. The server check launches a loopback ComfyUI process, verifies the default options and reads the included clips through Load Video → Get Video Components → Read Video Provenance → Preview as Text. It replaces output/data/server.json. The blind scripts replace their top-level reports.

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

For the additional model and paired timings, use the [Krea 2 instructions](models/README.md). To rebuild the matched images, run `python "$V2/scripts/replay.py"` and `python "$V2/scripts/model_pair.py" krea2` with ReportLab and pypdf installed. The model script reuses the record in output/data/krea2.json when present. The PDF generators use uv with pinned dependencies and require FFmpeg and Poppler on PATH. Rebuild against the published evidence to preserve the report assertions.

```sh
uv run "$V2/scripts/quality.py"
uv run "$V2/scripts/model_quality.py" krea2
uv run "$V2/scripts/update_paper.py"
uv run "$V2/scripts/compliance_report.py"
```
