# Pixel provenance after compression and geometric edits

[Backend PR #18739](https://github.com/Comfy-Org/ComfyUI/pull/18739) · [Source at 062e23f](https://github.com/artokun/ComfyUI/tree/062e23fe67107798d8a15a966bf3d0a28942134a/comfy_extras/image_provenance) · [Technical whitepaper](output/pdf/v3-whitepaper.pdf) · [California compliance gap report](output/pdf/compliance-report.pdf) · [Prior experiment](../v2/)

**Google’s public detector still recognized SynthID after ComfyUI applied BP1 to the tested Nano Banana 3 image.** The original JPEG and the two same-latent PNG decodes all tested positive for Google AI. Only the JPEG tested positive for Content Credentials. This is an observation on one input. The two PNGs do not preserve the original signed file history. See the [individual Google checks, VAE control and 150 local edit pairs](nano/).

BP1 makes a public, unsigned claim. Its CRC and format checks can reject corrupted observations. They cannot authenticate the claim, establish who created the media or show that a missing mark was never present. No geographic policy is implemented.

## Still images

![Original, previous and new sky areas with amplified residuals and measurements](output/krea2-sky.png)

Use the original [off](output/images/krea2-off.png) and [on](output/images/krea2-on.png) PNGs for extraction. The figure above is an illustration. The fixed-record comparisons reused the same source pixels, UUID and timestamp as [v2](../v2/). Separate RTX 4090 VAE timing pairs have fresh IDs.

| Source | Whole-image RGB PSNR | Sky luma RMS, v2 → v3 | Sky unchanged, v2 → v3 |
| --- | ---: | ---: | ---: |
| [Krea 2 Turbo](output/data/krea2.json) | 48.35 dB | 0.01032 → 0.91909 | 99.18% → 46.13% |
| [MiniMax H3 Image](output/data/minimax-h3.json) | 47.65 dB | 0.01023 → 1.00011 | 99.19% → 49.34% |

Both use a 192 × 192 sky patch at (16, 16). Average the rows of each aligned 8 × 8 luma difference block and take the RMS of the eight-pixel horizontal Fourier component. This measures vertical stripes specifically. It fell below 0.00001 luma levels in both v3 samples. A fine checker texture is still visible. Zero-sum rows and columns before clipping do not guarantee invisibility.

- [Paired edit replay](blind/) used one Krea and one H3 generation, plus one SD 1.5 scene at 704², 1000² and 1416². Of 199 transformations, 146 full records were exact by default and 167 with recovery. All 199 matched controls returned null in each mode.
- Ten 500 × 500 crops per Krea and H3 image, each encoded once at six JPEG qualities with 4:2:0 subsampling, gave 80/80 at Q80 through Q95, 17/20 at Q75 and 12/20 at Q70. The original six positions per model at Q90 went from 4/12 to 12/12. No wrong or non-null negative reads. A separate SD replay matched 36/36 lossless crops across the three sizes and 54/54 quarter-megapixel JPEGs at Q85, Q90 and Q95.
- [LSB comparison](lsb/results.json) uses a public HMAC seed to pick a pixel and RGB channel per block. Both profiles read 22/22 PNGs. LSB read 0/66 JPEGs where the diagonal profile read 66/66. Both preserved all alpha bytes in a separate RGBA test. The selector operates on cell indices and supplies no authentication. The test is outside the shipped writer.

## Read-time correction

Set `try_recovery` on the image or video reader. All changes from [3dc6642](https://github.com/artokun/ComfyUI/compare/3dc6642...062e23f) run on the reader side. No new mark or file metadata is needed. The clip reader keeps evidence separate by orientation and carrier. The still reader checks transformed pilots, tests registration on a central tile and can combine up to 12 complete copies ranked by pilot agreement. After error correction the CRC covers the record and padding. Trying weaker bytes as erasures does not relax the checksum or semantic checks.

| Test | Default | Recovery |
| --- | ---: | ---: |
| Krea and H3, quarter turns and reflections, full PNG and Q90 crop | 0/28 | 28/28 |
| Same sources, previously tested small tilts | 1/16 | 16/16 |
| [New tilt angles](blind/geometry-tilt-holdout-krea2.json) on [both sources](blind/geometry-tilt-holdout-minimax-h3.json) | 0/16 | 5/16 |
| [Shear replay](shear/replay.json), including crop and JPEG | 44/80 | 80/80 |
| [Quarter turns and reflections of decoded video](blind/geometry-video.json) | 0/28 | 28/28 |

[Before shear correction](shear/baseline.json) the already enabled recovery mode read 54/80. The paired files have matching hashes across runs. The original set covered both signs and axes at 0.1%, 0.25%, 0.5%, 1% and 2%. Independently selected magnitudes were 0.173%, 0.413% and 0.781%. These are global, fixed-canvas transforms. The later Nano Banana 3 pair reached 8/8 full-frame shear cases but only 3/8 sheared JPEG crops. No claim is made about arbitrary geometry or third-party detectors under these edits.

## Video

The [22 MP4s](output/video) came from actual ComfyUI Create Video and Save Video on the RTX 4090. Two short 12 fps clips show the same scene. The first is a 24-frame latent pan (1024 × 576). A temporal Wan 2.1 VAE processed 17 frames (704 × 400) from that scene. The matched trials use the same source RGB, latent and records as v2. See [per-file bytes and reference records](output/data/clips.json) and the [loopback ComfyUI server reads](output/data/server.json).

Each original and both retained frame parities returned all 16 expected records. On the first test of a second H.264 pass after frame removal, one of 64 reads failed. After adding an interior-block read, the same 64 matched, with 24 clear controls. [The archived miss](blind/initial-temporal-h264-results.json) and [replay](blind/temporal-h264-results.json) are separate. Frame selection keeps 12 fps and shortens playback. An exact result is a clip-level match. A single extracted frame often cannot be read.

| Source | CRF | Unmarked bytes | Mean v3 bytes | v2 growth | v3 growth |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pan | 23 | 255,040 | 261,295 | 45.15% | 2.45% |
| Pan | 28 | 123,456 | 128,260 | 64.33% | 3.89% |
| Wan | 23 | 47,321 | 53,470 | 151.34% | 12.99% |
| Wan | 28 | 23,641 | 27,844 | 177.89% | 17.78% |

The [totals](output/data/summary.json) count one matching unmarked file per marked trial for three records per source and CRF. Across those 12 encodes the change was +4.76%, down from +68.58%. A [separate Mac stress test](video-lab/stress-summary.json) added a moving color pattern. The first version lost 25/72 parity selections with another CRF 28 encode. After adding extra copies on dense color edges and a second color conversion at read time, the replay and a fresh six IDs per scene both matched 72/72. The fresh pattern alone averaged +27.99% at CRF 28. The two camera-like clips and this artificial pattern are a small correlated test set. Side strips may show blocks or flicker. Cropping them away, cutting all strong frames or transcoding can remove the claim.

## Reproduction

Use a separate checkout of the [tested backend](https://github.com/artokun/ComfyUI/tree/062e23fe67107798d8a15a966bf3d0a28942134a) and install its requirements. Run in a scratch copy so the original evidence stays intact. Apple Silicon tests used Python 3.12, NumPy 2.6, Pillow 13 and PyAV 19.1. The video edit scripts also require FFmpeg. Windows used Python 3.13.12, torch 2.14.1+cu130 and the bundled DLL. The native builds and source are in the backend branch.

```sh
export PYTHONPATH="/path/to/ComfyUI:$PWD/scripts"
python scripts/read_public.py image output/images/krea2-on.png --recover
python scripts/read_public.py video output/video/wan-on1-28.mp4
python scripts/check_pairs.py 704 1000 1416 krea2
python scripts/results.py
python lsb/compare.py krea2
uv run scripts/whitepaper.py
uv run scripts/compliance_report.py
```

- [Blind test instructions](blind/) describe each transformation. H3 includes metrics, hashes and test scripts only. H3 and Nano media, latents and private viewers are omitted. Replaying those image tests requires separately authorized originals. The comparison script can render Krea alone with `--model krea2`.
- The [SD benchmark](output/data/benchmark.json) and [Krea](models/timing/benchmark.json) and [H3](models/h3-timing/benchmark.json) trials ran at [fcad91b](https://github.com/artokun/ComfyUI/tree/fcad91b724671682fd3b65c2efeadff53459d013). Subsequent changes only affected video and optional reads. For SD, follow the [original benchmark](../README.md) with the same [latents](../output/latents/). For the other VAEs use [benchmark_saved.py](models/benchmark_saved.py) with [the previous source models](../v2/models/). In four graph runs the [bicubic](output/data/export.json) and [Remacri](output/data/upscale.json) paths lost BP1 after resize and restored the exact record at Save and Preview. The off branches remained unmarked.
- To rebuild videos, run `scripts/clips.py` from the ComfyUI checkout, setting `BP_SOURCE` to the original evidence output folder, `BP_PREVIOUS` to v2/output/data/clips.json and `BP_RESULTS` to this study's output folder. Configure `VAE_DIR` and `CHECKPOINT_DIR` for local weights. The fixture supplies frozen claims to isolate algorithm changes. Use [server_check.py](../v2/scripts/server_check.py) with the same results directory. The [3dc6642](https://github.com/artokun/ComfyUI/tree/3dc66423151c02a3a527283741c743944b6cb374) exports matched the previous 22 file hashes. The final server checked the identical files at 062e23f.
- The [stress control builder](video-lab/controls.py) uses the same weights. In the stress directory run `stress.py` at cb0e8d5 for the initial study and `stress_extended.py --replay stress.json --out replay-stress.json` then `stress_extended.py --out stress-new.json` at 3dc6642. These scripts verify the reader revision. The summary script compares all three logs. No model weights are included.
