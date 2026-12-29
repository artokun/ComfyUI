# BP1 readback after a VAE round trip

[Backend revision](https://github.com/artokun/ComfyUI/tree/41d5e0cd340be59bf74b34f9b3b435ad48e8cdbb) · [Technical addendum (PDF)](output/pdf/reconstruction-study.pdf) · [Still failure table](blind/DEFEATS.md) · [Video failure table](blind/VIDEO.md) · [Previous study](../v3/)

**The optional reader recovered eight of 18 fresh claims after SD 1.5 VAE reconstruction.** Enable `try_recovery` on Read Image Provenance. The VAE decoder’s writing toggle can stay off. A complete result must pass error correction, CRC and field checks. BP1 remains unsigned. These experiments are non-exhaustive and do not demonstrate parity with SynthID or legal compliance.

## What changed

The reader measures the diagonal pattern in smoother blocks, weights copies by local variance and estimates interference from neighboring cells on the repeating grid. At least 98 of the 128 pilot signs must agree. When ordinary correction fails, a second step treats the weakest 288 individual bits as erasures, using the existing Reed–Solomon parity and checking for up to two other bit errors. No fields are supplied as hints. This path requires an aligned image with at least 640 pixels per side and at most eight megapixels. Misalignment, high texture and a shortage of repeated observations can still defeat it.

The [original Nano Banana reconstruction](results/original.json) previously returned no record. On exactly the same saved file the revised reader recovered every field on Windows and macOS. Raw differences fell from 122 to four of 1,600 positions before correction. The unmarked control stayed clear. Google’s verdict for this particular file remains unknown. The [earlier coexistence result](../v3/nano/) refers to a different matched export, and the new tests did not invoke Google.

The [writer check](results/writer.json) produced identical pixels for all six original input/claim pairs. The code changes neither the mark nor the Blood libraries. The prior fine texture remains. The additional work runs during inspection, so the [matched decode timings and distortion measurements](../v3/) still apply.

## Independent VAE test

Six source files each received three fresh UUIDs. For each seed, both the marked and unmarked pixels passed through core VAE Encode and VAE Decode on the RTX 4090 with `embed_provenance=False`. Direct metadata-free PNG export excluded graph repair. A separate evaluator received 36 randomly named PNGs and the public reader adapter. Both sets of results were frozen before comparing against the key. All 18 controls stayed clear. These are new records on familiar scenes.

| Input | Size | Default | Recovery | Recovery misses |
| --- | ---: | ---: | ---: | ---: |
| SD 1.5 lighthouse | 704² | 0/3 | 0/3 | 3 |
| SD 1.5 lighthouse | 1000² | 0/3 | 0/3 | 3 |
| SD 1.5 lighthouse | 1416² | 0/3 | 0/3 | 3 |
| Krea 2 Turbo | 1024² | 0/3 | 3/3 | 0 |
| MiniMax H3 | 2048² | 0/3 | 2/3 | 1 |
| Nano Banana 3 | 2048² | 0/3 | 3/3 | 0 |

### Partial recovery on the ten misses

The [per-trial diagnostics](results/independent.json) compare hard decisions before error correction to the known source record, using its true byte boundaries. None of the ten had all four length bytes right. This analysis is optimistic because the production reader does not have the original. Single-bit matches can occur by chance. An invalid record yields no displayed fields.

| Field | Exact raw matches | Field | Exact raw matches |
| --- | ---: | --- | ---: |
| Content UUID | 0/10 | Timestamp | 2/10 |
| Model ID | 0/10 | Version | 3/10 |
| Provider | 0/10 | Created or altered bit | 7/10 |
| System | 1/10 | Assistive bit | 8/10 |

## Separating source from reconstruction model

For this [exploratory crossover](results/cross.json), four source images were first resized to 1024² with Lanczos. We applied the same two test claims and seeds across all four inputs and all three VAEs. Each marked input had an unmarked control. No control produced a claim. The Qwen and H3 checkpoint hashes match the [original workflow files](../v2/models/checkpoints.json). The Krea 2 workflow used the Qwen Image VAE.

| Input | SD 1.5 VAE | Qwen Image VAE | H3 Image VAE |
| --- | ---: | ---: | ---: |
| SD lighthouse | 0/2 | 2/2 | 0/2 |
| Krea 2 | 1/2 | 2/2 | 2/2 |
| H3 | 0/2 | 2/2 | 2/2 |
| Nano Banana | 0/2 | 2/2 | 2/2 |
| Total exact with recovery | **1/8** | **8/8** | **6/8** |

Both the source and the reconstruction path matter. With SD 1.5 at this resolution, the median summed weight per cell was about 2.0 for the SD scene and 5.6 for Krea. The reader discounts high-variance blocks. Model architecture, weights and precision vary together and the image scenes differ. The test cannot isolate one cause or rank the generators.

## Blind edit replay

The [57-row failure table](blind/DEFEATS.md) counts 599 distinct pixel-changing pairs. Default read 379/599. Recovery read 518/599, three more than the previous reader. All three gains came from the strongest unsharp mask. No edited negative gave a claim and no positive gave a different claim. The [six video reports](blind/VIDEO.md) matched the prior study byte for byte. Edited files from a small number of scenes are correlated.

## Reproduction

Use a private scratch copy with the tested backend and its requirements. Do not publish source pixels, latents, keys or unredacted execution logs. H3 and Nano require separately authorized inputs. The scripts are included for inspection and reruns. Fresh identifiers change the resulting hashes and may change outcomes.

1. For the image and clip edits unzip the [portable replay scripts](blind/bp1-blind-replay.zip) and follow their README. The archive includes the v3 transformations and adapter.
2. Copy `scripts/roundtrip.py`, `make_trials.py` and `cross.py` into a separate empty GPU working directory. Place the six unmarked inputs alongside them as `{704,1000,1416,krea2,minimax-h3,nano}-off.png`. Use the original Nano JPEG bytes despite the local alias. Run `python -B make_trials.py COMFYUI_DIR CHECKPOINT_DIR`. The key must remain separate from the randomly named images in `sealed/`.
3. Give a separate evaluator only the sealed PNGs and the reader adapter. Set PYTHONPATH to the tested ComfyUI checkout and run `python scripts/read_blind.py independent/sealed --output independent/reads.json`. Freeze and record the digest before moving the key to `lab/key.json`. From this private study copy run `python scripts/score.py --frozen-hash DIGEST` with the corresponding inputs in the sibling v3 tree.
4. For the crossover, set QWEN_VAE and H3_VAE to the full paths of the corresponding files and run `python -B cross.py COMFYUI_DIR CHECKPOINT_DIR` in the GPU directory. For the archived case, run `python scripts/original.py PATH_TO_PRIVATE_NANO_LOCAL`. The writer check uses `python scripts/writer.py` with the original private fixtures.
5. The archived JSON summaries suffice for `uv run scripts/whitepaper.py`. The PDF lists selected failures. The two Markdown tables contain all reported edit families.
