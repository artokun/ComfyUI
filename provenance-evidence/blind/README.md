# Blind edit test

The entire claim matched on 75 of 102 edited on samples by default and 79 with recovery. Every other on read was missing. Neither mode returned a wrong claim or a claim on any of the 102 edited off samples.

| Side length | Default exact | Recovery exact |
| --- | ---: | ---: |
| 704 px | 21/34 | 23/34 |
| 1000 px | 26/34 | 27/34 |
| 1416 px | 28/34 | 29/34 |

- All three sizes passed PNG re-export, JPEG quality 75/85/95, WebP quality 90, saturation factors 0/0.6/1.3/2, warm and cool shifts, and monochrome grain at σ 1/3/6 in 8-bit levels.
- Both modes missed all three sizes with grain at σ 12/24, Gaussian blur radius 2, or a center crop retaining 95% of each side followed by restoration to original dimensions.
- Scaling to 90%, 75% or 50% and back preserved every claim. Scaling to 25% and back lost every claim. Leaving the image at 75% required recovery in all three cases. Recovery also restored the 704 px read after radius-1 blur. These were the only four changes between modes.
- Sharpening passed 0/3 settings at 704 px, 1/3 at 1000 px and 3/3 at 1416 px. Only the 704 px file missed the duotone, contrast ×1.25 and mixed export.

## How to reproduce

From the PR checkout with ComfyUI on PYTHONPATH, run `python /path/to/provenance-evidence/blind/evaluate.py`. The script expects paired `{size}-on.png` and `{size}-off.png` RGB files under `../output/images/`. The original blind evaluation ran the standalone inspect CLI. This replay uses the corresponding functions in the PR directly, checks all rows against the original results and removes temporary samples. The JSON records library versions and edit parameters.

The blind evaluator read only the public `pixel_claim` returned by `inspect`, with and without `--recover`. All three original on claims were present and identical across modes for their respective file. Every original off claim was null. An exact read matches the entire original on object, including all values, ignoring key order. A different object counts as wrong. A non-null result on an off file counts as a false positive. This tests disclosure readability only. It establishes nothing about authenticity.

Each edit starts from the original pixels and gets the same settings on each paired control. The CLI sees a newly encoded RGB PNG without source metadata. JPEG and WebP rows include one lossy encode and decode before PNG storage. Grain is additive Gaussian noise shared across RGB channels, with the same standardized noise field within each size. Dimensions round to the nearest pixel, and resizing uses Lanczos. The mixed export applies saturation ×1.15, contrast ×1.1, unsharp masking (radius 1, 80%, threshold 2) and JPEG quality 85 with 4:2:0 subsampling.

These are observations on one pair per size, using one noise realization per size. Counts include the PNG re-export and exclude untouched controls. The edits are correlated and cannot estimate real-world success rates or separate image content from resolution.
