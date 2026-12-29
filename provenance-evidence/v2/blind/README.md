# Blind disclosure evaluation

This test uses the public reader only. Put the adapter module `read_public` on `PYTHONPATH` and run the following from this directory with Python, NumPy and Pillow with JPEG and WebP support.

```sh
python evaluate.py images
python evaluate.py models --model krea2
python evaluate_krea2_extra.py
python evaluate.py video --video-edits ffmpeg
```

Each command reads only the inputs for its suite and replaces only its own JSON report. The video edit suite needs FFmpeg with libx264. Use `--workers 1` to serialize an image run. The default is three workers. Temporary files stay under this directory and are removed after testing.

## Images

The lighthouse suite (`images`) uses `../output/images/{704,1000,1416}-{on,off}.png`. The separate `models` suite uses `../output/images/krea2-{on,off}.png`. The evaluator reads the dimensions of each model image independently and requires matching square RGB images within each pair at either 1024 or 2048 px.

In both suites, the default and recovery modes must agree on each original. Each on control must have a claim and each off control must have none. The original on claim for each pair is the comparison object for its edits.

The 34 edits use the same parameters as the previous blind evaluation. Each starts from the original pixels. Each edited sample is a fresh metadata-free RGB PNG. JPEG and WebP edits include one lossy encode and decode. Grain uses the same Gaussian noise field across channels and within each size, seeded with 20261229 plus width. All resize operations use Lanczos. The mixed export applies saturation ×1.15, contrast ×1.1, unsharp masking (radius 1, 80%, threshold 2) and JPEG 4:2:0 at quality 85.

The lighthouse report `results.json` includes 102 edited on samples and 102 edited off samples per mode. Each three-letter result reads left to right in 704, 1000, 1416 px order. The Krea 2 report `krea2-results.json` covers 34 edited positives and 34 edited negatives per mode. Counts include PNG re-export and exclude untouched controls.

The evaluator received paired PNGs and the public reader, without the implementation. The first results in [first/](first/) predate the additional recovery thresholds. The top-level reports repeat these edits using the final reader after the H3 grain adjustment. The separate [Krea 2 follow-up](krea2-extra-results.json) covers ten more edits chosen after tuning. Each starts with the unedited image and has a matched negative control.

## Video

The keys ending in `.mp4` in `../output/data/expected.json` must match the full set of filenames in `../output/video/`. Each value is the complete reference claim or JSON null. Every original is checked against its own reference in `video-results.json`.

Optional edits in `video-edits.json` compare each derived clip with the same reference. One remux copies the video stream. The other re-encodes to H.264 at CRF 23 with the medium preset and yuv420p. Both select the first video stream and disable copying global metadata and chapters. Container-generated fields and metadata embedded in a copied bitstream may remain.

## Interpretation

The reader returns a dictionary or null. Comparison uses the full object serialized as sorted-key JSON, including nested values and array order. E means an exact claim, M a missing claim, W a different claim, N a null negative and F a non-null negative. Invalid control reads, wrong claims and non-null negatives fail the run. Missing claims on edited positives are reported as losses and do not fail the run.

These tests measure readability. They cannot establish authenticity. With one pair per lighthouse size or additional model and one grain field per size, the correlated edits cannot estimate population success rates or isolate the effects of resolution or model choice.

## Frame selection

`python temporal.py` reads all 22 videos. It creates temporary FFV1 clips from the original RGB frames and verifies that every selected RGB byte survives conversion. The controls are the original clip and a full-length FFV1 round trip. The edits drop the first quarter, retain the middle eight frames or retain alternating frames starting at either zero or one. See [the indices and per-file results](temporal-results.json).

## Separate H3 Image run

The default suites need no MiniMax media. H3 Image used the same 34 individual edits and the same ten follow-ups at its own native resolution. The report includes the first H3 run and a repeat after adapting to grain. The evaluator selected [nine new edits](h3-holdout.json) after that change. Reproduction with authorized local inputs is described in the [generation notes](../models/README.md). The published package includes the result tables without the H3 images.
