# V3 blind disclosure tests

The public reader returned the complete original claim on **60 of 60 marked 500 × 500 JPEG crops** at Q90, Q95 and Q85 in both modes. Across the original 199 still edits, default returned 146 exact claims and recovery returned 167. All 16 marked clips remained readable after selecting either even or odd frames without additional loss. After a video reader revision, all 64 marked parity transcodes matched on replay. The first pass had one missing claim. The three earlier holdout edits also yielded all 48 expected marked claims on the final replay.

No test returned a wrong claim or a claim on an unmarked control. These results measure readability for particular samples and edits. They do not establish authenticity. Repeated edits of the same images and encodes of the same clips are correlated, so the counts cannot predict a population success rate.

## Scoring

For each still pair, the marked original must yield a claim and the unmarked original must yield null. The two reading modes must agree on each original. Edits are applied independently to the original pixels, using identical settings on the marked and unmarked samples. For videos, each suite collects all public reads before loading the reference manifest. Each derivative is compared with its source clip's reference.

The reader returns a dictionary or null. An exact read matches the full dictionary serialized as sorted-key JSON, including nested values and array order. The reports use E for exact, M for missing, W for wrong, N for a negative that returned null and F for a non-null negative. An invalid control, a wrong claim or a non-null negative fails the command. A missing claim after an edit is recorded as a loss. Untouched controls are excluded from the edited still counts.

## Quarter-megapixel JPEG crops

Each crop starts from the unmodified RGB image. The reader receives the JPEG directly after one 4:2:0 encode, without resizing. The test verifies dimensions and subsampling. The primary test uses six positions per source at Q90. Four independent positions per source were fixed before reading V3 results. Other qualities repeat the same coordinates. Default and recovery agreed on every crop.

| JPEG quality | Six positions per source | Four off-grid positions per source | Krea 2 | MiniMax H3 | Null negatives |
| --- | ---: | ---: | ---: | ---: | ---: |
| 90, primary | 12/12 | 8/8 | 10/10 | 10/10 | 20/20 |
| 95 | 12/12 | 8/8 | 10/10 | 10/10 | 20/20 |
| 85 | 12/12 | 8/8 | 10/10 | 10/10 | 20/20 |
| 80 | 12/12 | 8/8 | 10/10 | 10/10 | 20/20 |
| 75 | 12/12 | 5/8 | 8/10 | 9/10 | 20/20 |
| 70 | 9/12 | 3/8 | 5/10 | 7/10 | 20/20 |

Coordinates are zero-based. Let D = width − 500 and H = height − 500. The six positions are the four corners, the center rounded down, and (floor(0.27D), floor(0.61H)). The four additional positions use percentages (13, 21), (79, 34), (61, 82) and (39, 9). On each axis, use 2 × floor(travel × percent / 200) + 1 to select an odd pixel off the original 8-pixel grid.

The lower-quality checks were exploratory. Q75 missed the Krea 2 positions (13, 21) and (39, 9) and the H3 position (61, 82), all off-grid. Q70 missed the Krea 2 offset and all four of its off-grid positions. H3 missed the bottom-right corner, the center and (61, 82). Intermediate quality settings were not tested.

## Previous still suites

| Source and suite | Default exact | Recovery exact | Null negatives per mode |
| --- | ---: | ---: | ---: |
| Lighthouse 704 px | 19/34 | 24/34 | 34/34 |
| Lighthouse 1000 px | 26/34 | 29/34 | 34/34 |
| Lighthouse 1416 px | 28/34 | 31/34 | 34/34 |
| Krea 2 1024 px | 27/34 | 30/34 | 34/34 |
| Krea 2 additional edits | 7/10 | 9/10 | 10/10 |
| MiniMax H3 2048 px | 28/34 | 30/34 | 34/34 |
| MiniMax H3 additional edits | 7/10 | 9/10 | 10/10 |
| MiniMax H3 prior holdout | 4/9 | 5/9 | 9/9 |
| Total | 146/199 | 167/199 | 199/199 |

The 34 edits include a new PNG export. JPEG and WebP edits include one lossy encode and decode before storage as a fresh RGB PNG. Grain uses a shared Gaussian noise field across channels and within each size, seeded with 20261229 plus width. Resizes in this suite use Lanczos. The mixed export applies saturation ×1.15, contrast ×1.1, unsharp masking (radius 1, 80%, threshold 2) and JPEG 4:2:0 at quality 85. In `results.json`, the three-letter strings follow the ascending lighthouse sizes.

In the ten additional edits, default missed the horizontal flip, 0.5° rotation and width-only resize to 90% for both models. Recovery restored the horizontal flip and 0.5° rotation. The prior H3 holdout missed the 90° rotation, square and portrait JPEG exports, a widescreen slide and two consecutive JPEG exports by default. Recovery restored the 90° rotation. The nine-edit set was selected during V2 and replayed for V3.

## Orientation and tilt

The geometry tests change the input file and then read the same file twice, once by default and once with recovery. They use the existing marked and unmarked pairs. No new mark is added.

The first geometry evaluation used only public reads. It combined all seven nonidentity orientations with a separate set of small-angle tests. The seven exact pixel permutations are left-right and top-bottom mirrors, 90°, 180° and 270° turns, and reflections across each diagonal. The diagonal cases combine a turn with a mirror. No exact orientation interpolates pixels. Each tilt uses bicubic resampling on a fixed canvas with black fill. Positive angles are counterclockwise.

Each model was tested at its full dimensions as a fresh PNG and on an off-grid 500 × 500 crop. The top-left coordinates were (299, 225) for Krea 2 and (883, 665) for H3. The crop comes first. Each transformation starts from that same RGB crop and is encoded once as a 4:2:0 JPEG at Q90. Identity re-exports and their controls are checked separately.

The first run was blind to implementation and its results were recorded before further reader changes. Full images and all crop positions, angles and transform orders are reused in subsequent replays. The original outcomes are retained in `initial-geometry-krea2.json` and `initial-geometry-minimax-h3.json`.

| Initial still test | Default exact | Recovery exact | Null negatives per mode |
| --- | ---: | ---: | ---: |
| Full PNG, exact orientations | 0/14 | 14/14 | 14/14 |
| Cropped JPEG, exact orientations | 0/14 | 14/14 | 14/14 |
| Full PNG, small tilts | 0/8 | 6/8 | 8/8 |
| Cropped JPEG, small tilts | 1/8 | 1/8 | 8/8 |

The first pass recovered −1°, +1° and +2° on both full images. Both missed +0.25°. Only the Krea 2 crop at +0.25° matched among the eight tilted JPEGs, in both modes.

### Still replay and separate angle holdout

After the reader changed, `geometry-krea2.json` and `geometry-minimax-h3.json` recorded the replay of the same 44 edits. Default retained the same single exact read. Recovery matched all 28 exact orientations and all 16 tested tilts. Both modes returned null on all 44 matched negatives. Those tilt angles were already known when the reader was revised.

The independent follow-up used four new angles on the same sources and crop boxes. These angles were chosen before running the follow-up. Each cell below counts the four new angles once. Both modes kept all 16 negatives null.

| New angle tests | Default exact | Recovery exact | Angles matched with recovery |
| --- | ---: | ---: | --- |
| Krea 2 full PNG | 0/4 | 2/4 | −0.8°, +0.37° |
| Krea 2 cropped JPEG | 0/4 | 2/4 | −0.8°, +0.37° |
| H3 full PNG | 0/4 | 1/4 | +0.37° |
| H3 cropped JPEG | 0/4 | 0/4 | None |
| Total | 0/16 | 5/16 | |

Both modes missed −1.4° and +2.35° on both models and both formats. The new angles show why the perfect replay on the four earlier angles cannot be generalized to arbitrary rotations. The two `geometry-tilt-holdout-{model}.json` reports record these results separately.

### Video orientation

The first orientation run and its replay used the seven exact spatial transformations on eight clips. For both pan and Wan, the test uses `on1` and `off` at source CRF 23 and 28. All frames are decoded as RGB24, permuted without rescaling, encoded as FFV1 bgr0, and verified byte for byte before inspection. Quarter-turns and diagonal reflections exchange width and height. Frame count and playback rate stay fixed.

Both runs returned 0/28 exact marked orientations by default, 28/28 with recovery and 28/28 null negatives in each mode. Every orientation gave 4/4 exact marked reads with recovery. All 22 unmodified clips matched in both modes. The replay report `geometry-video.json` matched `initial-geometry-video.json` byte for byte. These results cover exact pixel permutations only. Video tilts are outside this test.

## Video

The earlier video replay used reader revision `3dc6642` on the same 22 V3 MP4s. The standard video suites also ran again after the geometry tests were introduced, with identical results. These counts exclude the separate orientation suite. All five current video reports matched their preceding versions byte for byte, including the earlier video holdout report. Every transformation had already been tested by this stage. The final run measures reproducibility on known inputs and edits.

Counting each original once, 15 conditions returned 240/240 exact marked claims and 90/90 null negatives. Excluding both the original and the full-length FFV1 control leaves 13 edits with 208/208 exact marked claims and 78/78 null negatives.

The 22 original MP4s contain 16 marked clips and six controls. All originals, video-stream remuxes and additional full-length libx264 medium CRF 23 encodes matched their references. Remuxing selects the first video stream and disables copying global metadata and chapters. Data embedded in the compressed stream may survive.

The lossless temporal suite decodes to RGB24 and retains the source rate of 12 fps. It tests the full sequence, dropping floor(n/4) leading frames, exactly eight frames starting at floor((n−8)/2), and every other frame starting at either index 0 or 1. Indices are zero-based. All 110 FFV1 bgr0 round trips matched the selected RGB bytes exactly. Each selection returned 16/16 exact marked claims and 6/6 null negatives.

The additional H.264 suite starts again from the source MP4. It decodes native yuv420p, selects the even or odd frames **first**, then encodes that selection independently with libx264 medium at CRF 23 and CRF 28, retaining 12 fps. Each output is checked for codec, pixel format, dimensions, frame count and rate. The output quality settings never feed into one another.

### First pass and replay

The first pass used the initial V3 video reader. After the reader changed, the same 22 inputs and the same transformations were replayed. The originals, remuxes, full-length CRF 23 transcodes and lossless temporal reports matched byte for byte. The following comparisons use the same frame selections for both readers.

| Selection and output CRF | First pass exact | Replay exact | Null negatives on each pass |
| --- | ---: | ---: | ---: |
| Even → 23 | 16/16 | 16/16 | 6/6 |
| Odd → 23 | 16/16 | 16/16 | 6/6 |
| Even → 28 | 15/16 | 16/16 | 6/6 |
| Odd → 28 | 16/16 | 16/16 | 6/6 |
| Total | 63/64 | 64/64 | 24/24 |

Only `wan-on3-28.mp4` changed. Its claim was missing in the first pass when even frames were selected and then encoded again at CRF 28. That group went from 5/6 to 6/6 marked source CRF 28 clips. Each of the four selections matched 6/6 marked source CRF 23 clips on both passes. The revised reader also matched 6/6 marked source CRF 28 clips in all four selections.

The first pass is preserved in `initial-temporal-h264-results.json`. The final replay is in `temporal-h264-results.json`. The replay includes the known failure case, so it is a repeat measurement.

### Initial video holdout and final replay

The three selections below were fixed before reviewing the first revised reader's replay results. They were new at their initial evaluation on the same 22 sources. The final reader replayed all three without changes. The table applies to both runs. The first removes the last floor(0.30 × n) frames. The irregular selection removes two leading frames, one trailing frame and original indices 5, 9 and 14. The exact indices were chosen independently for this holdout. The irregular selection is tested twice, once losslessly and once with a new H.264 encode. The H.264 input comes directly from the original decoded yuv420p frames. Both lossless selections use the same byte-for-byte verification as the earlier FFV1 tests.

| Additional edit | Exact marked | Null negatives |
| --- | ---: | ---: |
| Drop tail, FFV1 | 16/16 | 6/6 |
| Irregular selection, FFV1 | 16/16 | 6/6 |
| Irregular selection, then libx264 medium CRF 28 | 16/16 | 6/6 |
| Total | 48/48 | 18/18 |

Each holdout edit matched all six marked and both unmarked inputs at source CRF 23, and the same counts at source CRF 28. All inputs at source CRF 0 and 18 also matched their references.

## Reproduction

Run these commands from this directory with the public `read_public` module and its dependencies on `PYTHONPATH`. The adapter exposes `inspect_image(path, recover)` and `inspect_video(path, recover=False)`. The tests also need NumPy, Pillow with JPEG and WebP support, FFmpeg with libx264 and FFV1, and ffprobe. Each suite writes its own JSON and removes temporary samples.

Place RGB pairs named `{prefix}-{on,off}.png` under `../output/images/`. Prefixes are `704`, `1000`, `1416`, `krea2` and `minimax-h3`. Each model can run separately. The published H3 results contain measurements only. Replaying those rows requires the original H3 pair, which is excluded from the public package.

```sh
python crops.py --recover --quality 90 95 85
python crops.py --recover --quality 80 75 70
python evaluate.py images
python evaluate.py models --model krea2
python evaluate_krea2_extra.py
python evaluate.py models --model minimax-h3
python evaluate_minimax_h3_extra.py
python evaluate_h3_holdout.py
python geometry_stills.py
python geometry_tilt_holdout.py
```

Use `--model krea2` or `--model minimax-h3` with `crops.py`, `geometry_stills.py` or `geometry_tilt_holdout.py` to test a single pair. Omitting `--recover` runs only default and adds `-default` to each crop report filename. Reports named `crops-{model}-q{quality}.json` give the actual coordinates and the outcome for every paired crop.

For video, place the 22 MP4s under `../output/video/` and their filename-to-claim mapping under `../output/data/expected.json`. A reference is the complete claim or JSON null. The MP4 filename sets must match exactly.

```sh
python evaluate.py video --video-edits ffmpeg
python temporal.py
python temporal_h264.py
python temporal_holdout.py
python geometry_video.py
```

The corresponding reports are `video-results.json`, `video-edits.json`, `temporal-results.json`, `temporal-h264-results.json` `temporal-holdout-results.json` and `geometry-video.json`. Running these commands leaves the archived first-pass report intact.
