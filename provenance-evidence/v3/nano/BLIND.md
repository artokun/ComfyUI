# Nano Banana 3 BP1 readback

The untouched Gemini JPEG and the VAE-off PNG both returned null in default and recovery modes. The VAE-on PNG returned the same complete BP1 claim in both modes. All three inputs were 2048 × 2048 RGB. The BP1 checks ran locally through the public reader. They say nothing about any other watermark or the authenticity of the content.

Across 150 paired edits of the two VAE images, default returned 85 exact claims and recovery returned 120. Every other marked read was missing. Neither mode returned a different claim or a claim on any of the 150 edited negatives. The Gemini original was an extra untouched negative control.

| Suite | Default exact | Recovery exact | Null controls per mode |
| --- | ---: | ---: | ---: |
| 34 standard edits | 27/34 | 30/34 | 34/34 |
| 10 additional edits | 7/10 | 9/10 | 10/10 |
| 500 × 500 JPEGs | 49/60 | 49/60 | 60/60 |
| Exact orientations | 0/14 | 14/14 | 14/14 |
| Initial tilt angles | 0/8 | 7/8 | 8/8 |
| Previous holdout angles | 0/8 | 0/8 | 8/8 |
| Horizontal and vertical shear | 2/16 | 11/16 | 16/16 |

These are replays of previously selected edits on a new image. The evaluation used only public reads. Some edits recur across suites, including the horizontal flip. The 150 cases are correlated. One image pair cannot establish a general detection rate.

## Where claims were lost

- In the first 44 cases, recovery missed grain at σ12 and σ24, the strongest unsharp mask, a 95% center crop restored to the original dimensions, and a width-only resize to 90%.
- The ten JPEG crop positions all passed at Q90, Q95, Q85 and Q80. Both modes matched 5/10 at Q75 and 4/10 at Q70. Both lower qualities missed the bottom-right and center positions. Three of four off-grid positions missed at Q75, and all four missed at Q70.
- Recovery matched all seven exact orientations on both the full PNG and an off-grid Q90 crop. Of the initial −1°, +0.25°, +1° and +2° tilts, only +2° on the crop was missing with recovery. Both modes missed all four previous holdout angles on both formats. These angles were −1.4°, −0.8°, +0.37° and +2.35°.
- Shear was centered on the image and tested separately along each axis at ±0.5% and ±1%. Recovery matched all eight full PNGs. On cropped JPEGs, it matched horizontal −1%, +0.5% and +1% only. Default matched the full horizontal ±0.5% pair only.

## Method and replay

Each transformation began with the original RGB pixels from the VAE-on or VAE-off file. Settings matched across the pair. The [V3 blind protocol](../blind/README.md) defines the 34 standard edits, ten additional edits and six requested plus four off-grid JPEG crop positions. The new sample used those existing transformations. Each crop in the quality sweep was encoded once as a 4:2:0 JPEG and read directly.

For orientation, tilt and shear, each operation was applied once to the full RGB image or to a 500 × 500 crop at zero-based (883, 665). The full result was exported as PNG. Each transformed crop was encoded once as a 4:2:0 JPEG at Q90. Exact orientations used pixel permutations. Tilt and shear used bicubic resampling with a fixed canvas and black fill. A positive rotation is counterclockwise. For a horizontal shear coefficient k, the displacement is k times the vertical distance from the center, with positive y downward. A vertical shear exchanges the axes.

The replay requires the local inputs, the sibling `blind` scripts, NumPy and Pillow with JPEG and WebP support. Put the public `read_public` adapter and its dependencies on `PYTHONPATH`. From this directory, supply the untouched Gemini JPEG as `original.png` and the VAE pair as `local/vae-on.png` and `local/vae-off.png`. Pillow identifies the original from its content. Run the following command.

```sh
python evaluate_nano.py --workers 4
```

Use `--suites` followed by one or more of `standard`, `extra`, `crops`, `geometry`, `tilts` and `shear` for a partial replay. The script removes temporary samples and writes `nano-controls.json` and one `nano-{suite}.json` per selected suite. The reports omit pixels, raw claim objects and local machine paths.

E denotes an exact match against the entire VAE-on claim, including nested fields and array order. M denotes a missing claim, W a different claim, N a null negative and F a non-null negative. Missing edited positives are recorded as losses. A wrong claim, a false positive or an invalid untouched control fails the run.
