# BP1 still-image read failures

Across **599 distinct edited pairs**, default returned the full claim on **379/599** marked files and missed **220**. Recovery returned the full claim on **518/599** and missed **81**. Neither mode returned a wrong claim or any claim on an edited negative.

This non-exhaustive replay covers six pairs. Three pairs depict the lighthouse at different sizes. Krea 2, MiniMax H3 and Nano contribute one pair each. The edits are correlated and all conditions appeared in earlier testing. Counts describe these files only.

A missing read means the reader returned no claim. It does not establish that the signal disappeared. Exact means every field matches the original marked image’s claim. A wrong claim differs from that reference. A false positive is any claim on a matched unmarked file. The last two columns give **default / recovery** counts. Each row has as many negatives as marked files.

## Resizing and reframing

| Edit | Default exact | Missing | Recovery exact | Missing | Wrong | False positives |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Downsample to 90% per side and restore | 6/6 | 0 | 6/6 | 0 | 0 / 0 | 0 / 0 |
| Downsample to 75% per side and restore | 6/6 | 0 | 6/6 | 0 | 0 / 0 | 0 / 0 |
| Downsample to 50% per side and restore | 5/6 | 1 | 6/6 | 0 | 0 / 0 | 0 / 0 |
| Downsample to 25% per side and restore | 2/6 | 4 | 5/6 | 1 | 0 / 0 | 0 / 0 |
| Downsample to 75% per side | 0/6 | 6 | 6/6 | 0 | 0 / 0 | 0 / 0 |
| Retain 95% per side, then restore | 0/6 | 6 | 0/6 | 6 | 0 / 0 | 0 / 0 |
| Translate 3 px right and 5 px down | 3/3 | 0 | 3/3 | 0 | 0 / 0 | 0 / 0 |
| Resize width only to 90% | 0/3 | 3 | 0/3 | 3 | 0 / 0 | 0 / 0 |

## Noise and filtering

| Edit | Default exact | Missing | Recovery exact | Missing | Wrong | False positives |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Monochrome Gaussian grain, σ 1 | 6/6 | 0 | 6/6 | 0 | 0 / 0 | 0 / 0 |
| Monochrome Gaussian grain, σ 3 | 6/6 | 0 | 6/6 | 0 | 0 / 0 | 0 / 0 |
| Monochrome Gaussian grain, σ 6 | 5/6 | 1 | 5/6 | 1 | 0 / 0 | 0 / 0 |
| Monochrome Gaussian grain, σ 12 | 0/6 | 6 | 0/6 | 6 | 0 / 0 | 0 / 0 |
| Monochrome Gaussian grain, σ 24 | 0/6 | 6 | 0/6 | 6 | 0 / 0 | 0 / 0 |
| Unsharp mask, radius 1, 80%, threshold 2 | 5/6 | 1 | 6/6 | 0 | 0 / 0 | 0 / 0 |
| Unsharp mask, radius 1.5, 150%, threshold 3 | 4/6 | 2 | 5/6 | 1 | 0 / 0 | 0 / 0 |
| Unsharp mask, radius 2, 200%, threshold 0 | 0/6 | 6 | 4/6 | 2 | 0 / 0 | 0 / 0 |
| Gaussian blur, radius 0.5 px | 6/6 | 0 | 6/6 | 0 | 0 / 0 | 0 / 0 |
| Gaussian blur, radius 1 px | 5/6 | 1 | 5/6 | 1 | 0 / 0 | 0 / 0 |
| Gaussian blur, radius 2 px | 0/6 | 6 | 4/6 | 2 | 0 / 0 | 0 / 0 |
| 3 × 3 median filter | 3/3 | 0 | 3/3 | 0 | 0 / 0 | 0 / 0 |
| Independent Poisson noise on RGB channels | 3/3 | 0 | 3/3 | 0 | 0 / 0 | 0 / 0 |

## Full-image compression

| Edit | Default exact | Missing | Recovery exact | Missing | Wrong | False positives |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| JPEG Q95 with 4:2:0 sampling | 6/6 | 0 | 6/6 | 0 | 0 / 0 | 0 / 0 |
| JPEG Q85 with 4:2:0 sampling | 6/6 | 0 | 6/6 | 0 | 0 / 0 | 0 / 0 |
| JPEG Q75 with 4:2:0 sampling | 6/6 | 0 | 6/6 | 0 | 0 / 0 | 0 / 0 |
| WebP Q90 | 6/6 | 0 | 6/6 | 0 | 0 / 0 | 0 / 0 |
| Saturation, contrast, sharpening and JPEG Q85 | 5/6 | 1 | 5/6 | 1 | 0 / 0 | 0 / 0 |

## 500 × 500 JPEG crops

Each quality covers ten positions on each of the three model images. Each crop was encoded once at 4:2:0 with no resize.

| Edit | Default exact | Missing | Recovery exact | Missing | Wrong | False positives |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| JPEG Q95 | 30/30 | 0 | 30/30 | 0 | 0 / 0 | 0 / 0 |
| JPEG Q90 | 30/30 | 0 | 30/30 | 0 | 0 / 0 | 0 / 0 |
| JPEG Q85 | 30/30 | 0 | 30/30 | 0 | 0 / 0 | 0 / 0 |
| JPEG Q80 | 30/30 | 0 | 30/30 | 0 | 0 / 0 | 0 / 0 |
| JPEG Q75 | 22/30 | 8 | 22/30 | 8 | 0 / 0 | 0 / 0 |
| JPEG Q70 | 16/30 | 14 | 16/30 | 14 | 0 / 0 | 0 / 0 |

## Orientation and rotation

| Edit | Default exact | Missing | Recovery exact | Missing | Wrong | False positives |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Additional +0.5° tilt · Full PNG | 0/3 | 3 | 3/3 | 0 | 0 / 0 | 0 / 0 |
| Mirrors, right-angle rotations and diagonal reflections · Full PNG | 0/21 | 21 | 21/21 | 0 | 0 / 0 | 0 / 0 |
| Initial tilts of −1°, +0.25°, +1° or +2° · Full PNG | 0/12 | 12 | 12/12 | 0 | 0 / 0 | 0 / 0 |
| Mirrors, right-angle rotations and diagonal reflections · 500 × 500 JPEG Q90 | 0/21 | 21 | 21/21 | 0 | 0 / 0 | 0 / 0 |
| Initial tilts of −1°, +0.25°, +1° or +2° · 500 × 500 JPEG Q90 | 1/12 | 11 | 11/12 | 1 | 0 / 0 | 0 / 0 |
| Additional tilts of −1.4°, −0.8°, +0.37° or +2.35° · Full PNG | 0/12 | 12 | 3/12 | 9 | 0 / 0 | 0 / 0 |
| Additional tilts of −1.4°, −0.8°, +0.37° or +2.35° · 500 × 500 JPEG Q90 | 0/12 | 12 | 2/12 | 10 | 0 / 0 | 0 / 0 |

## Horizontal and vertical shear

Primary slopes were ±0.10%, ±0.25%, ±0.50%, ±1% and ±2%. Additional slopes were ±0.173%, ±0.413% and ±0.781%. Krea 2 and H3 crops used ±0.25% and ±1%. Nano used ±0.5% and ±1% on both formats with black edge fill. The other pairs used replicated edges.

| Edit | Default exact | Missing | Recovery exact | Missing | Wrong | False positives |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Krea 2 and H3 · full PNG · primary slopes | 22/40 | 18 | 40/40 | 0 | 0 / 0 | 0 / 0 |
| Krea 2 and H3 · full PNG · additional slopes | 14/24 | 10 | 24/24 | 0 | 0 / 0 | 0 / 0 |
| Krea 2 and H3 · 500 × 500 JPEG Q90 | 8/16 | 8 | 16/16 | 0 | 0 / 0 | 0 / 0 |
| Nano · full PNG | 2/8 | 6 | 8/8 | 0 | 0 / 0 | 0 / 0 |
| Nano · 500 × 500 JPEG Q90 | 0/8 | 8 | 3/8 | 5 | 0 / 0 | 0 / 0 |

## Color, tone and local edits

| Edit | Default exact | Missing | Recovery exact | Missing | Wrong | False positives |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Saturation factors 0, 0.6, 1.3 or 2 | 24/24 | 0 | 24/24 | 0 | 0 / 0 | 0 / 0 |
| Warm and cool RGB gains | 12/12 | 0 | 12/12 | 0 | 0 / 0 | 0 / 0 |
| Duotone | 5/6 | 1 | 6/6 | 0 | 0 / 0 | 0 / 0 |
| Autocontrast with 1% cutoff | 6/6 | 0 | 6/6 | 0 | 0 / 0 | 0 / 0 |
| Brightness ×1.15 | 6/6 | 0 | 6/6 | 0 | 0 / 0 | 0 / 0 |
| Contrast ×1.25 | 5/6 | 1 | 6/6 | 0 | 0 / 0 | 0 / 0 |
| Power curve, exponent 0.8 | 6/6 | 0 | 6/6 | 0 | 0 / 0 | 0 / 0 |
| Hue shift of 8/256 | 3/3 | 0 | 3/3 | 0 | 0 / 0 | 0 / 0 |
| Vignette | 3/3 | 0 | 3/3 | 0 | 0 / 0 | 0 / 0 |
| Quantize to 128 colors | 3/3 | 0 | 3/3 | 0 | 0 / 0 | 0 / 0 |
| Darken the bottom eighth | 3/3 | 0 | 3/3 | 0 | 0 / 0 | 0 / 0 |

## Additional MiniMax H3 exports

| Edit | Default exact | Missing | Recovery exact | Missing | Wrong | False positives |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Resized square, portrait, slide or two successive resizes | 0/4 | 4 | 0/4 | 4 | 0 / 0 | 0 / 0 |
| Print border, caption, video levels or chroma subsampling | 4/4 | 0 | 4/4 | 0 | 0 / 0 | 0 / 0 |

## Counting rules

The original suites list 609 paired edits. A check of decoded RGB dimensions and pixel hashes on both sides identified six PNG re-exports with unchanged pixels and four repeated transformations. The three repeated horizontal flips and one repeated quarter turn appear once under orientation. Eight separate geometry and shear identity checks are also outside the edited totals.

Both modes agreed on the six original marked claims. Each mode returned no claim on the six unmarked originals and the untouched Nano source. No external watermark checker was used. A matching unsigned record does not authenticate an image.
