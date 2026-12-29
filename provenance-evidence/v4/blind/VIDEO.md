# BP1 video replay

The V3 clips come from two sequences, pan and Wan, encoded at multiple settings. The 16 marked and six unmarked clips share source content. The spatial tests use four marked and four unmarked clips. Repeated controls appear once. The edit rows exclude remux, full-length lossless exports and untouched controls.

Only the original control and spatial suite request both modes. A dash marks an untested recovery read. Wrong claims and false positives are counts for default / recovery. The negatives column gives the number of unmarked clips per tested mode.

## Controls

| Condition | Default exact | Missing | Recovery exact | Missing | Wrong | Negatives | False positives |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Untouched control | 16/16 | 0 | 16/16 | 0 | 0 / 0 | 6 | 0 / 0 |
| Full sequence, FFV1 control | 16/16 | 0 | — | — | 0 / — | 6 | 0 / — |
| MP4 remux control | 16/16 | 0 | — | — | 0 / — | 6 | 0 / — |

## Transcodes and frame selections

| Condition | Default exact | Missing | Recovery exact | Missing | Wrong | Negatives | False positives |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| H.264 transcode at CRF 23 | 16/16 | 0 | — | — | 0 / — | 6 | 0 / — |
| Drop first quarter | 16/16 | 0 | — | — | 0 / — | 6 | 0 / — |
| Keep eight center frames | 16/16 | 0 | — | — | 0 / — | 6 | 0 / — |
| Keep even frames | 16/16 | 0 | — | — | 0 / — | 6 | 0 / — |
| Keep odd frames | 16/16 | 0 | — | — | 0 / — | 6 | 0 / — |
| Even frames at CRF 23 | 16/16 | 0 | — | — | 0 / — | 6 | 0 / — |
| Even frames at CRF 28 | 16/16 | 0 | — | — | 0 / — | 6 | 0 / — |
| Odd frames at CRF 23 | 16/16 | 0 | — | — | 0 / — | 6 | 0 / — |
| Odd frames at CRF 28 | 16/16 | 0 | — | — | 0 / — | 6 | 0 / — |
| Drop the last 30% of frames | 16/16 | 0 | — | — | 0 / — | 6 | 0 / — |
| Irregular cuts, FFV1 | 16/16 | 0 | — | — | 0 / — | 6 | 0 / — |
| Irregular cuts, H.264 at CRF 28 | 16/16 | 0 | — | — | 0 / — | 6 | 0 / — |

## Exact spatial transforms

| Condition | Default exact | Missing | Recovery exact | Missing | Wrong | Negatives | False positives |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Horizontal mirror | 0/4 | 4 | 4/4 | 0 | 0 / 0 | 4 | 0 / 0 |
| Vertical mirror | 0/4 | 4 | 4/4 | 0 | 0 / 0 | 4 | 0 / 0 |
| Quarter turn counterclockwise | 0/4 | 4 | 4/4 | 0 | 0 / 0 | 4 | 0 / 0 |
| Half turn | 0/4 | 4 | 4/4 | 0 | 0 / 0 | 4 | 0 / 0 |
| Quarter turn clockwise | 0/4 | 4 | 4/4 | 0 | 0 / 0 | 4 | 0 / 0 |
| Main diagonal reflection | 0/4 | 4 | 4/4 | 0 | 0 / 0 | 4 | 0 / 0 |
| Other diagonal reflection | 0/4 | 4 | 4/4 | 0 | 0 / 0 | 4 | 0 / 0 |

All six JSON reports matched the stored V3 reports byte for byte.
