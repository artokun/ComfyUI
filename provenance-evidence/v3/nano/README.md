# SynthID and BP1 on one Nano Banana 3 image

**Both marks were readable on the same file.** Google's [public SynthID Detector](https://synthid.com/) identified Google AI on the original JPEG and both matched ComfyUI reconstructions. The local reader recovered the full BP1 record only on the enabled reconstruction. Only the source showed Content Credentials. This single example establishes coexistence on one export. General noninterference, signature preservation and comparative robustness remain unproven.

## Individual observations on December 29, 2026

| Input | Google AI SynthID | Content Credentials | BP1, both local modes |
| --- | --- | --- | --- |
| Original JPEG | Detected | Detected | No record |
| Matched decode, BP1 off | Detected | None detected | No record |
| Matched decode, BP1 on | Detected | None detected | Exact |
| Separate test, BP1 added to source RGB before encoding | Detected | None detected | Exact |
| Separate test, reconstruction with writing disabled | Unknown | Unknown | No record |

The [observation log](detector.json) binds each manual reading to its file hash. There is no exported Google score. For the last file the standalone detector returned an error and [Gemini verification](https://support.google.com/gemini/answer/16722517?hl=en) reported a similar-image quota. Neither gave a verdict. A missing credential on the off branch means the credential result cannot be attributed to BP1. The two PNG exports were new files with metadata disabled. They did not carry forward the signed source history.

## Matched test

The source was an original full-size 2048 × 2048 JPEG downloaded from Gemini with [Nano Banana 3](https://blog.google/innovation-and-ai/models-and-research/gemini-models/nano-banana-3/) selected. The prompt requested a lighthouse at golden hour with smooth sky, rocky cliffs and detailed grasses. ComfyUI on an RTX 4090 ran VAE Encode once using the SD 1.5 VAE and seed 431220. Each VAE Decode read the same saved tensor. No diffusion sampling occurred. Both branches used core Save Image. The BP1 label for the source model came from the operator. The disclosure describes a local alteration.

- [Source to unmarked reconstruction](metrics.json) measured 22.1451 dB RGB PSNR. Comparing the two reconstructions isolates the mark at **48.2204 dB**. Its largest channel change was 3 out of 255. The PNG grew 100,947 bytes (1.326%).
- [Separate survival control](survival.json) put a fresh BP1 record on the original pixels before VAE Encode. Decoding that distinct latent with writing disabled lost BP1 in both modes at 22.2172 dB. This is why the proposed writer runs after reconstruction. A readable new claim is distinct from preservation of an incoming one.
- [Local paired edits](BLIND.md) returned 85/150 exact claims by default and 120/150 with recovery, with zero wrong records or non-null controls. Recovery matched 40/40 quarter-megapixel JPEG crops at Q80–95. It matched 8/8 full shears but 3/8 sheared JPEG crops. These edits tested BP1 alone. No Google robustness rate can be inferred.

## Reproduction

Use a private, empty directory with [roundtrip.py](roundtrip.py), [survival.py](survival.py), a permitted 2048 × 2048 source and the SD 1.5 checkpoint identified in the metrics. The scripts use the local alias `original.png` even for JPEG input. Copy the original bytes without re-encoding. Supply the correct source label when testing a different model.

```sh
python -B roundtrip.py COMFYUI_DIR CHECKPOINT_DIR --source-model "Nano Banana 3"
python -B survival.py COMFYUI_DIR CHECKPOINT_DIR --source-model "Nano Banana 3"
```

Keep the pixels, latent and local manifests private. Recreating the prompt yields different source bytes. The [paired edit instructions](BLIND.md) cover local readback. The scripts do not call Google services.
