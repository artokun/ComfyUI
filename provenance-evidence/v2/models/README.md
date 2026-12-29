# Unmarked generation controls

The AI-generated Krea 2 Turbo control tests flat sky gradients and detailed foregrounds. The JSON sidecar records the exact prompt, seed, hashes, ComfyUI and PyTorch versions, sampler settings, and pinned workflow reference. The scripts run ComfyUI nodes directly, offline during inference. No image server, prompt expansion, LoRA or reference image is involved.

| Baseline | Native size | Model | Sampler |
|---|---:|---|---|
| krea2-off.png | 1024 x 1024 | [Krea 2 Turbo](https://huggingface.co/Comfy-Org/Krea-2/tree/588feaf955b08b9ac4723eeb751752ab045dba71), INT8 ConvRot with 4B INT8 text encoder | Euler, simple, 8 steps, CFG 1 |

The [Krea template](https://github.com/Comfy-Org/workflow_templates/blob/0b7d926a3ea5e40a26e930dae06813d79c572b45/templates/image_krea2_turbo_t2i_int8.json) uses a 4B FP8 text encoder by default. The run uses the same repository's 4B INT8 ConvRot encoder. The exact prompt is in scenes.json. The decoder call sets embed_provenance=False and writes plain 8-bit RGB PNG with the core SaveImage quantization rule, without invoking export repair. Any later resizing or watermarking belongs to the measurement step.

The [Krea 2 Community License](https://cdn.jsdelivr.net/gh/krea-ai/krea-2@db3984fbc6e13b34c0064990fc2d95ac64d00058/assets/hf_samples/LICENSE.pdf) and [acceptable use policy](https://www.krea.ai/acceptable-use-policy) apply. The evidence contains generated pixels and run records. No model weights are included.

## Reproduction

Copy the two scripts and two input files (scenes.json and checkpoints.json) to an empty scratch directory on the GPU host. Use Python 3.11 or newer in the test build's ComfyUI environment. The Krea fetch step requests 18.61 GB of public weights and checks each SHA-256. Keep weights out of the evidence directory. The decoder must accept the embed_provenance argument. In the scratch directory run the following with the desired ComfyUI source path.

```sh
python fetch_models.py Krea-2
python -B generate_clean.py krea2 /path/to/ComfyUI
```

Exact pixels can depend on the GPU and software versions. The file and RGB hashes identify the supplied controls independently of whether a rerun is bit-exact.

## Timing the Krea 2 decoder

In a scratch copy of this directory with the pinned weights from the fetch step, run `python -B timing/benchmark_krea2.py /path/to/ComfyUI`. Keep the original krea2-off.json and krea2-off.png as references. This script resamples the scene from the same seed, saves the latent, warms up each setting three times and alternates on/off order for 20 synchronized pairs. The extra exported pair is outside the timing window. The unmarked file matched the reference byte for byte. The marked file contains a fresh UUID. The script replaces the files in the scratch timing directory.
