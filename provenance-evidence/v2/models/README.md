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

## MiniMax H3 Image

The public H3 evidence includes measurements, hashes, exact settings, test scripts and decoded test records. It excludes the generated pixels, weights and latent. See [the model license](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/blob/main/LICENSE), including territorial limits on model and output use. Run this optional test only with appropriate authorization.

The test uses the [Comfy-Org revision](https://huggingface.co/Comfy-Org/MiniMax-H3-Image/tree/bacff39403ac8e4a4cb6e34d5a130455b3da3bf2), its pruned INT8 ConvRot diffusion model, 32B INT8 ConvRot text encoder and FP16 VAE file. The model-specific conditioning node generates the inputs. The sampler uses Euler, simple scheduling, CFG 1, six steps and seed 910311. The nominal image is 2048 × 2048. Check the [source record](minimax-h3-off.json) for the complete prompt and pinned workflow.

In a scratch copy of the evidence package, use a ComfyUI environment with ReportLab and pypdf. Define V2 as the path to that copy's v2 directory, set PYTHONPATH as in the [study instructions](../README.md#reproduce) and leave the backend checkout as the current directory. The model fetch requires approximately 49.3 GB. The timing script generates the control first and reuses the same sampled latent for both decoder settings. The comparison script uses the published claim on that control if the JSON file is present. Its six crop coordinates match the Krea protocol. The two blind scripts compare each edited output with its own original record, never with a model name inferred from the image.

```sh
python "$V2/models/fetch_models.py" MiniMax-H3-Image
python -B "$V2/models/h3-timing/benchmark_h3.py" "$PWD"
python "$V2/scripts/model_pair.py" minimax-h3
python "$V2/scripts/jpeg_crops.py" minimax-h3
(cd "$V2/blind" && python evaluate.py models --model minimax-h3 && python evaluate_minimax_h3_extra.py && python evaluate_h3_holdout.py)
```

Save reports outside the original evidence checkout. Differences in hardware or dependency versions can change the generated control.


## Final decoder retest

The [saved-latent benchmark](benchmark_saved.py) reruns only the VAE, with a pinned latent file and the matching unmarked reference. Run `python -B "$V2/models/benchmark_saved.py" krea2 "$PWD"` from the backend checkout after setting up a scratch copy. For H3 use the minimax-h3 argument with the authorized local sample and reference files. The supplied SHA-256 values identify the exact benchmark inputs. If a new sampling run differs, the pinned replay stops. The generation benchmarks above can still test a new matched pair.
