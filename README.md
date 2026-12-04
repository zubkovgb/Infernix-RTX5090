# Infernix for RTX 5090

This fork runs Qwen4-35B-A3B with NVFP4 experts on a single RTX 5090 under x86-64 Linux. It combines the [Infernix engine](https://github.com/Wallawalla47/Infernix) with the [Qwen4 implementation for GB10](https://github.com/eugene-kamenev/Infernix-dgx-spark-gb10/commit/2c52f07cce8eb4cbc32823cfbdd28bd2c908d945). The RTX preset places routed experts in discrete VRAM and reads n-gram embeddings from a host volume. Speculative decoding uses the model's native MTP head.

## Run Qwen4 on an RTX 5090

Build with CMake 3.28+, Ninja, CUDA 13.4 and the Ubuntu development packages for FFmpeg, libjpeg-turbo and libcurl. For a CUDA toolkit installed outside the default search path, set `CUDACXX` to its `bin/nvcc` and pass `-DCUDAToolkit_ROOT=/path/to/cuda` at configure time.

```bash
cmake --preset rtx5090
cmake --build --preset rtx5090 --parallel 16
```

Download the two files from the [Qwen4 FastQ-RHT16 Infernix release](https://huggingface.co/eugene-kamenev/Qwen4-35B-A3B-NVFP4-FastQ-RHT16-Infernix/tree/deb9d512b63b1ee10494c1d23ac57fb9d96f6c83) into the same directory. Together they occupy 43.3 GB on disk.

```bash
model_dir="${HF_HOME:-$HOME/.cache/huggingface}/Qwen4-35B-A3B-NVFP4-FastQ-RHT16-Infernix"
hf download eugene-kamenev/Qwen4-35B-A3B-NVFP4-FastQ-RHT16-Infernix \
  --revision deb9d512b63b1ee10494c1d23ac57fb9d96f6c83 \
  --include '*.infernix' '*.ngram' --local-dir "$model_dir"

tools/serve_qwen4_5090.sh "$model_dir"
```

The launcher binds to `127.0.0.1:8503` and serves the model ID `Qwen4-35B-A3B`. The GPU profile sets a 262,144-token window, one request at a time and INT8 KV. Larger windows reserve more VRAM. Append `--plan` to print the memory estimate, or pass `--max-context N --kv-capacity N` to size a different window. To run with an on-demand expert cache, set `INFERNIX_EXPERTS_ON_GPU=0`. The executable accepts the native Infernix model and companion n-gram file. ModelOpt safetensors must first be converted.

```bash
curl -fsS http://127.0.0.1:8503/health
curl -fsS http://127.0.0.1:8503/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen4-35B-A3B","messages":[{"role":"user","content":"What is 17 plus 25?"}],"reasoning_effort":"none","temperature":0,"max_tokens":32}'
```

### One-million-token context

To run one request at the full native window on a 32 GB RTX 5090, keep a full copy of the routed expert banks in system RAM and let the GPU expert cache shrink as the INT8 KV pool grows. Use the same model directory and weights as above.

```bash
INFERNIX_EXPERTS_ON_GPU=0 tools/serve_qwen4_5090.sh "$model_dir" \
  --expert-ram-layout full --max-context 1048576 --kv-capacity 1048576
```

A cold 1,047,947-token input returned its verification code in 72.1 seconds. The startup plan budgeted 25.3 GiB of host RAM including the 4 GiB host prefix cache, plus an 8 GiB OS reserve. The full INT8 KV pool takes about 12 GiB of VRAM. See the [RTX 5090 validation results](docs/gb10/20261204-changelog.md) for the resident and offload measurements.

## DGX Spark

The `release` preset retains the GB10 target. The following features, setup and performance figures describe the Spark build.

## Features

- **Native `sm_121a` Execution**: Retuned CUDA kernels (`NVFP4 A4` TMA, `1:1` FP32 Tensor Core accumulation, 24 MiB L2 CTA rasterization) with unified-memory MoE residency and streaming Per-Layer Embedding (PLE) n-gram tables.
- **OpenAI & Anthropic HTTP Server**: `/v1/chat/completions`, `/v1/responses`, `/v1/messages`, and `/v1/decide` with streaming, reasoning controls, tolerant tool-call recovery, and constrained decoding (JSON Schema, regex, GBNF, choice grammars).
- **Multimodal Vision**: Built-in vision encoder support via `--vision`.
- **Speculative Decoding**: Multi-Token Prediction (`--spec mtp`) and n-gram copy drafting.
- **Hybrid Prefix Cache & Quantized KV**: Content-addressed 64-token KV + GDN/conv state snapshots across GPU, host RAM, and disk, with 7 KV cache formats (`bf16`, `fp8`, `int8`, `k8v4`, `nvfp4`, `k4v2`, `vq2`).

## Supported Models

| Model | Architecture | Artifact / Download | Notes |
|---|---|---|---|
| **Qwen3.8-Flash-Next** | `Qwen4ExpForCausalLM` | [eugene-kamenev/Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix-FastQ](https://huggingface.co/eugene-kamenev/Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix-FastQ) | `FastQ-RHT16` (`69.999 GiB`), `--vision`, `--expert-a4-activations`, PLE n-gram volume, MTP. |
| **Qwen4-35B-A3B** | `Qwen4ExpForCausalLM` | [eugene-kamenev/Qwen4-35B-A3B-NVFP4-FastQ-RHT16-Infernix](https://huggingface.co/eugene-kamenev/Qwen4-35B-A3B-NVFP4-FastQ-RHT16-Infernix) | `FastQ-RHT16` (`21.2 GiB`), `--vision`, `--expert-a4-activations`, PLE n-gram volume, MTP. |
| **Inkling 2 Mini** | — | [wallawalla47/Inkling-2-Mini-Infernix](https://huggingface.co/wallawalla47/Inkling-2-Mini-Infernix) | Pre-converted `.infernix` artifact. |
| **Qwen3.5 / Qwen3.6 / Qwen3.8** | `Qwen3_5ForCausalLM`, `Qwen3_5MoeForCausalLM` | [huggingface.co/wallawalla47](https://huggingface.co/wallawalla47) | Dense and MoE checkpoints. |

Other `.infernix` artifacts for **Qwen3.5**, **Qwen3.6**, and **Qwen3.8** can be found at [https://huggingface.co/wallawalla47](https://huggingface.co/wallawalla47).

## Quick Start

### Prerequisites

Ubuntu 24.04 LTS (`aarch64`), CUDA 13.0, GCC 13.3:

```bash
sudo apt-get update && sudo apt-get install -y \
  build-essential cmake ninja-build pkg-config \
  libavformat-dev libavcodec-dev libavutil-dev libswscale-dev \
  libcurl4-openssl-dev
```

### Build

```bash
cmake -B build-native -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=121a
ninja -C build-native -j "$(nproc)" infernix-serve infernix_bench
```

> [`Dockerfile`](Dockerfile) is untested; native host builds are recommended.

### Run

Start the server with any `.infernix` artifact:

```bash
./build-native/apps/infernix-serve /path/to/model.infernix \
  --chat-template tools/chat_templates/qwen3_8.jinja \
  --host 0.0.0.0 --port 8000
```

Or launch the `Qwen3.8-Flash-Next` (`FastQ-RHT16`) or `Qwen4-35B-A3B` (`FastQ-RHT16`) preset via [`tools/run_server.sh`](tools/run_server.sh) or [`tools/run_qwen4_35b.sh`](tools/run_qwen4_35b.sh):

```bash
./tools/run_server.sh fastq
./tools/run_qwen4_35b.sh
```

See [Qwen3.8-Flash-Next Guide](docs/qwen3_8-flash-next.md) and [HTTP Serving](docs/serving.md) for concurrency queueing (`--pending-timeout-ms`, `--max-pending-requests`), PLE cache sizing (`--ngram-cache-mib`), and `INFERNIX_DRAFT_EXPERT_PRUNE`.

## Performance Snapshot (`NVIDIA GB10`)

Measured on `Qwen3.8-Flash-Next` (`FastQ-RHT16`, `int8` KV cache, `68.8 GiB` GPU weights, `~14–16s` startup):

| Benchmark | Result |
|---|---|
| **`llama-benchy` (`pp2048 tg128 @ d0`, `c1 / c2 / c4`)** | `107.2` / `155.1` / `220.0 tok/s` |
| **Greedy decode (`c1`, real prompts, MTP)** | `101.6–122.5 tok/s` (`76.9–82.0%` acceptance) |
| **`262K` NIAH Gate (`2048` needles)** | **PASS (`2048/2048`)** at `163.4–365.6 tok/s` |
| **`tool-eval-bench` (`HC4-W4Dense`)** | **99 / 100** (`68` passed, `0` partial, `1` failed) |

## Documentation

Notice: Correct documentation for DGX Spark is in progress. Join the [Discord channel](https://discord.gg/4c5ZJ8rjtw) if you have a question.


**User Guides**
- [CLI Guide](docs/cli.md)
- [HTTP Serving & API Reference](docs/serving.md)
- [Qwen3.8-Flash-Next Guide](docs/qwen3_8-flash-next.md)
- [Weight Conversion Guide](docs/weight-conversion.md)
- [Perplexity & Quality Evaluation](docs/perplexity.md)

**Engineering & Architecture**
- [Performance Overview](docs/performance.md)
- [GB10 Optimization Roadmap](docs/gb10_roadmap.md)
- [Engine Architecture](docs/maintainer/engine-architecture.md)
- [Numerical Acceptance Policy](docs/maintainer/model-quality.md)
- [Documentation Map](docs/README.md)

## Credits

- **[Infernix](https://github.com/Wallawalla47)** ([Wallawalla47](https://github.com/Wallawalla47)) — base engine, `.infernix` v3 container, hybrid prefix cache, and `Qwen3.8-Flash-Next`
- **[NInfer](https://github.com/Neroued/ninfer)** ([Neroued](https://github.com/Neroued)) — original C++/CUDA engine and artifact architecture
- **[Strata](https://github.com/Niko1221/Strata)** ([Niko1221](https://github.com/Niko1221)) — single-GPU `Qwen3.8-Flash-Next` execution
- [IST-DASLab](https://github.com/IST-DASLab) (`llmq`), HyperQuant, Four Over Six, the Qwen team, and NVIDIA
