#!/usr/bin/env bash
set -euo pipefail

if [[ $# == 0 || $1 == --help || $1 == -h ]]; then
    echo "Usage: $0 MODEL_DIRECTORY [infernix-serve options]"
    echo "Serves Qwen4-35B-A3B with NVFP4 experts on one RTX 5090 at 127.0.0.1:8503."
    if [[ $# == 0 ]]; then exit 2; fi
    exit 0
fi

repo_dir=$(cd -- "$(dirname -- "$0")/.." && pwd)
model_dir=$1
shift
binary=${INFERNIX_SERVE_BIN:-"$repo_dir/build/rtx5090/apps/infernix-serve"}
model="$model_dir/Qwen4-35B-A3B-NVFP4-FastQ-RHT16-Infernix.infernix"
table="$model_dir/Qwen4-35B-A3B-NVFP4-Infernix.infernix.ngram"
if [[ ! -x $binary ]]; then
    echo "Build infernix-serve with the rtx5090 CMake preset first." >&2
    exit 1
fi
for artifact in "$model" "$table"; do
    if [[ ! -s $artifact ]]; then
        echo "Missing model file: $artifact" >&2
        exit 1
    fi
done

# Store routed experts once in VRAM. The n-gram rows are read from a host-side volume.
export INFERNIX_EXPERTS_ON_GPU=${INFERNIX_EXPERTS_ON_GPU:-1}
exec "$binary" "$model" \
    --ngram-volume "$table" --ngram-residency volume \
    --expert-a4-activations --spec mtp --draft-tokens auto \
    --vision --reasoning-effort high --tolerant-tool-calls \
    --kv-dtype int8 --max-context 262144 --kv-capacity 262144 \
    --max-concurrency 1 --prefill-chunk 1024 --vram-headroom-mib 1536 --host-context-mib 4096 \
    --host 127.0.0.1 --port 8503 --model-id Qwen4-35B-A3B "$@"
