#!/usr/bin/env bash
set -euo pipefail
export TZ=UTC
nvidia-smi --query-gpu=timestamp,uuid,name,pstate,clocks.current.sm,clocks.current.memory,temperature.gpu,power.draw,power.limit,utilization.gpu,utilization.memory,memory.used --format=csv,nounits -l 2 > gpu-telemetry.csv &
gpu_monitor=$!
"$env_python" "$RATE_WORKSPACE/host_telemetry.py" > host-telemetry.jsonl &
host_monitor=$!
trap 'kill "$gpu_monitor" "$host_monitor" 2>/dev/null || true' EXIT
for segment in 01-bf16 02-fp8 03-fp8 04-bf16; do
    mkdir "$segment"
    export TIMED_SEGMENT="$segment" TORCHINDUCTOR_CACHE_DIR="$PWD/$segment/inductor-cache" TRITON_CACHE_DIR="$PWD/$segment/triton-cache" CUDA_CACHE_PATH="$PWD/$segment/cuda-cache"
    "$env_python" "$RATE_WORKSPACE/timed_marin.py" "${segment#*-}" "$segment" 2>&1 | tee "$segment/benchmark.log"
    mv scores.parquet "$segment/scores.parquet"
    cp environment.txt "$segment/environment.txt"
    PYTHONPATH="$PWD/storage-site:$PYTHONPATH" "$env_python" "$RATE_WORKSPACE/publish_control.py" "$segment"
done
kill "$gpu_monitor" "$host_monitor" 2>/dev/null || true
wait "$gpu_monitor" "$host_monitor" 2>/dev/null || true
PYTHONPATH="$PWD/storage-site:$PYTHONPATH" "$env_python" "$RATE_WORKSPACE/publish_control.py"
