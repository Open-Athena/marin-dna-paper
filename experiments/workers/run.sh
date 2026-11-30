#!/usr/bin/env bash
# Iris stages this directory, including the pinned upstream scorer, as the job workspace.
set -euo pipefail
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false PIP_CONSTRAINT=""
export RATE_WORKSPACE="$PWD"
cd "$(mktemp -d)"
python3 - <<'PY'
import os
import platform
import torch

kind = os.environ["RATE_KIND"]
gpu, count = ("GB200", 1) if kind == "gb200" else ("H100", {"h100": 2, "evo40b": 8}.get(kind, 1))
assert platform.machine() == ("aarch64" if kind == "gb200" else "x86_64")
assert torch.cuda.device_count() == count
assert all(gpu in torch.cuda.get_device_name(i) for i in range(count))
PY
python3 "$RATE_WORKSPACE/fetch.py"
case "$RATE_KIND" in
    bf16|fp8|paired)
        exec bash "$RATE_WORKSPACE/marin.sh"
        ;;
esac

python3 -m pip --disable-pip-version-check install --target "$PWD/runtime-site" \
    --no-index --no-deps --ignore-installed wheels/*.whl > install.log
tar -xzf scorer.tar.gz
export PYTHONPATH="$PWD/src:$PWD/runtime-site"
touch -r genome.fa.gz genome.fa.gz.fai genome.fa.gz.gzi
python3 -m pip freeze > environment.txt
case "$RATE_KIND" in
    evo1b|evo7b)
        python3 "$RATE_WORKSPACE/timed_evo.py"
        python3 "$RATE_WORKSPACE/finish.py"
        ;;
    evo40b)
        python3 "$RATE_WORKSPACE/weights_40b.py"
        python3 "$RATE_WORKSPACE/sharded.py"
        ;;
    h100|gb200)
        python3 "$RATE_WORKSPACE/weights_40b.py"
        python3 "$RATE_WORKSPACE/hardware.py"
        ;;
esac
