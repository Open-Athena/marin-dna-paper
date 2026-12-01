#!/usr/bin/env bash
set -euo pipefail
target=h100
if [[ -n "${S5_BLACKWELL:-}" ]]; then target=gb200; fi
for precision in bf16 fp8; do
    name="marin-$target-$precision"
    "$env_python" "$RATE_WORKSPACE/timed_marin.py" "$precision" "$name"
    PYTHONPATH="$PWD/storage-site:$PYTHONPATH:$RATE_WORKSPACE" "$env_python" - "$name" <<'PY'
from pathlib import Path
import sys
from outputs import publish

name = sys.argv[1]
publish(Path("scores.parquet"), name + ".parquet")
publish(Path(name) / "benchmark.json", name + ".json")
publish(Path("environment.txt"), name + "-environment.txt")
PY
done
