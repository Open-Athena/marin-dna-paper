#!/usr/bin/env bash
set -euo pipefail
export UV_HTTP_TIMEOUT=180 UV_HTTP_RETRIES=5 UV_LINK_MODE=copy
project="$(pwd -P)/scripts/issue430/environments/transformer_engine_modern"
unset VIRTUAL_ENV PYTHONHOME
export UV_PROJECT_ENVIRONMENT="$project/.venv"
env_python="$UV_PROJECT_ENVIRONMENT/bin/python"
export CUDA_HOME=/usr/local/cuda
export PATH="$CUDA_HOME/bin:$PWD:$PATH"
export MAX_JOBS=4 NVTE_BUILD_THREADS_PER_JOB=1 NVTE_CUDA_ARCHS=90
export HF_HUB_OFFLINE=1
if [[ -n "${S5_BLACKWELL:-}" ]]; then
    # The archived uv binary is x86-only. The lock also pins the Arm wheels.
    python3 -m pip install --disable-pip-version-check --no-deps --target "$PWD/arm-uv" uv==0.13.6
    export PATH="$PWD/arm-uv/bin:$PATH"
    export NVTE_CUDA_ARCHS=100
fi
uv sync --project "$project" --python "$(command -v python3)" --locked --no-install-package transformer-engine-torch
test -x "$env_python"
"$env_python" -c 'import os,sys; assert sys.prefix==os.environ["UV_PROJECT_ENVIRONMENT"], sys.prefix'
site="$UV_PROJECT_ENVIRONMENT/lib/python3.12/site-packages"
export LD_LIBRARY_PATH="$site/nvidia/cudnn/lib:$site/nvidia/cublas/lib:$site/nvidia/nvjitlink/lib:${LD_LIBRARY_PATH:-}"
export CUDNN_PATH="$site/nvidia/cudnn"
export CPLUS_INCLUDE_PATH="$site/nvidia/cudnn/include:${CPLUS_INCLUDE_PATH:-}"
export PATH="$UV_PROJECT_ENVIRONMENT/bin:$PATH"
export PYTHONPATH="$PWD/src:$PWD/scripts/issue430"
if [[ "$RATE_KIND" != bf16 ]]; then
    uv pip install --python "$env_python" --no-build-isolation --no-deps transformer-engine-torch==2.13.0
    "$env_python" -c 'import torch, transformer_engine.pytorch as te; import transformer_engine; print(torch.__version__,transformer_engine.__version__,flush=True)'
fi
uv pip freeze --python "$env_python" > environment.txt
"$env_python" - <<'PY'
import hashlib,json,torch
from pathlib import Path
assert torch.__version__ == '2.10.0+cu128' and torch.version.cuda == '12.8'
assert hashlib.sha256(Path('harness.parquet').read_bytes()).hexdigest() == json.loads(Path('preflight.json').read_text())['harness_sha256']
PY
uv pip install --python "$env_python" --target "$PWD/storage-site" --no-deps --no-index storage-wheels/*.whl
export env_python
if [[ -n "${S5_PANEL:-}" ]]; then
    exec bash "$RATE_WORKSPACE/panel_marin.sh"
fi
if [[ "$RATE_KIND" == paired ]]; then
    exec bash "$RATE_WORKSPACE/paired.sh"
fi
"$env_python" "$RATE_WORKSPACE/timed_marin.py" "$RATE_KIND" . 2>&1 | tee benchmark.log
PYTHONPATH="$PWD/storage-site:$PYTHONPATH" "$env_python" "$RATE_WORKSPACE/finish.py"
