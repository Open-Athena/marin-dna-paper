import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from outputs import META, TEST_SHA, release

kind = os.environ["RATE_KIND"]
model, batch, width = {"evo1b": ("evo2_1b_base", 16, 1920), "evo7b": ("evo2_7b", 8, 4096)}[kind]
source = release(Path("test.parquet"))
pq.write_table(source.select(META), "variants.parquet")
args = [
    sys.executable,
    str(Path(__file__).with_name("score_evo2.py")),
    "--model",
    model,
    "--checkpoint",
    model + ".pt",
    "--variants",
    "variants.parquet",
    "--reference",
    "genome.fa.gz",
    "--batch-size",
    str(batch),
    "--embeddings",
    "--timings",
    ".",
    "--output",
    "scores.parquet",
]
with Path("score.log").open("w") as log:
    result = subprocess.run(args, stdout=log, stderr=subprocess.STDOUT)
if result.returncode:
    print(Path("score.log").read_text(errors="replace")[-3500:], flush=True)
    result.check_returncode()
scores = pq.read_table("scores.parquet")
pd.testing.assert_frame_equal(
    source.select(META).to_pandas(),
    scores.select(META).to_pandas(),
    check_dtype=False,
    check_categorical=False,
)
for col in ["llr", "minus_llr", "abs_llr", "next_token_jsd_mean"]:
    for suffix in ["", "_fwd", "_rev"]:
        assert np.isfinite(scores[col + suffix].to_numpy()).all()
for col in ["emb_ref", "emb_alt"]:
    for chunk in scores[col].chunks:
        assert not chunk.null_count and (chunk.value_lengths().to_numpy() == width).all()
        v = chunk.flatten().to_numpy()
        assert v.dtype == np.float32 and np.isfinite(v).all()
parts = [json.loads(Path("strand-" + s + ".json").read_text()) for s in "+-"]
n = source.num_rows
assert all(sum(b[0] for b in p["batches"]) == n for p in parts)
seconds = sum(p["seconds"] for p in parts)
summary = {
    "model": model,
    "n_variants": n,
    "gpu_count": 1,
    "gpu": torch.cuda.get_device_name(0),
    "variant_dataset_sha256": TEST_SHA,
    "context_tokens": 8192,
    "batch_size": batch,
    "warmup_batches_per_strand": 1,
    "both_strands_seconds": seconds,
    "variants_per_hour": 3600 * n / seconds,
    "variants_per_h100_hour": 3600 * n / seconds,
    "torch": torch.__version__,
    "cuda": torch.version.cuda,
    "worker_scoring_command": args,
    "weight_spec": json.loads(Path(__file__).with_name("models.json").read_text())[kind],
}
Path("benchmark.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary), flush=True)
