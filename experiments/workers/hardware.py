"""Score the eight development variants used for the hardware comparison."""

import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
from outputs import META, publish

kind = os.environ["RATE_KIND"]
if os.getenv("S5_PANEL"):
    panel = pd.read_csv(Path(__file__).with_name("panel100.csv"), dtype={"chrom": str})[META]
    out = Path(f"evo-{kind}.parquet")
else:
    panel = pd.read_parquet("development/train.parquet", columns=META).head(8)
    assert len(panel) == 8 and not panel.label.any()
    out = Path(f"{kind}-eight.parquet")
panel.to_parquet("variants.parquet", index=False)
subprocess.run(
    [
        sys.executable,
        str(Path(__file__).with_name("score_evo2.py")),
        "--model",
        "evo2_40b",
        "--checkpoint",
        "evo2_40b.pt",
        "--batch-size",
        "1",
        "--reference",
        "genome.fa.gz",
        "--variants",
        "variants.parquet",
        "--embeddings",
        "--output",
        str(out),
    ],
    check=True,
)
pd.testing.assert_frame_equal(pq.read_table(out, columns=META).to_pandas(), panel.reset_index(drop=True))
publish(out, out.name)
publish(Path("environment.txt"), "environment.txt")
