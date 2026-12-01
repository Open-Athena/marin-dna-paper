import json

import pandas as pd
import pytest

from .prepare import KEY
from .summarize import load_scores, tpu_parquet


def test_tpu_log_requires_both_strands_and_accepts_replayed_lines(tmp_path):
    key = ["10", 17, "A", "C"]
    panel = pd.MultiIndex.from_tuples([tuple(key)], names=KEY)
    run = "S5_RUN " + json.dumps({"device": "TPU", "seconds": 1})
    fwd = "S5_ROW " + json.dumps(key + ["+", 1.0])
    rev = "S5_ROW " + json.dumps(key + ["-", -3.0])
    log = tmp_path / "iris.log"
    log.write_text("\n".join([fwd, run]))
    with pytest.raises(ValueError):
        tpu_parquet(log, tmp_path, panel)
    log.write_text("\n".join([fwd, rev, fwd, run, run]))
    tpu_parquet(log, tmp_path, panel)
    path = tmp_path / "marin-tpu-bf16.parquet"
    assert load_scores(path, panel).tolist() == [1.0]
    frame = pd.read_parquet(path)
    frame["llr_fwd"] = float("nan")
    frame.to_parquet(path)
    with pytest.raises(ValueError, match="Nonfinite"):
        load_scores(path, panel)
