import json
import os
import subprocess
import sys
from textwrap import dedent
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from pyfaidx import Fasta

pytest.importorskip("torch", reason="the Evo worker tests use PyTorch")
from experiments.workers import score_evo2


@pytest.mark.parametrize("timed", [False, True])
def test_score_worker(tmp_path, timed):
    # Put a CPU model on the worker's package search path, as the wheelhouse is on Iris.
    (tmp_path / "evo2.py").write_text(
        dedent("""\
        from types import SimpleNamespace
        import torch

        class Evo2:
            def __init__(self, name, local_path):
                assert (name, local_path) == ("test-model", "local.pt")
                self.tokenizer = SimpleNamespace(tokenize=lambda s: ["ACGT".index(b) for b in s])
                self.model = torch.nn.Sequential()
                self.model.add_module("norm", torch.nn.Linear(1, 1))
                torch.cuda.synchronize = lambda device: None
                torch.cuda.max_memory_allocated = lambda device: 0

            def __call__(self, ids, **kwargs):
                with open("calls.txt", "a") as log:
                    print(len(ids), file=log)
                logits = torch.arange(4, dtype=torch.float32).expand(*ids.shape, 4)
                return (logits,), {"norm": ids.float().unsqueeze(-1)}
        """)
    )
    (tmp_path / "reference.fa").write_text(">1\nAAACGTACGTAA\n")
    variants = pd.DataFrame({"chrom": [1, 1], "pos": [4, 5], "ref": ["C", "G"], "alt": ["T", "C"]})
    variants.to_parquet(tmp_path / "variants.parquet", index=False)
    args = [
        sys.executable,
        score_evo2.__file__,
        "--variants",
        "variants.parquet",
        "--reference",
        "reference.fa",
        "--model",
        "test-model",
        "--checkpoint",
        "local.pt",
        "--batch-size",
        "1",
        "--window-size",
        "4",
        "--embeddings",
        "--output",
        "scores.parquet",
    ]
    if timed:
        args += ["--timings", "."]
    pythonpath = os.pathsep.join(filter(None, [str(tmp_path), os.getenv("PYTHONPATH")]))
    subprocess.run(args, cwd=tmp_path, env={**os.environ, "PYTHONPATH": pythonpath}, check=True)
    result = pd.read_parquet(tmp_path / "scores.parquet")
    pd.testing.assert_frame_equal(result[variants.columns], variants)
    assert (tmp_path / "calls.txt").read_text().splitlines() == ["2"] * (6 if timed else 4)
    np.testing.assert_allclose(result["llr_fwd"], [2, -1], atol=1e-6)
    np.testing.assert_allclose(result["llr_rev"], [-2, 1], atol=1e-6)
    np.testing.assert_allclose(result[["llr", "next_token_jsd_mean"]], 0, atol=1e-7)
    for field in ("emb_ref", "emb_alt"):
        embeddings = np.stack(result[field])
        assert embeddings.dtype == np.float32
        np.testing.assert_array_equal(embeddings, [[1.5], [1.5]])
    for strand in "+-":
        path = tmp_path / f"strand-{strand}.json"
        assert path.exists() == timed
        if timed:
            record = json.loads(path.read_text())
            assert [n for n, _ in record["batches"]] == [1, 1]
            assert record["seconds"] >= 0 and record["warmup_seconds"] >= 0


def test_window_and_position(tmp_path):
    fasta = tmp_path / "reference.fa"
    fasta.write_text(">1\ncrtg\n")
    with Fasta(str(fasta)) as reference:
        assert score_evo2._get_variant_window(reference, "1", 1, "C", "A", 4, "-") == ("RGNN", 1, "T")
        fractional = pd.DataFrame({"chrom": [1], "pos": [1.5], "ref": ["C"], "alt": ["A"]})
        tokenizer = SimpleNamespace(tokenize=lambda sequence: list(map(ord, sequence)))
        with pytest.raises(TypeError, match="integer position"):
            score_evo2._build_token_arrays(fractional, reference, tokenizer, 4, "+")


def test_reject_output_alias_before_loading_model(monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "score",
            "--variants",
            "input",
            "--output",
            "input",
            "--model",
            "test",
            "--reference",
            "reference.fa",
            "--checkpoint",
            "weights.pt",
            "--batch-size",
            "1",
        ],
    )
    with pytest.raises(SystemExit):
        score_evo2.main()
