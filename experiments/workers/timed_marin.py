"""Measure complete paired-strand scoring of the reserved test set on one H100."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import platform
import time
from pathlib import Path

import datasets
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import transformers
from benchmark_embeddings import (
    _autocast_context,
    _EmbeddingBundleModule,
    _parity_check,
)
from benchmark_llr import _quantize_model
from marin_dna.pipelines.evals.inference_benchmark import (
    VARIANT_KEY_COLUMNS,
    PreparedHarnessLlr,
    aggregate_harness_llr,
    prepare_harness_llr,
)
from sklearn.metrics import average_precision_score
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_REVISION = "c0676b2012b8b9c526deb26ff517f6b92b6d375d"
DATASET_ID = "marin-dna/evals_mendelian_traits_harness_255"
DATASET_REVISION = "7b92f047f9a36f90e9ac47886afa2a99264ee35c"
BYTES_PER_GIB = 1024**3


def _run_rows(
    wrapped: nn.Module,
    prepared: PreparedHarnessLlr,
    row_indices: np.ndarray,
    *,
    batch_size: int,
    repetitions: int,
    num_workers: int,
    prefetch_factor: int,
) -> tuple[np.ndarray, float, tuple[float, ...]]:
    pad_n = (batch_size - len(row_indices) % batch_size) % batch_size
    padded_indices = (
        np.concatenate([row_indices, np.repeat(row_indices[-1], pad_n)]) if pad_n > 0 else row_indices
    )
    index_tensor = torch.from_numpy(padded_indices)
    loader = DataLoader(
        TensorDataset(
            prepared.input_ids[index_tensor],
            prepared.alt_token_id[index_tensor],
        ),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=num_workers > 0,
        prefetch_factor=prefetch_factor if num_workers > 0 else None,
    )
    assert len(loader) > 0

    warm_input_ids, warm_alt = next(iter(loader))
    warm_input_ids = warm_input_ids.cuda(non_blocking=True)
    warm_alt = warm_alt.cuda(non_blocking=True)
    torch.cuda.synchronize()
    warm_start = time.perf_counter()
    with torch.inference_mode(), _autocast_context():
        warm_output = wrapped(warm_input_ids, warm_alt)
    torch.cuda.synchronize()
    warmup_seconds = time.perf_counter() - warm_start
    assert warm_output.ndim == 2 and warm_output.shape[0] == batch_size
    assert warm_output.shape[1] > 2

    repeat_seconds: list[float] = []
    last_output: np.ndarray | None = None
    for _ in range(repetitions):
        chunks: list[np.ndarray] = []
        torch.cuda.synchronize()
        wall_start = time.time()
        start = time.perf_counter()
        with torch.inference_mode(), _autocast_context():
            for batch_input_ids, batch_alt in loader:
                batch_input_ids = batch_input_ids.cuda(non_blocking=True)
                batch_alt = batch_alt.cuda(non_blocking=True)
                output = wrapped(batch_input_ids, batch_alt)
                chunks.append(output.float().cpu().numpy())
        combined = np.concatenate(chunks, axis=0)[: len(row_indices)]
        torch.cuda.synchronize()
        repeat_seconds.append(time.perf_counter() - start)
        wall_end = time.time()
        interval = dict(
            strand=str(prepared.metadata.iloc[row_indices[0]]["strand"]),
            repetition=len(repeat_seconds),
            start_epoch=wall_start,
            end_epoch=wall_end,
            measured_seconds=repeat_seconds[-1],
        )
        if "TIMED_SEGMENT" in os.environ:
            with (Path(os.environ["TIMED_SEGMENT"]) / "intervals.jsonl").open("a") as handle:
                handle.write(json.dumps(interval) + "\n")
        assert combined.shape == (len(row_indices), warm_output.shape[1])
        assert np.isfinite(combined).all()
        last_output = combined
    assert last_output is not None
    return last_output, warmup_seconds, tuple(repeat_seconds)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("precision", choices=["bf16", "fp8"])
    parser.add_argument("out_dir", type=Path)
    args = parser.parse_args()
    fp8 = args.precision == "fp8"
    quantization = "te-fp8-delayed" if fp8 else "none"
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    torch._dynamo.config.recompile_limit = 64

    tokenizer = AutoTokenizer.from_pretrained("ckpt")
    harness = pd.read_parquet("harness.parquet")
    expected_count = 9490
    if os.getenv("S5_PANEL"):
        panel = pd.read_csv(Path(__file__).with_name("panel100.csv"), dtype={"chrom": str})
        keys = VARIANT_KEY_COLUMNS + ["subset", "match_group", "target"]
        harness = panel.rename(columns={"label": "target"})[keys].merge(
            harness, on=keys, how="left", validate="one_to_many", sort=False
        )
        expected_count = len(panel)
    prepared = prepare_harness_llr(harness, tokenizer, subset=None)
    model = AutoModelForCausalLM.from_pretrained(
        "ckpt",
        dtype=torch.bfloat16,
        trust_remote_code=True,
    ).cuda()
    model.eval()
    (
        model,
        quantization_seconds,
        quantized_linear_count,
        fused_mlp_count,
        fused_qkv_count,
    ) = _quantize_model(
        model,
        quantization,
        te_amax_history_len=1,
        te_amax_compute_algo="most_recent",
        te_fp8_model_init=False,
        te_fused_mlp=fp8,
        te_fused_qkv=fp8,
    )
    parity = _parity_check(model, prepared)
    assert parity["max_abs_score_delta"] <= 1e-6, parity

    wrapped: nn.Module = _EmbeddingBundleModule(model, prepared).cuda().eval()
    wrapped = torch.compile(wrapped, mode="default")

    plus_indices = np.flatnonzero(prepared.metadata["strand"].to_numpy() == "+")
    minus_indices = np.flatnonzero(prepared.metadata["strand"].to_numpy() == "-")
    plus_keys = prepared.metadata.iloc[plus_indices][VARIANT_KEY_COLUMNS].reset_index(drop=True)
    minus_keys = prepared.metadata.iloc[minus_indices][VARIANT_KEY_COLUMNS].reset_index(drop=True)
    assert plus_keys.equals(minus_keys), "FWD/RC variant order differs"

    torch.cuda.reset_peak_memory_stats()
    plus_output, plus_warmup, plus_seconds = _run_rows(
        wrapped,
        prepared,
        plus_indices,
        batch_size=128,
        repetitions=3,
        num_workers=4,
        prefetch_factor=2,
    )
    minus_output, minus_warmup, minus_seconds = _run_rows(
        wrapped,
        prepared,
        minus_indices,
        batch_size=128,
        repetitions=3,
        num_workers=4,
        prefetch_factor=2,
    )
    repeat_seconds = tuple(plus + minus for plus, minus in zip(plus_seconds, minus_seconds, strict=True))
    median_seconds = float(np.median(repeat_seconds))

    row_indices = np.concatenate([plus_indices, minus_indices])
    row_llr = np.concatenate([plus_output[:, 0], minus_output[:, 0]])
    scores = aggregate_harness_llr(prepared, row_indices, row_llr)
    auprc = float(average_precision_score(scores["target"].astype(int), scores["minus_llr_avg"]))
    averaged_embeddings = 0.5 * (plus_output[:, 2:] + minus_output[:, 2:])
    assert averaged_embeddings.shape[0] == len(scores)
    assert averaged_embeddings.shape[1] % 2 == 0
    embedding_checksum = float(averaged_embeddings.astype(np.float64).sum())

    n_variants = len(scores)
    assert n_variants == expected_count and averaged_embeddings.shape == (expected_count, 3840)
    assert scores[VARIANT_KEY_COLUMNS].equals(plus_keys)
    assert np.isfinite(averaged_embeddings).all()
    scores["jsd_avg"] = (plus_output[:, 1] + minus_output[:, 1]) * 0.5
    scores["emb_ref"] = list(averaged_embeddings[:, :1920])
    scores["emb_alt"] = list(averaged_embeddings[:, 1920:])
    scores.to_parquet("scores.parquet", index=False)
    variants_per_second = n_variants / median_seconds
    seconds_per_million = 1_000_000 / variants_per_second
    properties = torch.cuda.get_device_properties(0)
    summary = {
        "model": "marin-dna/marin-dna-exp135-m5.1",
        "model_revision": MODEL_REVISION,
        "dataset": DATASET_ID,
        "dataset_revision": DATASET_REVISION,
        "subset": "all",
        "n_variants": n_variants,
        "n_strand_rows": len(prepared.metadata),
        "batch_size": 128,
        "num_workers": 4,
        "prefetch_factor": 2,
        "torch_compile": True,
        "compile_mode": "default",
        "dynamo_recompile_limit": 64,
        "quantization": quantization,
        "te_amax_history_len": 1,
        "te_amax_compute_algo": "most_recent",
        "te_fused_mlp": fp8,
        "fused_mlp_count": fused_mlp_count,
        "te_fused_qkv": fp8,
        "fused_qkv_count": fused_qkv_count,
        "quantization_seconds": quantization_seconds,
        "quantized_linear_count": quantized_linear_count,
        "output_contract": "llr+jsd+ref_embedding+alt_embedding; FWD+RC",
        "per_strand_output_width": int(plus_output.shape[1]),
        "fwd_rc_averaged_embedding_width": int(averaged_embeddings.shape[1]),
        "embedding_checksum": embedding_checksum,
        "warmup_seconds": plus_warmup + minus_warmup,
        "repeat_seconds": repeat_seconds,
        "median_seconds": median_seconds,
        "variants_per_second": variants_per_second,
        "variants_per_hour": variants_per_second * 3600,
        "seconds_per_million": seconds_per_million,
        "peak_vram_allocated_gib": torch.cuda.max_memory_allocated() / BYTES_PER_GIB,
        "peak_vram_reserved_gib": torch.cuda.max_memory_reserved() / BYTES_PER_GIB,
        "auprc": auprc,
        "parity": parity,
        "gpu": properties.name,
        "gpu_total_memory_gib": properties.total_memory / BYTES_PER_GIB,
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "transformer_engine": (
            importlib.metadata.version("transformer-engine") if quantization.startswith("te-") else None
        ),
        "transformers": transformers.__version__,
        "datasets": datasets.__version__,
        "platform": platform.platform(),
    }
    summary.update(
        split="test",
        subset="all",
        gpu_count=1,
        context_tokens=256,
        variants_per_h100_hour=3600 * variants_per_second,
        variant_dataset_sha256=json.loads(Path("preflight.json").read_text())["source_sha256"],
        harness_sha256=json.loads(Path("preflight.json").read_text())["harness_sha256"],
        forward_seconds=plus_seconds,
        reverse_seconds=minus_seconds,
    )
    if quantization == "te-fp8-delayed":
        assert quantized_linear_count > 0 and fused_mlp_count > 0 and fused_qkv_count > 0
    (out_dir / "benchmark.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
