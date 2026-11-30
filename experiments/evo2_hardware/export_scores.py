"""Verify archived artifacts and export the eight-variant paper comparison on CPU."""

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits

from experiments.artifacts import cached
from experiments.probes import probe_probabilities

HERE = Path(__file__).resolve().parent
KEY = ["chrom", "pos", "ref", "alt"]
META = ["subset", "label", "match_group"]
EMBEDDINGS = ["emb_ref", "emb_alt"]
SCALARS = ["minus_llr", "minus_llr_fwd", "minus_llr_rev", "next_token_jsd_mean"]


def export_scores(cache: Path, output_path: Path, fetch: bool, *, gb200=None, h100=None):
    new_scores = {"gb200": gb200, "h100": h100}
    cache.mkdir(parents=True, exist_ok=True)
    sources = json.loads((HERE / "sources.json").read_text())
    for filename, spec in sources["export_inputs"].items():
        if new_scores.get(Path(filename).stem) is None:
            cached(cache / filename, spec, fetch)

    release = pd.read_parquet(cache / "train.parquet", columns=KEY + META).head(8)
    release = release.set_index(KEY)
    audit = pd.read_csv(
        HERE / "runs/gb200/eight-variants.tsv", sep="\t", dtype={"chrom": str}
    ).set_index(KEY)
    pd.testing.assert_index_equal(release.index, audit.index)
    if len(release) != 8 or not release.index.is_unique or release.label.any():
        raise ValueError("Expected the first eight distinct, negative development examples")
    batch = next(pq.ParquetFile(cache / "gh200.parquet").iter_batches(batch_size=8))
    reference = batch.to_pandas().set_index(KEY)
    pd.testing.assert_index_equal(release.index, reference.index)
    # The exact original frozen classifier was verified against its published digest above.
    models = joblib.load(cache / "classifiers.joblib")
    tables = []
    for gpu in ["gh200", "gb200", "h100"]:
        frame = (
            reference
            if gpu == "gh200"
            else pd.read_parquet(new_scores[gpu] or cache / f"{gpu}.parquet").set_index(KEY)
        )
        pd.testing.assert_index_equal(frame.index.sort_values(), release.index.sort_values())
        frame = frame.loc[release.index]
        pd.testing.assert_frame_equal(frame[META], release, check_dtype=False)
        out = frame[META + SCALARS].copy()
        out["forward_sha256"] = audit.forward_sha256
        out["probe_probability"] = probe_probabilities(frame, models)
        for column in EMBEDDINGS:
            a, b = np.stack(frame[column]), np.stack(reference[column])
            if a.shape != (8, 8192) or a.dtype != np.float32 or not np.isfinite(a).all():
                raise ValueError(f"Invalid {gpu} {column}")
            if gpu == "h100" and h100 is None:
                np.testing.assert_array_equal(a, b)
            cosine = np.einsum("ij,ij->i", a, b) / (
                np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
            )
            out[column + "_cosine_vs_gh200"] = cosine.astype(np.float64)
        if gpu == "h100" and h100 is None:
            pd.testing.assert_frame_equal(
                frame.drop(columns=EMBEDDINGS), reference.drop(columns=EMBEDDINGS), check_exact=True
            )
        if gpu != "gh200":
            baseline = tables[0].set_index(KEY)
            observed = {
                "max_abs_llr": (out.minus_llr - reference.minus_llr).abs().max(),
                "min_llr_correlation": out.minus_llr.corr(reference.minus_llr),
                "min_embedding_cosine": out[["emb_ref_cosine_vs_gh200", "emb_alt_cosine_vs_gh200"]]
                .min()
                .min(),
                "max_abs_probe_probability": (out.probe_probability - baseline.probe_probability)
                .abs()
                .max(),
            }
            report = json.loads((HERE / f"runs/{gpu}/{gpu}-vs-gh200.json").read_text())
            if new_scores[gpu] is None:
                for name, value in observed.items():
                    np.testing.assert_allclose(value, report["observed"][name], rtol=0, atol=1e-6)
            else:
                passed = all(
                    observed[name] >= limit if name.startswith("min_") else observed[name] <= limit
                    for name, limit in report["thresholds"].items()
                )
                print(json.dumps({"gpu": gpu, "passed": bool(passed), "observed": observed}))

        out = out.reset_index()
        out.insert(0, "gpu", gpu)
        tables.append(out)

    output = pd.concat(tables, ignore_index=True)
    output.to_csv(output_path, index=False, lineterminator="\n")
    digest = hashlib.sha256(output_path.read_bytes()).hexdigest()
    print(f"{digest}  {output_path} ({len(output)} rows)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Compare fresh hardware measurements with the archived GH200 reference."
    )
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--gb200", type=Path, required=True)
    parser.add_argument("--h100", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        export_scores(args.cache, args.output, False, gb200=args.gb200, h100=args.h100)
