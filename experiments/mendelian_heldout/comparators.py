"""Produce reserved-test zero-shot comparator results from pinned variant scores."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.artifacts import cached
from experiments.mendelian_heldout.mendelian_holdout import HEADLINE, VARIANT_KEY
from experiments.mendelian_heldout.mendelian_holdout_metrics import pooled_results
from src.metrics import MACRO_AVG_SUBSET

HERE = Path(__file__).resolve().parent


def align(release, scores, model):
    if model == "GPN-Star-M":
        scores = scores.loc[scores.split == "test"].assign(score=lambda x: -x.llr_calibrated)
    elif model == "AlphaGenome":
        from experiments.mendelian_heldout.alphagenome import track_columns
        tracks = scores[track_columns(scores.columns)]
        if not np.isfinite(tracks).all().all():
            raise ValueError("Incomplete AlphaGenome tracks")
        scores = scores.assign(score=tracks.max(axis=1))
    else:
        raise ValueError(f"Unknown comparator {model}")
    aligned = release.merge(scores[VARIANT_KEY + ["score"]], on=VARIANT_KEY, how="outer",
                            validate="one_to_one", indicator=True)
    if not aligned._merge.eq("both").all() or not np.isfinite(aligned.score).all():
        raise ValueError("Scores must cover the exact test alleles")
    return aligned


def export_comparators(release_path, cache, output, fetch):
    release = pd.read_parquet(release_path, columns=VARIANT_KEY + ["subset", "label", "match_group"])
    records = []
    for model, spec in json.loads((HERE / "comparators.json").read_text()).items():
        scores = pd.read_parquet(cached(cache / f"{model}.parquet", spec, fetch))
        if model == "AlphaGenome":
            from experiments.mendelian_heldout.alphagenome import checked_parity, track_columns
            receipt = cached(cache / "AlphaGenome-parity.json", spec["parity"], fetch)
            if set(checked_parity(json.loads(receipt.read_text()))) != set(track_columns(scores.columns)):
                raise ValueError("Test track set differs from parity receipt")
        frame = align(release, scores, model)
        eligible = frame[frame.subset.isin(HEADLINE)]
        if (len(frame), len(eligible), eligible.label.sum()) != (9490, 9480, 948):
            raise ValueError("Unexpected reserved-test cohort")
        rng = np.random.default_rng(0)
        points, samples = [], []
        for subset in HEADLINE:
            rows = eligible[eligible.subset == subset]
            point, bootstrap = pooled_results(rows, rows[["score"]].to_numpy(), rng, 1000)
            points.append(point[0])
            samples.append(bootstrap[:, 0])
            records.append((model, subset, len(rows), rows.label.sum(), point[0], samples[-1].std(ddof=1)))
        records.append((model, MACRO_AVG_SUBSET, len(eligible), eligible.label.sum(),
                        np.mean(points), np.mean(samples, axis=0).std(ddof=1)))
    pd.DataFrame(records, columns=["model", "subset", "n", "n_positives", "value", "se"]).assign(
        split="test").to_csv(output, index=False)
