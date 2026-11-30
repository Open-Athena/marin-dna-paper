"""Repeat the nested chromosome-held-out development fit on archived embeddings."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, GroupKFold, LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from figure_inputs import KEY, validate_variants
from metrics import per_chrom_ap_table


def fit_subset(rows, jobs):
    ref = np.stack(rows.emb_ref).astype(np.float32)
    alt = np.stack(rows.emb_alt).astype(np.float32)
    features = np.concatenate([ref, alt - ref], axis=1)
    chrom = rows.chrom.to_numpy()
    labels = rows.label.to_numpy(dtype=int)
    result = np.full(len(rows), np.nan)
    for train, held in LeaveOneGroupOut().split(features, labels, chrom):
        fold = GridSearchCV(
            make_pipeline(StandardScaler(), LogisticRegression(l1_ratio=0., max_iter=2000)),
            {"logisticregression__C": np.logspace(-12, 4, 17)},
            scoring="average_precision", cv=GroupKFold(min(5, len(set(chrom[train])))),
            n_jobs=jobs, error_score="raise",
        )
        fold.fit(features[train], labels[train], groups=chrom[train])
        result[held] = fold.predict_proba(features[held])[:, 1]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scores", type=Path)
    parser.add_argument("predictions", type=Path, help="Archived out-of-fold probabilities")
    parser.add_argument("--release", type=Path, required=True, help="Pinned Mendelian train.parquet")
    parser.add_argument("--subset", help="Refit just this consequence class")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if hashlib.sha256(args.release.read_bytes()).hexdigest() != "919abf532debd9f5e339b94cd4eef9868cbfa92dbe4fc57a0b1398da481f469f":
        raise ValueError("Expected the pinned Mendelian development release")
    ref = pd.read_parquet(args.release, columns=KEY + ["label", "subset", "match_group"])
    frame = pd.read_parquet(args.scores)
    validate_variants(frame, "mendelian_traits", ref)
    archived = pd.read_parquet(args.predictions)
    validate_variants(archived, "mendelian_traits", ref)
    frame = frame.merge(archived[KEY + ["probe_score"]], on=KEY, validate="one_to_one")
    if args.subset:
        frame = frame[frame.subset == args.subset].copy()
        if frame.empty:
            parser.error("Unknown subset")
    probabilities = pd.Series(np.nan, index=frame.index)
    with threadpool_limits(limits=1):
        for name, rows in frame.groupby("subset"):
            if len(rows) >= 300 and rows.chrom.nunique() >= 3 and rows.label.nunique() == 2:
                probabilities.loc[rows.index] = fit_subset(rows, args.jobs)
                print(f"Refitted {name} ({len(rows)} variants)", flush=True)
    frame["refit_score"] = probabilities
    np.testing.assert_array_equal(frame.refit_score.isna(), frame.probe_score.isna())
    metrics = per_chrom_ap_table(frame, ["probe_score", "refit_score"])
    if args.subset:
        metrics = metrics[metrics.subset == args.subset]
    print(metrics.pivot(index="subset", columns="score_type", values=["value", "se"]).to_string())
    print(f"Maximum absolute probability difference: {(probabilities - frame.probe_score).abs().max():.8g}")
    frame.drop(columns=["emb_ref", "emb_alt", "refit_score"]).assign(probe_score=probabilities).to_parquet(
        args.output, index=False)


if __name__ == "__main__":
    main()
