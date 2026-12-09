"""Compare Marin and Evo 2 on eight Mendelian variant classes on held-out chromosomes."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from experiments.mendelian_heldout.mendelian_holdout import (
    HEADLINE,
    IDENTITY,
    TEST_SHA256,
    VARIANT_KEY,
    check_digest,
)
from src.metrics import MACRO_AVG_SUBSET

MODELS = ("marin", "evo2_40b")
READOUTS = ("minus_llr_avg", "probe_score")
SIZE_WEIGHTED_SUBSET = "_sample_size_weighted_"


def align_predictions(release: pd.DataFrame, predictions: pd.DataFrame, model: str) -> pd.DataFrame:
    if set(predictions["model"]) != {model} or set(predictions["split"]) != {"test"}:
        raise ValueError(f"Unexpected model or split in predictions for {model}")
    if predictions.duplicated(VARIANT_KEY).any() or release.duplicated(VARIANT_KEY).any():
        raise ValueError("Duplicate variant key")
    rows = release.merge(
        predictions[[*IDENTITY, *READOUTS]],
        how="outer",
        on=IDENTITY,
        validate="one_to_one",
        indicator=True,
    )
    if not rows["_merge"].eq("both").all():
        raise ValueError(f"Prediction keys or subsets differ from the test release for {model}")
    indexed = rows.set_index(VARIANT_KEY)
    values = indexed.loc[indexed["subset"].isin(HEADLINE), list(READOUTS)]
    if not np.isfinite(values.to_numpy()).all():
        raise ValueError(f"Missing or nonfinite headline prediction for {model}")
    return values.rename(columns=lambda col: f"{model}_{col}")


def pooled_results(
    rows: pd.DataFrame, scores: np.ndarray, rng: np.random.Generator, draws: int
) -> tuple[np.ndarray, np.ndarray]:
    labels = rows.label.to_numpy()
    codes, groups = pd.factorize(rows["match_group"], sort=True)
    point = np.array([average_precision_score(labels, col) for col in scores.T])
    bootstrap = np.empty((draws, scores.shape[1]))
    for i in range(draws):
        group_draw = rng.integers(len(groups), size=len(groups))
        weights = np.bincount(group_draw, minlength=len(groups))[codes]
        bootstrap[i] = [average_precision_score(labels, col, sample_weight=weights) for col in scores.T]
    return point, bootstrap


def pooled_summary(eligible, models):
    """Bootstrap intact matched groups within each class, then average each draw."""
    rng = np.random.default_rng(0)
    records, points, samples = [], [], []

    def record(subset, rows, point, sample):
        errors = sample.std(axis=0, ddof=1)
        for model, value, se in zip(models, point, errors, strict=True):
            records.append(dict(model=model, subset=subset, n=len(rows),
                                n_positives=int(rows.label.sum()), value=value, se=se, split="test"))

    for subset in HEADLINE:
        rows = eligible[eligible.subset == subset]
        point, sample = pooled_results(rows, rows[models].to_numpy(), rng, 1000)
        record(subset, rows, point, sample)
        points.append(point)
        samples.append(sample)
    record(MACRO_AVG_SUBSET, eligible, np.mean(points, axis=0), np.mean(samples, axis=0))
    return pd.DataFrame(records)


def summarize(
    readout: str,
    subset: str,
    rows: pd.DataFrame,
    point: np.ndarray,
    bootstrap: np.ndarray,
) -> dict:
    valid = bootstrap[np.isfinite(bootstrap).all(axis=1)]
    if len(valid) < 2:
        raise ValueError(f"Insufficient valid paired draws for {readout}, {subset}")
    delta = valid[:, 0] - valid[:, 1]
    lo, hi = np.quantile(delta, [0.025, 0.975])
    return {
        "split": "test",
        "readout": readout,
        "subset": subset,
        "n": len(rows),
        "n_positives": int(rows.label.sum()),
        "marin": point[0],
        "evo2_40b": point[1],
        "marin_se": valid[:, 0].std(ddof=1),
        "evo2_40b_se": valid[:, 1].std(ddof=1),
        "delta_pp": 100 * (point[0] - point[1]),
        "delta_lower_95_pp": 100 * lo,
        "delta_upper_95_pp": 100 * hi,
        "valid_draws": len(valid),
        "total_draws": len(bootstrap),
    }


def compare(frame: pd.DataFrame, *, draws: int = 1000, seed: int = 0) -> pd.DataFrame:
    """Input rows already match both models on the same eight-class evaluation frame."""
    if set(frame["subset"]) != set(HEADLINE):
        raise ValueError("All eight prespecified headline classes are required")
    if not frame.label.isin([0, 1]).all():
        raise ValueError("Invalid reference labels")
    groups = frame.groupby("match_group")
    if (
        frame["match_group"].isna().any()
        or not groups.size().eq(10).all()
        or not groups.label.sum().eq(1).all()
        or not groups.chrom.nunique().eq(1).all()
        or not groups.subset.nunique().eq(1).all()
    ):
        raise ValueError("Expected intact 1:9 matched groups within each class and chromosome")
    result = []
    for readout in READOUTS:
        # Replay the same stratified draws for both readouts.
        rng = np.random.default_rng(seed)
        points, resamples = [], []
        for subset in HEADLINE:
            rows = frame[frame["subset"] == subset]
            scores = rows[[f"{model}_{readout}" for model in MODELS]].to_numpy()
            if not np.isfinite(scores).all():
                raise ValueError(f"Nonfinite {readout} for {subset}")
            point, sample = pooled_results(rows, scores, rng, draws)
            result.append(summarize(readout, subset, rows, point, sample))
            points.append(point)
            resamples.append(sample)
        # An undefined class invalidates the entire draw for the fixed eight-class macro.
        result.append(
            summarize(
                readout,
                MACRO_AVG_SUBSET,
                frame,
                np.mean(points, axis=0),
                np.mean(resamples, axis=0),
            )
        )
        if readout == "probe_score":
            counts = frame["subset"].value_counts().loc[list(HEADLINE)].to_numpy()
            result.append(summarize(
                readout, SIZE_WEIGHTED_SUBSET, frame,
                np.average(points, weights=counts, axis=0),
                np.average(resamples, weights=counts, axis=0),
            ))
    return pd.DataFrame(result)


def paired_comparison(test_release: Path, predictions: dict[str, pd.DataFrame]) -> pd.DataFrame:
    check_digest(test_release, TEST_SHA256)
    release = pd.read_parquet(test_release, columns=[*IDENTITY, "label", "match_group"])
    reference = release[release["subset"].isin(HEADLINE)].set_index(VARIANT_KEY)
    for model in MODELS:
        values = align_predictions(release, predictions[model], model)
        reference = reference.join(values, validate="one_to_one")
    return compare(reference.reset_index())
