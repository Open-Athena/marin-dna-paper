"""Rebuild the paired, chromosome-weighted S4 comparison from development alleles."""
import argparse
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

from development_probes import fit_subset
from experiments.artifacts import cached
from figure_inputs import KEY, validate_variants
from metrics import joint_chrom_bootstrap, per_chrom_components

HERE = Path(__file__).resolve().parent
COUNTS = {"missense_variant": 5800, "tss_proximal": 2050}
ARMS = ("upstream_only", "cds_only", "proportional", "balanced")
STEPS = range(1000, 11001, 2000)
IDENTITY = KEY + ["label", "subset", "match_group"]
RELEASE_HASH = "919abf532debd9f5e339b94cd4eef9868cbfa92dbe4fc57a0b1398da481f469f"


def checkpoints():
    records = pd.read_csv(HERE / "checkpoints.csv")
    if sorted(zip(records.arm, records.step)) != sorted((a, s) for a in ARMS for s in STEPS):
        raise ValueError("Expected six matched checkpoints per mixture")
    return records


def development_rows(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != RELEASE_HASH:
        raise ValueError("Wrong Mendelian development release")
    release = pd.read_parquet(path, columns=IDENTITY)
    rows = release[release.subset.isin(COUNTS)].reset_index(drop=True)
    if rows.subset.value_counts().to_dict() != COUNTS:
        raise ValueError("Unexpected variant counts")
    return rows


def artifact_spec(record, kind):
    return {key: getattr(record, f"{kind}_{key}") for key in ("bytes", "uri", "sha256")}


def publish_parquet(frame, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as work:
        temp = Path(work) / path.name
        frame.to_parquet(temp, index=False)
        temp.replace(path)


def read_aligned(path, rows, checkpoint_hash=None):
    frame = pd.read_parquet(path)
    validate_variants(frame, "mendelian_traits", rows)
    if checkpoint_hash and not frame.checkpoint_sha256.eq(checkpoint_hash).all():
        raise ValueError(f"Wrong checkpoint in {path}")
    return rows.merge(frame, on=IDENTITY, validate="one_to_one")


def probe_scores(folder, record, rows, jobs):
    dest = folder / f"probe-{record.step}.parquet"
    embeddings = folder / f"embeddings-{record.step}.parquet"
    if dest.is_file():
        return read_aligned(dest, rows, record.checkpoint_sha256).probe_score
    if not embeddings.is_file():
        return None
    frame = read_aligned(embeddings, rows, record.checkpoint_sha256)
    probs = pd.Series(np.nan, index=frame.index)
    with threadpool_limits(limits=1):
        for _, subset in frame.groupby("subset"):
            probs.loc[subset.index] = fit_subset(subset, jobs)
    if not probs.between(0, 1).all():
        raise ValueError("Invalid out-of-fold predictions")
    publish_parquet(rows.assign(checkpoint_sha256=record.checkpoint_sha256, probe_score=probs), dest)
    return probs


def analyze(release, cache, output, jobs, fetch):
    rows = development_rows(release)
    pooled = pd.read_csv(HERE / "trajectory.csv").set_index(["arm", "step", "subset"])
    components, keys = [], []
    missing = []
    for record in checkpoints().itertuples(index=False):
        folder = cache / record.arm
        path = cached(folder / f"scores-{record.step}.parquet", artifact_spec(record, "score"), fetch)
        frame = read_aligned(path, rows)
        zero = -(frame.llr_fwd + frame.llr_rc) / 2
        np.testing.assert_array_equal(zero, frame.minus_llr_avg)
        predictions = {"minus_llr_avg": zero}
        probe = probe_scores(folder, record, rows, jobs)
        if probe is None:
            missing.append(f"{record.arm}/{record.step}")
        else:
            if not probe.between(0, 1).all():
                raise ValueError("Invalid cached out-of-fold probabilities")
            predictions["probe_score"] = probe
        for method, scores in predictions.items():
            if not np.isfinite(scores).all():
                raise ValueError(f"Incomplete {method} scores for {path}")
            for name, subset in rows.groupby("subset"):
                values = scores.loc[subset.index]
                if method == "minus_llr_avg":
                    np.testing.assert_allclose(average_precision_score(subset.label, values),
                                               pooled.loc[(record.arm, record.step, name), "value"],
                                               rtol=1e-12, atol=0)
                keys.append((record.arm, record.step, method, name))
                components.append(per_chrom_components(subset.label, values, subset.chrom))

    draws = joint_chrom_bootstrap(components)
    results = {}
    for key, (_, ap, count), samples in zip(keys, components, draws.T, strict=True):
        results[key] = (np.average(ap, weights=count), samples)
    for arm, step, method in sorted({key[:3] for key in keys}):
        pair = [results[arm, step, method, subset] for subset in COUNTS]
        results[arm, step, method, "two_class_mean"] = (np.mean([p for p, _ in pair]),
                                                        np.mean([d for _, d in pair], axis=0))
    records, contrasts = [], []
    for (arm, step, method, subset), (point, samples) in sorted(results.items()):
        common = dict(step=step, tokens=step * 8192 * 256, split="train", score_type=method,
                      metric="chromosome_weighted_auprc", subset=subset)
        records.append(dict(**common, arm=arm, value=point, se=np.nanstd(samples, ddof=1)))
        if arm == "balanced" and step == 11000 and subset != "tss_proximal":
            for comparator in ("cds_only", "proportional"):
                other = results.get((comparator, step, method, subset))
                if other is not None:
                    delta = samples - other[1]
                    lo, hi = np.nanquantile(delta, [0.025, 0.975])
                    contrasts.append(dict(**common, arm=arm, comparator=comparator,
                                          difference=point-other[0], lower_95=lo, upper_95=hi,
                                          draws=np.isfinite(delta).sum(), seed=0))
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(output / "weighted_trajectory.csv", index=False)
    pd.DataFrame(contrasts).to_csv(output / "weighted_endpoint_contrasts.csv", index=False)
    if missing:
        print("No probe inputs for " + ", ".join(missing))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--release", required=True, type=Path)
    p.add_argument("--cache", required=True, type=Path)
    p.add_argument("--output", type=Path, default=HERE)
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--fetch", action="store_true", help="Fetch missing zero-shot scores")
    args = p.parse_args()
    analyze(args.release, args.cache, args.output, args.jobs, args.fetch)
