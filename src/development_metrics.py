"""Recalculate published development metrics from variant-level archives."""
import math
from functools import cache

import numpy as np
import pandas as pd
import polars as pl
import pyarrow.parquet as pq
from sklearn.metrics import average_precision_score

import local_data
from figure_inputs import KEY, release, validate_variants
from metrics import per_chrom_ap_table

RESULTS = "s3://oa-bolinas/snakemake/analysis/evals_v2/results"
EVO = "s3://oa-bolinas/analysis/evo2_embeddings/mendelian_traits"
ALPHA = "s3://oa-bolinas/snakemake/alphagenome_eval/results/per_track_l2/mendelian_traits.parquet"
GPN = ("https://gist.githubusercontent.com/gonzalobenegas/db282f89aa00244fbb7437dce0f069ef/"
       "raw/02484d50d9bfd80337e313652b26f98a9362b6b1/bolinas_mendelian_traits_GPN-Star-M.parquet")
DATASET = "mendelian_traits"
# Populated only when the reproduction command explicitly repeats the nested fits.
refitted_predictions = {}



def pooled_ap(rows, score):
    """Reweight matched groups in descending score order, combining ties exactly."""
    scores = rows[score].to_numpy()
    if not np.isfinite(scores).all():
        raise ValueError(f"Nonfinite {score}")
    order = np.argsort(-scores, kind="stable")
    labels = rows.label.to_numpy(dtype=int)[order]
    end = np.r_[np.flatnonzero(np.diff(scores[order])), len(rows) - 1]
    codes, groups = pd.factorize(rows.match_group, sort=True)
    if (codes < 0).any():
        raise ValueError("Missing matched group")
    codes = codes[order]
    rng = np.random.default_rng(0)
    samples = []
    for _ in range(1000):
        draw = rng.integers(len(groups), size=len(groups))
        weights = np.bincount(draw, minlength=len(groups))[codes]
        positive = np.cumsum(weights * labels)[end]
        total = np.cumsum(weights)[end]
        retained = total > 0
        tp = positive[retained]
        samples.append(np.dot(np.diff(tp, prepend=0), tp / total[retained]) / tp[-1])
    return dict(value=average_precision_score(rows.label, scores), se=np.std(samples, ddof=1),
                n_groups=len(groups), n_rows=len(rows))


def pooled_table(rows, score):
    records = [dict(subset=name, **pooled_ap(group, score))
               for name, group in rows.groupby("subset", sort=False)]
    included = [r for r in records if r["n_groups"] >= 30]
    k = len(included)
    records.extend([
        dict(subset="_global_", **pooled_ap(rows, score)),
        dict(subset="_macro_avg_", value=np.mean([r["value"] for r in included]),
             se=math.sqrt(sum(r["se"] ** 2 for r in included)) / k,
             n_groups=k, n_rows=sum(r["n_rows"] for r in included)),
    ])
    return pd.DataFrame(records).assign(score_type=score)


def aligned_external(scores):
    ref = release(DATASET)
    frame = ref.merge(scores, on=KEY, how="outer", validate="one_to_one", indicator=True)
    if not frame._merge.eq("both").all():
        raise ValueError("Comparator scores differ from development alleles")
    return frame


def alpha_scores():
    # Wide Parquet. Reduce one row group at a time to avoid expanding the entire matrix.
    parquet = pq.ParquetFile(local_data.local_path(ALPHA))
    tracks = [n for n in parquet.schema_arrow.names if n.rpartition("_")[-1].isdigit()]
    fields = list(release(DATASET).columns)
    if len(tracks) != 4430 or set(parquet.schema_arrow.names) != set(fields + tracks):
        raise ValueError("Expected 4,430 AlphaGenome tracks and development variant metadata")
    parts = []
    for batch in parquet.iter_batches(batch_size=512, columns=fields + tracks):
        frame = batch.to_pandas()
        values = frame[tracks].to_numpy()
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite AlphaGenome track scores")
        parts.append(frame[fields].assign(alphagenome_max_l2=values.max(axis=1)))
    rows = pd.concat(parts, ignore_index=True)
    validate_variants(rows, DATASET)
    return rows


def prediction_uri(model, probe):
    if model.startswith("evo2_"):
        return (f"{EVO}/probe/{model}_train_probe.parquet" if probe else
                f"{EVO}/scores/{model}_train.parquet")
    kind = "probe" if probe else "scores"
    return f"{RESULTS}/{kind}/{model}/{DATASET}.parquet"


@cache
def rebuild(model, probe):
    score = "minus_llr_avg"
    if model == "GPN-Star-M":
        source = local_data.read_pandas(GPN).query("split == 'train'")
        score = "minus_llr_calibrated"
        rows = aligned_external(source[KEY].assign(minus_llr_calibrated=-source.llr_calibrated))
    elif model == "AlphaGenome":
        score = "alphagenome_max_l2"
        rows = alpha_scores()
    else:
        evo = model.startswith("evo2_")
        cols = list(release(DATASET).columns) + (["minus_llr"] if evo else ["llr_fwd", "llr_rc"])
        if probe:
            cols.append("probe_score")
        uri = prediction_uri(model, probe)
        rows = local_data.read_pandas(refitted_predictions.get(uri, uri), columns=cols)
        validate_variants(rows, DATASET)
        rows[score] = rows.minus_llr if evo else -(rows.llr_fwd + rows.llr_rc) / 2
        if probe:
            # A class is fitted whole or not at all, so both readouts rank the same rows.
            fitted = np.isfinite(rows.probe_score).groupby(rows.subset).mean()
            if not fitted.isin([0, 1]).all() or not np.isfinite(rows[score]).all():
                raise ValueError(f"Readouts of {model} cover different variants")
    data = per_chrom_ap_table(rows, ["probe_score", score]) if probe else pooled_table(rows, score)
    return pl.from_pandas(data.assign(model=model, dataset=DATASET, split="train"))


def from_metric_uri(uri):
    probe = "probe_metrics" in uri
    if uri.startswith(RESULTS):
        model = uri.split("/")[-2]
    elif "gist.githubusercontent.com" in uri:
        model = uri.split("/mendelian_")[-1].split("_train_")[0]
    elif "/alphagenome_eval/" in uri:
        model = "AlphaGenome"
    elif "/gpn_star_eval/" in uri:
        model = "GPN-Star-M"
    else:
        raise ValueError(f"Unknown metric archive {uri}")
    return rebuild(model, probe)
