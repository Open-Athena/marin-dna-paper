"""Cross-check the allele annotations and archived development-fitted predictions."""

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.preprocessing import StandardScaler

from experiments.mendelian_heldout.mendelian_holdout import HEADLINE, IDENTITY, VARIANT_KEY
from experiments.probes import probe_features


def check_annotations(release, path, label="label"):
    columns = [*IDENTITY, label, "match_group"]
    observed = pd.read_parquet(path, columns=columns).rename(columns={label: "label"})
    for rows in (release, observed):
        if rows.duplicated(VARIANT_KEY).any() or rows.isna().any().any():
            raise ValueError(f"Missing annotation or duplicate allele for {path}")
    pd.testing.assert_frame_equal(release.set_index(VARIANT_KEY).sort_index(),
                                  observed.set_index(VARIANT_KEY).sort_index(),
                                  check_dtype=False, obj=str(path))


def check_training(development, release, classifiers, training_scores):
    if set(development.chrom) & set(release.chrom):
        raise ValueError("Development and reserved chromosomes overlap")
    check_annotations(development, training_scores)
    # Recover the preprocessing moments from the exact development allele embeddings.
    moments = {subset: StandardScaler() for subset in HEADLINE}
    for batch in pq.ParquetFile(training_scores).iter_batches(
        columns=["subset", "emb_ref", "emb_alt"], batch_size=256
    ):
        for subset, rows in batch.to_pandas().groupby("subset", observed=True):
            if subset in moments:
                moments[subset].partial_fit(probe_features(rows))
    for subset in HEADLINE:
        labels = development.loc[development.subset == subset, "label"]
        model = classifiers[subset]
        scaler = model["pipeline"].named_steps["scaler"]
        np.testing.assert_allclose(scaler.mean_, moments[subset].mean_, rtol=0, atol=1e-12)
        np.testing.assert_allclose(scaler.var_, moments[subset].var_, rtol=0, atol=1e-12)
        if (model["n"], model["n_pos"]) != (len(labels), labels.sum()) or not np.all(
            scaler.n_samples_seen_ == len(labels)
        ):
            raise ValueError(f"Archived classifier training counts differ for {subset}")


def check_predictions(generated, archived_path):
    archived = pd.read_parquet(archived_path)
    columns = ["model", "split", *IDENTITY]
    left = generated.set_index(columns, verify_integrity=True).sort_index()
    right = archived.set_index(columns, verify_integrity=True).sort_index()
    pd.testing.assert_index_equal(left.index, right.index)
    np.testing.assert_allclose(left[right.columns], right, atol=1e-7, rtol=0, equal_nan=True)
