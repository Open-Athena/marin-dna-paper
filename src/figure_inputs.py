"""Identity checks shared by prediction-based paper reproductions."""
from functools import cache

import pandas as pd


REVISIONS = {
    "mendelian_traits": "4aed58e50c5dea0b878a665007af2ef9e5108e9f",
    "sge": "225d3d1ea32a4af547891b13c33b5e92a5aae849",
}
KEY = ["chrom", "pos", "ref", "alt"]


def release_uri(dataset):
    return (f"https://huggingface.co/datasets/bolinas-dna/evals_{dataset}/resolve/"
            f"{REVISIONS[dataset]}/train.parquet")


@cache
def release(dataset):
    import local_data

    columns = KEY + ["label", "subset"]
    columns += ["match_group"] if dataset == "mendelian_traits" else ["mavedb_urn", "gene"]
    return local_data.read_pandas(release_uri(dataset), columns=columns)


def validate_variants(rows, dataset, reference=None):
    if reference is None:
        reference = release(dataset)
    if rows.duplicated(KEY).any() or reference.duplicated(KEY).any():
        raise ValueError(f"Repeated variant in {dataset}")
    columns = list(reference.columns)
    pd.testing.assert_frame_equal(
        reference.sort_values(KEY).reset_index(drop=True),
        rows[columns].sort_values(KEY).reset_index(drop=True),
        check_dtype=False, check_exact=True,
    )
