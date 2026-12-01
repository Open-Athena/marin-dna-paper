"""Recreate the fixed S5 manifest from the pinned held-out release."""

import argparse
import hashlib
from pathlib import Path

import pandas as pd

KEY = ["chrom", "pos", "ref", "alt"]
HERE = Path(__file__).resolve().parent
PANEL = HERE.parent / "workers" / "panel100.csv"
RELEASE = "658dd3c49b2c171d7c5c973e014dd3d2e8d425e25187eb30513df64d9ef58883"


def prepare(source, output):
    with source.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != RELEASE:
            raise ValueError("Unexpected test release")
    rows = pd.read_parquet(source, columns=KEY + ["label", "subset", "match_group"])
    portions = [
        rows[rows.label == label].sample(n=n, random_state=42)
        for label, n in [(True, 10), (False, 90)]
    ]
    panel = pd.concat(portions).sort_values(KEY)
    assert len(panel) == 100 and not panel.duplicated(KEY).any()
    panel.to_csv(output, index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("--output", default=PANEL, type=Path)
    args = p.parse_args()
    prepare(args.source, args.output)
