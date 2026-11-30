"""Reconstruct the eight input windows and cross-check the two historical score archives."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from pyfaidx import Fasta

from experiments.artifacts import cached
from experiments.evo2_hardware.export_scores import HERE, KEY, SCALARS


def audit(cache, fetch, output):
    sources = json.loads((HERE / "sources.json").read_text())
    for name, spec in {
        **sources["reference"],
        **sources["export_inputs"],
        "public.parquet": sources["historical_score_crosscheck"],
    }.items():
        if name not in ("classifiers.joblib", "h100.parquet"):
            cached(cache / name, spec, fetch)

    def scores(path):
        return pd.read_parquet(path, columns=KEY + SCALARS).set_index(KEY).sort_index()

    historical = scores(cache / "gh200.parquet")
    public = scores(cache / "public.parquet")
    if not historical.index.is_unique:
        raise ValueError("Duplicate historical variant keys")
    pd.testing.assert_index_equal(historical.index, public.index)
    panel = pd.read_parquet(cache / "train.parquet", columns=KEY).head(8).set_index(KEY)
    gb = scores(cache / "gb200.parquet").loc[panel.index]
    gh = historical.loc[panel.index]
    positions = panel.index.get_level_values("pos")
    assert set(panel.index.get_level_values("chrom")) == {"1"}
    # Independently read the chromosome prefix as plain FASTA to check the indexed windows.
    fasta = cache / "genome.fa.gz"
    prefix = []
    bases = 0
    with gzip.open(fasta, "rt") as stream:
        assert stream.readline().split()[0] == ">1"
        while bases < max(positions) + 4096:
            line = stream.readline().strip().upper()
            if not line or line.startswith(">"):
                raise ValueError("Unexpected end of chromosome 1")
            prefix.append(line)
            bases += len(line)
    chromosome = "".join(prefix)
    rows = []
    complement = str.maketrans("ACGTN", "TGCAN")
    with Fasta(str(fasta), rebuild=False, build_index=False) as indexed:
        for key in panel.index:
            chrom, pos, ref, alt = key
            start = pos - 1 - 4096
            seq = chromosome[start : start + 8192]
            window = indexed[chrom][start : start + 8192]
            assert str(window).upper() == seq and seq[4096] == ref
            assert str(-window).upper() == seq.translate(complement)[::-1]
            row = dict(
                zip(KEY, key, strict=True), forward_sha256=hashlib.sha256(seq.encode()).hexdigest()
            )
            for metric in SCALARS:
                row["GH_" + metric] = gh.loc[key, metric]
                row["GB_" + metric] = gb.loc[key, metric]
            rows.append(row)
    report = {
        "historical_rows": len(historical),
        "historical_exact_rows": int((historical == public).all(axis=1).sum()),
        "historical_max_abs_difference": (historical - public).abs().max().to_dict(),
        "eight_historical_max_abs_difference": (gh - public.loc[gb.index]).abs().max().to_dict(),
        "independently_verified_strand_windows": 2 * len(panel),
        "gb_vs_gh_max_abs_difference": (gb - gh).abs().max().to_dict(),
        "median_downstream_jsd_ratio_gb_over_gh": float(
            gb.next_token_jsd_mean.median() / gh.next_token_jsd_mean.median()
        ),
        "gb_sign_flips": int((np.sign(gb.minus_llr) != np.sign(gh.minus_llr)).sum()),
    }
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output / "eight-variants.tsv", sep="\t", index=False)
    (output / "audit.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    audit(args.cache, args.fetch, args.output_dir)
