"""Extract independent H100 cross-checks for the frozen panel."""

import argparse
from pathlib import Path

import pandas as pd

from .prepare import KEY, PANEL
from .summarize import load_scores, summarize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    panel = pd.read_csv(PANEL, dtype={"chrom": str}).set_index(
        KEY, verify_integrity=True
    )
    scores = panel.copy()
    for name, source in [
        ("evo-h100", "evo40b/evo2_40b_test.parquet"),
        ("marin-h100-bf16", "paired/01-bf16/scores.parquet"),
        ("marin-h100-fp8", "paired/02-fp8/scores.parquet"),
    ]:
        scores[name] = load_scores(args.cache / source, panel.index, archive=True)
    scores.to_csv(args.output)
    print(summarize(scores["marin-h100-bf16"], scores["marin-h100-fp8"]))


if __name__ == "__main__":
    main()
