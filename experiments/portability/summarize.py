"""Validate the seven panel score files and render the publication table from paired observations."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .prepare import KEY, PANEL

PUBLICATION_PAIRS = [
    ("marin-h100-bf16", "marin-gb200-bf16"),
    ("marin-h100-bf16", "marin-tpu-bf16"),
    ("evo-h100", "evo-gb200"),
]

PAIRS = [
    ("evo-h100", "evo-gb200"),
    ("marin-h100-bf16", "marin-gb200-bf16"),
    ("marin-h100-fp8", "marin-gb200-fp8"),
    ("marin-h100-bf16", "marin-h100-fp8"),
    ("marin-gb200-bf16", "marin-gb200-fp8"),
    ("marin-h100-bf16", "marin-tpu-bf16"),
]


def load_scores(path, panel, *, archive=False, evo=None):
    if evo is None:
        evo = path.name.startswith("evo")
    fwd, rev, avg = (
        ("llr_fwd", "llr_rev", "minus_llr")
        if evo
        else ("llr_fwd", "llr_rc", "minus_llr_avg")
    )
    frame = pd.read_parquet(path, columns=KEY + [fwd, rev, avg])
    frame["chrom"] = frame.chrom.astype(str)
    frame = frame.set_index(KEY, verify_integrity=True)
    if not archive and len(frame) != len(panel):
        raise ValueError(f"Expected {len(panel)} alleles in {path}")
    scores = frame.loc[panel, [fwd, rev, avg]]
    if not np.isfinite(scores.to_numpy()).all():
        raise ValueError(f"Nonfinite score in {path}")
    np.testing.assert_allclose(scores[avg], -(scores[fwd] + scores[rev]) / 2, atol=1e-5)
    return scores[avg]


def summarize(left, right):
    delta = (left - right).abs()
    mean_abs_reference = left.abs().mean()
    mean_abs_delta = delta.mean()
    return dict(
        n=len(delta),
        spearman=left.corr(right, method="spearman"),
        median_abs_delta=delta.median(),
        max_abs_delta=delta.max(),
        sign_changes=int((np.sign(left) != np.sign(right)).sum()),
        mean_abs_delta=mean_abs_delta,
        relative_difference_pct=100 * mean_abs_delta / mean_abs_reference if mean_abs_reference else np.nan,
    )


def tpu_parquet(log, destination, panel):
    rows = []
    runs = []
    for line in log.read_text().splitlines():
        for tag, target in [("S5_ROW ", rows), ("S5_RUN ", runs)]:
            if tag in line:
                target.append(json.loads(line.split(tag, 1)[1]))
    runs = [json.loads(s) for s in set(map(json.dumps, runs))]
    if len(runs) != 1:
        raise ValueError("Expected one completed TPU run")
    frame = (
        pd.DataFrame(rows, columns=KEY + ["strand", "llr"])
        .drop_duplicates()
        .pivot(index=KEY, columns="strand", values="llr")
    )
    if len(frame) != len(panel) or set(frame.columns) != {"+", "-"}:
        raise ValueError("Unexpected TPU panel or strands")
    frame = frame.loc[panel].rename(columns={"+": "llr_fwd", "-": "llr_rc"})
    if not np.isfinite(frame.to_numpy()).all():
        raise ValueError("Missing or nonfinite TPU scores")
    frame["minus_llr_avg"] = -frame.mean(axis=1)
    frame.reset_index().to_parquet(destination / "marin-tpu-bf16.parquet", index=False)
    (destination / "marin-tpu-bf16.json").write_text(
        json.dumps(runs[0], indent=2) + "\n"
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--tpu-log", type=Path)
    p.add_argument("--latex", type=Path, help="Write table body for the supplement")
    p.add_argument("--publication", action="store_true", help="Select the three manuscript comparisons")
    args = p.parse_args()
    pairs = PUBLICATION_PAIRS if args.publication else PAIRS
    panel = (
        pd.read_csv(PANEL, dtype={"chrom": str})
        .set_index(KEY, verify_integrity=True)
        .index
    )
    if args.tpu_log:
        tpu_parquet(args.tpu_log, args.directory, panel)
    scores = {
        name: load_scores(args.directory / (name + ".parquet"), panel)
        for name in sorted({name for pair in pairs for name in pair})
    }
    rows = [
        dict(reference=a, comparison=b, **summarize(scores[a], scores[b]))
        for a, b in pairs
    ]
    if args.latex:
        labels = {
            "evo-h100": r"\shortstack[l]{Evo 2 40B\\H100}",
            "evo-gb200": r"\shortstack[l]{Evo 2 40B\\GB200}",
            "marin-h100-bf16": r"\shortstack[l]{Marin DNA\\H100}",
            "marin-gb200-bf16": r"\shortstack[l]{Marin DNA\\GB200}",
            "marin-tpu-bf16": r"\shortstack[l]{Marin DNA\\TPU v6e}",
        }
        by_pair = {(row["reference"], row["comparison"]): row for row in rows}
        lines = [
            " & ".join(
                [
                    labels[row["reference"]],
                    labels[row["comparison"]],
                    rf"{row['relative_difference_pct']:.1f}\%",
                    f"{row['spearman']:.4f}",
                    str(row["sign_changes"]),
                ]
            )
            + r" \\"
            for row in (by_pair[pair] for pair in PUBLICATION_PAIRS)
        ]
        args.latex.write_text("\n".join([r"\newcommand{\portabilityRows}{%", *lines, "}"]) + "\n")
    print(pd.DataFrame(rows).to_csv(index=False), end="")


if __name__ == "__main__":
    main()
