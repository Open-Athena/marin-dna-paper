# Evo 2 40B variant scoring across GPU configurations

We scored eight human Mendelian development variants with the original Arc Evo 2 40B checkpoint on one Blackwell GB200 and on a model sharded across two Hopper H100 80 GB GPUs. The reference was the historical single-GH200 run. The two H100s reproduced every archived scalar score and pooled embedding element. The GB200 changed the sign of four of eight strand-averaged scores. The GB200 used Arm libraries and the H100s used x86-64 libraries, so the comparison does not isolate the underlying numerical cause. All eight variants had negative labels. [Paper issue](https://github.com/Open-Athena/marin-dna-paper/issues/27) · [Experiment branch](https://github.com/jeromekelleher-bot/marin-dna/tree/codex/evo2-40b-hardware-comparison/experiments/evo2_hardware) · [Code, environment, and run record for this CSV](https://github.com/jeromekelleher-bot/marin-dna/tree/b5916b3dc11d32c2de6237cde2a864dfd463b73c/experiments/evo2_hardware)

| Compared with GH200 | One GB200 | Two H100s |
|---|---:|---:|
| Maximum absolute difference in strand-averaged log-likelihood ratio (LLR) | 7.89275 | 0 |
| Pearson correlation of strand-averaged scores | 0.53817 | 1 |
| Spearman rank correlation | 0.52381 | 1 |
| Lowest cosine similarity across both allele embeddings | 0.77800 | 0.9999993 |
| Maximum absolute difference in frozen classifier probability | 0.29200 | 0 |

The [paper CSV](../../plot_data/evo2_hardware_scores.csv) contains one row per variant and GPU configuration, with 1-based GRCh38 coordinates. It records negative LLR for each strand and their average, mean next-token Jensen–Shannon divergence, probe probability, and separate reference- and alternate-allele embedding cosines against GH200. Float32 cosine calculations can round slightly above or below one for identical embeddings. The experiment branch supplies the acceptance thresholds, the elementwise check, and instructions to regenerate the CSV from the archived outputs.

CSV SHA-256: `a961201fdde6a9a39c1310cc776580c011cbd751221255d647cbf3a603202019`.

Run this from the paper repository root to reproduce the table and sign-change counts from the CSV alone.

```sh
uv run --locked python - <<'PY'
import numpy as np
import pandas as pd

rows = pd.read_csv("plot_data/evo2_hardware_scores.csv")
key = ["chrom", "pos", "ref", "alt"]
ref = rows[rows.gpu == "gh200"].set_index(key).sort_index()
for gpu in ["gb200", "h100"]:
    data = rows[rows.gpu == gpu].set_index(key).sort_index()
    pd.testing.assert_index_equal(data.index, ref.index)
    a, b = data.minus_llr, ref.minus_llr
    cosines = data[["emb_ref_cosine_vs_gh200", "emb_alt_cosine_vs_gh200"]]
    print(gpu, {
        "max_abs_llr": (a - b).abs().max(),
        "pearson": a.corr(b),
        "spearman": a.corr(b, method="spearman"),
        "min_embedding_cosine": cosines.min().min(),
        "max_abs_probe_probability": (data.probe_probability - ref.probe_probability).abs().max(),
        "sign_changes": (np.sign(a) != np.sign(b)).sum(),
    })
PY
```

The [paper reproduction recipe](../../experiments/evo2_hardware/README.md) runs from this repository.
