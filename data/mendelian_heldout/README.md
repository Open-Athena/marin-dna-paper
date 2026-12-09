# Mendelian prediction on reserved chromosomes

The two models scored the same 9,490 variants on even autosomes and chromosome Y. The eight consequence classes selected on development chromosomes cover 9,480 test variants, including 948 positives. The remaining ten mature-miRNA variants are outside the prespecified macro-average.

Figures 2, S2 and S3 use these reserved-test estimates. Marin's zero-shot readout uses the compiled BF16 H100 predictions and its probe readout uses the original frozen probe predictions.

| Readout and aggregate (% ± SE) | Marin DNA 1B | Evo 2 40B | Marin minus Evo (paired 95% interval, percentage points) |
|---|---:|---:|---:|
| Zero-shot, macro-AUPRC | 37.97 ± 2.00 | 38.16 ± 1.96 | −0.18 (−4.42 to +4.17) |
| Linear probe, macro-AUPRC | 41.31 ± 2.35 | 35.81 ± 1.90 | +5.51 (+1.42 to +10.38) |
| Linear probe, sample-size-weighted mean of class AUPRCs | 46.21 ± 1.48 | 47.87 ± 1.40 | −1.67 (−4.56 to +1.57) |

Both readouts rank the same variants across chromosomes within each class. The macro is the unweighted mean of the eight class AUPRCs. The sample-size-weighted mean gives each class weight equal to its reserved-test count divided by 9,480. Each of the 1,000 bootstrap replicates (seed 0) resamples intact groups of one pathogenic variant and nine controls within each class. Models and readouts share the draws. Both aggregates use the original class weights in every draw. SEs are sample standard deviations. Each paired interval uses the 2.5th and 97.5th percentiles of the within-draw differences between the two models for that aggregate. All draws were defined. [Paired class, macro and sample-size-weighted results](../../plot_data/mendelian_test_comparison.csv) · [Shared figure table](../../plot_data/mendelian_test_summary.csv)

## Comparison with archived chromosome weighting

Entries give reserved-test probe AUPRC (% ± one SE). The archived estimate weights within-chromosome AUPRC by variant count and resamples chromosomes jointly across classes. The pooled estimate uses the matched-group bootstrap above.

| Variant class | Marin weighted | Marin pooled | Evo weighted | Evo pooled |
|---|---:|---:|---:|---:|
| Missense | 52.06 ± 2.18 | 50.75 ± 2.30 | 56.71 ± 2.08 | 56.01 ± 2.25 |
| Splicing | 51.12 ± 2.87 | 49.22 ± 3.22 | 64.95 ± 2.32 | 62.33 ± 3.19 |
| 5′ UTR | 33.79 ± 8.17 | 29.56 ± 4.11 | 22.29 ± 4.58 | 18.36 ± 3.44 |
| Promoter | 48.46 ± 6.68 | 41.12 ± 5.55 | 37.28 ± 5.73 | 34.17 ± 4.52 |
| ncRNA exon | 69.05 ± 12.02 | 56.23 ± 6.54 | 31.41 ± 10.23 | 23.43 ± 4.55 |
| 3′ UTR | 36.91 ± 9.79 | 30.78 ± 7.31 | 30.26 ± 6.25 | 23.99 ± 6.78 |
| Distal | 41.00 ± 4.98 | 34.80 ± 7.82 | 23.95 ± 3.97 | 17.25 ± 3.26 |
| Synonymous | 45.44 ± 8.24 | 38.05 ± 11.54 | 53.81 ± 12.48 | 50.91 ± 10.32 |
| **Eight-class macro** | 47.23 ± 2.70 | 41.31 ± 2.35 | 40.08 ± 2.05 | 35.81 ± 1.90 |

The Marin-minus-Evo probe difference decreased from +7.15 to +5.51 points. The archived paired 95% interval included zero (−2.54 to +10.32 points). The pooled interval is positive (+1.42 to +10.38 points). The model with the higher probe estimate stayed the same in every class. Compared with pooled zero-shot scores, the probe macro was 3.34 points higher for Marin and 2.35 points lower for Evo. Both readouts matched on every eligible allele. [Original comparison, including class SEs and paired intervals](mendelian_test_comparison_legacy.csv)

Rebuild the comparison figure from the paper repository root with `make figure-vep_performance_vs_throughput`. The cost columns extrapolate the [unrounded per-GPU rates](../../plot_data/h100_scoring_rates.csv) to one million variants. The AWS-equivalent hourly price is a parameter of the plotting function. The [pinned experiment](https://github.com/jeromekelleher-bot/marin-dna/tree/7dfcb3971f710a57f65ad9d653e47ff89a87a760/experiments/mendelian_heldout) gives the CPU commands, prediction locations and SHA-256 hashes for the original chromosome-weighted probe analysis.

The [paper reproduction recipe](../../experiments/mendelian_heldout/README.md) runs from this repository.

The [zero-shot comparator export](../../plot_data/heldout_comparators.csv) reports both comparators on the same reserved variants. GPN-Star-M achieved 45.37% macro-AUPRC (bootstrap SE 1.87 percentage points) and AlphaGenome 1 achieved 37.80% (SE 2.04 percentage points). The [paper-owned reproduction and AlphaGenome scoring commands](../../experiments/mendelian_heldout/README.md#reserved-test-zero-shot-comparators) describe both workflows.
