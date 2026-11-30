# Mendelian prediction on reserved chromosomes

The two models scored the same 9,490 variants on even autosomes and chromosome Y. The eight consequence classes selected on development chromosomes cover 9,480 test variants, including 948 positives. The remaining ten mature-miRNA variants are outside the prespecified macro-average.

| Readout | Marin DNA 1B, reserved test | Evo 2 40B, reserved test | Marin minus Evo (paired 95% interval) |
|---|---:|---:|---:|
| Zero-shot macro-AUPRC | 37.90% | 38.16% | −0.25 points (−4.50 to +4.09) |
| Linear-probe macro-AUPRC | 47.23% | 40.08% | +7.15 points (−2.54 to +10.32) |

For the test results, we applied each model's archived development-fitted probes with their original settings and weights. Both paired intervals include zero.

The [test CSV](../../plot_data/mendelian_test_comparison.csv) has one row for each class and the unweighted eight-class mean for each readout. AUPRC and standard errors are fractions. Differences and confidence limits are percentage points. The zero-shot readout pools predictions within class. The probe readout weights within-chromosome average precision by variant count within each class. The paired bootstrap uses 1,000 draws with seed 0, resampling matched groups within class for zero-shot scores and whole chromosomes jointly across classes for probes. Both models use the same draws. The CSV records the number of valid draws.

Rebuild the comparison figure from the paper repository root with `make figure-vep_performance_vs_throughput`. The throughput panel joins [test accuracy from the timed configurations](../../plot_data/h100_test_accuracy.csv) to the [H100 rates](../../plot_data/h100_scoring_rates.csv) by configuration. The Marin zero-shot bar uses the original reserved-test evaluation (37.90%). The BF16 and FP8 throughput points use the corresponding H100 outputs (37.97% and 38.04%). The [pinned experiment](https://github.com/jeromekelleher-bot/marin-dna/tree/7dfcb3971f710a57f65ad9d653e47ff89a87a760/experiments/mendelian_heldout) gives the CPU commands, prediction locations and SHA-256 hashes needed to reproduce the test CSV.

The [paper reproduction recipe](../../experiments/mendelian_heldout/README.md) runs from this repository.

The [zero-shot comparator export](../../plot_data/heldout_comparators.csv) reports both comparators on the same reserved variants. GPN-Star-M achieved 45.37% macro-AUPRC (bootstrap SE 1.87 percentage points) and AlphaGenome 1 achieved 37.80% (SE 2.04 percentage points). The [paper-owned reproduction and AlphaGenome scoring commands](../../experiments/mendelian_heldout/README.md#reserved-test-zero-shot-comparators) describe both workflows.
