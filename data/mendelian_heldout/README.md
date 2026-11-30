# Mendelian prediction on reserved chromosomes

The two models scored the same 9,490 variants on even autosomes and chromosome Y. The eight consequence classes selected on development chromosomes cover 9,480 test variants, including 948 positives. The remaining ten mature-miRNA variants are outside the prespecified macro-average.

| Readout | Development Marin / Evo | Reserved test Marin / Evo | Test difference, Marin minus Evo (paired 95% interval) |
|---|---:|---:|---:|
| Zero-shot macro-AUPRC | 39.45% / 38.24% | 37.90% / 38.16% | −0.25 points (−4.50 to +4.09) |
| Linear-probe macro-AUPRC | 47.79% / 36.71% | 47.23% / 40.08% | +7.15 points (−2.54 to +10.32) |

The development probe results use chromosome-held-out predictions. For the test results, we applied each model's archived development-fitted probes with their original settings and weights. Both paired intervals include zero.

The [test CSV](../../plot_data/mendelian_test_comparison.csv) has one row for each class and the unweighted eight-class mean for each readout. AUPRC and standard errors are fractions. Differences and confidence limits are percentage points. The zero-shot readout pools predictions within class. The probe readout weights within-chromosome average precision by variant count within each class. The paired bootstrap uses 1,000 draws with seed 0, resampling matched groups within class for zero-shot scores and whole chromosomes jointly across classes for probes. Both models use the same draws. The CSV records the number of valid draws.

Rebuild the comparison figure from the paper repository root with `make figure-vep_performance_vs_throughput`. Its development inputs are the existing [zero-shot](../../plot_data/mendelian_zero_shot_comparison.csv) and [linear-probe](../../plot_data/mendelian_probe_comparison.csv) tables. The historical GH200 throughput panel also uses development accuracy. The [pinned experiment](https://github.com/jeromekelleher-bot/marin-dna/tree/f12a6a2d205a8a9ca913c34d82ea4205b369bdaf/experiments/mendelian_heldout) gives the CPU commands, prediction locations and SHA-256 hashes needed to reproduce the test CSV.
