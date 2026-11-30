# Mendelian prediction on reserved chromosomes

`make reproduce-vep_performance_vs_throughput` rebuilds the test summaries and renders Figures 2, S2 and S3. The [reserved-test summaries](../../plot_data/mendelian_test_summary.csv) supply the supplementary class comparisons and Figure 2A. Figure 2 uses the [compiled BF16 H100 accuracy and SE](../../plot_data/h100_test_accuracy.csv) for Marin DNA's zero-shot bar and the same accuracy for its throughput point. Set `FIGURE_FETCH=1` to retrieve missing inputs; use `AWS_PROFILE` for AWS and `CW_PROFILE` for CoreWeave. To verify an independent export, run the following from the paper repo root.

```sh
uv run --locked --project experiments python -m experiments.reproduce throughput --output-dir /tmp/heldout
cmp /tmp/heldout/mendelian_test_comparison.csv plot_data/mendelian_test_comparison.csv
cmp /tmp/heldout/mendelian_test_summary.csv plot_data/mendelian_test_summary.csv
cmp /tmp/heldout/h100_test_accuracy.csv plot_data/h100_test_accuracy.csv
cmp /tmp/heldout/h100_scoring_rates.csv plot_data/h100_scoring_rates.csv
cmp /tmp/heldout/heldout_comparators.csv plot_data/heldout_comparators.csv
```

The recipe verifies the input hashes, pairs the archived Marin A10G and Evo H100 predictions by variant, and calculates pooled AUPRC within each class for both readouts. The [paired analysis](mendelian_holdout_metrics.py) checks identities, splits and matched groups and resamples the two models together. The [H100 analysis](h100_accuracy.py) reads the scores produced by each timed configuration. Its export retains both Marin precisions for the supplementary precision comparison. To reproduce the Figure 2 paired interval with the same analysis, substitute the `minus_llr_avg` column from `paired/01-bf16/scores.parquet` into the archived Marin predictions, aligning by chromosome, position, alleles and subset before calling `paired_comparison`.

The reconstruction compares allele coordinates, consequence class, benchmark label and matched group to the pinned benchmark wherever the score archive carries these annotations. AlphaGenome and GPN-Star carry allele keys, so their labels and classes come from one-to-one joins to the release. All six zero-shot bundles cover 9,490 unique test alleles. The ten mature-miRNA variants (one positive) are outside the eight eligible classes. Each available probe has finite probabilities for the other 9,480 alleles. The optional provenance check (add `--verify-probes` to the throughput command above) checks each archived classifier’s positive count, training count and scaler sample count against its development class, recovers all 16 stored scaler means and variances from the allele embeddings on disjoint development chromosomes (absolute tolerance $10^{-12}$), and reapplies the frozen pipelines to recover the archived variant predictions. Evo 2 1B and 7B have no archived test probe predictions. GPN-Star and AlphaGenome have no compatible probes.

To apply the frozen probes to another scoring run on the pinned release, select `--model marin` or `--model evo2_40b` and supply the corresponding trusted development classifiers.

```sh
OPENBLAS_NUM_THREADS=1 uv run --locked --project experiments python -m experiments.mendelian_heldout.mendelian_holdout \
    --model marin --test-release test.parquet --scores marin_test_scores.parquet \
    --classifiers marin_development.joblib --output marin_test_predictions.parquet
```

The original A10G job used the MarinDNA evaluation workflow. Its EC2 launch files, postprocessing scripts and input checksums are archived under `recovery/` at `s3://oa-bolinas/analysis/paper-issue-22/mendelian_traits/test/run/marin595-20261124T202033Z/`. The [run record](https://github.com/Open-Athena/marin-dna/issues/595) identifies the checkpoint and execution environment.

[Input and output manifest](sources.json) · [Reported estimates and paired intervals](../../data/mendelian_heldout/README.md) · [Original experiment and A10G provenance](https://github.com/jeromekelleher-bot/marin-dna/tree/7dfcb3971f710a57f65ad9d653e47ff89a87a760/experiments/mendelian_heldout)

## Reserved-test zero-shot comparators

The figure reproduction downloads the checksum-pinned GPN-Star-M predictions when fetching is enabled. It selects the test rows, aligns all 9,490 alleles to the release and negates the calibrated LLR. The eight-class macro uses 9,480 variants and 948 positives. Its SE is the sample standard deviation of the 1,000 matched-group bootstrap macro estimates (seed 0). Per-class and macro results are exported to `plot_data/heldout_comparators.csv`. [Producer archive](https://gist.github.com/gonzalobenegas/db282f89aa00244fbb7437dce0f069ef/02484d50d9bfd80337e313652b26f98a9362b6b1)

To reproduce only the comparator CSV, run this from the repository root. Fetching the AlphaGenome scores and cross-client check receipt requires read access to `s3://oa-bolinas`. Set `AWS_PROFILE` to a profile with that access. Once the inputs are cached, omit `--fetch` to reproduce the table offline.

```sh
uv run --project experiments --locked python -m experiments.reproduce comparators --fetch
```

### AlphaGenome acquisition

Live acquisition is explicit and requires `ALPHA_GENOME_API_KEY`. Run from the paper repo root. Set `DATA` to your artifact directory. Supply the pinned development and test releases (`train.parquet` and `test.parquet` at revision `4aed58e`).

The [completed AlphaGenome 1 experiment](alphagenome1_run/README.md) documents the discrepancy with the May archive, the independent fresh reference and the exact commands used for the paper.
For a new acquisition, record the development reference, compare all tracks before scoring the test set, and keep the parity receipt with the score artifacts.
The scorer defaults to one worker and accepts up to four concurrent requests. Rerunning the same command resumes at the first incomplete batch.
