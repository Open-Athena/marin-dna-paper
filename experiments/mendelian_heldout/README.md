# Mendelian prediction on reserved chromosomes

`make reproduce-vep_performance_vs_throughput` rebuilds the test summaries and renders Figures 2, S2 and S3. Figures 2, S2 and S3 share the [reserved-test summaries](../../plot_data/mendelian_test_summary.csv). Set `FIGURE_FETCH=1` to retrieve missing inputs; use `AWS_PROFILE` for AWS and `CW_PROFILE` for CoreWeave. To verify an independent export, run the following from the paper repo root.

```sh
uv run --locked --project experiments python -m experiments.reproduce throughput --output-dir /tmp/heldout
cmp /tmp/heldout/mendelian_test_comparison.csv plot_data/mendelian_test_comparison.csv
cmp /tmp/heldout/mendelian_test_summary.csv plot_data/mendelian_test_summary.csv
cmp /tmp/heldout/h100_test_accuracy.csv plot_data/h100_test_accuracy.csv
cmp /tmp/heldout/h100_scoring_rates.csv plot_data/h100_scoring_rates.csv
cmp /tmp/heldout/heldout_comparators.csv plot_data/heldout_comparators.csv
```

The recipe verifies the input hashes and aligns each prediction by chromosome, position, alleles and subset. The [paired analysis](mendelian_holdout_metrics.py) uses the compiled H100 BF16 Marin zero-shot scores from `paired/01-bf16/scores.parquet`, the frozen probe predictions from the archived Marin A10G embeddings, and Evo 2 40B H100 predictions. It computes pooled class AUPRC and resamples matched groups jointly for the two models. The separate [timed-configuration export](h100_accuracy.py) retains both Marin precisions for the archived precision comparison.

The reconstruction compares allele coordinates, consequence class, benchmark label and matched group to the pinned benchmark wherever the score archive carries these annotations. AlphaGenome and GPN-Star carry allele keys, so their labels and classes come from one-to-one joins to the release. All six zero-shot bundles cover 9,490 unique test alleles. The ten mature-miRNA variants (one positive) are outside the eight eligible classes. Each available probe has finite probabilities for the other 9,480 alleles. The optional provenance check (add `--verify-probes` to the throughput command above) checks each archived classifier’s positive count, training count and scaler sample count against its development class, recovers all 16 stored scaler means and variances from the allele embeddings on disjoint development chromosomes (absolute tolerance $10^{-12}$), and reapplies the frozen pipelines to recover the archived variant predictions. Evo 2 1B and 7B have no archived test probe predictions. GPN-Star and AlphaGenome have no compatible probes.

To apply the frozen probes to another scoring run on the pinned release, select `--model marin` or `--model evo2_40b` and supply the corresponding trusted development classifiers.

```sh
OPENBLAS_NUM_THREADS=1 uv run --locked --project experiments python -m experiments.mendelian_heldout.mendelian_holdout \
    --model marin --test-release test.parquet --scores marin_test_scores.parquet \
    --classifiers marin_development.joblib --output marin_test_predictions.parquet
```

The original A10G job used the MarinDNA evaluation workflow. Its EC2 launch files, postprocessing scripts and input checksums are archived under `recovery/` at `s3://oa-bolinas/analysis/paper-issue-22/mendelian_traits/test/run/marin595-20261124T202033Z/`. The [run record](https://github.com/Open-Athena/marin-dna/issues/595) identifies the checkpoint and execution environment.

[Input and output manifest](sources.json) · [Reported estimates and paired intervals](../../data/mendelian_heldout/README.md) · [Original experiment and A10G provenance](https://github.com/jeromekelleher-bot/marin-dna/tree/7dfcb3971f710a57f65ad9d653e47ff89a87a760/experiments/mendelian_heldout)

## Sequence and probe checks

The CPU window check takes the pinned reserved test release, the indexed Ensembl release 115 GRCh38 FASTA and the 255-base test harness. It verifies their hashes, reconstructs the allele and strand windows, and compares the 18,980 short strand rows to the original harness. Supply the FASTA with its matching `.fai` and `.gzi` alongside it. The long-window check uses the 8,192-base Evo scoring convention. [Input URLs and hashes](../h100_scoring_rates/sources.json) · [Evo window and target indexing](../workers/score_evo2.py)

```sh
uv run --locked --project experiments python -m experiments.h100_scoring_rates.verify_inputs test.parquet harness.parquet genome.fa.gz --audit-windows
```

All 9,490 SNVs had the expected reference and a distinct canonical alternate. No window crossed a chromosome boundary. All 255-base windows matched the harness on both strands. One 8,192-base missense control (GRCh38 12:7081005 C>A, group 362) contained 1,000 Ns in the forward scored suffix and none in the reverse scored suffix. Evo used its existing A-index fallback for these targets. The control contributed to the full benchmark and was absent from the 100-variant panel.

Each final classifier used a separate development-only chromosome-grouped search over the 17 candidate values of C, followed by fitting the selected pipeline on its full development class. The archived logistic regressions' C values match their stored full-fit metadata. The optional `--verify-probes` check above replays preprocessing and prediction using the original embeddings. It recovers the development scaler means and variances and the reserved-test predictions for all 16 pipelines without fitting a classifier. [Marin fitting implementation](https://github.com/Open-Athena/marin-dna/blob/cd45a510f83209ec11aa9b17f42738dc9ee63853/snakemake/analysis/evals_v2/src/marin_dna_evals/variant_probe.py) · [Evo fitting implementation](https://github.com/Open-Athena/marin-dna/blob/75a66669e90e6a6bde297415beb5e21a14b6d28f/src/marin_dna/pipelines/evals/variant_probe.py) · [Verification code](verification.py)

The historical paired *development* comparison used Staged Marin DNA and comparator scores matched by chromosome, position and alleles. It drew intact groups from the joined development sample 1,000 times and took the 2.5th and 97.5th percentiles of the paired macro differences. The generator was initialized once at seed 0 for the comparator loop. To reproduce it, run `uv run python scripts/issue361_verify_findings.py` in the linked checkout with access to its archived inputs. The reserved-test stratified bootstrap is implemented separately. [Historical analysis, finding 6](https://github.com/Open-Athena/marin-dna/blob/13e2bb8f74d91d74034320c5c67ec6b5b5fed183/scripts/issue361_verify_findings.py)

## Reserved-test zero-shot comparators

The figure reproduction downloads the checksum-pinned GPN-Star-M predictions when fetching is enabled. It selects the test rows, aligns all 9,490 alleles to the release and negates the calibrated LLR. The eight-class macro uses 9,480 variants and 948 positives. Its SE is the sample standard deviation of the 1,000 matched-group bootstrap macro estimates (seed 0). Per-class and macro results are exported to `plot_data/heldout_comparators.csv`. [Producer archive](https://gist.github.com/gonzalobenegas/db282f89aa00244fbb7437dce0f069ef/02484d50d9bfd80337e313652b26f98a9362b6b1) · [TraitGym calibration by reference pentanucleotide and alternate base](https://github.com/songlab-cal/TraitGym/blob/21067e3402e69822c6c520be2c0a1ccac15a390b/eval/workflow/rules/gpn_star.smk)

To reproduce only the comparator CSV, run this from the repository root. Fetching the AlphaGenome scores and cross-client check receipt requires read access to `s3://oa-bolinas`. Set `AWS_PROFILE` to a profile with that access. Once the inputs are cached, omit `--fetch` to reproduce the table offline.

```sh
uv run --project experiments --locked python -m experiments.reproduce comparators --fetch
```

### AlphaGenome acquisition

Live acquisition is explicit and requires `ALPHA_GENOME_API_KEY`. Run from the paper repo root. Set `DATA` to your artifact directory. Supply the pinned development and test releases (`train.parquet` and `test.parquet` at revision `4aed58e`).

The [completed AlphaGenome 1 experiment](alphagenome1_run/README.md) documents the discrepancy with the May archive, the independent fresh reference and the exact commands used for the paper.
For a new acquisition, record the development reference, compare all tracks before scoring the test set, and keep the parity receipt with the score artifacts.
The scorer defaults to one worker and accepts up to four concurrent requests. Rerunning the same command resumes at the first incomplete batch.
