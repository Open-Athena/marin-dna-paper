# Mendelian prediction on reserved chromosomes

`make reproduce-vep_performance_vs_throughput` rebuilds the three headline tables and renders the figure. Set `FIGURE_FETCH=1` to retrieve missing inputs; use `AWS_PROFILE` for AWS and `CW_PROFILE` for CoreWeave. To verify an independent export, run the following from the paper repo root.

```sh
uv run --locked --project experiments python -m experiments.reproduce throughput --output-dir /tmp/heldout
cmp /tmp/heldout/mendelian_test_comparison.csv plot_data/mendelian_test_comparison.csv
cmp /tmp/heldout/h100_test_accuracy.csv plot_data/h100_test_accuracy.csv
cmp /tmp/heldout/h100_scoring_rates.csv plot_data/h100_scoring_rates.csv
```

The recipe verifies the input hashes, applies both sets of development-fitted probes to the archived Marin A10G and Evo H100 embeddings, then pairs predictions by variant. The [paired analysis](mendelian_holdout_metrics.py) checks identities, splits and matched groups and resamples the two models together. The [H100 analysis](h100_accuracy.py) reads the scores produced by each timed configuration. The two Marin precisions have separate accuracy values in that panel.

To apply the frozen probes to another scoring run on the pinned release, select `--model marin` or `--model evo2_40b` and supply the corresponding trusted development classifiers.

```sh
OPENBLAS_NUM_THREADS=1 uv run --locked --project experiments python -m experiments.mendelian_heldout.mendelian_holdout \
    --model marin --test-release test.parquet --scores marin_test_scores.parquet \
    --classifiers marin_development.joblib --output marin_test_predictions.parquet
```

The original A10G job used the MarinDNA evaluation workflow. Its EC2 launch files, postprocessing scripts and input checksums are archived under `recovery/` at `s3://oa-bolinas/analysis/paper-issue-22/mendelian_traits/test/run/marin595-20261124T202033Z/`. The [run record](https://github.com/Open-Athena/marin-dna/issues/595) identifies the checkpoint and execution environment.

[Input and output manifest](sources.json) · [Reported estimates and paired intervals](../../data/mendelian_heldout/README.md) · [Original experiment and A10G provenance](https://github.com/jeromekelleher-bot/marin-dna/tree/7dfcb3971f710a57f65ad9d653e47ff89a87a760/experiments/mendelian_heldout)
