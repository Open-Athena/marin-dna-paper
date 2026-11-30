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

## Reserved-test zero-shot comparators

The figure reproduction downloads the checksum-pinned GPN-Star-M predictions when fetching is enabled. It selects the test rows, aligns all 9,490 alleles to the release and negates the calibrated LLR. The eight-class macro uses 9,480 variants and 948 positives. Its SE is the sample standard deviation of the 1,000 matched-group bootstrap macro estimates (seed 0). Per-class and macro results are exported to `plot_data/heldout_comparators.csv`. [Producer archive](https://gist.github.com/gonzalobenegas/db282f89aa00244fbb7437dce0f069ef/02484d50d9bfd80337e313652b26f98a9362b6b1)

To reproduce only the comparator CSV using the public artifacts, run this from the repository root. Omit `--fetch` when the inputs are cached.

```sh
uv run --project experiments --locked python -m experiments.reproduce comparators --fetch
```

### AlphaGenome acquisition

Live acquisition is explicit and requires `ALPHA_GENOME_API_KEY`. Run from the paper repo root. Set `DATA` to your artifact directory. Supply the pinned development and test releases (`train.parquet` and `test.parquet` at revision `4aed58e`) and download the historical development per-track reference from `s3://oa-bolinas/snakemake/alphagenome_eval/results/per_track_l2/mendelian_traits.parquet` as `ag-dev-reference.parquet`.

First check the first eight pinned development variants against their archived per-track values. The original workflow used the default checkpoint. This implementation requests AlphaGenome 1 ALL_FOLDS explicitly and checks every track with relative tolerance 1e-4 and absolute tolerance 1e-6. A failed check requires investigating model, track ordering and scorer differences before collecting test scores. [Original workflow](https://github.com/Open-Athena/marin-dna/blob/75a66669e90e6a6bde297415beb5e21a14b6d28f/src/marin_dna/pipelines/evals/alphagenome.py)

```sh
uv run --project experiments --locked --with alphagenome==2.0.0 python -m experiments.mendelian_heldout.alphagenome parity \
  --release "$DATA/train.parquet" --reference "$DATA/ag-dev-reference.parquet" --work "$DATA/ag-parity"
```

After parity succeeds, scoring the test release takes one API request per variant before retries. Rerun the same command to resume. It reuses completed 32-variant batches and records the checkpoint, SDK version, release digest, track names and strands. The paper score is the maximum raw full-window L2_DIFF_LOG1P across all tracks from the seven assay families.

```sh
uv run --project experiments --locked --with alphagenome==2.0.0 python -m experiments.mendelian_heldout.alphagenome test \
  --release "$DATA/test.parquet" --parity "$DATA/ag-parity/parity.json" --work "$DATA/ag-test"
```

Once verified, archive `ag-test/scores.parquet`, the configuration and track metadata, and the development parity receipt. Add an `AlphaGenome` entry to `comparators.json` with the score artifact's URI, byte size and SHA-256, and a nested `parity` object with the same fields for the receipt. Run `FIGURE_FETCH=1 make reproduce-vep_performance_vs_throughput` and commit the updated compact CSV and rendered figure. Ordinary figure reproduction uses pinned artifacts and makes no live prediction calls.
