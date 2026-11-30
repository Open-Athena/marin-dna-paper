# Scoring experiments

Run commands from the paper repository root. The CPU commands verify archived inputs and write the tables in `plot_data/`. Use `--output-dir` to put a reproduction alongside the published CSVs, and `--cache` to use an existing download directory.

| Experiment | CPU reproduction | New GPU measurements |
|---|---|---|
| [Reserved-chromosome comparison](mendelian_heldout/README.md) | `make reproduce-vep_performance_vs_throughput` rebuilds the paired comparison, five configuration accuracies and timing table, then renders the figure. | The Evo 40B held-out predictions use the same four sharded workers as the throughput study. The Marin bar uses the archived A10G scores and frozen probes. |
| [Evo 2 hardware comparison](evo2_hardware/README.md) | `make reproduce-evo2_hardware` checks all three score bundles and applies the frozen classifiers. | `gb200` and `h100` score the same eight development variants. |
| [H100 throughput](h100_scoring_rates/README.md) | `make reproduce-h100_scoring_rates` computes rates from the committed timing records. | `paired`, `evo1b`, `evo7b` and `evo40b` supply the published rates. `bf16` and `fp8` repeat the original isolated runs. |

### Run an Iris job

Preview the command and resources for one configuration. Adding `--submit` stages the worker and submits the job using the configured Iris workload account. Each submission writes to a fresh object-storage prefix printed by the launcher.

```sh
uv run --locked --project experiments python -m experiments.launch h100
uv run --locked --project experiments python -m experiments.launch paired --config /path/to/marin.yaml --user ACCOUNT --submit
```

For submission, install the Marin Iris CLI and configure read access to the archived input in CoreWeave object storage (`CW_PROFILE`). The GPU worker needs access to model checkpoints and write access to the output bucket. The image, input archive and checkpoint digests come from the experiment manifests. The archive contains the original genome, model runtime or wheels for that job. The launcher passes its signed URL as an Iris secret.

The [paper workers](workers/) define variant selection, GPU layout, repetitions, and output validation. The Evo workers use the [shared MarinDNA scorer](https://github.com/Open-Athena/marin-dna/pull/601) with local checkpoint and Parquet arguments. The launcher stages its pinned, checksum-verified source in the native Evo image. Use `--scorer-checkout /path/to/marin-dna` to stage that same commit from local Git. The Marin worker imports model loading, quantization and scoring operations from the original checksum-pinned benchmark runtime. Both environments remain separate from the CPU analysis.

### Verification

```sh
uv run --locked --project experiments python -m pytest -q experiments
uv run --locked python -m unittest discover -s tests
```

The migrated code retains the [MarinDNA Apache 2.0 license](../src/LICENSE). Each experiment directory links its original commit for the exact historical worker sources and environment records.
