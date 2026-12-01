# Scoring experiments

Run commands from the paper repository root. The CPU commands verify archived inputs and write the tables in `plot_data/`. Use `--output-dir` to put a reproduction alongside the published CSVs, and `--cache` to use an existing download directory.

| Experiment | CPU reproduction | New GPU measurements |
|---|---|---|
| [Reserved-chromosome comparison](mendelian_heldout/README.md) | `make reproduce-vep_performance_vs_throughput` rebuilds the shared test accuracy summary, paired intervals and timing tables, then renders Figures 2, S2 and S3. | The Evo 40B held-out predictions use the same four sharded workers as the throughput study. The Marin zero-shot bar uses the compiled BF16 H100 scores. The probe bar uses the archived A10G embeddings and frozen probes. |
| [100-variant hardware portability](portability/README.md) | `make reproduce-portability` rebuilds the supplementary cross-hardware table from paired strand scores. | Evo 2 40B on H100 and GB200, Marin BF16 and FP8 on both GPUs, and Marin BF16 on TPU. |
| [Evo 2 hardware comparison](evo2_hardware/README.md) | `make reproduce-evo2_hardware` checks all three score bundles and applies the frozen classifiers. | `gb200` and `h100` score the same eight development variants. |
| [H100 throughput](h100_scoring_rates/README.md) | `make reproduce-h100_scoring_rates` computes rates from the committed timing records. | `paired`, `evo1b`, `evo7b` and `evo40b` supply the published rates. `bf16` and `fp8` repeat the original isolated runs. |

### Run an Iris job

Preview the command and resources for one configuration. Adding `--submit` stages the worker and submits the job using the configured Iris workload account. Each submission writes to a fresh object-storage prefix printed by the launcher.

```sh
uv run --locked --project experiments python -m experiments.launch h100
uv run --locked --project experiments python -m experiments.launch paired --config /path/to/marin.yaml --user ACCOUNT --submit
```

For submission, install the Marin Iris CLI and configure read access to the archived input in CoreWeave object storage (`CW_PROFILE`). The GPU worker needs access to model checkpoints and write access to the output bucket. The image, input archive and checkpoint digests come from the experiment manifests. The archive contains the original genome, model runtime or wheels for that job. The launcher passes its signed URL as an Iris secret.

The [paper workers](workers/) define variant selection, GPU layout, repetitions, and output validation. The hardware, timing and sharded Evo jobs all call [score_evo2.py](workers/score_evo2.py) from this checkout. It reads a variant Parquet file, reference FASTA and local checkpoint, calls the native Evo 2 model installed from the archived wheels, and writes row-aligned strand scores and optional embeddings and timings. Windowing and scoring follow the [original MarinDNA implementation](https://github.com/Open-Athena/marin-dna/blob/75a66669e90e6a6bde297415beb5e21a14b6d28f/scripts/evo2_eval/_evo2_scoring.py). The Marin worker uses the model and scoring operations in its archived benchmark runtime.

### Verification

```sh
uv run --locked --project experiments python -m pytest -q experiments
uv run --locked python -m unittest discover -s tests
```

The Evo scorer tests use a small stand-in model and run on CPU. Include PyTorch and tqdm to run them alongside the analysis tests.

```sh
uv run --locked --project experiments --index https://download.pytorch.org/whl/cpu --with torch==2.13.0 --with tqdm python -m pytest -q experiments
```

The migrated code retains the [MarinDNA Apache 2.0 license](../src/LICENSE). Each experiment directory links its original commit for the exact historical worker sources and environment records.
