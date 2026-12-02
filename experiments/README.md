# Scoring experiments

Run commands from the paper repository root. The CPU commands verify archived inputs and write the tables in `plot_data/`. Use `--output-dir` to put a reproduction alongside the published CSVs, and `--cache` to use an existing download directory.

| Experiment | CPU reproduction | New GPU measurements |
|---|---|---|
| [Reserved-chromosome comparison](mendelian_heldout/README.md) | `make reproduce-vep_performance_vs_throughput` rebuilds the shared test accuracy summary, paired intervals and timing tables, then renders Figures 2, S2 and S3. | The Evo 40B held-out predictions use the same four sharded workers as the throughput study. The Marin zero-shot bar uses the compiled BF16 H100 scores. The probe bar uses the archived A10G embeddings and frozen probes. |
| [100-variant hardware portability](portability/README.md) | `make reproduce-portability` rebuilds the supplementary cross-hardware table from paired strand scores. | Evo 2 40B on H100 and GB200, Marin BF16 and FP8 on both GPUs, and Marin BF16 on TPU. |
| [Evo 2 hardware comparison](evo2_hardware/README.md) | `make reproduce-evo2_hardware` checks all three score bundles and applies the frozen classifiers. | `gb200` and `h100` score the same eight development variants. |
| [H100 throughput](h100_scoring_rates/README.md) | `make reproduce-h100_scoring_rates` computes rates from the committed timing records. | `paired`, `evo1b`, `evo7b` and `evo40b` supply the published rates. `bf16` and `fp8` repeat the original isolated runs. |

### Resources for code and data availability

| Resource | Data and code |
|---|---|
| Benchmark populations and sequence windows | Pinned [Mendelian release](https://huggingface.co/datasets/bolinas-dna/evals_mendelian_traits/tree/4aed58e50c5dea0b878a665007af2ef9e5108e9f) and [SGE release](https://huggingface.co/datasets/bolinas-dna/evals_sge/tree/225d3d1ea32a4af547891b13c33b5e92a5aae849), [GRCh38 reference and strand harness](h100_scoring_rates/sources.json), [window verification command](mendelian_heldout/README.md#sequence-and-probe-checks). |
| Six zero-shot comparisons and two probes | [Score, embedding and classifier manifest](mendelian_heldout/sources.json), [GPN-Star and AlphaGenome predictions](mendelian_heldout/comparators.json), [AlphaGenome acquisition and track metadata](mendelian_heldout/alphagenome1_run/README.md), [paired analysis](mendelian_heldout/mendelian_holdout_metrics.py), [shared figure estimates](../plot_data/mendelian_test_summary.csv). |
| Inference and training computation | [Worker code](workers/), [H100 timings, price and rate calculation](h100_scoring_rates/README.md), [training configuration and source revisions](../data/training_provenance/sources.json), [inherited training stages](https://github.com/Open-Athena/marin-dna/blob/220e7120ca22a05025fee8a9129927357f78a4d2/scripts/issue389/manifest.json), [Levanter estimator](https://github.com/marin-community/marin/blob/eb6b279bd827b2b239a7a853c2c3764cb98b8cd1/lib/levanter/src/levanter/utils/flop_utils.py), [Arc technical report, Table 1](https://arcinstitute.org/manuscripts/Evo2.pdf). |
| Hardware portability | [100-variant manifest](workers/panel100.csv), [archived per-strand results](portability/results/), [job and environment records](portability/runs.json), [table generator](portability/summarize.py). |

The plotted summaries, panel scores and analysis code are in this repository. Some full prediction bundles, embeddings, classifiers and run logs require access to the AWS or CoreWeave object stores identified in the manifests. Rendering the existing figures and rebuilding Table S4 are offline.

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
