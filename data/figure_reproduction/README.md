# Reproducing Figures 1–6 and Supplementary Figures S1–S9

Run these commands from the repository root. The archive build recalculates the measurements, renders from the new tables, and checks every exported column against the published CSVs. It also checks the fitted-parameter report for Figure 4 at its published precision. The checked-in tables and the ordinary paper build remain available independently.

```sh
uv sync --locked
uv sync --project experiments --locked
AWS_PROFILE=marin-dna uv run --locked python src/reproduce_figures.py fetch all
out=$(mktemp -d)
uv run --offline --locked python src/reproduce_figures.py build all --output "$out"
```

The historical input manifest covers 4.97 GB including local records. Figures 2, S2 and S3 also use the held-out experiment manifests and require access to the AWS and CoreWeave archives for retrieval. Downloads go under `plot_data/remote/`. Both commands check SHA-256. A missing or changed input is reported by URI. The `build` command reads the cache offline and writes under the supplied directory. Each row below gives the arguments for a single build, for example `src/reproduce_figures.py build 3 --output "$out"`. Use the same figure numbers with `fetch` to retrieve just those inputs. Use a new output directory for each build.

| Figure | Build argument | Verified starting point and quantities |
|---|---|---|
| 1 | `1` | Code for the training-sequence and next-base panels, authored SVG for variant scoring. All three newly built PDFs matched the published pages pixel for pixel at 120 dpi. |
| 2 | `2` | The [reserved-test summaries](../../plot_data/mendelian_test_summary.csv) supply both performance columns and Figures S2 and S3. The [CoreWeave H100 rates](../../plot_data/h100_scoring_rates.csv) supply GPU-hours and illustrative AWS costs. |
| 3 | `3` | Panel A selects all twelve 11,000-update values and SEs from the [controlled two-region development summary](../../experiments/two_region/trajectory.csv). Panel B uses archived development strand scores at the 24 selected five-region lineage checkpoints. |
| 4 | `4` | Eight terminal W&B monitoring losses, 16 paired Marin prediction files, and Evo 2 development predictions for 1B base, 7B and 40B. The fitted exponent is 0.169713 with RMSE 0.005875. All six plotted Evo cells have per-variant support. |
| 5 | `5` | Five pinned card-derived sequence counts multiplied by 255 nucleotide tokens per row. The total is 112,975,098,510 tokens. The authored scale is 136 SVG units per 20B tokens. Exact counts round three bar ends by one SVG unit relative to the original drawing. All five displayed labels agree. |
| 6 | `6` | Run configurations, control roles and selected global monitoring losses for the 76 transfer-validation runs. |
| S1 | `S1` | SHA-256-pinned class and order TimeTree Newicks and the two cohort manifests. The rebuilt animal panel has 499 annotation and 108 projection genomes. The mammal panel has 81 and 108. The two crown ages are 750.10308 and 181.19192 Ma. |
| S2 | `S2` | Class-level pooled AUPRC on reserved test variants for Marin DNA, three Evo sizes, GPN-Star (M) and AlphaGenome 1. |
| S3 | `S3` | Class-level pooled AUPRC on the same reserved test variants for the available frozen Marin DNA 1B and Evo 2 40B probes. |
| S4 | `S4` | The same two-region summary as Figure 3A, including promoter, missense and their unweighted mean at all six checkpoints in all four arms. The [experiment record](../../experiments/two_region/README.md) links the 24 per-allele score artifacts and CPU reconstruction procedure. |
| S5 | `S5` | Out-of-fold development probabilities at the same 24 lineage checkpoints used for Figure 3. Recomputes all eight classes and the joint chromosome-bootstrap macro. |
| S6 | `S6` | Same 16 Marin files as Figure 4. Recomputes 128 AUPRCs and SEs across parameter count, consequence class, dataset and readout. |
| S7 | `S7` | S6 readouts joined to the negative monitoring loss for the matched sequence region of each model. The correlations use those regenerated coordinates. |
| S8 | `S8` | Three regional monitoring losses and the transfer configurations and controls from the same 76 runs used in Figure 6. |
| S9 | `S9` | Eight scaling run IDs with train and monitoring losses co-recorded at 34 steps each, giving 544 long-form observations, including step 0 and step 215,573. |

## Offline verification

On 30 November 2026, the archive build verified 87 input hashes with the paper at `43c3a6f` as the comparison revision. With IPv4 and IPv6 sockets disabled, it generated 16 figure PDFs and matched all 1,660 rows in the 14 plotting CSVs, including standard errors, source identifiers and missing cells. The three reconstructed sweep source tables also matched their published snapshots. The Figure 4 fit report matched at the printed precision. A clean LaTeX build with these figures and the existing Figure 2 produced a 22-page paper.

## Variant identity, selection and uncertainty

The development releases contain 16,140 Mendelian and 23,853 SGE variants. The reproduction checks every chromosome, position, ref/alt allele, label and class against the pinned development release before computing scaling AUPRC. It also checks Mendelian matched-group IDs and SGE assay accessions and genes. Both scaling readouts use the same finite-probe rows. Class AUPRC is chromosome-weighted with 1,000 chromosome-bootstrap draws and seed 0. The historical Evo probe summaries in Figure 4 can all be checked against the archived predictions, including the paired zero-shot missense values. [Archive inputs](inputs.csv) · [Evo producer record](https://github.com/Open-Athena/marin-dna/issues/131#issuecomment-4869179889)

The development mixture zero-shot benchmarks use pooled average precision and resample whole matched groups. For the five-region lineages, the macro averages classes with at least 30 groups and its zero-shot SE combines disjoint class variances. Probe metrics weight chromosomes by contributing variant count and resample chromosomes jointly across classes for the macro SE. The eight eligible Mendelian classes cover 16,100 variants. The 40 mature-miRNA variants retain their undefined probe cell. Matching the archived tables includes the missing values.

Figures 3A and S4 use the same matched-group draws across arms and checkpoints. The two-class mean weights promoter and missense equally within each draw. For Figure 3B, inherited tokens come from the run’s parent at its documented branch fraction. The staged history skips `uniform_to_uniform_1` step 29,579 and the two controls retain their first checkpoint beyond the staged horizon. That leaves eight checkpoints in each lineage. The transition lies at about 103.99B cumulative input tokens. The exported rows retain the exact coordinate, checkpoint ID, selected step, split and historical metric URI. [Mixture run records](../../plot_data/data_mixture_results.csv) · [Lineage and checkpoint selection](../../src/process_data.py)

## Archived predictions and fresh probe fits

The archive build uses recorded checkpoint outputs and the pinned two-region summary. The 37 Marin checkpoint directories in the original inventory have weight-file listings in the evaluation archive. The inventory records the source checkpoint path, available weight filenames and sizes, development scores, embeddings, probe predictions and stored metrics. A weight listing verifies object presence. This reproduction did not load or rescore the model weights. The available S3 archives cover both allele embeddings for all 24 mixture trajectory checkpoints and all three Evo models. [Checkpoint inventory](checkpoints.csv) · [Historical aggregate hashes](stored_metrics.csv)

To repeat the probe stage from embeddings, also install the experiment lockfile. This runs the full nested search separately for each eligible consequence class and model and writes the resulting out-of-fold predictions under the output directory. The outer fold holds out a whole chromosome. Inner grouped folds choose the L2 strength by average precision, fitting the feature scaler on each training fold. Inputs are concatenated reference and alternate-minus-reference embeddings, converted to float32 before subtraction. The full-development classifiers used for reserved-test scoring have a different training population. [Historical probe implementation](https://github.com/Open-Athena/marin-dna/blob/cd45a510f83209ec11aa9b17f42738dc9ee63853/snakemake/analysis/evals_v2/src/marin_dna_evals/variant_probe.py)

```sh
uv sync --project experiments --locked
AWS_PROFILE=marin-dna uv run --locked python src/reproduce_figures.py fetch S5 --refit-probes
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run --offline --locked python \
    src/reproduce_figures.py build S5 --refit-probes --output "$(mktemp -d)"
```

The following command repeats one class for the final Marin model.

```sh
archive=plot_data/remote/s3/oa-bolinas/snakemake/analysis/evals_v2/results
model=mix-v0.9-p1B-i24-exp135-m5.1-step-59158
release=plot_data/remote/https/huggingface.co/datasets/bolinas-dna/evals_mendelian_traits/resolve/4aed58e50c5dea0b878a665007af2ef9e5108e9f/train.parquet
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run --project experiments --offline --locked python \
    src/development_probes.py "$archive/scores/$model/mendelian_traits.parquet" \
    "$archive/probe/$model/mendelian_traits.parquet" --release "$release" \
    --subset synonymous_variant --output "$(mktemp -d)/predictions.parquet"
```

Two fresh CPU fits on the same 460 synonymous variants gave the following results. The Evo run emitted L-BFGS convergence warnings.

| Model | Archived AUPRC (SE) | Fresh AUPRC (SE) | Maximum absolute probability difference |
|---|---:|---:|---:|
| Marin m5.1 step 59,158 | 0.482261 (0.055184) | 0.481828 (0.055012) | 0.05604 |
| Evo 2 1B base | 0.347246 (0.056742) | 0.321987 (0.059889) | 0.98874 |

Running the historical Evo producer’s nested fitting function directly in the same environment gave identical probabilities to the new Evo refit on all 460 rows. The origin of the difference from the archived run remains unresolved. [Original fitting code](https://github.com/Open-Athena/marin-dna/blob/75a66669e90e6a6bde297415beb5e21a14b6d28f/src/marin_dna/pipelines/evals/variant_probe.py)

Fresh fits retain their own results and the command reports discrepancies against the published table. The S5 parity check uses the original out-of-fold predictions. The full nested grid across all checkpoints was not rerun.

## Historical observations and outstanding provenance

The frozen W&B records were retrieved from `eric-czech/marin` by matching the selected display names to their stable run IDs. Config fields come from the run config and tags. Terminal observations come from the run summary. Monitoring steps were checked against `sampledHistory` with the published loss keys. Six of the 76 transfer runs have state `crashed` and passed the original completion threshold. For `dna-bolinas-transfer-v0.14-p1B-beta2-6`, the summary at step 9,529 contains the loss from monitoring step 8,577 even though later history exists. The recipe preserves that observation. All eight scaling endpoints use step 215,573. Each run is addressable at `https://wandb.ai/eric-czech/marin/runs/<run_id>`. [Run configurations and selected observations](sweep_runs.csv) · [Co-sampled history](scaling_history.csv)

The historical job’s dataset revision remains unresolved separately for CDS, upstream, downstream, enhancer and ncRNA. Each corresponding row of the training inventory gives the immutable revision of the **inspected dataset card**. Sequence counts include reverse complements and overlapping windows. Per-assembly RefSeq annotation release dates and checksums are absent from the genome manifest. [Training inventory](../dataset_provenance/training_datasets.csv) · [Dataset provenance](../dataset_provenance/sources.json)

The two step-22,000 exp13 mixture score files, the step-22,000 exp21 upstream file, and the step-22,000 and step-34,000 exp27 CDS files each lack allele embeddings. Their zero-shot scores support the archived panels. The [historical experiment record](../../experiments/historical_two_region/README.md) preserves the original Figure 3A and S4 reproduction instructions. The May AlphaGenome development archive has no recorded server revision. The [fresh AlphaGenome 1 test run](../../experiments/mendelian_heldout/alphagenome1_run/README.md) records the requested checkpoint and cross-client checks. The historical GPN-Star-M and Evo development jobs have archived scores but lack precise weight revisions. Individual model and artifact entries are in the [checkpoint inventory](checkpoints.csv).
