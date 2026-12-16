# Reproducing Figures 1–4 and Supplementary Figures S1–S11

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
| 1 | `1` | Panel A draws five pinned card-derived sequence counts multiplied by 255 nucleotide tokens per row, on one scale. The total is 112,975,098,510 tokens. Its two genome counts, 499 and 108, are the row counts of the cohort manifests. Code for the next-base panel, authored SVG for variant scoring. |
| 2 | `2` | The [reserved-test summaries](../../plot_data/mendelian_test_summary.csv) supply both performance columns and both panels of Figure S2. The [CoreWeave H100 rates](../../plot_data/h100_scoring_rates.csv) supply GPU-hours and illustrative AWS costs. |
| 3 | `3` | Panel A draws the sampling weights and inherited stages of the three five-region lineages from the [lineage record](../../src/local_data.py) and the plotted token coordinates. Panels B–E use archived development strand scores at the 24 selected lineage checkpoints (pooled AUPRC). Panels F and G use the out-of-fold prediction tables at the same checkpoints and compute chromosome-weighted ncRNA AUPRC for the zero-shot score and the probe on identical rows. |
| 4 | `4` | Eight smoothed training losses, 16 paired Marin prediction files, and Evo 2 development predictions for 1B base, 7B and 40B. The fitted exponent is 0.093905 with RMSE 0.002701. All six plotted Evo cells have per-variant support. |
| S1 | `S1` | SHA-256-pinned class and order TimeTree Newicks and the two cohort manifests. The rebuilt animal panel has 499 annotation and 108 projection genomes. The mammal panel has 81 and 108. The two crown ages are 750.10308 and 181.19192 Ma. |
| S2 | `S2` | Class-level pooled AUPRC and eight-class means on reserved Mendelian variants. Panel A shows the six zero-shot models. Panel B shows the available frozen Marin DNA 1B and Evo 2 40B probes. |
| S3 | `S3` | Reserved-test counts and Marin DNA 1B minus Evo 2 40B linear-probe AUPRC differences from the same eight classes and predictions as S2B. |
| S4 | `S4` | The [controlled two-region development summary](../../experiments/two_region/weighted_trajectory.csv), including promoter, missense and their unweighted mean at all six checkpoints in all four arms. The [experiment record](../../experiments/two_region/README.md) links the 24 per-allele score artifacts and CPU reconstruction procedure. |
| S5 | `S5` | The same archived strand scores as Figure 3B–E. Recomputes pooled AUPRC for all eight classes and their macro-average at the 24 lineage checkpoints. |
| S6 | `S6` | Out-of-fold development probabilities at the same 24 lineage checkpoints used for Figure 3. Recomputes all eight classes and the joint chromosome-bootstrap macro. |
| S7 | `S7` | Same 16 Marin files as Figure 4. Recomputes 128 AUPRCs and SEs across parameter count, consequence class, dataset and readout. |
| S8 | `S8` | S7 readouts joined to the negative smoothed training loss of each model. The correlations use those regenerated coordinates. |
| S9 | `S9` | Run configurations, control roles and selected global monitoring losses for the 76 transfer-validation runs. |
| S10 | `S10` | Three regional monitoring losses and the transfer configurations and controls from the same 76 runs used in Supplementary Figure S9. |
| S11 | `S11` | Eight scaling run IDs with train and monitoring losses co-recorded at 34 steps each, with individual train losses plotted at positive steps through step 215,573. |

## Offline verification

On 30 November 2026, the archive build verified 87 input hashes with the paper at `43c3a6f` as the comparison revision. With IPv4 and IPv6 sockets disabled, it generated 16 figure PDFs and matched all 1,660 rows in the 14 plotting CSVs, including standard errors, source identifiers and missing cells. The three reconstructed sweep source tables also matched their published snapshots. The Figure 4 fit report matched at the printed precision. A clean LaTeX build with these figures and the existing Figure 2 produced a 22-page paper.

The 4 December 2026 revision replaced Figure 3, added Figure S4 and renumbered the later supplementary figures. For that revision, the chromosome-weighted zero-shot ncRNA AUPRC and SE were recomputed offline from the archived strand scores of all 24 lineage checkpoints. Each used all 1,150 release-verified ncRNA variants and reproduced the stored probe-metric rows exactly. The pooled zero-shot and probe trajectory tables were re-exported byte for byte. The out-of-fold prediction file was available offline for the final Staged checkpoint alone, where all 1,150 ncRNA variants have finite probe probabilities. The prediction-level build of Figures 3 and S5 for the other 23 checkpoints, which applies the same check, has not been repeated since this revision.

A later revision on the same day moved the training-dataset bars of the former Figure 5 into Figure 1A and renumbered the hyperparameter-transfer figure from 6 to 5. The offline build of Figure 1 reads the same pinned inventory and reproduces the five token counts and their total.

## Variant identity, selection and uncertainty

The development releases contain 16,140 Mendelian and 23,853 SGE variants. The reproduction checks every chromosome, position, ref/alt allele, label and class against the pinned development release before computing scaling AUPRC. It also checks Mendelian matched-group IDs and SGE assay accessions and genes. Both scaling readouts use the same finite-probe rows. Class AUPRC is chromosome-weighted with 1,000 chromosome-bootstrap draws and seed 0. The historical Evo probe summaries in Figure 4 can all be checked against the archived predictions, including the paired zero-shot missense values. [Archive inputs](inputs.csv) · [Evo producer record](https://github.com/Open-Athena/marin-dna/issues/131#issuecomment-4869179889)

The development mixture zero-shot benchmarks use pooled average precision and resample whole matched groups. For the five-region lineages, the macro averages classes with at least 30 groups and its zero-shot SE combines disjoint class variances. Probe metrics weight chromosomes by contributing variant count and resample chromosomes jointly across classes for the macro SE. The eight eligible Mendelian classes cover 16,100 variants. The 40 mature-miRNA variants retain their undefined probe cell. Matching the archived tables includes the missing values.

Figure 3F and 3G compare the two ncRNA readouts under one metric. Each checkpoint’s probe-metric table holds chromosome-weighted AUPRC for the out-of-fold probe probability and for the negative strand-averaged LLR, computed from the same prediction table with the same chromosome weights and chromosome bootstrap. The export takes both ncRNA rows from that table (1,150 variants, 115 positives, 12 chromosomes). The archive build recomputes both from the out-of-fold prediction file and stops if any class has a partly defined probe or a nonfinite LLR, so that both readouts rank identical rows. The pooled zero-shot ncRNA trajectory remains in Figure S5. [Matched ncRNA export](../../plot_data/mixture_training_histories_ncrna.csv)

Figure S4 uses the same chromosome draws across classes, arms and checkpoints. The two-class mean weights promoter and missense equally within each draw. For Figures 3, S5 and S6, inherited tokens come from the run’s parent at its documented branch fraction. The staged history skips `uniform_to_uniform_1` step 29,579 and the two controls retain their first checkpoint beyond the staged horizon. That leaves eight checkpoints in each lineage. The transition lies at about 103.99B cumulative input tokens. The exported rows retain the exact coordinate, checkpoint ID, selected step, split and historical metric URI. [Mixture run records](../../plot_data/data_mixture_results.csv) · [Lineage and checkpoint selection](../../src/process_data.py)

## Archived predictions and fresh probe fits

The archive build uses recorded checkpoint outputs and the pinned two-region summary. The 37 Marin checkpoint directories in the original inventory have weight-file listings in the evaluation archive. The inventory records the source checkpoint path, available weight filenames and sizes, development scores, embeddings, probe predictions and stored metrics. A weight listing verifies object presence. This reproduction did not load or rescore the model weights. The available S3 archives cover both allele embeddings for all 24 five-region lineage checkpoints and all three Evo models. [Checkpoint inventory](checkpoints.csv) · [Historical aggregate hashes](stored_metrics.csv)

To repeat the probe stage from embeddings, also install the experiment lockfile. This runs the full nested search separately for each eligible consequence class and model and writes the resulting out-of-fold predictions under the output directory. The outer fold holds out a whole chromosome. Inner grouped folds choose the L2 strength by average precision, fitting the feature scaler on each training fold. Inputs are concatenated reference and alternate-minus-reference embeddings, converted to float32 before subtraction. The full-development classifiers used for reserved-test scoring have a different training population. [Historical probe implementation](https://github.com/Open-Athena/marin-dna/blob/cd45a510f83209ec11aa9b17f42738dc9ee63853/snakemake/analysis/evals_v2/src/marin_dna_evals/variant_probe.py)

```sh
uv sync --project experiments --locked
AWS_PROFILE=marin-dna uv run --locked python src/reproduce_figures.py fetch S6 --refit-probes
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run --offline --locked python \
    src/reproduce_figures.py build S6 --refit-probes --output "$(mktemp -d)"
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

Fresh fits retain their own results and the command reports discrepancies against the published table. The S6 parity check uses the original out-of-fold predictions. The full nested grid across all checkpoints was not rerun.

## Historical observations and outstanding provenance

Figures 4A and S8 derive their endpoints from 800 individual W&B `train/loss` observations, one per optimizer step from 215,474 through 215,573 for each scaling run. The stable run IDs, parameter counts, terminal steps and monitoring losses come from the archived sweep records. For each run, the endpoint calculation orders the observations by step and takes arithmetic means over the last 10, 50 and 100 steps. The figures use the 100-step mean. The reproduction build writes all seven endpoint columns to `scaling_endpoints.csv` in its output directory and checks the file byte for byte against the [original issue 605 CSV](https://github.com/Open-Athena/marin-dna/blob/df4d2b53ecb6c930c91d17002363991d38af694a/scripts/issue605/results/endpoints.csv). [Individual training losses](terminal_training_steps.csv) · [Sweep records](sweep_runs.csv)

To reproduce just the endpoint table offline, run the first two commands below. The last two independently retrieve the same 800 observations from the live W&B project and check them against the archived history.

```sh
uv run --offline --locked python src/scaling_endpoints.py > /tmp/scaling_endpoints.csv
cmp /tmp/scaling_endpoints.csv data/figure_reproduction/scaling_endpoints.csv
uv run --locked python src/scaling_endpoints.py --fetch-steps > /tmp/terminal_training_steps.csv
cmp /tmp/terminal_training_steps.csv data/figure_reproduction/terminal_training_steps.csv
```

The frozen W&B records were retrieved from `eric-czech/marin` by matching the selected display names to their stable run IDs. Config fields come from the run config and tags. Terminal observations come from the run summary. Monitoring steps were checked against `sampledHistory` with the published loss keys. Six of the 76 transfer runs have state `crashed` and passed the original completion threshold. For `dna-bolinas-transfer-v0.14-p1B-beta2-6`, the summary at step 9,529 contains the loss from monitoring step 8,577 even though later history exists. The recipe preserves that observation. All eight scaling endpoints use step 215,573. Each run is addressable at `https://wandb.ai/eric-czech/marin/runs/<run_id>`. [Run configurations and selected observations](sweep_runs.csv) · [Co-sampled history](scaling_history.csv)

The historical job’s dataset revision remains unresolved separately for CDS, upstream, downstream, enhancer and ncRNA. Each corresponding row of the training inventory gives the immutable revision of the **inspected dataset card**. Sequence counts include reverse complements and overlapping windows. Per-assembly RefSeq annotation release dates and checksums are absent from the genome manifest. [Training inventory](../dataset_provenance/training_datasets.csv) · [Dataset provenance](../dataset_provenance/sources.json)

The two step-22,000 exp13 mixture score files, the step-22,000 exp21 upstream file, and the step-22,000 and step-34,000 exp27 CDS files each lack allele embeddings. Their zero-shot scores support the archived panels. The [historical experiment record](../../experiments/historical_two_region/README.md) preserves the reproduction instructions for the original two-region endpoint panel and specialist figure, which predate the current figure numbering. The May AlphaGenome development archive has no recorded server revision. The [fresh AlphaGenome 1 test run](../../experiments/mendelian_heldout/alphagenome1_run/README.md) records the requested checkpoint and cross-client checks. The historical GPN-Star-M and Evo development jobs have archived scores but lack precise weight revisions. Individual model and artifact entries are in the [checkpoint inventory](checkpoints.csv).
