# Marin DNA paper

Work in progress.

Sources: [Marin DNA blog](https://openathena.ai/blog/marin-dna/),
[Marin DNA experiments](https://github.com/Open-Athena/marin-dna), and
[VCZ publication template](https://github.com/sgkit-dev/vcf-zarr-publication).

For the training experiments, the [architecture and training records](data/training_provenance/)
give model dimensions, per-experiment token budgets and batch sizes, and links to the versioned configurations.

## Build the paper and figures

Building the paper from existing figures needs GNU Make 4.3 or later,
`pdflatex`, and BibTeX. To rebuild figures, install the plotting environment
with `uv sync --locked` and the Lato font (`fonts-lato` on Debian and Ubuntu).

Empirical plots render from CSVs checked into `plot_data/` and the [two-region trajectory table](experiments/two_region/weighted_trajectory.csv) for Supplementary Figure S4. Figure 1A draws its bars from the pinned training-dataset inventory in `data/dataset_provenance/`, and its genome counts from the two cohort manifests there. No AWS
credentials, raw Parquets, network access, or untracked caches are needed to
render. The other schematics use local Python code or source SVG artwork rather than
measurement tables.

```sh
make                                      # paper.pdf using existing figures
make -B paper.pdf                         # Rebuild paper after figure-only changes
make figures                              # All figures, if code or inputs changed
make figures-all                          # Force regeneration of every figure
make figure-vep_by_model_size              # One figure
uv run --locked python src/plot.py --help
uv run --locked python src/plot.py --output-dir /tmp/figures vep_by_model_size mendelian_comparison
```

Plot commands, CSV basenames, and figure filenames share descriptive labels,
not manuscript figure numbers. Figures 2, S2 and S3 read `mendelian_test_summary.csv`, including
the compiled BF16 H100 Marin zero-shot estimates. Figure 2 uses
`h100_scoring_rates.csv` for the time and cost estimates. A figure with multiple tables adds a descriptive
suffix, such as `mixture_training_histories_ncrna.csv`. Figure 3
(`mixture_training_histories`) also reads `mixture_zero_shot_trajectories.csv`,
the table behind the complete zero-shot display in Supplementary Figure S5.

Paper builds do not rebuild figures or invoke `uv`. Build figures explicitly
with the targets above. `make figures` renders every figure in one process,
which takes a few seconds, whenever the plotting code or any input has changed.
`plot.py` accepts several figure names and builds them in the same way.
Figures are written as PDF only; `missense_readout_scaling` also writes the
fitted-parameter report `sequence_loss_scaling_fit.txt`. Source SVG diagrams
remain editable and are converted to PDF. The plotting code's original license
is retained in `src/LICENSE`.

Keep the Python environment on a local disk. Importing the plotting libraries
from a network or shared filesystem can take longer than drawing the figures.

## Reproduce the published measurements

From the repository root, fetch the frozen source inputs once, then rebuild into an empty directory:

```sh
uv sync --locked
uv sync --project experiments --locked
AWS_PROFILE=marin-dna uv run --locked python src/reproduce_figures.py fetch all
uv run --offline --locked python src/reproduce_figures.py build all --output "$(mktemp -d)"
```

You can replace `all` with manuscript figure numbers, for example `4 S7 S8`.
The [figure reproduction guide](data/figure_reproduction/README.md) identifies each panel’s
starting point, the archived checkpoint inventories, the separate probe-refitting command
and the results of the offline checks. Figures 2, S2 and S3 share the held-out experiment below.

## Prepare plotting data

`src/process_data.py` contains the S3 metric/prediction processing and exposes
Click commands named after each data-driven figure, plus `all`. Processing is
separate from rendering and only runs when explicitly requested:

```sh
uv run --locked python src/process_data.py --help
make process-data                         # Re-export all using cached sources
make data-vep_by_model_size                # One export using cached sources
AWS_PROFILE=marin-dna make fetch-data      # Fetch missing sources and export all
AWS_PROFILE=marin-dna make fetch-data-vep_by_model_size
AWS_PROFILE=marin-dna make fetch-figure-vep_by_model_size  # Export, then render
uv run --locked python src/process_data.py --output-dir /tmp/plot-data vep_by_model_size
```

The script preserves the original evaluation methods: scaling readouts use the
same finite-probe variants and chromosome-weighted AUPRC with 1,000 bootstrap
replicates and seed 0; leaderboard and lineage exports retain stored metrics
and standard errors. Mixture trajectories preserve the former supplementary
checkpoint selection and horizon, including its deliberate pre-transition
omission. The upstream/CDS comparison uses the four standard Marin DNA
1B runs at six checkpoints up to 11,000 updates. The two-class mean gives promoter and
missense equal weight. Chromosome-weighted AUPRC uses paired chromosome draws
across classes, arms and checkpoints. The full trajectories and
paired endpoint intervals are in the [two-region experiment](experiments/two_region/README.md).
The five-region histories use the stored eight-class result. The two ncRNA
readouts in Figure 3F,G are the chromosome-weighted zero-shot and probe rows
of the same stored probe-metric table for each checkpoint.
Undefined benchmark cells remain missing rather than being imputed.

The CSVs retain the values consumed by the plots, with source URIs and model or
checkpoint identifiers on externally derived metric tables. AUPRC values and
SEs in the plotting tables are fractions. Token coordinates are unrounded.
Readers preserve floating-point precision through the CSV round trip.

Original S3 and pinned public benchmark inputs are cached under the gitignored
`plot_data/remote/` directory. `--fetch` (or `FIGURE_FETCH=1`) retrieves missing
inputs; it does not refresh already cached snapshots. A preparation failure
leaves that figure's existing exports intact. Source metric values are not
estimated from figure images.

The transfer and loss-scaling commands prepare figure-specific
CSVs from the existing frozen source CSVs in `plot_data/`. Those snapshots are
retained as provenance and inputs to processing. `make fetch-sweeps` remains
the separate, explicit W&B source-refresh command; after refreshing sources,
run `process_data.py` to update plotting exports.

## Cohort time tree

`process_data.py dataset_timetree` exports dated tree nodes, parent relationships,
labels, source hashes, and cohort counts to `plot_data/dataset_timetree.csv`.
Preparation uses cached TimeTree higher-taxon Newick exports and the manifests
in `data/dataset_provenance/`; `--fetch` retrieves missing public exports.
`plot.py dataset_timetree` renders only the bundled node CSV. Collapsed nodes
retain their original ages, and the two panels retain distinct time axes.
Terminal branches include diversification hidden inside each taxonomic group;
this is not a species tree inferred from the training data.

## Cleanup and scientific checks

`make figure-clean` removes generated artwork while keeping all source CSVs and
SVG diagrams, so `make figures` can rebuild offline. `make clean` removes LaTeX
intermediates; `make mrproper` also removes `paper.pdf`.

Run the checks of the metric calculations and archived inputs with:

```sh
uv run --locked python -m unittest discover -s tests
```

## Reproduce the scoring experiments

Run these from the paper repository root. The CPU analysis uses its own small lockfile to match the versions used with the archived classifiers.

```sh
make reproduce-h100_scoring_rates               # From the bundled timing records, offline
make reproduce-evo2_hardware                    # From cached score bundles and classifiers
make reproduce-vep_performance_vs_throughput    # From archived test predictions and timing records
```

For the first download of the hardware or held-out inputs, set `FIGURE_FETCH=1`, `AWS_PROFILE` and `CW_PROFILE` (CoreWeave object storage). The cache lives in `plot_data/remote/paper-experiments/`. Ordinary figure rendering still needs only the committed CSVs. Use `uv run --project experiments --locked python -m experiments.reproduce --help` for alternate cache or output directories.

The [experiment guide](experiments/README.md) covers each analysis, the original run records, and the paper-owned Iris commands for repeating GPU measurements.
The [zero-shot comparator protocol](experiments/mendelian_heldout/README.md#reserved-test-zero-shot-comparators) reproduces the GPN-Star-M and AlphaGenome 1 results on reserved chromosomes from archived scores.

### Genome coverage and species representation

Run `uv run --extra coverage-analysis python src/genome_coverage.py` to reproduce the species and reference CSVs and the JSON summary in `data/dataset_provenance/`. The first run downloads the five pinned training releases, NCBI assembly reports and the sequence-index metadata of the Zoonomia 447-mammal alignment. It verifies each compressed shard against its published SHA-256 and caches coordinate extracts in `plot_data/remote/genome_coverage/`.

Example counts include both sequence orientations. Coverage counts genomic positions once across overlapping windows, orientations and functional regions. Reference denominators include all contigs in each NCBI assembly report or HAL target, including contigs with zero training windows. On the NCBI side this includes organelles, alternate loci and patches where present, so totals can differ from the assembly-size column of the cohort manifest.

The pooled and species-level bounds use the RefSeq reference when a species appears in both cohorts, and the HAL target otherwise. The lower bound includes projection intervals on verified common contigs. The upper bound allows each covered base on an unresolved HAL contig to contribute at most one additional base on the chosen reference, capped by its size. Per-cohort coverage is measured directly in each cohort's own coordinates.

Expected draws per million use each species' share of the released records within each region and the region weights for the principal staged Marin DNA 1B model. The full-run estimate weights the two stages by their cumulative input-token budgets. The CSV identifies species by their manifest names, normalizing the alignment's `Ateles_geoffroyi_a` sample to `Ateles geoffroyi`.
