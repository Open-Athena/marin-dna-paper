.DEFAULT_GOAL := all
FIGURE_PYTHON ?= uv run --locked python
PLOT := $(FIGURE_PYTHON) src/plot.py
PROCESS_DATA := $(FIGURE_PYTHON) src/process_data.py
FIGURE_CODE := src/plot.py src/plot_dataset_timetree.py src/local_data.py src/metrics.py pyproject.toml uv.lock

DATA_FIGURES := mixture_training_histories vep_by_model_size vep_by_sequence_likelihood missense_readout_scaling mixture_zero_shot_trajectories mixture_probe_trajectories mendelian_comparison regional_probe_differences hyperparameter_transfer regional_hyperparameter_transfer sequence_loss_scaling vep_performance_vs_throughput dataset_timetree
SUMMARY_FIGURES := two_region_trajectories
SCHEMATIC_FIGURES := multispecies_training_sequences next_base_prediction
ARTWORK_FIGURES := variant_scoring_workflow
ALL_FIGURES := $(DATA_FIGURES) $(SUMMARY_FIGURES) $(SCHEMATIC_FIGURES) $(ARTWORK_FIGURES)
FIGURE_OUTPUTS := $(addprefix figures/,$(addsuffix .pdf,$(ALL_FIGURES))) figures/sequence_loss_scaling_fit.txt

CSV_mixture_training_histories := plot_data/mixture_zero_shot_trajectories.csv plot_data/mixture_training_histories_ncrna.csv
CSV_vep_by_model_size := plot_data/vep_by_model_size.csv
CSV_vep_by_sequence_likelihood := plot_data/vep_by_sequence_likelihood.csv
CSV_missense_readout_scaling := plot_data/missense_readout_scaling.csv plot_data/smoothed_training_loss.csv plot_data/vep_by_model_size.csv
CSV_mixture_zero_shot_trajectories := plot_data/mixture_zero_shot_trajectories.csv
CSV_mixture_probe_trajectories := plot_data/mixture_probe_trajectories.csv
CSV_mendelian_comparison := plot_data/mendelian_test_summary.csv
CSV_regional_probe_differences := plot_data/mendelian_test_summary.csv
CSV_two_region_trajectories := experiments/two_region/weighted_trajectory.csv
CSV_hyperparameter_transfer := plot_data/hyperparameter_transfer.csv
CSV_regional_hyperparameter_transfer := plot_data/regional_hyperparameter_transfer.csv
CSV_sequence_loss_scaling := plot_data/sequence_loss_scaling_results.csv plot_data/sequence_loss_scaling_history.csv
CSV_vep_performance_vs_throughput := plot_data/mendelian_test_summary.csv plot_data/h100_scoring_rates.csv
CSV_multispecies_training_sequences := data/dataset_provenance/training_datasets.csv data/dataset_provenance/annotation_genomes.tsv data/dataset_provenance/projection_species.tsv
CSV_dataset_timetree := plot_data/dataset_timetree.csv
CSV_variant_scoring_workflow := figures/variant_scoring_workflow.svg
FIGURE_INPUTS := $(sort $(foreach name,$(ALL_FIGURES),$(CSV_$(name))))

.PHONY: all figures figures-all process-data fetch-data fetch-sweeps figure-clean clean mrproper
all: paper.pdf
# All rendering is offline. Missing exports fail rather than silently fetching.
figures: $(FIGURE_OUTPUTS)
figures-all:
	$(PLOT) $(ALL_FIGURES)
process-data:
	$(PROCESS_DATA) all
fetch-data:
	$(PROCESS_DATA) --fetch all
fetch-sweeps:
	$(FIGURE_PYTHON) src/fetch_sweeps.py

EXPERIMENT := uv run --project experiments --locked python -m experiments.reproduce
.PHONY: reproduce-vep_performance_vs_throughput reproduce-evo2_hardware reproduce-h100_scoring_rates
reproduce-vep_performance_vs_throughput: data-vep_performance_vs_throughput
	$(MAKE) figure-vep_performance_vs_throughput figure-mendelian_comparison figure-regional_probe_differences
.PHONY: reproduce-portability
reproduce-portability:
	uv run --locked --project experiments python -m experiments.portability.summarize experiments/portability/results --publication --latex experiments/portability/table_rows.tex

reproduce-evo2_hardware:
	$(EXPERIMENT) hardware $(if $(filter 1,$(FIGURE_FETCH)),--fetch)
reproduce-h100_scoring_rates:
	$(EXPERIMENT) rates

# Preparation is explicit and never a prerequisite of normal rendering.
define data_targets
.PHONY: data-$(1) fetch-data-$(1) fetch-figure-$(1)
data-$(1):
	$$(PROCESS_DATA) $(1)
fetch-data-$(1):
	$$(PROCESS_DATA) --fetch $(1)
fetch-figure-$(1): fetch-data-$(1)
	$$(MAKE) figure-$(1)
endef
$(foreach name,$(DATA_FIGURES),$(eval $(call data_targets,$(name))))

# One process renders every figure in a few seconds, so a change to the
# plotting code or to any input rebuilds them all.
$(FIGURE_OUTPUTS) &: $(FIGURE_CODE) $(FIGURE_INPUTS)
	$(PLOT) $(ALL_FIGURES)

define plot_targets
.PHONY: figure-$(1)
figure-$(1):
	$$(PLOT) $(1)
endef
$(foreach name,$(ALL_FIGURES),$(eval $(call plot_targets,$(name))))

# These figures have no archived measurements to fetch.
$(foreach name,$(SUMMARY_FIGURES) $(SCHEMATIC_FIGURES) $(ARTWORK_FIGURES),$(eval .PHONY: fetch-figure-$(name)))
$(foreach name,$(SUMMARY_FIGURES) $(SCHEMATIC_FIGURES) $(ARTWORK_FIGURES),$(eval fetch-figure-$(name): figure-$(name)))

# Figures are built explicitly with `make figures` or `make figure-<name>`.
paper.pdf: paper.tex experiments/portability/table_rows.tex paper.bib oup-contemporary.cls vancouver-authoryear.bst
	pdflatex -interaction=nonstopmode -halt-on-error paper.tex
	@if grep -q '\\citation{' paper.aux && grep -q '\\bibdata{' paper.aux; then bibtex paper; fi
	pdflatex -interaction=nonstopmode -halt-on-error paper.tex
	pdflatex -interaction=nonstopmode -halt-on-error paper.tex

figure-clean:
	rm -f $(FIGURE_OUTPUTS)
clean:
	rm -f paper.aux paper.log paper.out paper.bbl paper.blg paper.fls paper.fdb_latexmk paper.synctex.gz
mrproper: clean
	rm -f paper.pdf
