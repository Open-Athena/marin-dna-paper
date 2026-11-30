# Evo 2 40B hardware comparison

Run `make reproduce-evo2_hardware` to rebuild `plot_data/evo2_hardware_scores.csv`. Set `FIGURE_FETCH=1`, `AWS_PROFILE` and `CW_PROFILE` for the first download. The five inputs in the [manifest](sources.json) are cached under `plot_data/remote/paper-experiments/hardware/`.

The [exporter](export_scores.py) checks file sizes and hashes before loading the classifiers. It matches variant identities and labels to the eight-row development panel, applies the original frozen probes, and compares scores and embeddings against the historical GH200 run. The [GB200](runs/gb200/) and [H100](runs/h100/) records preserve the panel audit, environment and comparisons. In the published run all H100 scores and embedding elements matched the GH200 archive.

To repeat GPU scoring, use the `gb200` or `h100` configuration in the [launch guide](../README.md). Both jobs read the first eight variants from the pinned release and use Evo 2 40B at context 8,192 and batch size one. Each job writes the eight-row score Parquet and environment inventory.

To evaluate fresh Parquets against the original acceptance thresholds, use the local reference cache and a new output path. The panel audit can also be rebuilt independently from the indexed and plain FASTA and the two GH200 score archives.

```sh
uv run --locked --project experiments python -m experiments.evo2_hardware.export_scores \
    --cache plot_data/remote/paper-experiments/hardware --gb200 gb200-eight.parquet --h100 h100-eight.parquet --output comparison.csv
uv run --locked --project experiments python -m experiments.evo2_hardware.audit_panel \
    --cache plot_data/remote/paper-experiments/hardware --fetch --output-dir /tmp/panel
```

[Reported hardware differences](../../data/evo2_hardware/README.md) · [Original launchers, validators and worker scripts](https://github.com/jeromekelleher-bot/marin-dna/tree/b5916b3dc11d32c2de6237cde2a864dfd463b73c/experiments/evo2_hardware)
