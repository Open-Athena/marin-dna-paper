# H100 variant scoring throughput

`make reproduce-h100_scoring_rates` rebuilds the five published rows from the bundled [timing records](records/). The [exporter](export_rates.py) takes the median of six paired-strand durations per Marin precision. The smaller Evo models have separate strand timings. The four Evo 40B shards use the first and last completed batch timestamps; each worker's rate is divided by two for its two GPUs.

To verify the bundled summaries against the original logs, use a CoreWeave credentials profile and a local cache directory.

```sh
CW_PROFILE=coreweave uv run --locked --project experiments python -m experiments.h100_scoring_rates.fetch_timings /tmp/h100-logs
uv run --locked --project experiments python -m experiments.h100_scoring_rates.export_rates --archive /tmp/h100-logs --output /tmp/rates.csv
cmp /tmp/rates.csv plot_data/h100_scoring_rates.csv
```

The [launcher](../README.md) accepts `paired` to repeat the BF16, FP8, FP8, BF16 sequence on one H100. Each segment warms up a new process and times three complete passes per strand. Use `evo1b`, `evo7b` or `evo40b` for the Evo jobs. New jobs publish scores, timings or progress logs, environment inventories and completion records to the printed output prefix. Check downloaded scores with `python -m experiments.h100_scoring_rates.check_scores CONFIGURATION test.parquet scores.parquet` in the experiment environment.

[Manifest and original job IDs](sources.json) · [Reported rates and timing definitions](../../data/h100_scoring_rates/README.md) · [Historical workers and telemetry](https://github.com/jeromekelleher-bot/marin-dna/tree/2900797c66ee749d18dae35426244fc57023ec6d/experiments/h100_scoring_rates)
