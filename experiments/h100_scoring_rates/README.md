# H100 variant scoring throughput

`make reproduce-h100_scoring_rates` rebuilds the five archived rows from the bundled [timing records](records/). The [exporter](export_rates.py) takes the median of six paired-strand durations per Marin precision. The smaller Evo models have separate strand timings. The four Evo 40B shards use the first and last completed batch timestamps; each worker's rate is divided by two for its two GPUs.

To verify the bundled summaries against the original logs, use a CoreWeave credentials profile and a local cache directory.

```sh
CW_PROFILE=coreweave uv run --locked --project experiments python -m experiments.h100_scoring_rates.fetch_timings /tmp/h100-logs
uv run --locked --project experiments python -m experiments.h100_scoring_rates.export_rates --archive /tmp/h100-logs --output /tmp/rates.csv
cmp /tmp/rates.csv plot_data/h100_scoring_rates.csv
```

The [launcher](../README.md) accepts `paired` to repeat the BF16, FP8, FP8, BF16 sequence on one H100. Each segment warms up a new process and times three complete passes per strand. Use `evo1b`, `evo7b` or `evo40b` for the Evo jobs. New jobs publish scores, timings or progress logs, environment inventories and completion records to the printed output prefix. Check downloaded scores with `python -m experiments.h100_scoring_rates.check_scores CONFIGURATION test.parquet scores.parquet` in the experiment environment.

[Manifest and original job IDs](sources.json) · [Reported rates and timing definitions](../../data/h100_scoring_rates/README.md) · [Historical workers and telemetry](https://github.com/jeromekelleher-bot/marin-dna/tree/2900797c66ee749d18dae35426244fc57023ec6d/experiments/h100_scoring_rates)

## Supplementary Table S1 and Figure 2

Batch sizes count variants on one strand. A full Marin batch processes 128 shared prefixes and the 256 reference and alternate suffixes. Timed passes include fetching the padded batches from the loader, host-to-device transfer, scoring both alleles, pooling embeddings and collecting results on the host. Evo stages each strand's input tensors on the GPU before timing and scores both full allele windows per variant. The 40B estimate uses differences between completed-batch timestamps per strand and shard. Final output writes and cross-strand reduction are outside these intervals. [Marin worker](../workers/timed_marin.py) · [Evo worker](../workers/score_evo2.py) · [40B timing endpoints](records/evo40b/shard-times.json)

For the 9,490 variants, six BF16 passes gave a median paired-strand time of 43.031841 s. The fastest and slowest passes (33.807792 and 61.839555 s) imply 0.990–1.810 H100-hours per million. Holding the Evo rates fixed, the observed range gives 1,753–3,207 times the throughput of Evo 2 40B or 50.5–92.4 times that of Evo 2 1B. These are observed extremes. The first segment's six strand intervals had median sampled GPU utilization of 99–100%, versus 0–100% in the final segment on the same GPU. Sampled cgroup counters recorded no CPU throttling. The telemetry does not identify the cause of the slower segment. [Intervals and telemetry](records/paired/strand-telemetry.csv)

Figure 2 divides one million by each rate before rounding, then multiplies by $6.88 per H100-hour. The archived shared Linux on-demand row for `BoxUsage:p5.48xlarge`, SKU `3D4V8UAYEMB38GU2`, lists $55.04 per hour in US East (N. Virginia) with eight GPUs. The recorded access date is 30 November 2026. At full utilization the estimates before display rounding are $8.67 (Marin), $629.19 (Evo 1B), $2,292.41 (7B) and $21,833.73 (40B). They exclude setup, storage, transfer and other overheads. [Dated AWS offer](https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonEC2/20261124231417/us-east-1/index.csv) · [GPU specifications](https://aws.amazon.com/ec2/instance-types/p5/) · [Figure code](../../src/plot.py)
