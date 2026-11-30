# Variant scoring rates on H100

These measurements cover 9,490 held-out human Mendelian variants scored on CoreWeave H100 80 GB GPUs. A complete variant includes both alleles on both strands, likelihood and Jensen–Shannon scores, and pooled embeddings. The [five-row CSV](../../plot_data/h100_scoring_rates.csv) records the rates to six decimal places, timing denominators, GPU counts and Iris jobs.

| Configuration | Context tokens | Batch size | H100s per worker | Variants per worker-hour | Variants per H100-hour |
|---|---:|---:|---:|---:|---:|
| Marin DNA 1B, optimized fp8 | 256 | 128 | 1 | 636,094.0 | 636,094.0 |
| Marin DNA 1B, compiled bf16 | 256 | 128 | 1 | 793,923.7 | 793,923.7 |
| Evo 2 1B base | 8,192 | 16 | 1 | 10,934.6 | 10,934.6 |
| Evo 2 7B | 8,192 | 8 | 1 | 3,001.2 | 3,001.2 |
| Evo 2 40B | 8,192 | 1 | 2 | 630.2 | 315.1 |

For a throughput plot, identify each row by `method_id` and `configuration`, and use `variants_per_h100_hour` on the rate axis. For single-GPU workers, the two rates coincide. For Evo 2 40B one model replica used two H100s, and four replicas scored disjoint partitions concurrently. Its per-H100 rate divides the worker rate by two.

Marin used 255 bases plus BOS. One H100 ran BF16, FP8, FP8 and BF16 in sequence. Each segment started a fresh process, warmed up and timed three complete paired-strand passes. We used the median of all six durations per precision. The BF16 times were 34.45, 33.83, 33.81, 51.61, 60.14, 61.84 seconds, and the FP8 times were 52.57, 68.98, 54.85, 50.43, 47.89, 61.10 seconds. On this GPU the median FP8 rate was 0.80 times the BF16 rate. The first BF16 segment was faster than the last, and the two precisions' durations overlap. These rates describe this run.

Across the timed strand intervals, median sampled GPU utilization was zero in 8 of 12 FP8 intervals and 1 of 12 BF16 intervals. The sampled cgroup counters recorded no CPU throttling during the covered portions. The cause of the idle periods remains undetermined.

The initial independent jobs recorded 34.13, 33.50 and 33.41 seconds for BF16 and 27.32, 42.11 and 60.82 seconds for FP8. That spread motivated the same-GPU check. All original measurements, the four same-GPU segment records and telemetry are available at the pinned experiment commit.

Evo used 8,192 bases. The 1B and 7B timers each covered both passes over all variants after a separate warmup batch per strand. For 40B we used the first and final completed batch timestamps in each shard's progress log, giving 9,486 timed variants out of 9,490 scored and whole-second timing resolution. Marin timing includes transfers from pretokenized host tensors. Evo stages each strand's inputs on the device before timing. Rates describe the deployed context lengths and scoring implementations and exclude model setup and final artifact writes.

The experiment record contains the exact runner code, environments, input and output hashes, validation results, and CPU exporter. The SHA-256 of the paper CSV is `7dd971a001868dc5f27773526a8e283c5a0b1ba0890794a438a03ff05a5038af`. [Experiment branch](https://github.com/jeromekelleher-bot/marin-dna/tree/codex/h100-variant-scoring-rates/experiments/h100_scoring_rates) · [Commit used for this export](https://github.com/jeromekelleher-bot/marin-dna/tree/2900797c66ee749d18dae35426244fc57023ec6d/experiments/h100_scoring_rates)

The [paper reproduction recipe](../../experiments/h100_scoring_rates/README.md) runs from this repository.
