# Reproduce the 100-variant hardware comparison

The frozen [manifest](../workers/panel100.csv) samples ten positives and ninety controls from the pinned reserved-chromosome Mendelian test release with seed 42. It contains 44 missense, 27 splicing, ten 5′ UTR, six noncoding transcript exon, five TSS-proximal, three 3′ UTR, three synonymous, and two distal variants. All positions are 1-based GRCh38. A row's scalar score is the negative mean of forward- and reverse-strand alternate-minus-reference log-likelihood ratios.

Run these commands from the paper repository root. The existing [reproduction guide](../README.md) describes Iris credentials and the CoreWeave input cache. Use the locked experiments environment for preparation, collection and analysis.

```sh
py() { uv run --locked --project experiments python "$@"; }
cache=plot_data/remote/paper-experiments
py -m experiments.portability.prepare "$cache/test.parquet" --output /tmp/panel.csv
cmp /tmp/panel.csv experiments/workers/panel100.csv
py -m experiments.portability.archive "$cache" /tmp/archive.csv
```

The [archived H100 scores](archived_h100.csv) come from scoring the full release and then extracting the panel. A fresh panel run changes FP8 batch composition and scaling history. The archived rows are an independent cross-check.

## Launch

Point `MARIN` at a Marin checkout with the Iris CLI installed. Select a CoreWeave profile with `CW_PROFILE`, or supply standard AWS environment credentials for the input store. Each GPU submission prints a unique S3 output prefix. Omit `--submit` to preview.

```sh
gpu() {
    py -m experiments.launch "$@" --panel100 --submit \
        --iris "$MARIN/.venv/bin/iris" --config "$MARIN/lib/iris/config/marin.yaml"
}
gpu h100
gpu gb200
gpu paired
gpu paired --blackwell
py -m experiments.portability.launch_tpu "$MARIN" "$HARNESS"
```

`HARNESS` is `harness.parquet` from the [paired-control input bundle](../h100_scoring_rates/sources.json). The TPU launcher verifies the full input hash and stages only the two strands of the 100 selected alleles with the locked Marin source. The TPU worker loads the pinned Hugging Face checkpoint into Levanter Qwen3, checks the tokenizer output allele by allele, and scores the two completions with a causal mask and four-nucleotide FP32 log-softmax. It records scores and device metadata in the job log. The TPU job requests a preemptible v6e-4 slice and runs inference on one chip.

Evo uses the original 40B checkpoint at 8,192 bases, batch one, on two H100s or one GB200. Each Marin GPU job scores BF16 followed by optimized delayed-scaling FP8 on one device, at BOS plus 255 bases, batch 128, with the same padding and warm-up. The Blackwell worker uses Arm NVIDIA libraries. The table compares deployed configurations including runtime and sharding.

## Collect and rebuild

Use the output prefixes from the four GPU submissions in launch order. The collector verifies S3 checksums, retains both strand scores and the average, and records source and local digests. Use a successful TPU job's ID for the log.

```sh
py -m experiments.portability.collect results \
    --evo-h100 "$EVO_H100" --evo-gb200 "$EVO_GB200" \
    --marin-h100 "$MARIN_H100" --marin-gb200 "$MARIN_GB200"
"$MARIN/.venv/bin/iris" --cluster marin job logs "$TPU_JOB" --substring S5_ --max-lines 5000 > results/tpu.log
py -m experiments.portability.summarize results --tpu-log results/tpu.log
```

Once all seven score files exist, `py -m experiments.portability.summarize results` is CPU-only. It checks complete allele alignment, finite strand scores and the score sign convention, then emits the six comparisons as CSV. Sign changes include transitions to or from zero. The rank statistic is Spearman correlation.

The [run record](runs.json) lists the Iris jobs, including the unsuccessful setup attempts. The successful TPU configuration uses a one-device JAX mesh. Both GPU precisions on GB200 use the pinned Arm wheels for PyTorch and Transformer Engine. The TPU elapsed time starts in the scorer before checkpoint loading and ends after the last strand. Iris scheduling and dependency installation have separate timings.

For the manuscript, `make reproduce-portability` selects the two BF16 cross-platform comparisons and the original Evo 2 comparison, in that order. The sample size appears once in the caption.
