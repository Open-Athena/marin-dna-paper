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

## Historical scope

The matched [100-variant cross-platform experiment](../portability/README.md) supersedes this development-panel check in the manuscript. The original question was whether Blackwell reproduced the historical GH200 outputs. All eight controls came from the beginning of the Mendelian development release at revision `4aed58e5`. The [source manifest](sources.json) pins the release Parquet, genome, weights and score bundles. Both new deployments used Arc weights at `d529aa57`, native FP8 input projections, CUDA 12.9, NVIDIA PyTorch 25.04, Evo 2 0.6.0 and Vortex 1.1.0. The architecture-specific libraries and model sharding differed. The per-device run records above preserve the image and weight digests, input panel, frozen probes and environment. The [eight-variant results](../../data/evo2_hardware/README.md) document the sign changes, embedding and probe checks, and limitations.

### Companion Marin DNA check on RTX PRO 6000

This earlier investigation asked whether a BF16 run on a Blackwell Server Edition GPU recovered archived BRCA1 development AUPRCs. A saved Marimo session scored all 2,751 BRCA1 SGE development variants (598 positives) on one RTX PRO 6000, using `marin-dna-exp135-m5.1@c0676b20`, `evals_sge@225d3d1e`, PyTorch 2.13.0 and CUDA 13.0. Compiled BF16 inference used BOS plus 255 bases, both strands, batch 128 and both allele embeddings. The scalar readout was the negative strand-averaged LLR.

| Cohort | Variants | Archive AUPRC | RTX PRO 6000 AUPRC |
|---|---:|---:|---:|
| Pooled | 2,751 | 0.38840 | 0.38831 |
| Missense | 2,010 | 0.40346 | 0.40348 |
| Splicing | 741 | 0.30782 | 0.30723 |

The largest absolute AUPRC difference was 0.00059. The archive GPU is unverified and this comparison establishes aggregate accuracy only. Neither historical portability study measured matched steady-state throughput across generations. [Executed notebook output](https://github.com/Open-Athena/marin-dna/blob/7f5a000921f0fd25f84f5a5ebbb4815ecdf2a788/examples/__marimo__/session/model_inference_and_vep.py.json) · [Archived SGE metrics](https://s3.console.aws.amazon.com/s3/object/oa-bolinas?prefix=snakemake/analysis/evals_v2/results/metrics/mix-v0.9-p1B-i24-exp135-m5.1-step-59158/sge.parquet)

To reproduce the RTX check on a BF16-capable CUDA GPU, run the following from a Marin DNA checkout and execute the notebook cells. The notebook declares the environment and pins model and dataset revisions. [Notebook and execution guide](https://github.com/Open-Athena/marin-dna/tree/7f5a000921f0fd25f84f5a5ebbb4815ecdf2a788/examples)

```sh
git worktree add --detach ../marin-dna-brca1-rtx 7f5a000921f0fd25f84f5a5ebbb4815ecdf2a788
cd ../marin-dna-brca1-rtx
uv run marimo edit examples/model_inference_and_vep.py
```
