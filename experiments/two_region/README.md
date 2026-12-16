# Upstream and coding sequence mixtures

The four Marin DNA 1B runs each completed 11,000 optimizer updates on four H100s at Iris batch priority.
At 8,192 sequences of 256 tokens per update, each run saw 23,068,672,000 input tokens.
The upstream/CDS sampling weights were 100/0, 0/100, 50/50 and proportional to the 68,286,166 upstream and 242,334,716 CDS examples in the pinned releases.
Each run used the same initialization seed and training recipe.

- [Training code and input revisions](https://github.com/jeromekelleher-bot/marin-dna/tree/2df862db986f94fd0d516470d4e34938a7156366/experiments/exp602_two_region)
- [Training job receipts](https://github.com/jeromekelleher-bot/marin-dna/blob/2d3c6b8a380197e8d22224e195141c2decd058e0/experiments/exp602_two_region/h100/production-submissions.json)
- [Evaluation implementation and checksum inventory for the 24 checkpoints](https://github.com/jeromekelleher-bot/marin-dna/tree/2d3c6b8a380197e8d22224e195141c2decd058e0/experiments/exp602_two_region/evaluation)
- [Experiment PR](https://github.com/Open-Athena/marin-dna/pull/603) and [paper issue](https://github.com/Open-Athena/marin-dna-paper/issues/24)

The evaluation uses the same 2,050 promoter and 5,800 missense development variants at each checkpoint.
Each matched group contains one positive and nine controls.
The six matched exposures are 1,000, 3,000, 5,000, 7,000, 9,000 and 11,000 completed updates. The archive labels are one less than the update counts. The [checkpoint inventory](checkpoints.csv) identifies every checkpoint and its per-allele zero-shot scores by URI, size and SHA-256.

## Chromosome-weighted results at 23.07B input tokens

| Mixture | Zero-shot promoter (%) | Zero-shot missense (%) | Two-class mean (%) |
| --- | ---: | ---: | ---: |
| Upstream only | 41.62 | 15.95 | 28.78 |
| CDS only | 13.12 | 43.04 | 28.08 |
| Dataset-proportional | 16.53 | 44.28 | 30.41 |
| Balanced | 17.29 | 47.24 | 32.26 |

| Balanced minus comparator | Missense difference, pp (95% CI) | Two-class mean difference, pp (95% CI) |
| --- | ---: | ---: |
| CDS only | +4.19 (+1.40, +6.77) | +4.18 (+1.82, +6.12) |
| Dataset-proportional | +2.95 (+0.14, +5.62) | +1.85 (−0.15, +3.18) |

The balanced mixture leads on zero-shot missense prediction with both aggregation methods. Both weighted missense contrasts have positive lower bounds. For the two-class mean, the interval against dataset-proportional includes zero after chromosome weighting. Proportional exceeds balanced at each of the first three checkpoints and balanced exceeds proportional at the last three. CDS only leads all four arms at 3,000 updates.

All 24 archived score files contain the two strand LLRs and their negative mean. The analysis verified the checksums, release alleles, labels and match groups, and checked the original pooled AUPRCs for both classes at every checkpoint. The workspace had no allele embeddings or out-of-fold probe predictions for these four arms. Access to all 24 weight archives required authentication. Panels D–F consequently have no observations. The probe ranking and its endpoint contrasts remain undetermined.

The [weighted trajectories](weighted_trajectory.csv) include the paired bootstrap SEs. The [weighted endpoint contrasts](weighted_endpoint_contrasts.csv) give percentile intervals. Values in the CSVs are fractions. Each estimate weights within-chromosome average precision by the number of variants on chromosomes with both labels. The 1,000 shared draws (seed 0) resample the union of contributing chromosomes across classes, mixtures, checkpoints and readouts. Each draw recomputes the two class values, their simple mean and the paired differences. The intervals describe variation over evaluation chromosomes at one fixed training seed.

## Reproduction

From the paper root, set `CACHE` to the per-arm score cache and `DATA` to the directory containing the pinned development release and reference genome. For the CPU analysis the only required input in `DATA` is `train.parquet`. The published score layout is `$CACHE/<arm>/scores-<completed updates>.parquet`. Add `--fetch` to retrieve missing scores using the CoreWeave profile configured through `CW_PROFILE` (default `coreweave`).

```bash
PYTHONPATH=src uv run --locked --project experiments python -m experiments.two_region.analyze \
    --release "$DATA/train.parquet" --cache "$CACHE"
make figure-two_region_trajectories
```

On a BF16 CUDA worker, use the locked original S4 `snakemake/analysis/evals_v2` Python environment with its dashboard dependency group. The local checkpoint layout is `$CACHE/<arm>/checkpoint-<zero-based label>.tar`. Extraction skips existing embedding caches. With `--fetch` it stages uncached archives one at a time. The optional `--arm` and `--step` select individual checkpoints. [Pinned inference environment and input manifest](https://github.com/jeromekelleher-bot/marin-dna/tree/2d3c6b8a380197e8d22224e195141c2decd058e0/experiments/exp602_two_region/evaluation)

```bash
PYTHONPATH=src "$EVAL_PYTHON" -m experiments.two_region.extract \
    --data "$DATA" --cache "$CACHE" --fetch
```

Rerun the CPU analysis after extraction. It uses the S6 fitting function on each available pair of reference and alternate embeddings, separately by class. Features concatenate the reference representation and alternate-minus-reference difference. Each outer fold holds out a chromosome. Grouped inner folds choose among 17 L2 regularization strengths using average precision, with feature standardization fitted inside each training fold. The analysis caches the out-of-fold probabilities beside the embeddings and verifies allele and checkpoint identity on reuse. [Extraction](extract.py) · [Analysis](analyze.py) · [S6 probe implementation](../../src/development_probes.py)

## Original pooled zero-shot results at 11,000 updates

| Upstream/CDS sampling | Promoter AUPRC (%) | Missense AUPRC (%) | Two-class mean (%) |
| --- | ---: | ---: | ---: |
| Upstream only | 39.16 | 14.54 | 26.85 |
| CDS only | 10.62 | 41.86 | 26.24 |
| Dataset-proportional | 12.48 | 43.19 | 27.84 |
| Balanced | 14.52 | 46.14 | 30.33 |

The balanced-minus-proportional difference in mean AUPRC was +2.50 percentage points (paired 95% interval +0.62 to +4.25).
The missense difference was +2.95 points (+0.58 to +5.65) and the promoter difference was +2.04 points (−0.85 to +4.54).
The group bootstrap measures uncertainty over development variants for one fixed training seed.

The [original pooled trajectories](trajectory.csv) and [original paired endpoint contrasts](paired_endpoint.csv) retain the matched-group bootstrap results. The [original experiment snapshot](https://github.com/jeromekelleher-bot/marin-dna/tree/3e6dc4ae5b15d9ec33c67ee7a0a18a507cd85f2c/experiments/exp602_two_region) includes their reconstruction commands and per-allele checksums.
