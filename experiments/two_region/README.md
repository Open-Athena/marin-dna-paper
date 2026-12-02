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
For each model we negate the mean of the two strand-specific log-likelihood ratios, compute pooled average precision within each class, and give the classes equal weight.
The comparison at 11,000 updates pairs the balanced and proportional arms on the same matched groups.

## Results at 11,000 updates

| Upstream/CDS sampling | Promoter AUPRC (%) | Missense AUPRC (%) | Two-class mean (%) |
| --- | ---: | ---: | ---: |
| Upstream only | 39.16 | 14.54 | 26.85 |
| CDS only | 10.62 | 41.86 | 26.24 |
| Dataset-proportional | 12.48 | 43.19 | 27.84 |
| Balanced | 14.52 | 46.14 | 30.33 |

The balanced-minus-proportional difference in mean AUPRC was +2.50 percentage points (paired 95% interval +0.62 to +4.25).
The missense difference was +2.95 points (+0.58 to +5.65) and the promoter difference was +2.04 points (−0.85 to +4.54).
The group bootstrap measures uncertainty over development variants for one fixed training seed.

The [trajectory table](trajectory.csv) contains all six matched exposures for each arm, including standard errors.
The [endpoint contrasts](paired_endpoint.csv) report differences in AUPRC on the 0–1 scale.
Figure 3A uses the 11,000-update rows exported from this trajectory table to `plot_data/upstream_coding_mixture_balance_endpoints.csv`. Supplementary Figure S4 reads the full trajectory table. All 24 score files contain the two strand LLRs and their negative mean for promoter and missense. The other six eligible classes and probe predictions are absent from this evaluation.
Run `make figure-upstream_coding_mixture_balance figure-two_region_trajectories` from the paper root to redraw Figures 3 and S4 offline.
The experiment snapshot includes the reconstruction commands and the SHA-256 of every per-allele score file. [Pinned experiment branch and results](https://github.com/jeromekelleher-bot/marin-dna/tree/3e6dc4ae5b15d9ec33c67ee7a0a18a507cd85f2c/experiments/exp602_two_region)
