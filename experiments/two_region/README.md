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
