# Historical upstream/CDS specialists and mixtures

The controlled [Marin DNA 1B experiment](../two_region/README.md) supersedes these experiments in the manuscript. The original specialist figure and its twenty development-set AUPRCs, matched-group bootstrap SEs, population counts and source URIs remain archived. [Figure PDF](../../figures/region_specialist_performance.pdf) · [Figure data](../../plot_data/region_specialist_performance.csv)

The four runs used the nominal Qwen3 1.7B preset (28 layers, hidden width 2048, feed-forward width 6144, 16 query and eight key/value heads of dimension 128, tied embeddings). The preset name was not a parameter recount for the DNA vocabulary. Each update comprised 2,048 sequences of 512 bases without BOS, or 1,048,576 input tokens. The configured Adam-family optimizer used a learning rate of 0.0008 and an inverse schedule with 2,000-step cycles. The exp21 standard-loss promoter control omitted repeat downweighting. The plotted upstream checkpoint used repeat weight 0.01. The development window check for all 16,140 Mendelian variants matched the reference allele and found only A/C/G/T within chromosome bounds at 512 bases. [Versioned configuration sources, dataset counts and provenance limits](../../data/training_provenance/sources.json)

The upstream and CDS datasets were the genomes-v3 animal releases `gonzalobenegas/genomes-v3-genome_set-animals-intervals-v1_512_256` and `gonzalobenegas/genomes-v3-genome_set-animals-intervals-v3_512_256`. Their 22,588,618 and 189,627,296 sequences gave proportional upstream/CDS sampling of 10.64/89.36 (labelled 10/90). The other conditions used 100/0, 0/100 and 50/50. The archived direct mixture comparison used the shared step-22,000 checkpoints (23.07B input tokens). Its two-class means were 37.25% balanced, 30.92% proportional, 29.84% CDS and 28.49% upstream. The mean SE was half the square root of the sum of the two class variances. The shared trajectory steps were 2,000, 6,000, 10,000, 14,000, 18,000 and 22,000. [Original endpoints and plotting inputs at the last pre-replacement revision](https://github.com/Open-Athena/marin-dna-paper/tree/cf089eb47ef5ca2f261cec3ab9100374651c886a/plot_data)

The original S4 used exp21 upstream step 22,000 (23.1B tokens) and exp27 CDS step 34,000 (35.7B tokens). These are evaluated exposures. Full run durations and some original launch defaults remain unverified. The figure compared both specialists with Evo 2 40B and GPN-Star (M) on promoter, 5′ UTR, missense, splicing and synonymous variants. For 5′ UTR, upstream, Evo 2 and GPN-Star achieved 45.5%, 37.9% and 43.6%. For splicing, CDS, Evo 2 and GPN-Star achieved 60.8%, 60.9% and 62.6%. GPN-Star used the development rows of the calibrated-score archive. Evo 2 used the pooled zero-shot metrics at revision 1bce02fe. [Checkpoint and prediction inventory](../../data/figure_reproduction/checkpoints.csv) · [Input hashes](../../data/figure_reproduction/inputs.csv) · [Stored metric hashes](../../data/figure_reproduction/stored_metrics.csv)

## Reproduce the original figures

From the paper repository root, redraw the original S4 offline with `make figure-region_specialist_performance`. To recalculate all twenty cells from archived predictions and compare them with the frozen figure data, run:

```sh
AWS_PROFILE=marin-dna uv run --locked python src/reproduce_figures.py fetch historical-specialists
uv run --offline --locked python src/reproduce_figures.py build historical-specialists --output "$(mktemp -d)"
```

For the original four-arm mixture endpoint figure, use `make figure-upstream_coding_mixture_balance` in a separate checkout of paper revision `cf089eb47ef5ca2f261cec3ab9100374651c886a`. Its archive-reproduction guide documents the prediction-level build as figure `3`.
