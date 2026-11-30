"""Rebuild paper tables on CPU from the original scores and timing records."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from threadpoolctl import threadpool_limits

from experiments.artifacts import cached
from experiments.mendelian_heldout.comparators import export_comparators
from experiments.evo2_hardware.export_scores import export_scores
from experiments.h100_scoring_rates.export_rates import export_rates
from experiments.mendelian_heldout.h100_accuracy import export_accuracy
from experiments.mendelian_heldout.mendelian_holdout import apply_probes
from experiments.mendelian_heldout.mendelian_holdout_metrics import paired_comparison

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TIMING = HERE / "h100_scoring_rates"
HELDOUT = HERE / "mendelian_heldout"


def throughput(cache, stage, fetch):
    inputs = json.loads((HELDOUT / "sources.json").read_text())["inputs"]
    timing = json.loads((TIMING / "sources.json").read_text())
    release = cached(cache / "test.parquet", inputs["test.parquet"], fetch)
    # The Evo 40B run supplies both its timed scores and the embeddings for the frozen probes.
    for model in ("evo40b", "evo1b", "evo7b"):
        spec = timing["runs"][model]["scores"]
        cached(cache / model / Path(spec["uri"]).name, spec, fetch)
    for segment, files in timing["paired_control"]["segments"].items():
        cached(cache / "paired" / segment / "scores.parquet", files["scores.parquet"], fetch)

    evo_scores = cache / "evo40b" / Path(inputs["evo_scores.parquet"]["uri"]).name
    marin_scores = cached(cache / "marin_scores.parquet", inputs["marin_scores.parquet"], fetch)
    predictions = {}
    for model, scores, probe in [
        ("marin", marin_scores, "marin_development.joblib"),
        ("evo2_40b", evo_scores, "evo_development.joblib"),
    ]:
        classifiers = cached(cache / probe, inputs[probe], fetch)
        predictions[model] = apply_probes(release, scores, classifiers, model)

    comparison = stage / "mendelian_test_comparison.csv"
    paired_comparison(release, predictions).to_csv(comparison, index=False)
    export_comparators(release, cache, stage / "heldout_comparators.csv", fetch)
    export_accuracy(release, cache, comparison, stage / "h100_test_accuracy.csv")
    export_rates(stage / "h100_scoring_rates.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=["throughput", "hardware", "rates", "comparators"])
    parser.add_argument("--cache", type=Path, default=ROOT / "plot_data/remote/paper-experiments")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "plot_data")
    parser.add_argument("--fetch", action="store_true", help="Download missing verified inputs")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    cache = args.cache.resolve()
    with threadpool_limits(limits=1), TemporaryDirectory(dir=output) as tmp:
        stage = Path(tmp)
        if args.experiment == "throughput":
            throughput(cache, stage, args.fetch)
        elif args.experiment == "comparators":
            spec = json.loads((HELDOUT / "sources.json").read_text())["inputs"]["test.parquet"]
            release = cached(cache / "test.parquet", spec, args.fetch)
            export_comparators(release, cache, stage / "heldout_comparators.csv", args.fetch)
        elif args.experiment == "hardware":
            export_scores(cache / "hardware", stage / "evo2_hardware_scores.csv", args.fetch)
        else:
            export_rates(stage / "h100_scoring_rates.csv")
        for table in sorted(stage.glob("*.csv")):
            table.replace(output / table.name)
            print(output / table.name)


if __name__ == "__main__":
    main()
