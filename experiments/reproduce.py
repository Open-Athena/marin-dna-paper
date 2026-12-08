"""Rebuild paper tables on CPU from the original scores and timing records."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.artifacts import cached
from experiments.mendelian_heldout.comparators import export_comparators
from experiments.evo2_hardware.export_scores import export_scores
from experiments.h100_scoring_rates.export_rates import export_rates
from experiments.mendelian_heldout.h100_accuracy import export_accuracy
from experiments.mendelian_heldout.mendelian_holdout import IDENTITY, apply_probes
from experiments.mendelian_heldout.mendelian_holdout_metrics import SIZE_WEIGHTED_SUBSET, paired_comparison
from experiments.mendelian_heldout.verification import check_annotations, check_predictions, check_training

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TIMING = HERE / "h100_scoring_rates"
HELDOUT = HERE / "mendelian_heldout"


def verify_frozen_probes(cache, fetch, inputs, release, annotations, prediction_paths):
    development = cached(cache / "train.parquet", inputs["train.parquet"], fetch)
    train = pd.read_parquet(development, columns=[*IDENTITY, "label", "match_group"])
    evo_scores = cache / "evo40b" / Path(inputs["evo_scores.parquet"]["uri"]).name
    marin_scores = cached(cache / "marin_scores.parquet", inputs["marin_scores.parquet"], fetch)
    check_annotations(annotations, marin_scores)
    for model, scores, probe in [
        ("marin", marin_scores, "marin_development.joblib"),
        ("evo2_40b", evo_scores, "evo_development.joblib"),
    ]:
        classifiers = cached(cache / probe, inputs[probe], fetch)
        train_name = probe.replace("_development.joblib", "_train_scores.parquet")
        train_scores = cached(cache / train_name, inputs[train_name], fetch)
        check_training(train, annotations, joblib.load(classifiers), train_scores)
        generated = apply_probes(release, scores, classifiers, model)
        check_predictions(generated, prediction_paths[model])


def throughput(cache, stage, fetch, verify_probes=False):
    manifest = json.loads((HELDOUT / "sources.json").read_text())
    inputs = manifest["inputs"]
    timing = json.loads((TIMING / "sources.json").read_text())
    release = cached(cache / "test.parquet", inputs["test.parquet"], fetch)
    annotations = pd.read_parquet(release, columns=[*IDENTITY, "label", "match_group"])
    # The Evo 40B run supplies both its timed scores and the embeddings for the frozen probes.
    for model in ("evo40b", "evo1b", "evo7b"):
        spec = timing["runs"][model]["scores"]
        path = cached(cache / model / Path(spec["uri"]).name, spec, fetch)
        check_annotations(annotations, path)
    for segment, files in timing["paired_control"]["segments"].items():
        path = cached(cache / "paired" / segment / "scores.parquet", files["scores.parquet"], fetch)
        check_annotations(annotations, path, label="target")

    prediction_paths = {
        "marin": cached(cache / "marin_predictions.parquet", inputs["marin_predictions.parquet"], fetch),
        "evo2_40b": cached(cache / "evo2_test_predictions.parquet",
                           manifest["results"]["evo2_test_predictions.parquet"], fetch),
    }
    if verify_probes:
        verify_frozen_probes(cache, fetch, inputs, release, annotations, prediction_paths)
    predictions = {model: pd.read_parquet(path) for model, path in prediction_paths.items()}
    # Use the timed BF16 zero-shot scores and the archived development-fitted probe predictions.
    bf16 = pd.read_parquet(cache / "paired/01-bf16/scores.parquet", columns=[*IDENTITY, "minus_llr_avg"])
    predictions["marin"] = predictions["marin"].drop(columns="minus_llr_avg").merge(
        bf16, on=IDENTITY, how="outer", validate="one_to_one"
    )

    comparison = stage / "mendelian_test_comparison.csv"
    paired = paired_comparison(release, predictions)
    paired.to_csv(comparison, index=False)
    paired = paired.loc[paired.subset != SIZE_WEIGHTED_SUBSET]
    extras = export_comparators(release, cache, stage / "heldout_comparators.csv", fetch)
    small_evo = export_accuracy(release, cache, comparison, stage / "h100_test_accuracy.csv")
    rows = []
    for key, model in [("marin", "Marin DNA 1B"), ("evo2_40b", "Evo 2 40B")]:
        rows.append(paired.assign(model=model, value=paired[key], se=paired[key + "_se"]))
    rows.extend(table.assign(readout="minus_llr_avg") for table in [small_evo, extras])
    columns = ["split", "model", "readout", "subset", "n", "n_positives", "value", "se"]
    pd.concat(rows)[columns].to_csv(stage / "mendelian_test_summary.csv", index=False)
    export_rates(stage / "h100_scoring_rates.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=["throughput", "hardware", "rates", "comparators"])
    parser.add_argument("--cache", type=Path, default=ROOT / "plot_data/remote/paper-experiments")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "plot_data")
    parser.add_argument("--fetch", action="store_true", help="Download missing verified inputs")
    parser.add_argument("--verify-probes", action="store_true",
                        help="Cross-check archived predictions against classifiers and embeddings (throughput only)")
    args = parser.parse_args()
    if args.verify_probes and args.experiment != "throughput":
        parser.error("--verify-probes requires throughput")
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    cache = args.cache.resolve()
    with threadpool_limits(limits=1), TemporaryDirectory(dir=output) as tmp:
        stage = Path(tmp)
        if args.experiment == "throughput":
            throughput(cache, stage, args.fetch, args.verify_probes)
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
