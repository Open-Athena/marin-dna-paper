"""Reproduce the paper figures from frozen inputs and compare every exported cell."""
import argparse
import csv
import os
import subprocess
import sys
from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np
import pandas as pd

import local_data
import process_data
import scaling_endpoints

PAPER = local_data.ROOT.parent
SOURCES = PAPER / "data/figure_reproduction"
FIGURES = {
    "1": ["multispecies_training_sequences", "next_base_prediction", "variant_scoring_workflow"],
    "2": ["vep_performance_vs_throughput"],
    "3": ["mixture_training_histories"],
    "4": ["missense_readout_scaling"],
    "S1": ["dataset_timetree"],
    "S2": ["mendelian_comparison"],
    "S3": ["regional_probe_differences"],
    "S4": ["two_region_trajectories"],
    "S5": ["mixture_zero_shot_trajectories"],
    "S6": ["mixture_probe_trajectories"],
    "S7": ["vep_by_model_size"],
    "S8": ["vep_by_sequence_likelihood"],
    "S9": ["hyperparameter_transfer"],
    "S10": ["regional_hyperparameter_transfer"],
    "S11": ["sequence_loss_scaling"],
}


def verify_inputs(figures, refit=False):
    errors = []
    with (SOURCES / "inputs.csv").open() as handle:
        for row in csv.DictReader(handle):
            uses = row["figures"].split()
            if refit:
                uses += row["refit_figures"].split()
            if not figures.intersection(uses):
                continue
            try:
                uri = row["uri"]
                cache_path = None
                if row["role"] == "TimeTree":
                    import plot_dataset_timetree as tt
                    cache_path = tt.CACHE / row["file"]
                local_data.local_path(uri if "://" in uri else PAPER / uri,
                                      cache_path=cache_path, sha256=row["sha256"])
            except Exception as exc:
                errors.append(f"{row['uri']}: {exc}")
    if errors:
        raise ValueError("\n".join(errors))


def compare_table(path, reference=None):
    reference = reference or local_data.ROOT / path.name

    def read(p):
        return pd.read_csv(p, float_precision="round_trip")

    actual, expected = read(path), read(reference)
    pd.testing.assert_frame_equal(actual, expected, check_dtype=False, rtol=2e-12, atol=0,
                                  obj=path.name)
    print(f"Verified {path.name} ({len(actual)} rows)", flush=True)


def restore_sweeps(output):
    """Project the pinned W&B records into the historical exporter schemas."""
    runs = pd.read_csv(SOURCES / "sweep_runs.csv", float_precision="round_trip")
    history = pd.read_csv(SOURCES / "scaling_history.csv", float_precision="round_trip")
    scaling = runs[runs.version == "v0.5"]
    transfer = runs[runs.version != "v0.5"]
    if len(scaling) != 8 or len(transfer) != 76 or not runs.run_id.is_unique:
        raise ValueError("Unexpected historical sweep membership")
    if (runs.monitor_step > runs.summary_step).any():
        raise ValueError("Monitoring observation follows the selected run summary")
    history = history.merge(scaling[["run_id", "run_name"]], on="run_id", validate="many_to_one")
    if len(history) != 272 or history.duplicated(["run_id", "_step"]).any():
        raise ValueError("Unexpected monitoring history")
    groups = history.groupby("run_id")
    if not (groups.size().eq(34).all() and groups["_step"].min().eq(0).all()):
        raise ValueError("Expected 34 recorded checkpoints per scaling model")
    terminal = history.loc[groups["_step"].idxmax()].set_index("run_id")
    summaries = scaling.set_index("run_id").loc[terminal.index]
    np.testing.assert_array_equal(terminal["_step"], summaries.monitor_step)
    np.testing.assert_allclose(terminal["eval/loss"], summaries.eval_loss, rtol=1e-12, atol=0)
    long = history.rename(columns={"_step": "step"}).melt(
        id_vars=["run_name", "step"], value_vars=["train/loss", "eval/loss"],
        var_name="metric", value_name="value")
    sources = [
        ("DATA_PATH", transfer.sort_values(["version", "params", "run_name"])),
        ("SCALING_RESULTS_PATH", scaling.sort_values("params")),
        ("SCALING_HISTORY_PATH", long.sort_values(["run_name", "metric", "step"])),
    ]
    output.mkdir()
    for attr, frame in sources:
        published = getattr(local_data, attr)
        dest = output / published.name
        # Read the header only. All observations and configurations come from run records.
        frame[list(pd.read_csv(published, nrows=0))].to_csv(dest, index=False)
        compare_table(dest, published)
        setattr(local_data, attr, dest)


def refit_probes(figures, output):
    import development_metrics as dev
    from figure_inputs import release_uri

    output.mkdir()
    with (SOURCES / "inputs.csv").open() as handle:
        for row in csv.DictReader(handle):
            if not figures.intersection(row["refit_figures"].split()):
                continue
            model = row["model"]
            uri = dev.prediction_uri(model, probe=True)
            dest = output / f"{model}.parquet"
            cmd = ["uv", "run", "--offline", "--locked", "--project", str(PAPER / "experiments"),
                   "python", str(PAPER / "src/development_probes.py"),
                   str(local_data.local_path(row["uri"])), str(local_data.local_path(uri)),
                   "--release", str(local_data.local_path(release_uri(dev.DATASET))),
                   "--output", str(dest)]
            subprocess.run(cmd, check=True)
            dev.refitted_predictions[uri] = dest


def reproduce(figures, output, refit=False):
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError(f"Choose an empty output directory: {output}")
    tables, artwork = output / "plot_data", output / "figures"
    tables.mkdir()
    artwork.mkdir()
    if figures.intersection({"4", "S7", "S8", "S9", "S10", "S11"}):
        restore_sweeps(output / "sweeps")
    if figures.intersection({"4", "S8"}):
        regenerated = output / "scaling_endpoints.csv"
        scaling_endpoints.endpoints().to_csv(regenerated, index=False)
        if regenerated.read_bytes() != (SOURCES / regenerated.name).read_bytes():
            raise ValueError("Reconstructed scaling endpoints differ from the issue 605 CSV")
        print("Verified scaling_endpoints.csv byte for byte", flush=True)
    if refit:
        refit_probes(figures, output / "refitted")
    if figures.intersection({"2", "S2", "S3"}):
        process_data.export("vep_performance_vs_throughput", tables)
    process_data.REBUILD_PREDICTIONS = True
    env = {**os.environ, "FIGURE_TABLE_DIR": str(tables), "FIGURE_FETCH": "0"}
    for number, names in FIGURES.items():
        if number not in figures:
            continue
        for name in names:
            if name in process_data.RECIPES:
                process_data.export(name, tables)
            cmd = ["plot.py", "--output-dir", str(artwork), name]
            subprocess.run([sys.executable, str(PAPER / "src" / cmd[0]), *cmd[1:]], check=True, env=env)
            if not (artwork / f"{name}.pdf").read_bytes().startswith(b"%PDF"):
                raise ValueError(f"Missing PDF for {name}")
    for path in sorted(tables.glob("*.csv")):
        compare_table(path)
    if "4" in figures:
        fit = "sequence_loss_scaling_fit.txt"
        if (artwork / fit).read_text() != (PAPER / "figures" / fit).read_text():
            raise ValueError("Scaling fit differs at the published precision")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["fetch", "build"])
    p.add_argument("figures", nargs="+", choices=[*FIGURES, "all"])
    p.add_argument("--refit-probes", action="store_true",
                   help="Use the original nested chromosome CV on embeddings for S6")
    p.add_argument("--output", type=Path, help="Empty output directory for build")
    args = p.parse_args()
    figures = set(args.figures)
    if "all" in figures:
        figures.remove("all")
        figures.update(FIGURES)
    local_data.FETCH = args.action == "fetch"
    os.environ.pop("FIGURE_FETCH", None)
    if args.refit_probes and "S6" not in figures:
        p.error("--refit-probes requires S6")
    verify_inputs(figures, args.refit_probes)
    if args.action == "fetch":
        if figures.intersection({"2", "S2", "S3"}):
            with TemporaryDirectory() as tmp:
                process_data.export("vep_performance_vs_throughput", Path(tmp))
        print("All selected input hashes verified.")
    if args.action == "build":
        if not args.output:
            p.error("build requires --output")
        reproduce(figures, args.output.resolve(), args.refit_probes)


if __name__ == "__main__":
    main()
