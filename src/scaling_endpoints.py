"""Reconstruct the issue 605 endpoint CSV from the eight original W&B runs."""
import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SOURCES = Path(__file__).resolve().parents[1] / "data/figure_reproduction"
STEPS = SOURCES / "terminal_training_steps.csv"
FINAL_STEP = 215573
WINDOW = range(FINAL_STEP - 99, FINAL_STEP + 1)


def scaling_runs():
    with (SOURCES / "sweep_runs.csv").open() as handle:
        runs = sorted((row for row in csv.DictReader(handle) if row["version"] == "v0.5"),
                      key=lambda row: int(row["params"]))
    if (len(runs) != 8 or len({row["params"] for row in runs}) != 8
            or len({row["run_id"] for row in runs}) != 8
            or any(int(row[key]) != FINAL_STEP for row in runs
                   for key in ("summary_step", "monitor_step"))):
        raise ValueError("Expected eight distinct scaling runs ending at step 215573")
    return runs


def fetch_steps():
    """Fetch unsmoothed observations for the terminal window of each run."""
    query = """query ($run: String!, $specs: [JSONString!]!) {
      project(name: "marin", entityName: "eric-czech") {
        run(name: $run) { tags summaryMetrics sampledHistory(specs: $specs) }
      }
    }"""
    spec = json.dumps({"keys": ["_step", "train/loss"], "minStep": WINDOW.start,
                       "maxStep": WINDOW.stop, "samples": len(WINDOW) + 2})
    records = []
    for row in scaling_runs():
        run = row["run_id"]
        payload = {"query": query, "variables": {"run": run, "specs": [spec]}}
        response = subprocess.run(
            ["curl", "--fail", "--silent", "--show-error", "--max-time", "60",
             "--retry", "2", "--netrc-optional", "--json", "@-", "https://api.wandb.ai/graphql"],
            input=json.dumps(payload), stdout=subprocess.PIPE, text=True, check=True)
        body = json.loads(response.stdout)
        if body.get("errors"):
            raise ValueError(f"W&B query failed for {run}: {body['errors']}")
        record = body["data"]["project"]["run"]
        summary = json.loads(record["summaryMetrics"])
        params = [tag for tag in record["tags"] if tag.startswith("params=")]
        if (params != [f"params={row['params']}"] or summary["_step"] != FINAL_STEP
                or summary["eval/loss"] != float(row["eval_loss"])):
            raise ValueError(f"Archived run metadata differs from W&B for {run}")
        rows, = record["sampledHistory"]
        records.extend((run, r["_step"], r["train/loss"]) for r in rows if r["_step"] in WINDOW)
    steps = pd.DataFrame(records, columns=["run_id", "step", "train_loss"])
    endpoints(steps)  # Validate the entire snapshot before emitting any rows.
    return steps.sort_values(["run_id", "step"])


def endpoints(steps=None):
    if steps is None:
        steps = pd.read_csv(STEPS, float_precision="round_trip")
    runs = scaling_runs()
    if set(steps.run_id) != {r["run_id"] for r in runs}:
        raise ValueError("Training history and scaling runs have different run IDs")
    rows = []
    for r in runs:
        run = r["run_id"]
        window = steps[steps.run_id == run].sort_values("step")
        losses = window.train_loss.to_numpy(dtype=float)
        if list(window.step) != list(WINDOW) or not np.isfinite(losses).all():
            raise ValueError(f"Expected one finite loss per terminal step for {run}")
        rows.append(dict(run_id=run, params=int(r["params"]), step=FINAL_STEP,
                         monitor=float(r["eval_loss"]),
                         **{f"train{n}": np.mean(losses[-n:]) for n in (10, 50, 100)}))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch-steps", action="store_true",
                        help="Write individual loss records from live W&B history to stdout")
    args = parser.parse_args()
    (fetch_steps() if args.fetch_steps else endpoints()).to_csv(sys.stdout, index=False)
