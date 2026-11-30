"""Explicit AlphaGenome 1 API acquisition for the reserved Mendelian comparison."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import re

import numpy as np
import pandas as pd

from experiments.mendelian_heldout.mendelian_holdout import VARIANT_KEY, TEST_SHA256, check_digest

ASSAYS = ("ATAC", "DNASE", "CHIP_TF", "CHIP_HISTONE", "CAGE", "PROCAP", "RNA_SEQ")
HERE = Path(__file__).resolve().parent
CONFIG = dict(client="2.0.0", checkpoint="ALL_FOLDS", model="AlphaGenome 1",
              window=1048576, strand="+", aggregation="L2_DIFF_LOG1P", assays=list(ASSAYS))


def track_columns(columns):
    tracks = []
    for assay in ASSAYS:
        names = [c for c in columns if re.fullmatch(assay + r"_\d+", c)]
        expected = [f"{assay}_{i}" for i in range(len(names))]
        if not expected or set(names) != set(expected):
            raise ValueError(f"Incomplete track set for {assay}")
        tracks.extend(expected)
    return tracks


def parse_response(tidy):
    if set(tidy.output_type) != set(ASSAYS) or not np.isfinite(tidy.raw_score).all():
        raise ValueError("Missing assays or nonfinite raw scores")
    scores, metadata = {}, {}
    for assay in ASSAYS:
        rows = tidy[tidy.output_type == assay]
        for i, row in enumerate(rows.itertuples()):
            key = f"{assay}_{i}"
            scores[key] = float(row.raw_score)
            metadata[key] = [str(row.track_name), str(row.track_strand)]
    return scores, metadata


def client_scorer():
    from alphagenome.data import genome
    from alphagenome.models.v1 import dna_client, variant_scorers

    if version("alphagenome") != CONFIG["client"]:
        raise ValueError("Install the documented AlphaGenome client version")
    client = dna_client.create(os.environ["ALPHA_GENOME_API_KEY"], model_version=dna_client.ModelVersion.ALL_FOLDS)
    scorers = [variant_scorers.CenterMaskScorer(requested_output=dna_client.OutputType[name], width=None,
               aggregation_type=variant_scorers.AggregationType.L2_DIFF_LOG1P) for name in ASSAYS]

    def score(row):
        chrom = str(row.chrom).removeprefix("chr")
        variant = genome.Variant(chromosome="chr" + chrom, position=int(row.pos),
                                 reference_bases=row.ref, alternate_bases=row.alt)
        interval = variant.reference_interval.resize(CONFIG["window"]).copy()
        interval.strand = "+"
        response = client.score_variant(interval=interval, variant=variant, organism=dna_client.Organism.HOMO_SAPIENS,
                                        variant_scorers=scorers)
        return parse_response(variant_scorers.tidy_scores([response]))
    return score


def save_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def acquire(rows, work, identity, score, tracks=None, *, map_scores=map):
    """Caller holds the work directory lock. Atomic batches survive interruptions."""
    state = work / "config.json"
    if state.exists() and json.loads(state.read_text()) != identity:
        raise ValueError("Existing batches belong to a different configuration")
    save_json(state, identity)
    metadata = work / "tracks.json"
    if metadata.exists():
        saved = json.loads(metadata.read_text())
        if tracks is not None and tracks != saved:
            raise ValueError("Parity track metadata differs")
        tracks = saved
    parts = []
    for start in range(0, len(rows), 32):
        keys = rows.iloc[start:start + 32][VARIANT_KEY].reset_index(drop=True)
        path = work / f"batch-{start:05}.parquet"
        if not path.exists():
            values = []
            for scores, observed in map_scores(score, keys.itertuples()):
                if tracks is None:
                    tracks = observed
                if tracks != observed:
                    raise ValueError("AlphaGenome track metadata changed")
                values.append(scores)
            save_json(metadata, tracks)
            tmp = path.with_suffix(".tmp")
            pd.concat([keys, pd.DataFrame(values)], axis=1).to_parquet(tmp, index=False)
            tmp.replace(path)
        part = pd.read_parquet(path)
        pd.testing.assert_frame_equal(part[VARIANT_KEY], keys)
        cols = track_columns(part.columns)
        if set(cols) != set(tracks) or not np.isfinite(part[cols]).all().all():
            raise ValueError(f"Invalid track scores in {path}")
        parts.append(part)
    return pd.concat(parts, ignore_index=True), tracks


def checked_parity(receipt):
    train = json.loads((HERE.parent / "evo2_hardware/sources.json").read_text())["export_inputs"]["train.parquet"]
    if (receipt["protocol"] != CONFIG or receipt["mode"] != "parity"
            or receipt["release"] != train["sha256"] or not receipt.get("reference_sha256")):
        raise ValueError("Parity receipt does not match this protocol")
    track_columns(receipt["tracks"])
    return receipt["tracks"]


def verify_development(result, reference, tracks):
    cols = track_columns(reference.columns)
    if set(cols) != set(tracks):
        raise ValueError("Development reference has a different track set")
    np.testing.assert_allclose(result[cols], reference[cols], rtol=1e-4, atol=1e-6, equal_nan=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    parity = sub.add_parser("parity")
    parity.add_argument("--reference", type=Path, required=True, help="Per-track predictions from an independently identified development reference")
    test = sub.add_parser("test")
    test.add_argument("--parity", type=Path, required=True, help="Successful development parity receipt")
    for cmd in (parity, test):
        cmd.add_argument("--workers", type=int, choices=range(1, 5), default=1)
        cmd.add_argument("--release", type=Path, required=True)
        cmd.add_argument("--work", type=Path, required=True)
    args = parser.parse_args()
    dev = args.mode == "parity"
    train = json.loads((HERE.parent / "evo2_hardware/sources.json").read_text())["export_inputs"]["train.parquet"]
    digest = train["sha256"] if dev else TEST_SHA256
    check_digest(args.release, digest)
    rows = pd.read_parquet(args.release, columns=VARIANT_KEY)
    identity = dict(protocol=CONFIG, mode=args.mode, release=digest)
    tracks = None
    if dev:
        rows = rows.head(8)
        ref = pd.read_parquet(args.reference).set_index(VARIANT_KEY, verify_integrity=True)
        ref = ref.loc[pd.MultiIndex.from_frame(rows)]
        with args.reference.open("rb") as stream:
            identity["reference_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    else:
        receipt = json.loads(args.parity.read_text())
        tracks = checked_parity(receipt)
        identity["parity_sha256"] = hashlib.sha256(args.parity.read_bytes()).hexdigest()

    args.work.mkdir(parents=True, exist_ok=True)
    with (args.work / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            result, tracks = acquire(rows, args.work, identity, client_scorer(), tracks, map_scores=executor.map)
        if dev:
            verify_development(result, ref, tracks)
            save_json(args.work / "parity.json", dict(identity, tracks=tracks))
        else:
            tmp = args.work / "scores.tmp"
            result.to_parquet(tmp, index=False)
            tmp.replace(args.work / "scores.parquet")


if __name__ == "__main__":
    main()
