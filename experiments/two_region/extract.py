"""Cache strand-averaged allele embeddings with the original S4 inference runtime."""
import argparse
import json
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from experiments.artifacts import cached, verify
from experiments.two_region.analyze import (
    ARMS, STEPS, artifact_spec, checkpoints, development_rows, publish_parquet,
)


def embeddings(record, path, work, rows, genome):
    """Run the original inference pipeline with representation output enabled."""
    import torch
    from marin_dna_evals.inference import compute_variant_scores

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("S4 inference requires a BF16 CUDA worker")
    model = Path("hf") / f"step-{record.step - 1}"
    with tarfile.open(path) as packed:
        members = [m for m in packed if m.isfile() and model in Path(m.name).parents]
        packed.extractall(work, members=members, filter="data")
    scores = compute_variant_scores(
        work / model, rows, genome, context_size=255,
        batch_size=64, num_workers=2, torch_compile=False, data_transform_on_the_fly=True,
        rc=True, bf16=True, return_embeddings=True, eval_accumulation_steps=1,
    )
    if not scores.index.equals(rows.index):
        raise ValueError("Inference returned different allele rows")
    width = json.loads((work / model / "config.json").read_text())["hidden_size"]
    for column in ("emb_ref", "emb_alt"):
        vectors = np.stack(scores[column])
        if vectors.shape != (len(rows), width) or not np.isfinite(vectors).all():
            raise ValueError(f"Invalid {column} for {record.arm} at update {record.step}")
    frame = rows.join(scores[["emb_ref", "emb_alt"]])
    return frame.assign(checkpoint_sha256=record.checkpoint_sha256)


def extract(args):
    rows = development_rows(args.data / "train.parquet")
    reference_manifest = Path(__file__).resolve().parents[1] / "h100_scoring_rates/sources.json"
    reference = json.loads(reference_manifest.read_text())["dataset"]["reference"]
    for name, spec in reference.items():
        verify(args.data / name, spec)
    for record in checkpoints().itertuples(index=False):
        if (args.arm and record.arm != args.arm) or (args.step and record.step != args.step):
            continue
        folder = args.cache / record.arm
        output = folder / f"embeddings-{record.step}.parquet"
        if output.is_file():
            continue
        archive = folder / f"checkpoint-{record.step - 1}.tar"
        if not args.fetch and not archive.exists():
            print(f"Missing {record.arm} at update {record.step}: {record.checkpoint_uri}")
            continue
        folder.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=folder) as tmp:
            # Stage remote archives one at a time. Local archives remain available for reuse.
            work = Path(tmp)
            path = cached(archive if archive.is_file() else work / archive.name,
                          artifact_spec(record, "checkpoint"), args.fetch)
            frame = embeddings(record, path, work, rows, args.data / "genome.fa.gz")
            publish_parquet(frame, output)
            print(f"Wrote {output}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True, type=Path, help="Pinned train.parquet and indexed genome.fa.gz")
    p.add_argument("--cache", required=True, type=Path)
    p.add_argument("--arm", choices=ARMS)
    p.add_argument("--step", type=int, choices=STEPS)
    p.add_argument("--fetch", action="store_true", help="Stage missing checkpoint tar from CoreWeave")
    extract(p.parse_args())
