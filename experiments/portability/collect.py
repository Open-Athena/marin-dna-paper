"""Retrieve and verify fresh GPU scores using the four output prefixes printed by Iris launch."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from urllib.parse import urlsplit

import boto3
import pandas as pd
from botocore.config import Config

from .prepare import KEY, PANEL
from .summarize import load_scores


def collect(store, prefix, name, dest, panel):
    uri = urlsplit(prefix)
    if uri.scheme != "s3":
        raise ValueError("Expected the s3:// output prefix from the launcher")
    obj = store.get_object(Bucket=uri.netloc, Key=uri.path.strip("/") + "/" + name)
    payload = obj["Body"].read()
    digest = hashlib.sha256(payload).hexdigest()
    if digest != obj["Metadata"].get("sha256"):
        raise ValueError(f"Checksum mismatch for {name}")
    path = dest / name
    if path.suffix == ".parquet":
        from io import BytesIO

        columns = KEY + (
            ["llr_fwd", "llr_rev", "minus_llr"]
            if name.startswith("evo")
            else ["llr_fwd", "llr_rc", "minus_llr_avg"]
        )
        tmp = path.with_suffix(".tmp")
        pd.read_parquet(BytesIO(payload), columns=columns).to_parquet(tmp, index=False)
        # Validate the score convention and complete panel before publication.
        try:
            load_scores(tmp, panel, evo=name.startswith("evo"))
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
    else:
        path.write_bytes(payload)
    return dict(
        uri=prefix.rstrip("/") + "/" + name,
        source_sha256=digest,
        local_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    for run in ["evo-h100", "evo-gb200", "marin-h100", "marin-gb200"]:
        p.add_argument("--" + run)
    args = p.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    store = boto3.Session(profile_name=os.getenv("CW_PROFILE")).client(
        "s3",
        region_name="US-EAST-02A",
        endpoint_url="https://cwobject.com",
        config=Config(signature_version="s3v4", s3={"addressing_style": "virtual"}),
    )
    panel = pd.read_csv(PANEL, dtype={"chrom": str}).set_index(KEY).index
    for model in ["evo", "marin"]:
        for target in ["h100", "gb200"]:
            run = f"{model}-{target}"
            prefix = getattr(args, run.replace("-", "_"))
            if not prefix:
                continue
            names = (
                [run + ".parquet"]
                if model == "evo"
                else [
                    run + "-" + precision + ext
                    for precision in ["bf16", "fp8"]
                    for ext in [".parquet", ".json"]
                ]
            )
            records = [
                collect(store, prefix, name, args.directory, panel) for name in names
            ]
            (args.directory / (run + "-sources.json")).write_text(
                json.dumps(records, indent=2) + "\n"
            )


if __name__ == "__main__":
    main()
