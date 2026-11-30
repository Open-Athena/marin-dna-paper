"""Score four disjoint human test partitions, verify them, and publish the ordered release."""

import hashlib
import os
import time

import boto3
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from botocore.config import Config

N = 9490
KEY = ["chrom", "pos", "ref", "alt"]
META = KEY + ["label", "subset", "match_group"]
TEST_SHA = "658dd3c49b2c171d7c5c973e014dd3d2e8d425e25187eb30513df64d9ef58883"
BUCKET = "marin-us-east-02a"


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def release(path):
    if digest(path) != TEST_SHA:
        raise ValueError("Test release checksum mismatch")
    frame = pq.read_table(path)
    meta = frame.select(META).to_pandas()
    if len(meta) != N or meta.duplicated(KEY).any() or meta.isna().any().any():
        raise ValueError("Unexpected variant keys or missing release metadata")
    if (
        set(meta.chrom.astype(str)) != {str(i) for i in range(2, 23, 2)} | {"Y"}
        or meta.label.sum() != 949
    ):
        raise ValueError("Unexpected release chromosomes or labels")
    return frame


def validate(table, expected):
    pd.testing.assert_frame_equal(
        table.select(META).to_pandas(),
        expected.select(META).to_pandas(),
        check_dtype=False,
        check_categorical=False,
    )
    for base in ("llr", "minus_llr", "abs_llr", "next_token_jsd_mean"):
        for suffix in ("", "_fwd", "_rev"):
            if not np.isfinite(table[base + suffix].to_numpy()).all():
                raise ValueError(f"Nonfinite {base + suffix}")
    for field in ("emb_ref", "emb_alt"):
        for chunk in table[field].chunks:
            if (
                chunk.type.value_type != pa.float32()
                or chunk.null_count
                or not np.all(chunk.value_lengths().to_numpy() == 8192)
            ):
                raise ValueError(f"Invalid {field} shape or dtype")
            if not np.isfinite(chunk.flatten().to_numpy()).all():
                raise ValueError(f"Nonfinite {field}")


def store(endpoint="http://cwlota.com"):
    return boto3.client(
        "s3",
        region_name="US-EAST-02A",
        endpoint_url=endpoint,
        config=Config(s3={"addressing_style": "virtual"}, retries={"max_attempts": 5}),
    )


def verify_object(client, key, size, checksum):
    for attempt in range(5):
        try:
            with client.get_object(Bucket=BUCKET, Key=key)["Body"] as body:
                hashed = hashlib.sha256()
                received = 0
                while block := body.read(8 * 1024**2):
                    hashed.update(block)
                    received += len(block)
            if (received, hashed.hexdigest()) == (size, checksum):
                return
            raise ValueError(
                f"Read-back mismatch for {key}: {received} bytes, sha256={hashed.hexdigest()}"
            )
        except Exception:
            if attempt == 4:
                raise
            print(f"Retrying read-back for {key} (attempt {attempt + 2})", flush=True)
            time.sleep(2**attempt)
            if attempt >= 1:
                client = store("https://cwobject.com")


def publish(path, name):
    client = store()
    key = os.environ["FULL_OUTPUT_KEY"] + "/" + name
    checksum = digest(path)
    client.upload_file(str(path), BUCKET, key, ExtraArgs={"Metadata": {"sha256": checksum}})
    verify_object(client, key, path.stat().st_size, checksum)
    return {"file": name, "sha256": checksum, "bytes": path.stat().st_size}
