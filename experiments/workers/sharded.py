"""Run four disjoint reserved-test shards, each on a pair of H100 GPUs."""

import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from outputs import META, TEST_SHA, N, publish, release, validate

PARTS = 4
PARQUET = "evo2_40b_test.parquet"


def partition(frame, index):
    start, end = index * N // PARTS, (index + 1) * N // PARTS
    return frame.slice(start, end - start)


def score(index, source):
    folder = Path(f"partition-{index}")
    folder.mkdir()
    expected = partition(source, index).select(META)
    pq.write_table(expected, folder / "test.parquet")
    output = Path(f"scores-{index}.parquet")
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": f"{2 * index},{2 * index + 1}",
        "FULL_PARTITION": str(index),
    }
    env.pop("LOCAL_RANK", None)
    env.pop("RANK", None)
    args = [
        sys.executable,
        str(Path(__file__).with_name("score_evo2.py")),
        "--model",
        "evo2_40b",
        "--checkpoint",
        "evo2_40b.pt",
        "--variants",
        str(folder / "test.parquet"),
        "--reference",
        "genome.fa.gz",
        "--batch-size",
        "1",
        "--embeddings",
        "--output",
        str(output),
    ]
    print(
        f"Starting partition {index}: {expected.num_rows} test variants on GPU pair {env['CUDA_VISIBLE_DEVICES']}",
        flush=True,
    )
    log = Path(f"partition-{index}.log")
    with log.open("w") as stream:
        result = subprocess.run(args, env=env, stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode:
        print(log.read_text(errors="replace")[-3000:], flush=True)
        raise RuntimeError(f"Partition {index} exited with {result.returncode}")
    validate(pq.read_table(output), expected)
    receipt = publish(output, "shards/" + output.name)
    publish(log, "logs/" + log.name)
    print(f"Verified and published partition {index}", flush=True)
    return index, receipt


def main():
    frame = release(Path("test.parquet"))
    publish(Path("environment.txt"), "environment.txt")
    receipts = {}
    with ThreadPoolExecutor(PARTS) as pool:
        for index, receipt in pool.map(lambda index: score(index, frame), range(PARTS)):
            receipts[index] = receipt
    merged = pa.concat_tables([pq.read_table(f"scores-{i}.parquet") for i in range(PARTS)])
    target = Path(PARQUET)
    pq.write_table(merged, target)
    del merged
    validate(pq.read_table(target), frame)
    manifest = {
        "iris_task": os.environ["IRIS_TASK_ID"],
        "rows": N,
        "dataset_sha256": TEST_SHA,
        "result": publish(target, PARQUET),
        "partitions": [receipts[i] for i in range(PARTS)],
    }
    marker = Path("complete.json")
    marker.write_text(json.dumps(manifest, indent=2) + "\n")
    publish(marker, marker.name)
    print(f"Full test release complete: {N} variants, sha256={manifest['result']['sha256']}", flush=True)


if __name__ == "__main__":
    main()
