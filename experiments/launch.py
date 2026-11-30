"""Submit one paper GPU configuration to Iris using the original image and input archive."""

import argparse
import json
import os
import shlex
import shutil
import subprocess
from pathlib import Path
from urllib.parse import urlsplit
from uuid import uuid4

import boto3
from botocore.config import Config

HERE = Path(__file__).resolve().parent
KINDS = ("h100", "gb200", "paired", "bf16", "fp8", "evo1b", "evo7b", "evo40b")


def job_inputs(kind):
    if kind in ("gb200", "h100"):
        record = json.loads((HERE / "evo2_hardware/sources.json").read_text())["runs"][kind]
        return record["container"], record["input_bundle"], record["gpu_count"]
    timing = json.loads((HERE / "h100_scoring_rates/sources.json").read_text())
    if kind == "paired":
        record = timing["paired_control"]
        bundle = {"uri": record["input"], "sha256": record["input_sha256"]}
    else:
        record = timing["runs"][kind]
        bundle = record["input"]
    return record["container"], bundle, record["gpus_per_task"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("configuration", choices=KINDS)
    parser.add_argument("--iris", default="iris", help="Iris executable")
    parser.add_argument("--config", help="Iris cluster config path")
    parser.add_argument("--user", help="Iris workload account")
    parser.add_argument("--submit", action="store_true", help="Submit the job shown in the preview")
    args = parser.parse_args()
    kind = args.configuration
    image, bundle, count = job_inputs(kind)
    name = f"marin-paper-{kind}-{uuid4().hex[:12]}"
    key = f"marin/experiments/paper-replications/{name}"
    cmd = [shutil.which(args.iris) or args.iris]
    if args.config:
        cmd.extend(["--config", str(Path(args.config).resolve())])
    smoke = kind in ("h100", "gb200")
    cmd += [
        "job",
        "run",
        "--target-cluster",
        "cw-us-east-08a" if kind == "gb200" else "cw-us-east-02a",
        "--enable-extra-resources",
        "--gpu",
        f"{'GB200' if kind == 'gb200' else 'H100'}x{count}",
        "--cpu",
        "48" if count == 8 else "12",
        "--memory",
        "640GB" if count == 8 else "256GB" if smoke else "100GB",
        "--disk",
        "300GB" if count == 8 else "180GB" if smoke else "115GB",
        "--task-image",
        image,
        "--no-sync",
        "--timeout",
        "1800" if smoke else "0",
        "--max-retries",
        "0",
        "--job-name",
        name,
        "--no-wait",
    ]
    if args.user:
        cmd += ["--user", args.user]
    cmd += [
        "--secret",
        "FULL_INPUT_URL",
        "env:FULL_INPUT_URL",
        "-e",
        "FULL_INPUT_SHA256",
        bundle["sha256"],
        "-e",
        "FULL_OUTPUT_KEY",
        key,
        "-e",
        "RATE_KIND",
        kind,
        "--",
        "bash",
        "run.sh",
    ]
    print(shlex.join(cmd), flush=True)
    print(f"Outputs: s3://marin-us-east-02a/{key}/", flush=True)
    if args.submit:
        uri = urlsplit(bundle["uri"])
        store = boto3.Session(profile_name=os.getenv("CW_PROFILE", "coreweave")).client(
            "s3",
            endpoint_url="https://cwobject.com",
            region_name="US-EAST-02A",
            config=Config(signature_version="s3v4", s3={"addressing_style": "virtual"}),
        )
        signed_url = store.generate_presigned_url(
            "get_object", Params={"Bucket": uri.netloc, "Key": uri.path.lstrip("/")}, ExpiresIn=86400
        )
        subprocess.run(cmd, cwd=HERE / "workers", env={**os.environ, "FULL_INPUT_URL": signed_url}, check=True)


if __name__ == "__main__":
    main()
