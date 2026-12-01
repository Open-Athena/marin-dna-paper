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
        record = json.loads((HERE / "evo2_hardware/sources.json").read_text())["runs"][
            kind
        ]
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
    parser.add_argument(
        "--blackwell", action="store_true", help="Run paired Marin panel on GB200"
    )
    parser.add_argument(
        "--panel100",
        action="store_true",
        help="Run the S5 panel with h100, gb200 or paired",
    )
    parser.add_argument(
        "--submit", action="store_true", help="Submit the job shown in the preview"
    )
    args = parser.parse_args()
    kind = args.configuration
    if args.panel100 and kind not in {"h100", "gb200", "paired"}:
        parser.error("--panel100 requires h100, gb200 or paired")
    image, bundle, count = job_inputs(kind)
    name = f"marin-paper-{kind}-{uuid4().hex[:12]}"
    key = f"marin/experiments/paper-replications/{name}"
    cmd = [shutil.which(args.iris) or args.iris]
    if args.config:
        cmd.extend(["--config", str(Path(args.config).resolve())])
    blackwell = kind == "gb200" or args.blackwell
    if args.blackwell:
        if kind != "paired" or not args.panel100:
            parser.error("--blackwell requires paired --panel100")
        image = job_inputs("gb200")[0]
    smoke = kind in ("h100", "gb200")
    cmd += [
        "job",
        "run",
        "--target-cluster",
        "cw-us-east-08a" if blackwell else "cw-us-east-02a",
        "--enable-extra-resources",
        "--gpu",
        f"{'GB200' if blackwell else 'H100'}x{count}",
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
        "5400" if args.panel100 else "1800" if smoke else "0",
        "--max-retries",
        "0",
        "--job-name",
        name,
        "--no-wait",
    ]
    if args.blackwell:
        cmd.extend(["-e", "S5_BLACKWELL", "1"])
    if args.panel100:
        cmd.extend(["-e", "S5_PANEL", "1"])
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
        store = boto3.Session(
            profile_name=os.getenv(
                "CW_PROFILE", None if os.getenv("AWS_ACCESS_KEY_ID") else "coreweave"
            )
        ).client(
            "s3",
            endpoint_url="https://cwobject.com",
            region_name="US-EAST-02A",
            config=Config(signature_version="s3v4", s3={"addressing_style": "virtual"}),
        )
        signed_url = store.generate_presigned_url(
            "get_object",
            Params={"Bucket": uri.netloc, "Key": uri.path.lstrip("/")},
            ExpiresIn=86400,
        )
        subprocess.run(
            cmd,
            cwd=HERE / "workers",
            env={**os.environ, "FULL_INPUT_URL": signed_url},
            check=True,
        )


if __name__ == "__main__":
    main()
