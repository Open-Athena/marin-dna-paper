"""Stage the pinned Marin runtime and submit one TPU BF16 job."""

import argparse
import hashlib
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path
from uuid import uuid4

import pandas as pd

from .prepare import HERE, KEY, PANEL

MARIN = "04ba26139a61d902fd97d693d01bc19598cecc32"


def stage(harness, work):
    with harness.open("rb") as f:
        assert (
            hashlib.file_digest(f, "sha256").hexdigest()
            == "63993248c8c328e64da700d77997c8a00486dabbca6513463027ca401372ffc1"
        )
    panel = pd.read_csv(PANEL, dtype={"chrom": str})
    rows = panel.merge(
        pd.read_parquet(harness),
        on=KEY + ["subset", "match_group"],
        validate="one_to_many",
    )
    assert (rows.label == rows.target).all()
    assert len(rows) == 200 and not rows.duplicated(KEY + ["strand"]).any()
    rows[KEY + ["strand", "context", "ref_completion", "alt_completion"]].to_parquet(
        work / "s5-harness.parquet"
    )
    shutil.copy(HERE / "tpu.py", work / "s5_tpu.py")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("marin", type=Path)
    p.add_argument("harness", type=Path)
    args = p.parse_args()
    marin = args.marin.resolve()
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        with subprocess.Popen(
            ["git", "-C", str(marin), "archive", MARIN], stdout=subprocess.PIPE
        ) as proc:
            with tarfile.open(fileobj=proc.stdout, mode="r|") as tar:
                tar.extractall(work, filter="data")
            if proc.wait():
                raise RuntimeError("Could not stage pinned Marin checkout")
        stage(args.harness, work)
        subprocess.run(
            [
                str(marin / ".venv/bin/iris"),
                "--cluster",
                "marin",
                "job",
                "run",
                "--tpu",
                "v6e-4",
                "--preemptible",
                "--enable-extra-resources",
                "--cpu",
                "8",
                "--memory",
                "48GB",
                "--disk",
                "50GB",
                "--sync-package",
                "marin-levanter",
                "--extra",
                "tpu",
                "--timeout",
                "3600",
                "--max-retries",
                "0",
                "--job-name",
                "marin-s5-tpu-" + uuid4().hex[:10],
                "--no-wait",
                "--",
                "python",
                "s5_tpu.py",
            ],
            cwd=work,
            check=True,
        )


if __name__ == "__main__":
    main()
