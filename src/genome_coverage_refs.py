"""Reference metadata for genome_coverage.py."""

import csv
import re
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import fsspec
import h5py

HAL = "https://cgl.gi.ucsc.edu/data/cactus/447-mammalian-2022v1.hal"
ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "plot_data/remote/genome_coverage"
DATA = ROOT / "data/dataset_provenance"


def manifest(name):
    with (DATA / name).open() as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def report(row):
    accession = row["Assembly Accession"]
    out = CACHE / "reports" / f"{accession}.txt"
    if out.exists():
        return
    prefix, number = accession.split("_")
    group = "/".join(number[i : i + 3] for i in (0, 3, 6))
    base = f"https://ftp.ncbi.nlm.nih.gov/genomes/all/{prefix}/{group}/"
    listing = urllib.request.urlopen(base, timeout=60).read().decode()
    (directory,) = re.findall(f'href="({re.escape(accession)}_[^"]+)/"', listing)
    url = f"{base}{directory}/{directory}_assembly_report.txt"
    content = urllib.request.urlopen(url, timeout=60).read()
    if b"# Sequence-Name" not in content:
        raise ValueError(url)
    out.write_bytes(content)


def reference_metadata():
    (CACHE / "reports").mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(report, manifest("annotation_genomes.tsv")))
    hal_sizes = CACHE / "hal_sizes.tsv"
    if not hal_sizes.exists():
        with (
            fsspec.open(HAL, block_size=131072, cache_type="blockcache") as remote,
            h5py.File(remote) as h,
        ):
            with hal_sizes.with_suffix(".tmp").open("w") as out:
                out.write("species\tlength\n")
                for row in manifest("projection_species.tsv"):
                    name = row["species"]
                    # HAL stores cumulative start offsets and a terminal sentinel.
                    length = int(h[name]["SEQIDX_ARRAY"][-1]["start"])
                    out.write(f"{name}\t{length}\n")
        hal_sizes.with_suffix(".tmp").replace(hal_sizes)


if __name__ == "__main__":
    reference_metadata()
