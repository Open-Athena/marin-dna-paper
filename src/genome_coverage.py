"""Compute species representation and interval coverage for the pinned releases.

Run from the repository root with uv run --extra coverage-analysis python src/genome_coverage.py.
Verified shard extracts are cached under plot_data/remote for resumable runs.
"""

import argparse
import csv
import hashlib
import json
import subprocess
import tempfile
import urllib.request
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import duckdb
import pandas as pd
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from genome_coverage_refs import manifest, reference_metadata

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/dataset_provenance"
CACHE = ROOT / "plot_data/remote/genome_coverage"
REGIONS = list(
    csv.DictReader((DATA / "training_datasets.csv").read_text().splitlines())
)


def download(url, path):
    subprocess.run(
        [
            "curl",
            "-fLsS",
            "--retry",
            "4",
            "--retry-all-errors",
            "--connect-timeout",
            "20",
            "--max-time",
            "600",
            "-o",
            str(path),
            url,
        ],
        check=True,
    )


def extract(task):
    region, item = task
    folder = CACHE / region["region"] / region["inspected_revision"]
    folder.mkdir(parents=True, exist_ok=True)
    output = folder / (Path(item["path"]).stem + ".parquet")
    if output.exists():
        return
    url = f"https://huggingface.co/datasets/{region['dataset']}/resolve/{region['inspected_revision']}/{item['path']}?download=true"
    with tempfile.TemporaryDirectory() as tmp, duckdb.connect() as db:
        src = Path(tmp) / "rows.jsonl.zst"
        download(url, src)
        with src.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != item["lfs"]["oid"]:
                raise ValueError(f"Checksum mismatch for {url}")
        db.execute("SET threads=1")
        if region["region"] in ("CDS", "Downstream", "Upstream"):
            columns = "{id:'VARCHAR'}"
            select = """'' species, split_part(id, ':', 1) chrom,
              split_part(split_part(id, ':', 2), '-', 1)::BIGINT pos,
              split_part(split_part(id, '-', 2), '_', 1)::BIGINT stop, NULL::BIGINT size"""
        else:
            columns = "{species:'VARCHAR',t_chrom:'VARCHAR',t_start:'BIGINT',t_end:'BIGINT',t_src_size:'BIGINT'}"
            select = "species, t_chrom chrom, t_start pos, t_end stop, t_src_size size"
        query = f"SELECT {select} FROM read_json(?, format='newline_delimited', columns={columns})"
        result = Path(tmp) / "positions.parquet"
        db.execute(f"COPY ({query}) TO '{result}' (FORMAT parquet)", [str(src)])
        staged = folder / (Path(tmp).name + ".partial")
        shutil.move(result, staged)
        staged.replace(output)
    print(region["region"], output.name, flush=True)


def stage():
    tasks = []
    for region in REGIONS:
        url = f"https://huggingface.co/api/datasets/{region['dataset']}/tree/{region['inspected_revision']}/data/train"
        items = json.load(urllib.request.urlopen(url, timeout=60))
        assert len(items) == int(region["shards"])
        tasks.extend((region, item) for item in items)
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(extract, tasks))


def species_name(target):
    return target.removesuffix("_a").replace("_", " ")


def build_catalog():
    """Keep all reported contigs, including mitochondria, patches and alternate loci."""
    annotations = manifest("annotation_genomes.tsv")
    targets = {
        species_name(r["species"]): r for r in manifest("projection_species.tsv")
    }
    references = []
    catalog = CACHE / "catalog.parquet"
    schema = pa.schema(
        [
            ("name", pa.string()),
            ("chrom", pa.string()),
            ("species", pa.string()),
            ("scope", pa.string()),
            ("length", pa.int64()),
        ]
    )
    with pq.ParquetWriter(catalog, schema) as writer:
        for row in annotations:
            sp, acc = row["species"], row["Assembly Accession"]
            target = targets.get(sp, {})
            shared_build = (
                target.get("accession") == acc
                and target.get("quality_source") == "zoonomia_supp_st2"
            )
            rows = []
            length = 0
            with (CACHE / "reports" / f"{acc}.txt").open() as handle:
                for line in handle:
                    if line.startswith("#"):
                        continue
                    name, _, _, _, gb, relationship, rs, _, size, ucsc = (
                        line.rstrip().split("\t")
                    )
                    size = int(size)
                    chrom = gb if rs == "na" else rs
                    length += size
                    rows.append((chrom, chrom, sp, "annotation", size))
                    if target:
                        aliases = {chrom}
                        if relationship == "=":
                            aliases.add(gb)
                        if shared_build:
                            aliases.update([name, ucsc])
                        # Human projections originate on GRCh38. Verify chromosome length
                        # in the join as patch versions differ between the manifests.
                        if sp == "Homo sapiens" and ucsc in HUMAN_CHROMS:
                            aliases.add(ucsc)
                        rows.extend(
                            (v, chrom, sp, "projection", size) for v in aliases - {"na"}
                        )
            writer.write_table(pa.Table.from_arrays(list(zip(*rows)), schema=schema))
            references.append((sp, "annotation", acc, length))
    for r in pd.read_csv(CACHE / "hal_sizes.tsv", sep="\t").itertuples():
        references.append(
            (
                species_name(r.species),
                "projection",
                f"447-mammalian-2022v1:{r.species}",
                r.length,
            )
        )
    return pd.DataFrame(
        references, columns=["species", "cohort", "reference", "assembled_bp"]
    )


HUMAN_CHROMS = {"chr" + s for s in [*map(str, range(1, 23)), "X", "Y"]}


def partition(db, work):
    """Assign windows to coordinate systems before sorting in bounded-size partitions."""
    catalog = str(CACHE / "catalog.parquet")
    db.execute(
        """CREATE TEMP TABLE lookup AS SELECT scope, name,
        CASE WHEN scope='projection' THEN species ELSE '' END AS target,
        min(species) species, min(chrom) chrom, min(length) length
        FROM read_parquet(?) GROUP BY ALL
        HAVING count(DISTINCT (species,chrom,length))=1""",
        [catalog],
    )
    pieces = []
    for r in REGIONS:
        path = CACHE / r["region"] / r["inspected_revision"]
        shards = list(path.glob("shard*.parquet"))
        if len(shards) != int(r["shards"]):
            raise ValueError(f"Incomplete shard cache for {r['region']}")
        pieces.append(
            f"SELECT *, '{r['region']}' region FROM read_parquet('{path}/shard*.parquet')"
        )
    db.execute("CREATE TEMP VIEW raw AS " + " UNION ALL ".join(pieces))
    db.execute(f"""COPY (
        WITH labels AS (SELECT *, CASE WHEN species='' THEN 'annotation' ELSE 'projection' END cohort,
           replace(regexp_replace(species,'_a$',''),'_',' ') AS target FROM raw), named AS (
        SELECT coalesce(l.species, nullif(w.target,''), error('Unassigned RefSeq contig ' || w.chrom)) AS sp,
           coalesce(l.chrom,w.chrom) AS contig, w.cohort, w.region, l.name IS NOT NULL AS mapped,
           CASE WHEN w.pos >= 0 AND w.stop-w.pos=255 AND w.stop<=coalesce(w.size,l.length)
                THEN w.pos ELSE error('Invalid window on ' || w.chrom) END AS pos
        FROM labels w LEFT JOIN lookup l ON w.cohort=l.scope AND w.target=l.target AND w.chrom=l.name
           AND (w.size IS NULL OR w.size=l.length))
        SELECT *, hash(sp,contig) % 64 AS bucket FROM named
        ) TO '{work}' (FORMAT parquet, PARTITION_BY(bucket))""")


def union_counts(db, source):
    """All windows are 255 bp, so each adds min(255, distance to previous start)."""
    return db.execute(
        """WITH gaps AS (
        SELECT *, pos-lag(pos) OVER (
          PARTITION BY sp,contig,track ORDER BY pos) AS gap FROM (
            SELECT sp,contig,pos,unnest(CASE
              WHEN cohort='annotation' THEN ['annotation','resolved']
              WHEN mapped THEN ['projection','resolved']
              ELSE ['projection','unmapped'] END) AS track
            FROM read_parquet(?)))
        SELECT sp,track,sum(least(255,coalesce(gap,255)))::BIGINT bp FROM gaps GROUP BY ALL""",
        [source],
    ).df()


def summarize(refs, covered, counts, out):
    bp = covered.groupby(["sp", "track"]).bp.sum().unstack(fill_value=0)
    counts = counts.groupby(["sp", "region"]).n.sum().unstack(fill_value=0)
    species = sorted(set(refs.species))
    if not set(counts.index) <= set(species):
        raise ValueError(f"Unknown species: {set(counts.index) - set(species)}")
    counts = counts.reindex(species, fill_value=0)
    bp = bp.reindex(
        index=species,
        columns=["annotation", "projection", "resolved", "unmapped"],
        fill_value=0,
    )
    sizes = refs.pivot(index="species", columns="cohort", values="assembled_bp")
    s = counts.copy()
    regions = [r["region"] for r in REGIONS]
    for r in REGIONS:
        if int(s[r["region"]].sum()) != int(r["sequences"]):
            raise ValueError(f"Row count mismatch for {r['region']}")
    s["examples"] = counts.sum(axis=1)
    s["corpus_share"] = s.examples / s.examples.sum()
    fractions = counts[regions] / counts[regions].sum()
    s["three_region_per_million"] = fractions[regions[:3]].mean(axis=1) * 1e6
    s["five_region_per_million"] = fractions.mean(axis=1) * 1e6
    histories = pd.read_csv(ROOT / "plot_data/mixture_training_histories_ncrna.csv")
    staged = histories[histories.lineage == "exp135-zoonomia-m5.1"]
    (transition,) = staged.transition_tokens.unique()
    weight = transition / staged.tokens.max()
    s["staged_per_million"] = (
        weight * s.three_region_per_million + (1 - weight) * s.five_region_per_million
    )
    for col in (
        "three_region_per_million",
        "five_region_per_million",
        "staged_per_million",
    ):
        assert np.isclose(s[col].sum(), 1e6)
    # Choose the annotation reference for shared species. A one-to-one mapping
    # may contribute at most one new reference base per unresolved HAL base.
    s["reference_bp"] = sizes.annotation.fillna(sizes.projection).astype("int64")
    s["covered_bp_lower"] = bp.resolved.where(sizes.annotation.notna(), bp.projection)
    s["covered_bp_upper"] = (bp.resolved + bp.unmapped).clip(upper=s.reference_bp)
    for side in ("lower", "upper"):
        s[f"coverage_pct_{side}"] = 100 * s[f"covered_bp_{side}"] / s.reference_bp
    assert (s.covered_bp_lower <= s.covered_bp_upper).all()
    refs["covered_bp"] = [int(bp.loc[r.species, r.cohort]) for r in refs.itertuples()]
    assert (refs.covered_bp <= refs.assembled_bp).all()
    refs["coverage_pct"] = 100 * refs.covered_bp / refs.assembled_bp
    out.mkdir(parents=True, exist_ok=True)
    s.to_csv(out / "species_representation.csv", index_label="species")
    refs.to_csv(out / "reference_coverage.csv", index=False)
    cohort = refs.groupby("cohort")[["covered_bp", "assembled_bp"]].sum()
    cohort["coverage_pct"] = 100 * cohort.covered_bp / cohort.assembled_bp
    summary = {
        "species": len(s),
        "examples": int(s.examples.sum()),
        "reference_bp": int(s.reference_bp.sum()),
        "staged_three_region_tokens": int(transition),
        "staged_total_tokens": int(staged.tokens.max()),
        "cohorts": cohort.to_dict("index"),
        "pooled_coverage_pct_bounds": [
            100 * s[f"covered_bp_{side}"].sum() / s.reference_bp.sum()
            for side in ("lower", "upper")
        ],
        "pooled_covered_bp_bounds": [
            int(s[f"covered_bp_{side}"].sum()) for side in ("lower", "upper")
        ],
        "distribution": s[
            regions
            + [
                "examples",
                "three_region_per_million",
                "five_region_per_million",
                "staged_per_million",
                "coverage_pct_lower",
                "coverage_pct_upper",
            ]
        ]
        .describe(percentiles=[0.1, 0.5, 0.9])
        .to_dict(),
        "top_ten_examples": s.examples.nlargest(10).to_dict(),
        "top_ten_corpus_share": s.corpus_share.nlargest(10).sum(),
        "human": s.loc["Homo sapiens"].to_dict(),
        "human_staged_rank": int(
            s.staged_per_million.rank(ascending=False, method="min")["Homo sapiens"]
        ),
        "human_example_rank": int(
            s.examples.rank(ascending=False, method="min")["Homo sapiens"]
        ),
        "species_with_unresolved_coverage": s.index[
            s.covered_bp_lower != s.covered_bp_upper
        ].tolist(),
    }
    (out / "genome_coverage_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DATA)
    args = parser.parse_args()
    reference_metadata()
    stage()
    refs = build_catalog()
    with tempfile.TemporaryDirectory(dir=CACHE) as tmp, duckdb.connect() as db:
        db.execute("SET threads=3")
        db.execute("SET memory_limit='5GB'")
        db.execute("SET preserve_insertion_order=false")
        db.execute(f"SET temp_directory='{tmp}/spill'")
        parts = Path(tmp) / "partitions"
        partition(db, parts)
        coverage, counts = [], []
        for folder in sorted(parts.glob("bucket=*")):
            source = str(folder / "*.parquet")
            coverage.append(union_counts(db, source))
            counts.append(
                db.execute(
                    """SELECT sp,region,count(*) n FROM read_parquet(?)
                                     GROUP BY ALL""",
                    [source],
                ).df()
            )
        summarize(refs, pd.concat(coverage), pd.concat(counts), args.output)


if __name__ == "__main__":
    main()
