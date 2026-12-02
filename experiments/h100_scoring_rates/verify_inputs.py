import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
from pyfaidx import Fasta

parser = argparse.ArgumentParser(description="Check all allele windows on both strands against GRCh38.")
parser.add_argument("raw", type=Path)
parser.add_argument("harness", type=Path)
parser.add_argument("genome", type=Path)
parser.add_argument("--audit-windows", action="store_true",
                    help="Verify the pinned genome and audit 255- and 8,192-base windows.")
args = parser.parse_args()
raw, harness = args.raw, args.harness
frame = pd.read_parquet(raw)
views = pd.read_parquet(harness)
meta = ["chrom", "pos", "ref", "alt", "subset", "label", "match_group"]
genome = Fasta(str(args.genome), rebuild=False, build_index=False)
complement = str.maketrans("ACGTN", "TGCAN")
assert len(views) == len(frame) * 2 == 18980
audit = {}
if args.audit_windows:
    source = json.loads(Path(__file__).with_name("sources.json").read_text())["dataset"]
    for suffix in ("", ".fai", ".gzi"):
        expected = source["reference"]["genome.fa.gz" + suffix]["sha256"]
        with Path(str(args.genome) + suffix).open("rb") as handle:
            assert hashlib.file_digest(handle, "sha256").hexdigest() == expected
    assert not frame.duplicated(meta[:4]).any()
    assert set(frame.chrom) <= {str(c) for c in range(2, 23, 2)} | {"Y"}
    assert frame.ref.isin(list("ACGT")).all() and frame.alt.isin(list("ACGT")).all()
    assert (frame.ref != frame.alt).all()

widths = (255, 8192) if args.audit_windows else (255,)
for strand in "+-":
    rows = views[views.strand == strand].reset_index(drop=True)
    pd.testing.assert_frame_equal(
        frame[meta], rows.rename(columns={"target": "label"})[meta], check_dtype=False
    )
    for width in widths:
        left = width // 2
        index = left if strand == "+" else width - 1 - left
        padded = 0
        ambiguous = []
        for r in rows.itertuples():
            chromosome = genome[str(r.chrom)]
            center = r.pos - 1
            assert 0 <= center < len(chromosome)
            start = center - left
            stop = start + width
            seq = str(chromosome[max(0, start):min(len(chromosome), stop)]).upper()
            if start < 0 or stop > len(chromosome):
                padded += 1
                seq = "N" * max(0, -start) + seq + "N" * max(0, stop - len(chromosome))
            ref, alt = r.ref, r.alt
            if strand == "-":
                seq = seq.translate(complement)[::-1]
                ref, alt = ref.translate(complement), alt.translate(complement)
            assert len(seq) == width and seq[index] == ref
            if width == 255:
                assert seq[:index] == r.context and seq[index:] == r.ref_completion
                assert alt + seq[index + 1:] == r.alt_completion
            if args.audit_windows and set(seq) - set("ACGT"):
                ambiguous.append(dict(chrom=r.chrom, pos=r.pos, ref=r.ref, alt=r.alt,
                                      ambiguous_bases=sum(b not in "ACGT" for b in seq),
                                      ambiguous_targets=sum(b not in "ACGT" for b in seq[index:])))
        if args.audit_windows:
            audit[f"{width}/{strand}"] = dict(rows=len(rows), variant_index=index,
                                              padded_windows=padded, ambiguous_windows=ambiguous)
report = {
    "rows": len(frame),
    "strand_rows": len(views),
    "source_sha256": hashlib.sha256(raw.read_bytes()).hexdigest(),
    "harness_sha256": hashlib.sha256(harness.read_bytes()).hexdigest(),
    "both_strands_metadata_and_255_bases_verified": True,
}
assert report["source_sha256"] == "658dd3c49b2c171d7c5c973e014dd3d2e8d425e25187eb30513df64d9ef58883"
assert report["harness_sha256"] == "63993248c8c328e64da700d77997c8a00486dabbca6513463027ca401372ffc1"
if args.audit_windows:
    report["windows"] = audit
print(json.dumps(report, indent=2))
