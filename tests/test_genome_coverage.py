"""Interval union regression for the optional coverage-analysis dependencies."""

import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
try:
    import duckdb
    from genome_coverage import union_counts
except ModuleNotFoundError as exc:
    if exc.name not in {"duckdb", "h5py", "fsspec"}:
        raise
    duckdb = None


@unittest.skipUnless(duckdb, "requires coverage-analysis extra")
class CoverageTests(unittest.TestCase):
    def test_overlapping_windows_duplicate_orientations_and_distinct_builds(self):
        rows = [
            ("mouse", "chr1", 0, "annotation", True),
            ("mouse", "chr1", 0, "annotation", True),
            ("mouse", "chr1", 128, "annotation", True),
            ("mouse", "chr1", 300, "projection", True),
            ("mouse", "other_build", 0, "projection", False),
            ("mouse", "chr2", 0, "annotation", True),
            ("human", "chr1", 0, "annotation", True),
        ]
        with tempfile.TemporaryDirectory() as directory, duckdb.connect() as db:
            source = str(Path(directory) / "rows.parquet")
            pd.DataFrame(
                rows, columns=["sp", "contig", "pos", "cohort", "mapped"]
            ).to_parquet(source)
            result = union_counts(db, source).set_index(["sp", "track"]).bp
        self.assertEqual(result["mouse", "annotation"], 383 + 255)
        self.assertEqual(result["mouse", "projection"], 510)
        self.assertEqual(result["mouse", "resolved"], 555 + 255)
        self.assertEqual(result["mouse", "unmapped"], 255)
        self.assertEqual(result["human", "resolved"], 255)
