"""Offline regressions for the archived figure recipes."""
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from xml.etree import ElementTree

import numpy as np
import pandas as pd
from click.testing import CliRunner
from sklearn.metrics import average_precision_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import development_metrics
import figure_inputs
import local_data
import plot
import process_data


class ReproductionTests(unittest.TestCase):
    def test_release_alignment_checks_alleles_labels_and_groups(self):
        reference = pd.DataFrame(dict(chrom=["1", "3"], pos=[10, 11], ref=["C", "A"],
                                      alt=["G", "T"], label=[0, 1], subset=["A", "B"],
                                      match_group=[1, 2]))
        figure_inputs.validate_variants(reference.iloc[::-1], "mendelian_traits", reference)
        for column in ["alt", "label", "match_group"]:
            changed = reference.copy()
            changed[column] = reference[column][::-1].to_numpy()
            with self.assertRaises(AssertionError):
                figure_inputs.validate_variants(changed, "mendelian_traits", reference)
        with self.assertRaises(ValueError):
            figure_inputs.validate_variants(reference.iloc[[0, 0]], "mendelian_traits", reference)

    def test_matched_group_bootstrap_preserves_ties(self):
        frame = pd.DataFrame(dict(label=[1, 0, 0, 1, 1, 0], match_group=[7, 7, 2, 2, 4, 4],
                                  score=[.2, .3, .3, .5, .1, .3]))
        rng = np.random.default_rng(0)
        groups = list(frame.groupby("match_group").indices.values())
        draws = []
        for _ in range(1000):
            indices = np.concatenate([groups[i] for i in rng.integers(3, size=3)])
            draws.append(average_precision_score(frame.label.values[indices], frame.score.values[indices]))
        actual = development_metrics.pooled_ap(frame, "score")
        self.assertAlmostEqual(actual["se"], np.std(draws, ddof=1), places=14)

    def test_timetree_rejects_changed_export(self):
        import plot_dataset_timetree as tt
        with tempfile.TemporaryDirectory() as directory, patch.object(tt, "CACHE", Path(directory)):
            (tt.CACHE / "metazoa_class.nwk").write_bytes(b"(a:1,b:1);")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                process_data.prepare_dataset_timetree()

    def test_failed_hash_does_not_publish_download(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(local_data, "FETCH", True):
            target = Path(directory) / "tree.nwk"
            with patch.object(local_data, "urlopen", return_value=io.BytesIO(b"changed")):
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    local_data.local_path("https://example.invalid/tree", cache_path=target,
                                          sha256="0" * 64)
            self.assertEqual(list(target.parent.iterdir()), [])

    def test_provenance_axis_matches_tokens_for_every_region(self):
        with tempfile.TemporaryDirectory() as directory:
            result = CliRunner().invoke(plot.cli, ["--output-dir", directory, "training_dataset_provenance"])
            self.assertEqual(result.exit_code, 0, result.exception)
            root = ElementTree.parse(Path(directory) / "training_dataset_provenance.svg")
        bars = {group[1][0].text: (int(group[2].get("width")), group[3].text)
                for group in root.findall("{*}g") if len(group) == 4 and group[0].get("width") == "11"}
        inventory = pd.read_csv(local_data.ROOT.parent / "data/dataset_provenance/training_datasets.csv")
        self.assertEqual(set(bars), set(inventory.region))
        for row in inventory.itertuples():
            width, label = bars[row.region]
            billions = row.sequences * row.window_bp / 1e9
            self.assertEqual(label, f"{billions:.1f}B")
            self.assertLessEqual(abs(width - billions * 6.8), 0.5)
