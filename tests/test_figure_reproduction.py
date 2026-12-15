"""Offline checks for archived data inputs and bootstrap estimates."""
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import development_metrics
import figure_inputs
import local_data
import plot
import process_data
import scaling_endpoints


class ReproductionTests(unittest.TestCase):
    def test_scaling_windows_require_each_optimizer_step(self):
        steps = pd.read_csv(scaling_endpoints.STEPS)
        # Keep the row count unchanged while duplicating one step and dropping another.
        steps.loc[1, "step"] = steps.loc[0, "step"]
        with self.assertRaisesRegex(ValueError, "one finite loss per terminal step"):
            scaling_endpoints.endpoints(steps)

    def test_training_dataset_bars_match_reported_totals(self):
        tokens, genomes = plot.load_dataset_provenance()
        self.assertEqual(genomes, (499, 108))
        # The Methods report these totals in billions, to two decimal places.
        annotation = sum(tokens[region] for region in ("cds", "upstream", "downstream"))
        projection = sum(tokens[region] for region in ("ncrna_exon", "ccre_non_promoter"))
        self.assertEqual((round(annotation / 1e9, 2), round(projection / 1e9, 2)), (84.44, 28.54))
        self.assertEqual(annotation + projection, 112_975_098_510)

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
