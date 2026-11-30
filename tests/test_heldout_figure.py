"""Guard the split, run identity and GPU normalization of the headline comparison."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from local_data import load_plot_csv
from plot import plot_throughput, plt


class HeldoutFigureTests(unittest.TestCase):
    def test_reserved_test_bars_and_configuration_specific_h100_points(self):
        paired = load_plot_csv("mendelian_test_comparison")
        measured = load_plot_csv("h100_test_accuracy")
        rates = load_plot_csv("h100_scoring_rates")
        extras = load_plot_csv("heldout_comparators")
        gpn = extras.query("model == 'GPN-Star-M' and subset == '_macro_avg_'").iloc[0]
        self.assertEqual((gpn.n, gpn.n_positives), (9480, 948))
        np.testing.assert_allclose([gpn.value, gpn.se], [.45367686068443486, .018682547588979127])
        ag = extras.query("model == 'AlphaGenome' and subset == '_macro_avg_'").iloc[0]
        self.assertEqual((ag.split, ag.n, ag.n_positives), ("test", 9480, 948))
        np.testing.assert_allclose([ag.value, ag.se], [.3779544497382447, .020412114722203323])
        development = load_plot_csv("mendelian_zero_shot_comparison")
        self.assertFalse(development.method_display.str.contains("AlphaGenome", case=False).any())
        figure = plot_throughput(paired, measured, rates, extras)
        self.addCleanup(plt.close, figure)
        zero, probe, throughput = figure.axes
        macro = paired.query("split == 'test' and subset == '_macro_avg_'").set_index("readout")
        accuracy = measured.query("split == 'test'").set_index("configuration").zero_shot_macro_auprc
        for axis, readout in [(zero, "minus_llr_avg"), (probe, "probe_score")]:
            expected = list(macro.loc[readout, ["marin", "evo2_40b"]])
            if axis is zero:
                expected.extend(accuracy[["Evo 2 7B", "Evo 2 1B base"]])
                expected.extend(extras.query("split == 'test' and subset == '_macro_avg_'").value)
            np.testing.assert_allclose([bar.get_height() for bar in axis.patches], np.array(expected) * 100)
        points = np.concatenate([artist.get_offsets() for artist in throughput.collections])
        expected = [(r.variants_per_worker_hour / r.gpus_per_worker, 100 * accuracy[r.configuration])
                    for r in rates.itertuples()]
        np.testing.assert_allclose(points, expected)
