"""Guard the split, run identity and GPU normalization of the headline comparison."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from local_data import load_plot_csv
from plot import MACRO_SUBSET, SUBSET_ORDER, TEST_DISPLAY, plot_mendelian_heatmap, plot_throughput, plt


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
        summary = load_plot_csv("mendelian_test_summary")
        figure = plot_throughput(summary, measured, rates)
        self.addCleanup(plt.close, figure)
        zero, probe, throughput = figure.axes
        macro = paired.query("split == 'test' and subset == '_macro_avg_'").set_index("readout")
        accuracy = measured.query("split == 'test'").set_index("configuration").zero_shot_macro_auprc
        bf16 = measured.set_index("configuration").loc["Compiled BF16"]
        for axis, readout in [(zero, "minus_llr_avg"), (probe, "probe_score")]:
            expected = list(macro.loc[readout, ["marin", "evo2_40b"]])
            if axis is zero:
                expected[0] = bf16.zero_shot_macro_auprc
                expected.extend(accuracy[["Evo 2 7B", "Evo 2 1B base"]])
                expected.extend(extras.query("split == 'test' and subset == '_macro_avg_'").value)
            heights = [bar.get_height() for bar in axis.patches]
            np.testing.assert_allclose(heights, np.array(expected) * 100)
            errors = list(macro.loc[readout, ["marin_se", "evo2_40b_se"]])
            if axis is zero:
                errors[0] = bf16.se
                errors.extend(measured.set_index("configuration").loc[["Evo 2 7B", "Evo 2 1B base"], "se"])
                errors.extend(extras.query("subset == '_macro_avg_'").se)
            for container, height, error in zip(axis.containers[1::2], heights, errors, strict=True):
                segment = container.errorbar.lines[2][0].get_segments()[0]
                np.testing.assert_allclose(segment[:, 1], [height - 100 * error, height + 100 * error])

            heatmap = plot_mendelian_heatmap(readout)
            self.addCleanup(plt.close, heatmap)
            cells = heatmap.axes[0].images[0].get_array()
            names = [tick.get_text() for tick in heatmap.axes[0].get_yticklabels()]
            bar_names = [tick.get_text() for tick in axis.get_xticklabels()]
            rows = summary[summary.readout == readout]
            self.assertEqual(set(rows.split), {"test"})
            self.assertEqual(len(rows), len(expected) * 9)
            for model, group in rows.groupby("model"):
                values = group.set_index("subset")
                by_class = values.loc[SUBSET_ORDER]
                self.assertEqual(tuple(by_class[["n", "n_positives"]].sum()), (9480, 948))
                self.assertAlmostEqual(by_class.value.mean(), values.loc[MACRO_SUBSET, "value"])
                name = TEST_DISPLAY.get(model, model)
                row = cells[names.index(name)]
                self.assertAlmostEqual(row[0], 100 * values.loc[MACRO_SUBSET, "value"])
                if model != "Marin DNA 1B" or axis is probe:
                    self.assertAlmostEqual(row[0], heights[bar_names.index(name)])
                np.testing.assert_allclose(row[1:], 100 * by_class.value)
        self.assertCountEqual([label.get_text() for label in throughput.texts],
                              ["Marin DNA 1B", "Evo 2 40B", "Evo 2 7B", "Evo 2 1B base"])
        self.assertEqual(throughput.get_xscale(), "log")
        self.assertFalse(any("FP8" in label.get_text() for label in figure.texts))
        rates = rates.set_index("configuration")
        for label, artist in zip(throughput.texts, throughput.collections, strict=True):
            config = "Compiled BF16" if label.get_text() == "Marin DNA 1B" else label.get_text()
            rate = rates.loc[config]
            per_gpu = rate.variants_per_worker_hour / rate.gpus_per_worker
            np.testing.assert_allclose(artist.get_offsets(), [[per_gpu, 100 * accuracy[config]]])
