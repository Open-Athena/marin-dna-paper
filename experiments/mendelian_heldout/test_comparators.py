import numpy as np
import pandas as pd
import pytest

from experiments.mendelian_heldout.alphagenome import ASSAYS, acquire, parse_response
from experiments.mendelian_heldout.comparators import align
from experiments.mendelian_heldout.mendelian_holdout import VARIANT_KEY


def variants(n):
    return pd.DataFrame(dict(chrom=["chr2"] * n, pos=range(1, n + 1), ref="A", alt="T"))


def test_gpn_alignment_and_sign():
    keys = variants(2)
    scores = keys.assign(split="test", llr_calibrated=[1., -2.]).iloc[::-1]
    np.testing.assert_equal(align(keys, scores, "GPN-Star-M").sort_values("pos").score.values, [-1, 2])
    for bad in (scores.iloc[:1], pd.concat([scores, scores]), scores.assign(llr_calibrated=np.nan)):
        with pytest.raises(ValueError):
            align(keys, bad, "GPN-Star-M")


def test_resume_and_maximum(tmp_path):
    rows = variants(34)
    calls = []
    tidy = pd.DataFrame(dict(output_type=ASSAYS, raw_score=range(7), track_name=ASSAYS, track_strand="+"))

    def score(row):
        calls.append(row.pos)
        if row.pos == 33 and calls.count(33) == 1:
            raise RuntimeError("interrupted")
        return parse_response(tidy)

    with pytest.raises(RuntimeError):
        acquire(rows, tmp_path, {"model": 1}, score)
    with pytest.raises(ValueError, match="different configuration"):
        acquire(rows, tmp_path, {"model": 2}, score)
    scores, tracks = acquire(rows, tmp_path, {"model": 1}, score)
    assert calls == list(range(1, 34)) + [33, 34]
    assert len(tracks) == 7 and align(rows, scores, "AlphaGenome").score.eq(6).all()
    with pytest.raises(ValueError):
        align(rows, scores.drop(columns="ATAC_0"), "AlphaGenome")
    with pytest.raises(ValueError):
        align(rows, scores.iloc[:-1], "AlphaGenome")
    with pytest.raises(ValueError):
        parse_response(tidy.iloc[:-1])
    pd.testing.assert_frame_equal(scores[VARIANT_KEY], rows)


def test_parity_detects_nonmaximum_track_difference():
    from experiments.mendelian_heldout.alphagenome import verify_development

    ref = pd.DataFrame({assay + "_0": [i / 10] for i, assay in enumerate(ASSAYS)})
    tracks = dict.fromkeys(ref.columns)
    verify_development(ref.copy(), ref, tracks)
    with pytest.raises(AssertionError):
        verify_development(ref.assign(ATAC_0=0.02), ref, tracks)
