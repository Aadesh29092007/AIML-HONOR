import numpy as np
import patsy

from lastmile import modeling as M


def test_temporal_split_has_no_overlap(small_world):
    tr, te = M.temporal_split(small_world["mf"])
    assert tr.date.max() < te.date.min()


def test_formulas_full_rank_and_replayable(small_world):
    tr, te = M.temporal_split(small_world["mf"])
    for f in M.FORMULAS.values():
        y, X = patsy.dmatrices(f, tr, return_type="dataframe")
        assert np.linalg.matrix_rank(X.to_numpy()) == X.shape[1]
        (Xt,) = patsy.build_design_matrices([X.design_info], te, return_type="dataframe")
        assert list(Xt.columns) == list(X.columns)        # knots from train reused on test


def test_contrasts_present(small_world):
    tr, _ = M.temporal_split(small_world["mf"])
    _, X = patsy.dmatrices(M.FORMULAS["M2_spline_peak_interaction"], tr, return_type="dataframe")
    cols = " ".join(X.columns)
    assert "[S." in cols and "[H." in cols and "Treatment('clear')" in cols and "is_peak:bs" in cols


def test_heteroskedasticity_detected(small_world):
    tr, te = M.temporal_split(small_world["mf"])
    pat = M.fit_patsy_models(tr, te)
    res, X, y, Xt = pat["fitted"]["M2_spline_peak_interaction"]
    h = M.heteroskedasticity_report(res, X, y, tr, Xt, te)
    assert h["breusch_pagan"]["p"] < 0.05
    assert all(v > 0 for v in h["hc3_se_inflation_top"].values())
