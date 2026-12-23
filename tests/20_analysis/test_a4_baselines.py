# -*- coding: utf-8 -*-
"""Tests for scripts/20_analysis/cc_a4_baselines.py (A4-b, plan v03 section 4.4).

V1 AS-VQC margin at p = 0.5, S = 128 matches the quantile of |Bin(S,p)/S - p| within Monte
   Carlo error.
V2 the budget shuffle preserves the multiset and the mean of shots exactly.
V3 on synthetic exchangeable data the split conformal sets (QCP score) have marginal coverage
   >= 1 - eps within Monte Carlo error.
V4 all methods draw test shots from the same stream (default_rng(2000+seed), one trajectory).
Plus regressions against the E1 ladder. Synthetic data only; no result file is read or written.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import binom

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "20_analysis"))

import cc_a4_baselines as a4  # noqa: E402
from cc_e1_joint_grid import fixed_sim, fixed_decide, ladder_sim, ladder_decide  # noqa: E402


def _exact_abs_dev_quantile(S, p, q):
    """Inverse CDF of |Bin(S,p)/S - p| at level q (smallest x with F(x) >= q)."""
    k = np.arange(S + 1)
    x = np.abs(k / S - p)
    pm = binom.pmf(k, S, p)
    vals = np.unique(np.round(x, 12))
    cdf = np.array([pm[np.round(x, 12) <= v].sum() for v in vals])
    return float(vals[np.searchsorted(cdf, min(q, 1.0) - 1e-12)])


def _synthetic_dump(seed=3, n_dev=300, n_cal=400, n_test=500):
    r = np.random.default_rng(99 + seed)

    def part(n):
        p1 = r.beta(0.7, 0.7, n)
        y = (r.random(n) < np.clip(0.15 + 0.7 * p1, 0, 1)).astype(np.int8)
        return np.c_[1 - p1, p1], y

    pd, yd = part(n_dev)
    pc, yc = part(n_cal)
    pt, yt = part(n_test)
    return {"seed": np.int64(seed), "p_exact_dev": pd, "y_dev": yd, "p_exact_cal": pc,
            "y_cal": yc, "p_exact_test": pt, "y_test": yt}


# ---------------------------------------------------------------------------------- V1
@pytest.mark.parametrize("S", [128, 256, 512])
def test_v1_asvqc_margin_matches_binomial_quantile(S):
    n, R = 4000, 25
    N = n * R
    margins = a4.asvqc_margins(np.full(n, 0.5), R, np.random.default_rng(4000))
    for b in a4.BETAS:
        se = np.sqrt(b * (1 - b) / N)
        lo = _exact_abs_dev_quantile(S, 0.5, b - 4 * se)
        hi = _exact_abs_dev_quantile(S, 0.5, b + 4 * se)
        got = margins[float(b)][S]
        assert lo - 1e-12 <= got <= hi + 1e-12, (S, b, got, lo, hi)


def test_v1_asvqc_stopping_rule_eqs_11_to_13():
    # 4 records; margins chosen by hand
    traj = [np.array([40, 32, 32, 20.]), np.array([90, 64, 64, 60.]),
            np.array([200, 128, 100, 140.]), np.array([400, 256, 300, 200.]),
            np.array([800, 512, 600, 400.])]
    st = a4.ShotStream(traj)
    m = {128: 0.1, 256: 0.1, 512: 0.05}
    pred, shots, early = a4.asvqc_decide(st, m, 0.5)
    # rec0: 90/128=.703 > .6 -> stop 128, pred 1
    # rec1: 64/128=.5 no; 128/256=.5 no; 256/512=.5 no -> 1024, 512/1024=.5 -> pred 1
    # rec2: 64/128 no; 100/256=.39 > .1 -> stop 256 pred 0
    # rec3: 60/128=.469 no; 140/256=.547 no; 200/512=.391 dist .109 > .05 -> stop 512 pred 0
    assert shots.tolist() == [128, 1024, 256, 512]
    assert pred.tolist() == [1, 1, 0, 0]
    assert early.tolist() == [True, False, True, True]


# ---------------------------------------------------------------------------------- V2
def test_v2_shuffle_preserves_multiset_and_mean():
    r = np.random.default_rng(0)
    shots = r.choice([128., 256., 512., 1024.], size=12000, p=[.7, .15, .1, .05])
    perms = a4.budget_shuffle(shots, np.random.default_rng(5000), 20)
    assert len(perms) == 20
    for sh in perms:
        assert np.array_equal(np.sort(sh), np.sort(shots))
        assert sh.mean() == shots.mean()
    assert any(not np.array_equal(sh, shots) for sh in perms)


# ---------------------------------------------------------------------------------- V3
@pytest.mark.parametrize("eps,M", [(0.10, 64), (0.20, 32), (0.05, 128)])
def test_v3_conformal_marginal_coverage(eps, M):
    r = np.random.default_rng(11)
    T, nc, nt = 400, 150, 150
    cov, n_tot, err_single, n_empty = 0, 0, 0, 0
    for _ in range(T):
        p = r.beta(1.2, 1.2, nc + nt)
        y = (r.random(nc + nt) < p).astype(int)
        k = r.binomial(M, p).astype(float)
        res = a4.b3_conformal(k[:nc], y[:nc], k[nc:], M, eps)
        yt = y[nc:]
        covered = np.where(yt == 1, res["in1"], res["in0"])
        cov += covered.sum()
        n_tot += nt
        n_empty += (res["size"] == 0).sum()
        err_single += (res["accept"] & ~covered).sum()
    se = np.sqrt(eps * (1 - eps) / n_tot) * 3          # inflate: records within a trial share cal
    assert cov / n_tot >= 1 - eps - 4 * se
    # Szabadvary (15): P(err) = P(E) + P(err|S)P(S) <= eps
    assert (n_empty + err_single) / n_tot <= eps + 4 * se


def test_v3_quantile_and_pvalue_forms_agree():
    r = np.random.default_rng(5)
    for _ in range(50):
        n = int(r.integers(5, 60))
        sc = r.choice([1.0, 1.5, 2.0, 4.0, np.inf], size=n)
        s = r.choice([1.0, 1.5, 2.0, 3.0, 4.0, np.inf], size=40)
        for eps in (0.05, 0.1, 0.2, 0.3):
            Q = a4.conformal_quantile(sc, eps)
            assert np.array_equal(s <= Q, a4.conformal_pvalue(sc, s) > eps)


def test_qcp_score_definition():
    k = np.array([0., 10., 64.])
    assert np.array_equal(a4.qcp_score(k, 64, 1), [np.inf, 6.4, 1.0])
    assert np.array_equal(a4.qcp_score(k, 64, 0), [1.0, 64 / 54, np.inf])
    assert a4.conformal_quantile([1, 2, 3, 4, 5, 6, 7, 8, 9], 0.1) == 9.0     # ceil(.9*10)=9
    assert a4.conformal_quantile([1, 2, 3], 0.1) == float("inf")             # ceil(.9*4)=4 > 3


# ---------------------------------------------------------------------------------- V4
def test_v4_shared_stream_is_e1_trajectory():
    d = _synthetic_dump()
    st = a4.test_stream(d["p_exact_test"], 3)
    ref = ladder_sim(d["p_exact_test"], np.random.default_rng(2003))
    for s, t in zip(a4.OUR_STAGES, ref):
        assert np.array_equal(st.at(s), t)


def test_v4_all_methods_use_one_test_stream(monkeypatch):
    d = _synthetic_dump(seed=3)
    used = []
    real = np.random.default_rng

    def spy(seed=None):
        used.append(seed)
        return real(seed)

    monkeypatch.setattr(a4.np.random, "default_rng", spy)
    row = a4.analyse_seed(d, R=5)
    monkeypatch.setattr(a4.np.random, "default_rng", real)
    assert used.count(2003) == 1                     # exactly one test generator
    assert set(used) <= {1003, 2003, 4003, 5003}
    # every method's final decision is a function of that stream at its own final shots
    st = a4.test_stream(d["p_exact_test"], 3)
    p1 = d["p_exact_test"][:, 1]
    mg = a4.asvqc_margins(d["p_exact_dev"][:, 1], 5, real(4003))
    for b in a4.BETAS:
        pred, shots, _ = a4.asvqc_decide(st, mg[float(b)], 0.5)
        assert np.array_equal(pred, (st.at_shots(shots) / shots >= 0.5).astype(np.int8))
        ref = (p1 >= .5).astype(int)
        assert row["methods"][f"AS-VQC-{int(round(b*100))} (tau=0.5)"]["disagree_all"] == \
            pytest.approx((pred != ref).mean(), abs=0)
    for dsh in a4.DSHOTS:
        for stages in (a4.OUR_STAGES, a4.AS_STAGES):
            acc, pred, shots = a4.cp_ladder_resolution(st, stages, dsh)
            assert np.array_equal(pred, (st.at_shots(shots) / shots >= 0.5).astype(np.int8))
    for M in a4.B3_MS:
        res = a4.b3_conformal(a4.make_stream(d["p_exact_cal"], 1000, 3).at(M), d["y_cal"],
                              st.at(M), M, 0.1)
        acc = res["accept"]
        assert np.array_equal(res["in1"], a4.qcp_score(st.at(M), M, 1) <= res["Q"])
        assert np.array_equal(res["in0"], a4.qcp_score(st.at(M), M, 0) <= res["Q"])
        assert np.array_equal(res["pred"][acc], res["in1"][acc].astype(np.int8))


# ------------------------------------------------------------------------- regressions
@pytest.mark.parametrize("lam,dsh", [(0.0, 0.05), (0.11, 0.01), (0.33, 0.10), (0.6, 0.05)])
def test_cp_ladder_equals_e1_ladder_decide(lam, dsh):
    d = _synthetic_dump(seed=7, n_test=3000)
    traj = ladder_sim(d["p_exact_test"], np.random.default_rng(2007))
    acc_e1, pred_e1, sh_e1 = ladder_decide(traj, lam, dsh)
    acc, pred, sh, _ = a4.cp_ladder(a4.ShotStream(traj), a4.OUR_STAGES, lam, dsh)
    assert np.array_equal(acc, acc_e1)
    assert np.array_equal(pred[acc], pred_e1[acc_e1])
    assert np.array_equal(sh, sh_e1)


def test_resolution_mode_accepts_iff_cp_excludes_half():
    st = a4.ShotStream([np.array([60., 32.]), np.array([120., 64.]), np.array([240., 128.]),
                        np.array([480., 256.]), np.array([960., 512.])])
    acc, pred, shots = a4.cp_ladder_resolution(st, a4.OUR_STAGES, 0.05)
    assert acc.tolist() == [True, False]
    assert shots.tolist() == [64.0, 1024.0]
    assert pred.tolist() == [1, 1]                   # 512/1024 >= 1/2 forced


def test_comparison_ii_reproduces_e1_deployment():
    d = _synthetic_dump(seed=4, n_test=2000)
    p, y = d["p_exact_test"], d["y_test"].astype(int)
    by = {}
    for B, (pol, lam, dsh) in zip([64, 128, 256], [("M64", 0.1, 0.01), ("ladder", 0.2, 0.05),
                                                   ("M256", 0.3, 0.10)]):
        rt = np.random.default_rng(2004)
        if pol == "ladder":
            acc, pred, sh = ladder_decide(ladder_sim(p, rt), lam, dsh)
            cost = float(sh.mean())
        else:
            M = int(pol[1:])
            acc, pred = fixed_decide(fixed_sim(p, M, rt), M, lam, dsh)
            cost = float(M)
        by[str(B)] = {"policy": pol, "lambda": lam, "dshot": dsh, "test_cov": float(acc.mean()),
                      "test_risk": float((pred[acc] != y[acc]).mean()), "test_cost": cost}
    st = a4.test_stream(p, 4)
    out = a4.comparison_ii_seed(by, p, y, (p[:, 1] >= .5).astype(int), st, 4, 0.1)
    for B in ("64", "128", "256"):
        assert out[B]["reproduces_recorded"], (B, out[B])
    assert out["512"] is None


def test_youden_threshold():
    p = np.array([0.1, 0.4, 0.35, 0.8, 0.7, 0.2])
    y = np.array([0, 0, 1, 1, 1, 0])
    # tau=0.35 -> TPR 1, FPR 1/3 (J=.667); tau=0.7 -> TPR 2/3, FPR 0 (J=.667); tie -> largest
    assert a4.youden_threshold(p, y) == 0.7


def test_youden_matches_authors_sklearn_rule():
    """Authors' code (src/train_qnn.py:79-81): thr[int(np.argmax(tpr - fpr))] after roc_curve."""
    roc_curve = pytest.importorskip("sklearn.metrics").roc_curve
    r = np.random.default_rng(21)
    for _ in range(200):
        n = int(r.integers(10, 300))
        p = np.round(r.beta(0.8, 0.8, n), int(r.integers(1, 4)))     # coarse rounding -> ties
        y = (r.random(n) < 0.2 + 0.6 * p).astype(int)
        if y.min() == y.max():
            continue
        fpr, tpr, thr = roc_curve(y, p)
        j = tpr - fpr
        if j.max() <= 0:                                          # degenerate: sklearn -> inf
            continue
        assert a4.youden_threshold(p, y) == float(thr[int(np.argmax(j))])


def test_refuses_overwrite(tmp_path):
    f = tmp_path / "x.json"
    f.write_text("{}")
    with pytest.raises(SystemExit):
        a4._refuse_existing(f)


def test_analyse_seed_smoke_json_ready():
    import json
    row = a4.analyse_seed(_synthetic_dump(seed=2), R=4)
    s = a4.summarise([row, a4.analyse_seed(_synthetic_dump(seed=5), R=4)])
    json.dumps({"row": row, "s": s}, allow_nan=False)
    sh = s["Shuffled-AS-VQC-95 (tau=0.5)"]
    assert sh["mean_shots"]["mean"] == s["AS-VQC-95 (tau=0.5)"]["mean_shots"]["mean"]
