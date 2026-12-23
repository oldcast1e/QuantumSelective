# -*- coding: utf-8 -*-
"""Tests for scripts/20_analysis/cc_s34_prior_threshold.py (S34, plan v16 section 3 and section 4).

Synthetic dumps and stored files built by the project's own S8 / A1 / S14 / S27 functions only (no real result file is read).
  * tau = 1/2 equals the existing decisions: the tau-margin is |2q - 1| bit for bit, the image equals margin_interval, the
    fixed and ladder decisions and config_decisions_tau equal A1's; the CP bounds reused over lambda equal fresh bounds
  * both ends of the tau-margin image (inf and sup over a dense grid, inclusive straddle), Delta_tau(0) = Delta_tau(1) = 1,
    Delta_tau(tau) = 0
  * the side of the prediction (1{k/M >= tau} matches the side of the interval of every accepted input; a crafted violation stops)
  * the intersection-union p-value (maximum of the class p-values, equal to S27.class_certify), a class with no accepted input
    (NaN, never certified even at level 1, ends its chain, Bonferroni does not reject it), a zero target
  * the selection rule: deploy_tau at tau = 1/2 equals A1.select_and_deploy (nine keys, certified list); at another tau the
    first maximum of the calibration coverage under the budget (ties, tolerance 1e-9)
  * targets, full-coverage class errors, the first-node report, the paired summary, the JSON cleaner
  * end to end: checks-only writes nothing, output once, refusal to overwrite, strict JSON, values equal an independent
    recomputation, tampered stored S8 / S27 / S14 abort without output, worker pool equals inline, plan-hash refusal, a tag
    without S27 and S14 files, a runner-registered third tag, importing changes no frozen file
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import binom

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts" / "20_analysis"
sys.path.insert(0, str(SCRIPTS))

import cc_a1_fixed_sequence as A1  # noqa: E402
import cc_risk_control as RC  # noqa: E402
import cc_s8_fs_levels as S8  # noqa: E402
import cc_s14_classwise as S14  # noqa: E402
import cc_s17_frontier_gap as S17  # noqa: E402
import cc_s27_classwise_certificate as S27  # noqa: E402
import cc_s34_prior_threshold as S34  # noqa: E402

SEEDS = [0, 1, 2]
N = (400, 1500, 800)                       # dev, cal, test sizes of the synthetic dumps


# ------------------------------------------------------------------------------------- fixtures
def _synth(rng, m):
    q = np.where(rng.random(m) < 0.5, rng.beta(0.15, 0.4, m), rng.uniform(0.1, 0.6, m)).clip(1e-6, 1 - 1e-6)
    return np.stack([1 - q, q], 1), (rng.random(m) < q).astype(np.int8)


def _dump(path: Path, s: int):
    rng = np.random.default_rng(900 + s)
    arrays = {"seed": np.array(s)}
    for name, m in zip(("dev", "cal", "test"), N):
        arrays[f"p_exact_{name}"], arrays[f"y_{name}"] = _synth(rng, m)
    np.savez(path, **arrays)


def _make_inputs(root: Path, tag: str, seeds):
    rd = root / f"res_{tag}"
    inst = rd / "instances"
    inst.mkdir(parents=True)
    s8, a1 = [], []
    for s in seeds:
        f = inst / f"cc_{tag}_seed{s}.npz"
        _dump(f, s)
        with np.load(f) as d:
            s8.append(S8.analyse_seed(d, procs=("fs_d54",)))
            a1.append(A1.analyse_seed(d, procedures=("primary",)))
    (rd / f"cc_s8_fs_levels_{tag}.json").write_text(json.dumps({"per_seed": s8}, default=float), encoding="utf-8")
    (rd / f"cc_a1_fixed_sequence_{tag}.json").write_text(json.dumps({"per_seed": a1}, default=float), encoding="utf-8")
    runs = [{"seed": s, "train_info": {"selected_dev_bacc": 0.8}} for s in seeds]
    (rd / f"cc_{tag}.json").write_text(json.dumps({"runs": runs}), encoding="utf-8")
    with pytest.MonkeyPatch.context() as mp:
        mp.setitem(S27.TAG_SEEDS, tag, list(seeds))
        mp.setitem(S14.TAG_SEEDS, tag, list(seeds))
        S27.main(["--tag", tag, "--results-dir", str(rd), "--out-dir", str(rd), "--workers", "1", "--min-free-gb", "0"])
        S14.main(["--tag", tag, "--results-dir", str(rd), "--out-dir", str(rd)])
    return rd


@pytest.fixture(scope="module")
def stored(tmp_path_factory):
    return _make_inputs(tmp_path_factory.mktemp("s34"), "sb_ts", SEEDS)


@pytest.fixture(autouse=True)
def small_plan(monkeypatch):
    monkeypatch.setitem(S34.TAG_SEEDS, "sb_ts", SEEDS)
    monkeypatch.setitem(S34.TAG_SEEDS, "q12_ts_cf", SEEDS)


def _run(rd, od, *extra, tag="sb_ts", workers="1"):
    return S34.main(["--tag", tag, "--results-dir", str(rd), "--out-dir", str(od), "--workers", workers,
                     "--min-free-gb", "0", *extra])


def _copy(src, tmp_path, name="res"):
    rd = tmp_path / name
    shutil.copytree(src, rd)
    return rd


def _p(n, seed):
    p, y = _synth(np.random.default_rng(seed), n)
    return p, y.astype(int)


# ------------------------------------------------------------------------------------- tau-margin and image
def test_tau_margin_at_half_is_the_existing_margin_bit_for_bit():
    rng = np.random.default_rng(1)
    q = np.concatenate([rng.random(100000), [0.0, 0.5, 1.0, np.nextafter(0.5, 0), np.nextafter(0.5, 1)]])
    assert np.array_equal(S34.tau_margin(q, 0.5), np.abs(2 * q - 1))
    lo = rng.random(50000)
    hi = np.minimum(1.0, lo + 0.4 * rng.random(50000))
    lo[:100], hi[100:200] = 0.5, 0.5
    for a, b in zip(S34.margin_interval_tau(lo, hi, 0.5), RC.margin_interval(lo, hi)):
        assert np.array_equal(a, b)


@pytest.mark.parametrize("tau", [0.05, 0.221, 0.394, 0.3513, 0.8])
def test_tau_margin_ends_and_both_ends_of_the_image(tau):
    assert S34.tau_margin(0.0, tau) == 1.0 and S34.tau_margin(1.0, tau) == 1.0 and S34.tau_margin(tau, tau) == 0.0
    g = np.linspace(0, 1, 4001)
    v = S34.tau_margin(g, tau)
    assert (np.diff(v[g <= tau]) <= 0).all() and (np.diff(v[g >= tau]) >= 0).all() and (v >= 0).all() and (v <= 1).all()
    rng = np.random.default_rng(2)
    lo = rng.random(400)
    hi = np.minimum(1.0, lo + rng.random(400) * rng.choice([0.01, 0.2, 0.9], 400))
    und, ove = S34.margin_interval_tau(lo, hi, tau)
    for i in range(len(lo)):
        pts = [np.linspace(lo[i], hi[i], 801), [lo[i], hi[i]]] + ([[tau]] if lo[i] <= tau <= hi[i] else [])
        vals = S34.tau_margin(np.concatenate(pts), tau)
        assert und[i] == vals.min() and ove[i] == vals.max()
    # inclusive straddle: an end exactly at tau gives a lower end 0; just above tau gives a positive lower end
    u, o = S34.margin_interval_tau(np.array([tau, tau - 0.1, np.nextafter(tau, 1)]),
                                   np.array([tau + 0.1, tau, tau + 0.1]), tau)
    assert u[0] == 0.0 and u[1] == 0.0 and u[2] > 0.0
    assert o[0] == pytest.approx(0.1 / (1 - tau)) and o[1] == pytest.approx(0.1 / tau)


# ------------------------------------------------------------------------------------- the side of the prediction
@pytest.mark.parametrize("tau", [0.25, 0.221, 0.394])
def test_prediction_side_fixed(tau):
    for M in (64, 256, 1024):
        k = np.arange(M + 1, dtype=float)
        for dsh in A1.DSHOT_GRID:
            lo, hi = A1.cp_bounds(k, M, dsh)
            for lam in (0.02, 0.3, 0.6):
                acc, pred = S34.fixed_decide_tau(k, M, lam, dsh, tau, check_side=True)
                assert np.array_equal(pred, (k / M >= tau).astype(np.int8))
                assert (pred[acc] == (lo[acc] > tau)).all() and (pred[acc] == 1 - (hi[acc] < tau)).all()
    if tau == 0.25:                                                    # k/M == tau exactly predicts 1
        _a, pred = S34.fixed_decide_tau(np.array([16.0]), 64, 0.3, 0.05, tau)
        assert pred[0] == 1


def test_prediction_side_ladder_and_crafted_violation():
    p, _y = _p(3000, 5)
    traj = A1.ladder_sim(p, np.random.default_rng(3))
    for tau in (0.2, 0.37):
        for lam in (0.02, 0.2, 0.5):
            acc, pred, sh = S34.ladder_decide_tau(traj, lam, 0.05, tau, check_side=True)
            st = np.searchsorted(A1.STAGES, sh)
            for i in np.flatnonzero(acc)[:300]:
                M, kk = A1.STAGES[st[i]], traj[st[i]][i]
                assert pred[i] == int(kk / M >= tau)
                lo, hi = A1.cp_bounds(np.array([kk]), M, 0.05 / 5)
                assert (lo[0] > tau) == (pred[i] == 1) and (hi[0] < tau) == (pred[i] == 0)
    with pytest.raises(SystemExit, match="CHECK \\(4\\)"):
        S34._check_side(np.array([True]), np.array([1]), np.array([0.1]), np.array([0.2]), 0.3, "crafted")


# ------------------------------------------------------------------------------------- tau = 1/2 equals the existing decisions
def test_decisions_at_half_equal_A1():
    p, y = _p(700, 7)
    k = A1.fixed_sim(p, 128, np.random.default_rng(4))
    traj = A1.ladder_sim(p, np.random.default_rng(4))
    for lam in A1.LAMBDA_GRID[::3]:
        for dsh in A1.DSHOT_GRID:
            a1, p1 = A1.fixed_decide(k, 128, lam, dsh)
            a2, p2 = S34.fixed_decide_tau(k, 128, lam, dsh, 0.5, check_side=True)
            assert np.array_equal(a1, a2) and np.array_equal(p1, p2) and p1.dtype == p2.dtype
            r1 = A1.ladder_decide(traj, lam, dsh)
            r2 = S34.ladder_decide_tau(traj, lam, dsh, 0.5, check_side=True)
            assert all(np.array_equal(u, v) for u, v in zip(r1, r2))
    acc, err, cost = A1.config_decisions(p, y, 1000, 3)
    acc2, err2, cost2, pred2 = S34.config_decisions_tau(p, y, 1000, 3, 0.5)
    assert np.array_equal(acc, acc2) and np.array_equal(err, err2) and np.array_equal(cost, cost2)
    assert np.array_equal(err2, acc2 & (pred2 != y))


def test_reused_bounds_equal_fresh_bounds_at_another_tau():
    p, y = _p(600, 8)
    tau = 0.31
    acc, err, cost, pred = S34.config_decisions_tau(p, y, 1000, 2, tau)
    for pi, M in enumerate(A1.FIXED_MS):
        kk = A1.fixed_sim(p, M, np.random.default_rng(1002))
        for j, dsh in enumerate(A1.DSHOT_GRID):
            for h in (0, 9, 19):
                a, pr = S34.fixed_decide_tau(kk, M, A1.LAMBDA_GRID[h], dsh, tau)
                assert np.array_equal(acc[pi * 3 + j, h], a) and np.array_equal(pred[pi * 3 + j, h], pr)
    traj = A1.ladder_sim(p, np.random.default_rng(1002))
    for j, dsh in enumerate(A1.DSHOT_GRID):
        for h in (0, 9, 19):
            a, pr, sh = S34.ladder_decide_tau(traj, A1.LAMBDA_GRID[h], dsh, tau)
            assert np.array_equal(acc[15 + j, h], a) and np.array_equal(pred[15 + j, h], pr) and cost[15 + j, h] == sh.mean()
    m, k, m_y, k_y = S34.class_counts(acc, err, y)
    assert np.array_equal(m_y.sum(0), m) and np.array_equal(k_y.sum(0), k) and (k_y <= m_y).all()


# ------------------------------------------------------------------------------------- intersection-union p-value
def _random_counts(rng, K=2, C=18, H=20):
    m = rng.integers(1, 700, size=(K, C, H))
    k = np.minimum(m, rng.integers(0, 40, size=(K, C, H)))
    return m, k


def test_intersection_union_pvalue():
    rng = np.random.default_rng(11)
    m, k = _random_counts(rng)
    m[1, 3, 5] = 0
    k[1, 3, 5] = 0
    alphas = [0.07, 0.19]
    p, P = S34.iu_pvalues(m, k, alphas)
    P0 = np.where(m[0] > 0, binom.cdf(k[0], np.maximum(m[0], 1), alphas[0]), 1.0)
    P1 = np.where(m[1] > 0, binom.cdf(k[1], np.maximum(m[1], 1), alphas[1]), 1.0)
    assert np.array_equal(P[0], P0) and np.array_equal(P[1], P1)
    ref = np.maximum(P0, P1)
    ref[3, 5] = np.nan
    assert np.array_equal(p, ref, equal_nan=True) and np.isnan(p).sum() == 1
    order = A1.primary_order(A1.LAMBDA_GRID)
    _c, p27 = S27.class_certify(m, k, alphas, A1.DELTA_FWER / 54, order)
    assert np.array_equal(p, p27, equal_nan=True)
    # hand example: the larger class p-value decides
    mm, kk = np.array([[[300]], [[300]]]), np.array([[[1]], [[25]]])
    p2, P2 = S34.iu_pvalues(mm, kk, [0.05, 0.05])
    assert p2[0, 0] == binom.cdf(25, 300, 0.05) == P2[1, 0, 0] and P2[0, 0, 0] < 1e-3 < p2[0, 0]
    assert not A1.fixed_sequence_reject(p2, np.zeros((1, 1), np.int64), 1e-3)[0, 0]
    # one class reproduces A1's overall p-values where something is accepted
    po, _ = S34.iu_pvalues(m[:1], k[:1], [0.08])
    assert np.array_equal(po, A1.binom_pvalues(k[0], m[0], 0.08))


def test_class_with_no_accepted_input_and_zero_target():
    m = np.full((2, 1, 20), 200)
    k = np.zeros((2, 1, 20), dtype=int)
    order = A1.primary_order(A1.LAMBDA_GRID, n_chains=1)
    p, _ = S34.iu_pvalues(m, k, [0.1, 0.1])
    assert A1.fixed_sequence_reject(p, order, 1e-3).all()
    m2 = m.copy()
    m2[1, 0, 12] = 0
    p2, _ = S34.iu_pvalues(m2, k, [0.1, 0.1])
    assert np.isnan(p2[0, 12])
    for level in (1e-3, 1.0):
        cert = A1.fixed_sequence_reject(p2, order, level)
        pos = list(order[0]).index(12)
        assert not cert[0, 12] and cert[0, order[0][:pos]].all() and not cert[0, order[0][pos:]].any()
        assert not A1.single_config_reject(p2, level)[0, 12]
    for alphas in ([0.0, 0.1], [0.1, 0.0], [None, 0.1]):
        p3, _ = S34.iu_pvalues(m, k, alphas)
        assert np.isnan(p3).all() and not A1.fixed_sequence_reject(p3, order, 1.0).any()


# ------------------------------------------------------------------------------------- the selection rule
def _cal_inputs(seed, tau, n=1500):
    p, y = _p(n, 20 + seed)
    acc, err, cost, _pred = S34.config_decisions_tau(p, y, 1000, seed, tau)
    m, k, m_y, k_y = S34.class_counts(acc, err, y)
    pt, yt = _p(900, 40 + seed)
    return y, cost, m, k, m_y, k_y, pt, yt


def test_selection_rule_equals_A1_select_and_deploy_at_half():
    for seed in (0, 1):
        y, cost, m, k, _my, _ky, pt, yt = _cal_inputs(seed, 0.5)
        alpha = 0.12
        rng = np.random.default_rng(seed)
        for trial in range(4):
            if trial == 0:
                cert = A1.fixed_sequence_reject(A1.binom_pvalues(k, m, alpha), A1.primary_order(A1.LAMBDA_GRID),
                                                A1.DELTA_FWER / 54)
            else:
                cert = rng.random((18, 20)) < 0.3
            c1, b1 = A1.select_and_deploy(cert, m, len(y), cost, pt, yt, seed, alpha)
            c2, b2 = S34.deploy_tau(cert, m, len(y), cost, pt, yt, seed, alpha, 0.5)
            assert c1 == c2 and S34.nine_keys(b2) == b1
            for B, x in b2.items():
                if x is not None:
                    assert x["test_risk_above_alpha"] == (x["test_risk"] is not None and x["test_risk"] > alpha)
                    assert sum(x["class"][c]["n_accepted"] for c in "01") == round(x["test_cov"] * len(yt))


def test_selection_rule_at_another_tau_first_maximum_and_tolerance():
    tau = 0.33
    y, cost, m, k, m_y, k_y, pt, yt = _cal_inputs(2, tau)
    n = len(y)
    cert = np.ones((18, 20), bool)
    mm = m.copy()
    mm[:, :] = 100
    mm[3, 4] = mm[7, 2] = mm[16, 1] = 900                    # chain 3 = M128 dshot 0.01, 7 = M256 dshot 0.05, 16 = ladder 0.05
    cc = cost.copy()
    cc[16, :] = 255.0

    def cfg(x):
        return (x["policy"], x["lambda"], x["dshot"])

    first = ("M64", float(A1.LAMBDA_GRID[0]), 0.01)       # (chain 0, lambda 0) is the first configuration of the enumeration
    _c, by = S34.deploy_tau(cert, mm, n, cc, pt, yt, 2, 0.1, tau, [0.1, 0.2])
    assert cfg(by["64"]) == first
    assert cfg(by["128"]) == cfg(by["256"]) == ("M128", float(A1.LAMBDA_GRID[4]), 0.01)   # a three-way tie: first in order
    mm[3, 4] = 100
    _c, by = S34.deploy_tau(cert, mm, n, cc, pt, yt, 2, 0.1, tau, [0.1, 0.2])
    assert cfg(by["128"]) == first                                                       # all equal: the first configuration
    assert cfg(by["256"]) == ("M256", float(A1.LAMBDA_GRID[2]), 0.05)                     # (7, 2) precedes (16, 1)
    mm[7, 2] = 100
    cc[16, 1] = 256.0 + 5e-10                                                            # within the tolerance 1e-9
    _c, by = S34.deploy_tau(cert, mm, n, cc, pt, yt, 2, 0.1, tau, [0.1, 0.2])
    assert cfg(by["256"]) == ("ladder", float(A1.LAMBDA_GRID[1]), 0.05) and by["256"]["cal_cost"] == 256.0 + 5e-10
    cc[16, 1] = 256.0 + 2e-9                                                             # outside the tolerance
    _c, by = S34.deploy_tau(cert, mm, n, cc, pt, yt, 2, 0.1, tau, [0.1, 0.2])
    assert cfg(by["256"]) == first and cfg(by["512"]) == ("ladder", float(A1.LAMBDA_GRID[1]), 0.05)
    # the test decisions are the configuration at tau from a fresh default_rng(2000 + seed)
    x = by["512"]
    acc, pred, tc = S34.test_decisions_tau(pt, x["policy"], x["lambda"], x["dshot"], 2, tau)
    assert x["test_cov"] == float(acc.mean()) and x["test_cost"] == tc
    for i, c in enumerate("01"):
        sel = acc & (yt == i)
        assert x["class"][c]["n_accepted"] == int(sel.sum()) and x["class"][c]["n_errors_accepted"] == int((sel & (pred != yt)).sum())
        e = x["class"][c]["error_rate_accepted"]
        assert x["class"][c]["held"] == (e is not None and e <= [0.1, 0.2][i])
    assert x["both_classes_held"] == (x["class"]["0"]["held"] and x["class"]["1"]["held"])


def test_half_redraw_stops_on_a_changed_stored_value():
    p, y = _p(500, 3)
    st = {"policy": "M256", "lambda": 0.3253, "dshot": 0.05, "cal_cov": 0.5, "cal_cost": 256.0, "held": True}
    acc, pred, cost = S14.test_decisions(p, "M256", 0.3253, 0.05, 1)
    cov, risk = S14.overall(acc, pred, y)
    ok = {**st, "test_cov": cov, "test_risk": risk, "test_cost": cost}
    r = S34.half_redraw(p, y, ok, 1, 0.1)
    assert r["class"] == S14.classwise(acc, pred, y)
    with pytest.raises(SystemExit, match="redrawn stored fs_d54"):
        S34.half_redraw(p, y, {**ok, "test_cov": cov + 1e-15}, 1, 0.1)


# ------------------------------------------------------------------------------------- definitions and helpers
def test_targets_full_coverage_errors_and_tau():
    p = np.array([[.9, .1], [.8, .2], [.6, .4], [.7, .3], [.6, .4], [.1, .9]])
    y = np.array([0, 0, 0, 1, 1, 1])
    tau = S34.dev_prior(y)
    assert tau == 0.5
    t = S34.class_targets_tau(p, y, 0.35)            # predictions 0 0 1 | 0 1 1
    assert t == [pytest.approx(0.8 / 3), pytest.approx(0.8 / 3)]
    assert S34.full_coverage_class_errors(p, y, 0.35) == {"0": pytest.approx(1 / 3), "1": pytest.approx(1 / 3)}
    assert S34.full_coverage_class_errors(p, y, 0.5) == {"0": 0.0, "1": pytest.approx(2 / 3)}
    assert S34.class_targets_tau(p, np.zeros(6, int), 0.35)[1] is None
    for bad in (np.zeros(5, int), np.ones(5, int)):
        with pytest.raises(SystemExit, match="not in \\(0, 1\\)"):
            S34.dev_prior(bad)


def test_first_node_report():
    order = A1.primary_order(A1.LAMBDA_GRID)
    m_y = np.full((2, 18, 20), 100)                   # k = 0 of 100 at target 0.1: p = 0.9^100 < delta/54
    m_y[1, 2, 19] = 0                                 # chain 2: no accepted input of class 1 at its first node
    k_y = np.zeros((2, 18, 20), int)
    k_y[0, 0, 19] = 30                                # chain 0: class 0 dominates
    k_y[:, 1, 19] = 30                                # chain 1: equal class p-values
    p, P = S34.iu_pvalues(m_y, k_y, [0.1, 0.1])
    cert = A1.fixed_sequence_reject(p, order, A1.DELTA_FWER / 54)
    r = S34.first_node_report(cert, p, P, m_y, [0.1, 0.1], order)
    assert r["n_chains_stopped_at_first_node"] == 3
    ch = {x["chain"]: x for x in r["chains"]}
    assert ch[A1.CHAIN_LABELS[0]]["max_class"] == ["0"] and ch[A1.CHAIN_LABELS[0]]["reason"] == "max_p"
    assert ch[A1.CHAIN_LABELS[1]]["max_class"] == ["0", "1"]
    x2 = ch[A1.CHAIN_LABELS[2]]
    assert x2["reason"] == "no_accepted_input" and x2["max_class"] == ["1"] and x2["p"] is None and x2["p_class"]["1"] is None
    assert r["by_reason_and_class"] == {"max_p:0": 1, "max_p:0+1": 1, "no_accepted_input:1": 1}
    assert all(x["lambda"] == 0.6 for x in r["chains"])
    pz, Pz = S34.iu_pvalues(m_y, k_y, [0.0, 0.1])
    rz = S34.first_node_report(A1.fixed_sequence_reject(pz, order, 1.0), pz, Pz, m_y, [0.0, 0.1], order)
    assert rz["n_chains_stopped_at_first_node"] == 18 and rz["by_reason_and_class"] == {"zero_target:0": 18}


def test_paired_summary_and_clean():
    z = S34.paired_summary([0.0, 0.0, 0.0])
    assert z["ci95_t"] is None and z["status"] == "all seeds: difference 0"
    s = S34.paired_summary([0.25, 0.25])
    assert s["ci95_t"] is None and s["status"].startswith("all seeds: the same difference")
    c = S34.paired_summary([0.01, -0.02, 0.03, 0.0])
    assert c["status"] == "computed" and c["ci95_t"][0] < c["mean"] < c["ci95_t"][1] and c["n_zero"] == 1
    o = S34.clean({"a": np.int64(3), "b": [np.float64("nan"), float("inf"), np.bool_(True)], 4: (1, 2.5)})
    assert o == {"a": 3, "b": [None, None, True], "4": [1, 2.5]}
    json.dumps(o, allow_nan=False)


# ------------------------------------------------------------------------------------- end to end
def _strict(path):
    def no_const(x):
        raise ValueError(f"non-finite constant {x}")
    return json.loads(Path(path).read_text(encoding="utf-8"), parse_constant=no_const)


def _hand_chain(p_row, order_row, level):
    rej = np.zeros(len(p_row), dtype=bool)
    for idx in order_row:
        if p_row[idx] <= level:
            rej[idx] = True
        else:
            break
    return rej


def test_end_to_end_values_equal_an_independent_recomputation(stored, tmp_path):
    od = tmp_path / "out"
    r = _run(stored, od, "--checks-only")
    reg = r["regression"]
    assert reg["2_argmax_targets_equal_stored_S27"]["pass"] and reg["5_pooled_class_counts_equal_stored_S14"]["pass"]
    assert reg["4_prediction_side_of_the_interval"]["n_test_accepted_checked"] > 0
    assert not od.exists() or not any(od.iterdir())
    out = _run(stored, od)
    outp = od / "cc_s34_prior_threshold_sb_ts.json"
    blob = _strict(outp)
    assert set(blob) == {"config", "provenance", "regression", "summary", "per_seed"}
    pv = blob["provenance"]
    assert pv["plan_sha256"] == S34.PLAN_SHA256 and pv["audit_sha256_embedded"] == S34.AUDIT_SHA256
    assert set(pv["stored_file_sha256"]) == {"cc_s8_fs_levels_sb_ts.json", "cc_s27_classwise_certificate_sb_ts.json",
                                             "cc_s14_classwise_sb_ts.json"}
    assert blob["regression"]["frozen_files_sha256"]["all_equal_D21_before_and_after"] is True
    order = A1.primary_order(A1.LAMBDA_GRID)
    n_dep = 0
    for row in blob["per_seed"]:
        s = row["seed"]
        d = np.load(stored / "instances" / f"cc_sb_ts_seed{s}.npz")
        pc, yc = d["p_exact_cal"], d["y_cal"].astype(int)
        pt, yt = d["p_exact_test"], d["y_test"].astype(int)
        pd_, yd = d["p_exact_dev"], d["y_dev"].astype(int)
        tau = float(np.mean(yd == 1))
        assert row["tau"] == tau and 0 < tau < 0.5
        a_y = [0.8 * float(((pd_[:, 1] >= tau).astype(int)[yd == c] != c).mean()) for c in (0, 1)]
        assert row["alpha_class"] == {"0": pytest.approx(a_y[0], abs=1e-15), "1": pytest.approx(a_y[1], abs=1e-15)}
        acc, err, cost, _pr = S34.config_decisions_tau(pc, yc, 1000, s, tau)
        P = []
        for c, al in zip((0, 1), a_y):
            mm = (acc & (yc == c)).sum(-1)
            kk = (err & (yc == c)).sum(-1)
            P.append(np.where(mm > 0, binom.cdf(kk, np.maximum(mm, 1), al), np.nan))
        p = np.where(np.isnan(P[0]) | np.isnan(P[1]), np.nan, np.maximum(P[0], P[1]))
        cert = np.stack([_hand_chain(p[c], order[c], A1.DELTA_FWER / 54) for c in range(18)])
        lv = row["levels"]["fs_d54"]
        assert lv["n_certified"] == int(cert.sum())
        assert lv["chain_prefix_len"] == {A1.CHAIN_LABELS[c]: int(cert[c].sum()) for c in range(18)}
        assert lv["first_node"]["n_chains_stopped_at_first_node"] == int(sum(not cert[c, order[c, 0]] for c in range(18)))
        bonf = np.nan_to_num(p, nan=2.0) <= A1.DELTA_FWER / 1080
        assert row["levels"]["bonf_d1080"]["n_certified"] == int(bonf.sum())
        m_tot = acc.sum(-1)
        for B in S34.BUDGETS:
            cands = [(c, h) for c in range(18) for h in range(20) if cert[c, h] and cost[c, h] <= B + 1e-9]
            got = lv["by_budget"][str(B)]
            if not cands:
                assert got is None
                continue
            n_dep += 1
            best = max(m_tot[c, h] for c, h in cands)
            c, h = next((c, h) for c, h in cands if m_tot[c, h] == best)
            pol, lam, dsh = A1.POLICIES[c // 3], float(A1.LAMBDA_GRID[h]), float(A1.DSHOT_GRID[c % 3])
            assert (got["policy"], got["lambda"], got["dshot"], got["cal_cov"]) == (pol, lam, dsh, best / len(yc))
            rt = np.random.default_rng(2000 + s)
            if pol == "ladder":
                at, prt, sh = S34.ladder_decide_tau(A1.ladder_sim(pt, rt), lam, dsh, tau)
                tc = float(sh.mean())
            else:
                M = int(pol[1:])
                at, prt = S34.fixed_decide_tau(A1.fixed_sim(pt, M, rt), M, lam, dsh, tau)
                tc = float(M)
            assert got["test_cov"] == float(at.mean()) and got["test_cost"] == tc
            for cl in (0, 1):
                sel = at & (yt == cl)
                assert got["class"][str(cl)]["n_accepted"] == int(sel.sum())
                assert got["class"][str(cl)]["n_errors_accepted"] == int((sel & (prt != yt)).sum())
        # the threshold-1/2 comparison is the stored fs_d54 redrawn
        st8 = {r_["seed"]: r_ for r_ in json.loads((stored / "cc_s8_fs_levels_sb_ts.json").read_text())["per_seed"]}[s]
        for B in S34.BUDGETS:
            h = row["half_threshold_fs_d54"][str(B)]
            sb = st8["procedures"]["fs_d54"]["by_budget"][str(B)]
            assert {k_: h[k_] for k_ in S34.A1_KEYS} == sb
            at, prt, _c = S14.test_decisions(pt, sb["policy"], sb["lambda"], sb["dshot"], s)
            assert h["class"] == S14.classwise(at, prt, yt)
    assert n_dep > 0                                                           # the synthetic data are not vacuous
    sm = blob["summary"]["levels"]["fs_d54"]["by_budget"]["256"]
    recs = [r_["levels"]["fs_d54"]["by_budget"]["256"] for r_ in blob["per_seed"]]
    dep = [x for x in recs if x is not None]
    assert sm["n_deployed"] == len(dep)
    for c in "01":
        assert sm["pooled"]["class"][c]["pooled_accepted"] == sum(x["class"][c]["n_accepted"] for x in dep)
        assert sm["pooled"]["class"][c]["pooled_errors_accepted"] == sum(x["class"][c]["n_errors_accepted"] for x in dep)
    covs = [x["test_cov"] if x else 0.0 for x in recs]
    assert sm["test_cov_all_seeds_undeployed_as_0"]["mean"] == pytest.approx(np.mean(covs), abs=1e-15)
    assert sm["n_both_class_risks_at_or_below_target"] == sum(x["both_classes_held"] for x in dep)
    hal = sm["half_threshold_fs_d54"]["all_seeds"]["pooled"]["class"]["1"]
    assert hal["pooled_accepted"] == sum(r_["half_threshold_fs_d54"]["256"]["class"]["1"]["n_accepted"]
                                         for r_ in blob["per_seed"])
    s5 = blob["summary"]["section5_values"]["256"]
    assert s5["a_n_deployed"] == len(dep) and blob["summary"]["section5_values"]["applies_to_plan_sentence"] is True
    assert blob["summary"]["stored_s14_reference"]["by_budget"]["256"]["deployed_seeds"] == len(SEEDS)
    assert out["summary"]["n_seeds"] == len(SEEDS)
    b1 = outp.read_bytes()
    with pytest.raises(SystemExit, match="REFUSED: output .* already exists"):
        _run(stored, od)
    assert outp.read_bytes() == b1
    _run(stored, od, "--label", "rerun")
    assert _strict(od / "cc_s34_prior_threshold_sb_ts_rerun.json")["per_seed"] == blob["per_seed"]


def _tamper(rd, what):
    if what == "s8":
        f = rd / "cc_s8_fs_levels_sb_ts.json"
        b = json.loads(f.read_text())
        x = b["per_seed"][0]["procedures"]["fs_d54"]["by_budget"]["256"]
        x["test_cov"] = x["test_cov"] + (1e-15 if x["test_cov"] < 1 else -1e-15)
    elif what == "s8_prefix":
        f = rd / "cc_s8_fs_levels_sb_ts.json"
        b = json.loads(f.read_text())
        b["per_seed"][1]["procedures"]["fs_d54"]["chain_prefix_len"][A1.CHAIN_LABELS[0]] += 1
    elif what == "s27":
        f = rd / "cc_s27_classwise_certificate_sb_ts.json"
        b = json.loads(f.read_text())
        r = b["per_seed"][2]
        x = r["by_budget"]["1024"]
        if x["deployed"]:
            x["class"]["1"]["n_errors_accepted"] += 1
        else:
            r["n_certified_class"] += 1
    elif what == "s27_alpha":
        f = rd / "cc_s27_classwise_certificate_sb_ts.json"
        b = json.loads(f.read_text())
        b["per_seed"][0]["alpha_class"]["0"] += 1e-10
    else:
        f = rd / "cc_s14_classwise_sb_ts.json"
        b = json.loads(f.read_text())
        b["summary"]["by_budget"]["1024"]["class"]["0"]["pooled_accepted"] += 1
    f.write_text(json.dumps(b), encoding="utf-8")


@pytest.mark.parametrize("what", ["s8", "s8_prefix", "s27", "s27_alpha", "s14"])
def test_tampered_stored_inputs_abort_without_output(stored, tmp_path, what):
    rd = _copy(stored, tmp_path)
    _tamper(rd, what)
    od = tmp_path / "out"
    for extra in (("--checks-only",), ()):
        with pytest.raises(SystemExit, match="REGRESSION FAILED"):
            _run(rd, od, *extra)
    assert not (od / "cc_s34_prior_threshold_sb_ts.json").exists()


def test_missing_stored_file_is_refused(stored, tmp_path):
    rd = _copy(stored, tmp_path)
    (rd / "cc_s27_classwise_certificate_sb_ts.json").unlink()
    with pytest.raises(SystemExit, match="is missing"):
        _run(rd, tmp_path / "o")


def test_worker_pool_equals_inline(stored, tmp_path):
    a = _run(stored, tmp_path / "a", workers="1")
    b = _run(stored, tmp_path / "b", workers="2")
    assert a["summary"] == b["summary"] and a["per_seed"] == b["per_seed"]


def test_plan_hash_refusal(stored, tmp_path, monkeypatch):
    monkeypatch.setattr(S34, "PLAN_SHA256", "0" * 64)
    with pytest.raises(SystemExit, match="REFUSED: plan file SHA-256"):
        _run(stored, tmp_path / "o")
    assert not (tmp_path / "o").exists()


def test_tag_without_s27_and_s14_files(stored, tmp_path):
    rd = tmp_path / "res_cf"
    (rd / "instances").mkdir(parents=True)
    for s in SEEDS:
        shutil.copy(stored / "instances" / f"cc_sb_ts_seed{s}.npz", rd / "instances" / f"cc_q12_ts_cf_seed{s}.npz")
    shutil.copy(stored / "cc_s8_fs_levels_sb_ts.json", rd / "cc_s8_fs_levels_q12_ts_cf.json")
    out = _run(rd, tmp_path / "o", tag="q12_ts_cf")
    reg = out["regression"]
    assert reg["2_argmax_targets_equal_stored_S27"]["applies"] is False
    assert reg["5_pooled_class_counts_equal_stored_S14"]["applies"] is False
    assert out["summary"]["stored_s14_reference"] is None and out["config"]["role"].startswith("confirmation")
    assert set(out["provenance"]["stored_file_sha256"]) == {"cc_s8_fs_levels_q12_ts_cf.json"}


def test_runner_registered_third_tag(stored, tmp_path, monkeypatch):
    import run_s34 as RUN
    rd = _copy(stored, tmp_path, "res3")
    for s in SEEDS:
        shutil.copy(rd / "instances" / f"cc_sb_ts_seed{s}.npz", rd / "instances" / f"cc_mg_ts_seed{s}.npz")
    for stem in ("cc_s8_fs_levels", "cc_s27_classwise_certificate", "cc_s14_classwise"):
        shutil.copy(rd / f"{stem}_sb_ts.json", rd / f"{stem}_mg_ts.json")
    monkeypatch.setattr(RUN, "THIRD_SEEDS", SEEDS)
    monkeypatch.delitem(S34.TAG_SEEDS, "mg_ts", raising=False)
    monkeypatch.delitem(S34.DATASET, "mg_ts", raising=False)
    try:
        outs = RUN.main(["--tags", "mg_ts", "--workers", "1", "--min-free-gb", "0", "--results-dir", str(rd),
                         "--out-dir", str(tmp_path / "o3")])
        out = outs["mg_ts"]
        assert out["config"]["dataset"] == "mg" and out["config"]["role"].startswith("third dataset")
        assert out["regression"]["2_argmax_targets_equal_stored_S27"]["pass"]
        assert out["regression"]["5_pooled_class_counts_equal_stored_S14"]["pass"]
        assert (tmp_path / "o3" / "cc_s34_prior_threshold_mg_ts.json").exists()
    finally:
        S34.TAG_SEEDS.pop("mg_ts", None)
        S34.DATASET.pop("mg_ts", None)


def test_import_changes_no_frozen_file():
    before = {n: S17.sha256_file(SCRIPTS / n) for n in S17.FROZEN_EXPECTED}
    assert before == S17.FROZEN_EXPECTED
    code = "import sys; sys.path.insert(0, %r); import cc_s34_prior_threshold" % str(SCRIPTS)
    subprocess.run([sys.executable, "-c", code], check=True, cwd=str(ROOT))
    assert {n: S17.sha256_file(SCRIPTS / n) for n in S17.FROZEN_EXPECTED} == before
    assert S34.PLAN_SHA256 == "c6e6656e95525ad95985266d388503c49fad023b8c30d2413d089e533ca21616"
    assert S17.sha256_file(ROOT / S34.PLAN_REL) == S34.PLAN_SHA256
    assert S34.AUDIT_SHA256 == "88824fe0b42ad6c15729e60c1cc7e5935007060395a13849a61c9523f8b73b48"
    assert math.isclose(S34.LEVEL_54, A1.DELTA_FWER / 54) and S34.level_of("bonf_d1080") == A1.DELTA_FWER / 1080
