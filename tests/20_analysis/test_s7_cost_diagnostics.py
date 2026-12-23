# -*- coding: utf-8 -*-
"""Tests for scripts/20_analysis/cc_s7_cost_diagnostics.py and cc_ladder_dp.py (S7, plan v10 section 4).

Synthetic inputs only (no result file is read or written except a temporary folder):
  * the exact dynamic programme of the ladder agrees with Monte Carlo of the unmodified
    `cc_e2_heterogeneity.ladder_decide` (coverage, E[N 1{A=1}], E[N 1{A=0}] within 4 standard errors),
  * the fixed-budget acceptance probability agrees with `fixed_decide` Monte Carlo,
  * a hand example of one input (accept, defer and continue mass),
  * K: zero inside the band, kl to the nearest edge outside, K(1) = ln(1/e+),
  * Phi: hand example with a fractional last item, monotone, capped at P(K>0),
  * F1 Phi form <= trivial ceiling, and >= the exact ladder coverage (the bound holds),
  * proposition A identity residual, overwrite refusal.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import binom

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "20_analysis"))

import cc_e2_heterogeneity as E2  # noqa: E402
import cc_ladder_dp as DP  # noqa: E402
import cc_s7_cost_diagnostics as S7  # noqa: E402


def _mc_ladder(p, lam, dsh, reps, seed0=100):
    P = np.stack([1 - p, p], 1)
    acc, nacc, nrej = [], [], []
    for r in range(reps):
        tr = E2.ladder_sim(P, np.random.default_rng(seed0 + r))
        a, _, s = E2.ladder_decide(tr, lam, dsh)
        acc.append(a.mean())
        nacc.append((s * a).mean())
        nrej.append((s * ~a).mean())
    return np.array(acc), np.array(nacc), np.array(nrej)


@pytest.mark.parametrize("lam,dsh", [(0.3, 0.05), (0.6, 0.01), (0.1, 0.10)])
def test_ladder_dp_matches_monte_carlo(lam, dsh):
    rng = np.random.default_rng(7)
    p = 0.5 + 0.5 * rng.beta(1.2, 0.9, 400) * rng.choice([-1, 1], 400)
    a, na, nr = DP.ladder_exact(p, lam, dsh)
    acc, nacc, nrej = _mc_ladder(p, lam, dsh, reps=200)
    for exact, mc in ((a.mean(), acc), (na.mean(), nacc), (nr.mean(), nrej)):
        se = mc.std(ddof=1) / math.sqrt(len(mc))
        assert abs(exact - mc.mean()) <= 4 * se + 1e-12
    assert np.all((a >= -1e-12) & (a <= 1 + 1e-12))


def test_ladder_dp_mass_and_hand_example():
    # one input with p = 0.95 at lam = 0.3, dsh = 0.05: total stopping mass is 1
    lam, dsh, p = 0.3, 0.05, 0.95
    sets = DP.ladder_stage_sets(lam, dsh)
    a, na, nr = DP.ladder_exact(np.array([p]), lam, dsh)
    # first stage by hand: accept mass = P(k in Acc_1) under Bin(64, p)
    acc1 = sets[0][0]
    pa1 = binom.pmf(np.arange(65), 64, p)[acc1].sum()
    assert a[0] >= pa1 - 1e-15
    assert na[0] >= 64 * pa1 - 1e-12
    # expected shots between 64 and 1024
    assert 64 - 1e-9 <= na[0] + nr[0] <= 1024 + 1e-9
    # accept and defer sets are disjoint at every stage
    for acc, dfr in sets:
        assert not np.any(acc & dfr)


def test_fixed_accept_prob_matches_fixed_decide():
    rng = np.random.default_rng(3)
    p = rng.uniform(0, 1, 300)
    P = np.stack([1 - p, p], 1)
    for M in (64, 256):
        exact = DP.fixed_accept_prob(p, M, 0.3, 0.05)
        reps = []
        for r in range(300):
            k = E2.fixed_sim(P, M, np.random.default_rng(500 + r))
            acc, _ = E2.fixed_decide(k, M, 0.3, 0.05)
            reps.append(acc.mean())
        reps = np.array(reps)
        assert abs(exact.mean() - reps.mean()) <= 4 * reps.std(ddof=1) / math.sqrt(len(reps)) + 1e-12


def test_info_gap():
    lam = 0.3
    p = np.array([0.5, 0.649, 0.66, 0.9, 1.0, 0.0, 0.2])
    K, above = S7.info_gap(p, lam)
    assert list(above) == [False, False, True, True, True, True, True]
    assert K[0] == 0 and K[1] == 0
    assert math.isclose(K[4], math.log(1 / 0.65), rel_tol=1e-12)
    assert math.isclose(K[5], math.log(1 / 0.65), rel_tol=1e-12)
    x, q = 0.9, 0.65
    assert math.isclose(K[3], x * math.log(x / q) + (1 - x) * math.log((1 - x) / (1 - q)), rel_tol=1e-12)


def test_knapsack_phi_hand_example():
    # n = 4 inputs, K = [2, 1, 0.5, 0]. Costs (1/n)/K = 0.125, 0.25, 0.5.
    K = np.array([2.0, 1.0, 0.5, 0.0])
    assert S7.knapsack_phi(K, 0.0) == 0.0
    assert math.isclose(S7.knapsack_phi(K, 0.125), 0.25)
    # b = 0.25: first item full (0.125), half of the second (0.125 of 0.25) -> (1 + 0.5)/4
    assert math.isclose(S7.knapsack_phi(K, 0.25), 1.5 / 4)
    assert math.isclose(S7.knapsack_phi(K, 10.0), 0.75)   # capped at P(K > 0)
    bs = np.linspace(0, 2, 41)
    vals = [S7.knapsack_phi(K, b) for b in bs]
    assert all(v2 >= v1 - 1e-15 for v1, v2 in zip(vals, vals[1:]))


def test_f1_bound_between_coverage_and_trivial():
    rng = np.random.default_rng(11)
    p = 0.5 + 0.5 * rng.beta(1.25, 0.72, 600) * rng.choice([-1, 1], 600)
    for lam, dsh in ((0.3, 0.05), (0.5, 0.01), (0.2, 0.10)):
        rec = S7.analyse_seed(p, lam, dsh)
        c = rec["c_F1_phi"]
        assert c["empirical_plugin_value"] <= c["trivial_ceiling"] + 1e-15
        assert c["bound_holds_for_ladder"]
        assert c["ladder_exact_coverage"] <= c["empirical_plugin_value"] + 1e-12
        d = rec["d_shots"]
        assert math.isclose(d["B_expected_shots"], d["E_N_accepted"] + d["W_E_N_not_accepted"])
        for v in rec["b_U"].values():
            assert abs(v["propA_residual"]) < 1e-12
            assert v["eps"] <= dsh * (1 - rec["C_star"]) + 1e-12   # proposition A: eps <= delta (1 - C*)
        assert c["asymptotic_baseline_Phi_B_over_Lambda"] <= rec["C_star"] + 1e-15


def test_refuses_existing_output(tmp_path):
    rd = tmp_path / "res"
    (rd / "instances").mkdir(parents=True)
    od = tmp_path / "out"
    od.mkdir()
    (od / "cc_s7_cost_diagnostics_sb_ts.json").write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit, match="REFUSED"):
        S7.main(["--tag", "sb_ts", "--results-dir", str(rd), "--out-dir", str(od)])
    assert json.loads((od / "cc_s7_cost_diagnostics_sb_ts.json").read_text(encoding="utf-8")) == {}
