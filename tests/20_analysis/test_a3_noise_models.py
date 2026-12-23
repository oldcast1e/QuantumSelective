# -*- coding: utf-8 -*-
"""Tests for scripts/20_analysis/cc_a3_readout_noise.py (A3, plan v03 section 4.3).

V1  zero error in N2 mode reproduces the E3 eps = 0 row (E3 streams 1000+seed / 2000+seed).
V2  single wire, N2, e01 = e10 = e equals E3 depolarising eps = 2e (eps in {0.05, 0.10}).
V3  parity flip formula against an independent brute-force bit-flip enumeration (n = 3..8).
V4  N3 with c = 0 equals N1.
Plus: lookup-table rule == cc_risk_control.apply_rule, certification order, Beta moments,
block sharing, dispersion index behaviour, stream definition, overwrite refusal.
No result file is written.
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import binom

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "20_analysis"))

import cc_a3_readout_noise as a3  # noqa: E402
from cc_risk_control import (LAMBDA_GRID, DSHOT_GRID, L_GRID, DELTA_FWER,  # noqa: E402
                             simulate_trajectory, apply_rule)

INST = ROOT / "results" / "instances"
E3_Q12 = ROOT / "results" / "cc_e3_drift_q12.json"


def _insts(tag, seeds):
    return [a3.Instance(INST / f"cc_{tag}_seed{s}.npz", a3.TAGS[tag]) for s in seeds]


# ---------------------------------------------------------------- noise maps
def test_single_wire_symmetric_equals_depolarising():
    rng = np.random.default_rng(0)
    p = rng.random(1000)
    for e in (0.0, 0.025, 0.05, 0.2):
        eps = 2 * e
        assert np.allclose(a3.single_wire_noisy(p, e, e), (1 - eps) * p + eps * 0.5,
                           atol=1e-15, rtol=0)


def test_single_wire_asymmetric_endpoints():
    assert a3.single_wire_noisy(1.0, 0.01, 0.05) == pytest.approx(0.95)
    assert a3.single_wire_noisy(0.0, 0.01, 0.05) == pytest.approx(0.01)


def _brute_parity(q, n, e01, e10):
    """Enumerate every true bitstring x and every flip pattern f; parity of x xor f."""
    out = 0.0
    for x in range(2 ** n):
        if q[x] == 0:
            continue
        xb = [(x >> i) & 1 for i in range(n)]
        for f in itertools.product((0, 1), repeat=n):
            pr = 1.0
            for b, fl in zip(xb, f):
                pe = e10 if b == 1 else e01
                pr *= pe if fl else (1 - pe)
            if (sum(xb) + sum(f)) % 2 == 1:
                out += q[x] * pr
    return out


@pytest.mark.parametrize("n", [3, 4, 5, 6, 7, 8])
def test_v3_parity_formula_vs_bruteforce(n):
    rng = np.random.default_rng(100 + n)
    for _ in range(2 if n >= 7 else 4):
        q = rng.dirichlet(np.full(2 ** n, 0.5))
        e01, e10 = rng.uniform(0, 0.25), rng.uniform(0, 0.25)
        wt = np.array([bin(x).count("1") for x in range(2 ** n)])
        p_hw = np.bincount(wt, weights=q, minlength=n + 1)[None, :]
        got = a3.parity_noisy(p_hw, e01, e10)[0]
        assert abs(got - _brute_parity(q, n, e01, e10)) <= 1e-12


def test_v3_in_script_check_passes():
    ok, worst = a3.parity_bruteforce_check(n_states=5)
    assert ok and worst <= 1e-12


def test_parity_zero_noise_and_per_instance_errors():
    rng = np.random.default_rng(1)
    p_hw = rng.dirichlet(np.ones(9), size=50)
    odd = p_hw[:, 1::2].sum(1)
    assert np.allclose(a3.parity_noisy(p_hw, 0.0, 0.0), odd, atol=1e-15)
    e01, e10 = rng.uniform(0, .1, 50), rng.uniform(0, .2, 50)
    vec = a3.parity_noisy(p_hw, e01, e10)
    one = [a3.parity_noisy(p_hw[i:i + 1], e01[i], e10[i])[0] for i in range(50)]
    assert np.allclose(vec, one, atol=1e-15)


def test_parity_symmetric_noise_contracts_margin():
    # e01 = e10 = e: flip probability independent of w, so 2p'-1 = (1-2e)^n (2p-1)
    rng = np.random.default_rng(2)
    p_hw = rng.dirichlet(np.ones(9), size=20)
    p = p_hw[:, 1::2].sum(1)
    e = 0.03
    assert np.allclose(2 * a3.parity_noisy(p_hw, e, e) - 1, (1 - 2 * e) ** 8 * (2 * p - 1),
                       atol=1e-14)


def test_dump_class1_is_odd_parity():
    inst = _insts("sb_par", [0])[0]
    for s in a3.SPLITS:
        assert np.abs(inst.p_hw[s][:, 1::2].sum(1) - inst.p1[s]).max() < 1e-12


# ---------------------------------------------------------------- N3 block errors
def test_block_errors_c0_constant_and_block_sharing():
    rng = np.random.default_rng(3)
    e01, e10 = a3.block_errors(rng, 1000, 0.02, 0.10, 0.0)
    assert np.all(e01 == 0.02) and np.all(e10 == 0.10)
    e01, e10 = a3.block_errors(np.random.default_rng(4), 1000, 0.02, 0.10, 0.5)
    for b in range(10):
        assert np.unique(e01[b * 100:(b + 1) * 100]).size == 1
        assert np.unique(e10[b * 100:(b + 1) * 100]).size == 1
    assert np.unique(e01).size == 10


@pytest.mark.parametrize("mu,c", [(0.005, 0.25), (0.02, 0.5), (0.10, 1.0)])
def test_beta_moments(mu, c):
    a, b = a3.beta_params(mu, c)
    assert a > 0 and b > 0
    mean = a / (a + b)
    sd = np.sqrt(a * b / ((a + b) ** 2 * (a + b + 1)))
    assert mean == pytest.approx(mu, rel=1e-12)
    assert sd / mean == pytest.approx(c, rel=1e-12)


def test_block_dispersion_iid_vs_correlated():
    rng = np.random.default_rng(5)
    n, reps = 2000, 300
    iid, cor = [], []
    for _ in range(reps):
        acc = rng.random(n) < 0.7
        err = rng.random(n) < 0.15
        iid.append(a3.block_dispersion(acc, err))
        rb = np.repeat(rng.beta(*a3.beta_params(0.15, 0.5), size=n // 100), 100)
        err2 = rng.random(n) < rb
        cor.append(a3.block_dispersion(acc, err2))
    assert abs(np.mean(iid) - 1.0) < 0.05
    assert np.mean(cor) > 2.0


# ---------------------------------------------------------------- rule and certification
def test_fast_rule_equals_apply_rule_synthetic():
    rng = np.random.default_rng(6)
    p = rng.beta(0.6, 0.6, 3000)
    traj = simulate_trajectory(np.stack([1 - p, p], 1), rng)
    for di, dsh in enumerate(DSHOT_GRID):
        A, P, S = a3.rule_grid(traj, di)
        for li, lam in enumerate(LAMBDA_GRID):
            acc, pred, sh = apply_rule(traj, lam, dsh)
            assert np.array_equal(acc, A[:, li])
            assert np.array_equal(pred, P[:, li])
            assert np.array_equal(sh, S[:, li])


def test_certify_matches_e3_loop():
    rng = np.random.default_rng(7)
    p = rng.beta(0.7, 0.7, 2000)
    y = (rng.random(2000) < p).astype(int)
    traj = simulate_trajectory(np.stack([1 - p, p], 1), rng)
    for alpha in (0.05, 0.12, 0.2):
        best = None
        for dsh in DSHOT_GRID:
            for lam in LAMBDA_GRID:
                acc, pred, _ = apply_rule(traj, lam, dsh)
                m = int(acc.sum())
                if m == 0:
                    continue
                if binom.cdf(int((pred[acc] != y[acc]).sum()), m, alpha) <= DELTA_FWER / L_GRID \
                        and (best is None or m > best[0]):
                    best = (m, float(lam), dsh)
        got = a3.certify(traj, y, alpha)
        if best is None:
            assert got is None
        else:
            assert (got["m_cal"], got["lambda"], got["dshot"]) == best


# ---------------------------------------------------------------- V1, V2 (q12 only)
@pytest.mark.skipif(not E3_Q12.exists(), reason="E3 q12 result missing")
def test_v1_v2_reproduce_e3_rows():
    e3 = json.loads(E3_Q12.read_text(encoding="utf-8"))
    seeds = sorted(r["seed"] for r in e3["by_eps"]["0.0"]["rows"])
    insts = _insts("q12", seeds)
    res = a3.e3_regression(insts, e3, {"0.0": 0.0, "0.05": 0.025, "0.1": 0.05})
    for eps, r in res.items():
        assert r["seeds_compared"] == 20, eps
        assert r["max_abs_diff"] <= 1e-12, (eps, r)
        assert r["violations_a3"] == r["violations_e3"], (eps, r)
        assert r["pass"]


# ---------------------------------------------------------------- V4
@pytest.mark.parametrize("tag", ["q12", "sb", "sb_par"])
def test_v4_n3_c0_equals_n1(tag):
    ok, bad, n = a3.v4_check(_insts(tag, [0, 1]), n_reps=2)
    assert ok and bad == 0 and n == 4


# ---------------------------------------------------------------- streams and setting grid
def test_replicate_stream_definition():
    inst = _insts("sb", [3])[0]
    st = {"model": "N1", "mu01": 0.01, "mu10": 0.05}
    rows = a3.run_setting([inst], st, n_reps=2)
    r1 = a3.run_replicate(inst, st, np.random.default_rng([6003, 1]),
                          rng_block=np.random.default_rng([6003, 1, 1]))
    for k in ("alpha", "lambda", "test_cov", "test_risk", "mean_shots"):
        assert rows[1][k] == r1[k]


def test_settings_grid_is_the_preregistered_grid():
    g = a3.settings_grid()
    assert len(g) == 1 + 4 + 12 + 12
    assert a3.MU_PAIRS == [(0.005, 0.02), (0.01, 0.05), (0.02, 0.05), (0.02, 0.10)]
    assert a3.KAPPAS == [0.5, 1.0, 2.0] and a3.CVS == [0.25, 0.5, 1.0]
    assert a3.BLOCK == 100 and a3.N_REPS == 10 and a3.STREAM_BASE == 6000
    assert len(LAMBDA_GRID) == 20 and len(DSHOT_GRID) == 3 and L_GRID == 60


def test_n2_keeps_dev_and_cal_noiseless():
    inst = _insts("sb", [0])[0]
    errs = a3.noise_for({"model": "N2", "mu01": 0.02, "mu10": 0.1, "kappa": 2.0}, inst, None)
    assert errs["dev"] == (0.0, 0.0) and errs["cal"] == (0.0, 0.0)
    assert errs["test"] == pytest.approx((0.04, 0.2))


def test_refuses_to_overwrite(tmp_path, monkeypatch):
    (tmp_path / "cc_a3_readout_noise_sb.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(a3, "RESULTS", tmp_path)
    monkeypatch.setattr(sys, "argv", ["x", "--tag", "sb"])
    with pytest.raises(SystemExit, match="refusing to overwrite"):
        a3.main()
    assert (tmp_path / "cc_a3_readout_noise_sb.json").read_text(encoding="utf-8") == "{}"
