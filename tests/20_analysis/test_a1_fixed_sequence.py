# -*- coding: utf-8 -*-
"""Unit tests for scripts/20_analysis/cc_a1_fixed_sequence.py (A1, plan v03 section 4.1).

Covers the pure testing function, the Bonferroni (single-configuration chain) mode, the
order functions (V3: order independence from calibration data), and a small synthetic
E1-style regression of the grid p-values. No result file is read or written.
"""
from __future__ import annotations

import inspect
import sys
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import binom

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "20_analysis"))

import cc_a1_fixed_sequence as a1  # noqa: E402
from cc_e1_joint_grid import fixed_sim, fixed_decide, ladder_sim, ladder_decide  # noqa: E402


# ---------------------------------------------------------------- pure testing function
def test_stops_at_first_non_rejection_and_maps_back():
    p = np.array([[0.01, 0.2, 0.0, 0.0]])
    order = np.array([[3, 2, 1, 0]])                  # test h=3, h=2, h=1, h=0
    rej = a1.fixed_sequence_reject(p, order, 0.05)
    # h3 (0.0) and h2 (0.0) rejected, h1 (0.2) fails -> stop; h0 never tested even though 0.01
    assert rej.tolist() == [[False, False, True, True]]


def test_inclusive_comparison_and_p_zero():
    p = np.array([[0.05, 0.0]])
    rej = a1.fixed_sequence_reject(p, np.array([[0, 1]]), 0.05)
    assert rej.all()                                  # p == level is rejected
    rej0 = a1.fixed_sequence_reject(np.zeros((1, 3)), np.array([[2, 1, 0]]), 0.0)
    assert rej0.all()                                 # p = 0 always rejected, even at level 0


def test_nan_never_rejects():
    p = np.array([[np.nan, 0.0]])
    rej = a1.fixed_sequence_reject(p, np.array([[0, 1]]), 0.5)
    assert not rej.any()


def test_union_over_chains_is_independent():
    p = np.array([[0.0, 0.9, 0.0], [0.0, 0.0, 0.0]])
    order = np.array([[0, 1, 2], [2, 1, 0]])
    rej = a1.fixed_sequence_reject(p, order, 0.01)
    assert rej.tolist() == [[True, False, False], [True, True, True]]


def test_batch_dims_match_single_calls():
    rng = np.random.default_rng(0)
    p = rng.random((7, 18, 20)) ** 3
    order = a1.primary_order(a1.LAMBDA_GRID)
    batch = a1.fixed_sequence_reject(p, order, a1.LEVEL_FS)
    for r in range(7):
        assert np.array_equal(batch[r], a1.fixed_sequence_reject(p[r], order, a1.LEVEL_FS))


def test_pure_no_mutation():
    p = np.array([[0.3, 0.0, 0.1]])
    o = np.array([[1, 2, 0]])
    p0, o0 = p.copy(), o.copy()
    a1.fixed_sequence_reject(p, o, 0.2)
    assert np.array_equal(p, p0) and np.array_equal(o, o0)


def test_order_must_be_permutation():
    with pytest.raises(ValueError):
        a1.fixed_sequence_reject(np.zeros((1, 3)), np.array([[0, 0, 1]]), 0.1)
    with pytest.raises(TypeError):
        a1.fixed_sequence_reject(np.zeros((1, 2)), np.array([[0.0, 1.0]]), 0.1)


def test_single_config_mode_is_elementwise_bonferroni():
    rng = np.random.default_rng(1)
    p = rng.random((5, 18, 20)) * 0.002
    rej = a1.single_config_reject(p, a1.LEVEL_BONF)
    assert np.array_equal(rej, p <= a1.LEVEL_BONF)


def test_fixed_sequence_against_brute_force_loop():
    rng = np.random.default_rng(2)
    for _ in range(200):
        C, H = 4, 6
        p = rng.choice([0.0, 0.004, 0.01, 0.3], size=(C, H))
        order = np.stack([rng.permutation(H) for _ in range(C)])
        rej = a1.fixed_sequence_reject(p, order, 0.01)
        ref = np.zeros((C, H), bool)
        for c in range(C):
            for h in order[c]:
                if p[c, h] <= 0.01:
                    ref[c, h] = True
                else:
                    break
        assert np.array_equal(rej, ref)


def test_levels():
    assert a1.N_CHAINS == 18 and a1.N_LAM == 20 and a1.L_JOINT == 360
    assert a1.LEVEL_FS == pytest.approx(0.10 / 18)
    assert a1.LEVEL_BONF == pytest.approx(0.10 / 360)
    assert a1.CHAIN_LABELS[0] == "M64|dshot=0.01" and a1.CHAIN_LABELS[-1] == "ladder|dshot=0.1"


# ---------------------------------------------------------------- V3 order independence
def test_primary_order_is_lambda_descending_and_depends_only_on_lambda():
    o = a1.primary_order(a1.LAMBDA_GRID)
    assert o.shape == (18, 20)
    lam_seq = np.asarray(a1.LAMBDA_GRID)[o[0]]
    assert lam_seq[0] == pytest.approx(0.60) and lam_seq[-1] == pytest.approx(0.02)
    assert np.all(np.diff(lam_seq) < 0)
    assert all(np.array_equal(o[c], o[0]) for c in range(18))
    assert list(inspect.signature(a1.primary_order).parameters) == ["lambdas", "n_chains"]
    # shuffled lambda values: order still sorts by lambda descending
    lam = np.array([0.1, 0.5, 0.3])
    assert a1.primary_order(lam, 1).tolist() == [[1, 2, 0]]


def test_dev_order_signature_and_tie_breaks():
    assert list(inspect.signature(a1.dev_order).parameters) == ["dev_p", "dev_cov", "lambdas"]
    lam = np.array([0.1, 0.2, 0.3, 0.4])
    dp = np.array([[0.5, 0.01, 0.01, 0.01]])
    dc = np.array([[0.9, 0.3, 0.5, 0.5]])
    # p asc -> {1,2,3}; among them cov desc -> {2,3} (0.5) before 1 (0.3); 2 vs 3 tie -> lambda asc
    assert a1.dev_order(dp, dc, lam).tolist() == [[2, 3, 1, 0]]


class _DevOnly(Mapping):
    """Dump wrapper that records accessed keys and forbids calibration / test keys."""

    def __init__(self, d, forbid=("p_exact_cal", "y_cal", "p_exact_test", "y_test")):
        self._d, self._forbid, self.accessed = dict(d), set(forbid), set()

    def __getitem__(self, k):
        if k in self._forbid:
            raise KeyError(f"forbidden key accessed: {k}")
        self.accessed.add(k)
        return self._d[k]

    def __iter__(self):
        return iter(self._d)

    def __len__(self):
        return len(self._d)


def _synthetic_dump(seed=0, n_dev=300, n_cal=400, n_test=300):
    rng = np.random.default_rng(100 + seed)

    def block(n):
        p1 = rng.beta(0.6, 0.6, n)
        y = (rng.random(n) < p1).astype(np.int64)
        return np.stack([1 - p1, p1], 1), y

    pd_, yd = block(n_dev)
    pc, yc = block(n_cal)
    pt, yt = block(n_test)
    return {"p_exact_dev": pd_, "y_dev": yd, "p_exact_cal": pc, "y_cal": yc,
            "p_exact_test": pt, "y_test": yt, "seed": np.array(seed)}


def test_compute_orders_reads_only_dev_and_ignores_calibration():
    d = _synthetic_dump()
    alpha = a1.alpha_from_dev(d)
    ref_pri, ref_dev, _, _ = a1.compute_orders(d, 0, alpha)

    wrapped = _DevOnly(d)
    o_pri, o_dev, _, _ = a1.compute_orders(wrapped, 0, alpha)
    assert wrapped.accessed == {"p_exact_dev", "y_dev"}
    assert np.array_equal(o_pri, ref_pri) and np.array_equal(o_dev, ref_dev)

    rng = np.random.default_rng(5)
    d_nan = dict(d, p_exact_cal=np.full_like(d["p_exact_cal"], np.nan),
                 y_cal=np.full(len(d["y_cal"]), -1), p_exact_test=np.full_like(d["p_exact_test"], np.nan))
    perm = rng.permutation(len(d["y_cal"]))
    d_perm = dict(d, p_exact_cal=d["p_exact_cal"][perm], y_cal=d["y_cal"][rng.permutation(len(perm))])
    for dd in (d_nan, d_perm):
        a_pri, a_dev, _, _ = a1.compute_orders(dd, 0, alpha)
        assert np.array_equal(a_pri, ref_pri)
        assert np.array_equal(a_dev, ref_dev)
    # the dev order does respond to the dev arrays (otherwise the checks above are vacuous)
    d_dev2 = dict(d, y_dev=1 - d["y_dev"])
    _, other_dev, _, _ = a1.compute_orders(d_dev2, 0, alpha)
    assert not np.array_equal(other_dev, ref_dev)


def test_alpha_from_dev_reads_only_dev():
    d = _synthetic_dump()
    w = _DevOnly(d)
    a1.alpha_from_dev(w)
    assert w.accessed == {"p_exact_dev", "y_dev"}


# ---------------------------------------------------------------- grid regression (mini E1)
def test_grid_pvalues_match_e1_style_loop():
    d = _synthetic_dump(seed=3, n_cal=500)
    seed, yc = 3, d["y_cal"]
    alpha = a1.alpha_from_dev(d)
    acc, err, cost = a1.config_decisions(d["p_exact_cal"], yc, 1000, seed)
    m, k = acc.sum(-1), err.sum(-1)
    p = a1.binom_pvalues(k, m, alpha)
    # E1-style loop, verbatim structure
    rows = []
    for M in a1.FIXED_MS:
        rc = np.random.default_rng(1000 + seed)
        kc = fixed_sim(d["p_exact_cal"], M, rc)
        for dsh in a1.DSHOT_GRID:
            for lam in a1.LAMBDA_GRID:
                a_, pred = fixed_decide(kc, M, lam, dsh)
                mm = int(a_.sum())
                kk = int((pred[a_] != yc[a_]).sum())
                rows.append((mm, kk, float(binom.cdf(kk, mm, alpha)) if mm else 1.0, float(M)))
    rc = np.random.default_rng(1000 + seed)
    trc = ladder_sim(d["p_exact_cal"], rc)
    for dsh in a1.DSHOT_GRID:
        for lam in a1.LAMBDA_GRID:
            a_, pred, sh = ladder_decide(trc, lam, dsh)
            mm = int(a_.sum())
            kk = int((pred[a_] != yc[a_]).sum())
            rows.append((mm, kk, float(binom.cdf(kk, mm, alpha)) if mm else 1.0, float(sh.mean())))
    ref = np.array(rows).reshape(18, 20, 4)
    assert np.array_equal(m, ref[..., 0]) and np.array_equal(k, ref[..., 1])
    assert np.array_equal(p, ref[..., 2])
    assert np.array_equal(cost, ref[..., 3])


def test_binom_pvalues_m_zero_is_one():
    p = a1.binom_pvalues(np.array([0, 2]), np.array([0, 10]), 0.1)
    assert p[0] == 1.0 and p[1] == pytest.approx(binom.cdf(2, 10, 0.1))


def test_analyse_seed_runs_and_nests():
    d = _synthetic_dump(seed=4, n_cal=600, n_test=400)
    row = a1.analyse_seed(d)
    pr = row["procedures"]
    assert set(pr) == {"primary", "bonferroni", "dev_order"}
    # every certified config of the primary procedure is a rejected prefix of its chain
    lam_desc = sorted(a1.LAMBDA_GRID.tolist(), reverse=True)
    for lab, n in pr["primary"]["chain_prefix_len"].items():
        pol, dsh = lab.split("|dshot=")
        got = sorted([c[1] for c in pr["primary"]["certified_configs"]
                      if c[0] == pol and c[2] == float(dsh)], reverse=True)
        assert got == [float(x) for x in lam_desc[:n]]
