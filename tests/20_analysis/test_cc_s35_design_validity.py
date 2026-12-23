# -*- coding: utf-8 -*-
"""Tests for scripts/20_analysis/cc_s35_design_validity.py (S35b, plan v17 sections 3, 4 and 5).

Synthetic data only (no real result file is read or written).
  * population acceptance and risk on a hand-made case (R = 0 when nothing is accepted, the evaluation set, the bands, v_c and
    the normal approximation by hand)
  * the four designs: sizes, class counts kept by strat and strat_wr, no repeated rows in srs and strat, repeats in iid and
    strat_wr, records in 0..7, the fixed generator keys [35200, g, d, s] and the documented draw order
  * the exact i.i.d. size s_c(t) against a brute-force enumeration (and k* against a direct search)
  * a homogeneous population (no class difference): iid agrees with the exact size within 3 SE, strat_wr agrees too (4 SE; with
    replacement and no class difference it is i.i.d. in distribution), srs and strat are at most the reference + 3 SE (sampling
    without replacement from a finite pool is conservative, so they may be clearly below it; no lower bound is asserted)
  * one class always accepted and right, the other always accepted and wrong: strat_wr far below iid
  * a deliberately mis-allocated design (class-1 share of the calibration sample below the deployment share for the high-error
    class) gives a frequency above t + 3 SE (the simulation detects an anti-conservative design)
  * the batch certification equals the A1 / S8 functions replication by replication, and the whole M1 / M2 / M3 counters
    equal a slow replay with binom.cdf, A1.binom_pvalues, S8.certify and S32.cost_pvalue
  * the budget-test shortcut (critical sum) equals S32.cost_pvalue
  * the SE floor, the empty-band rule, the stop rule and the readings
  * refusals (existing output or log, --seeds / --reps without --label, plan hash, workers), the ladder check, end-to-end main()
    on synthetic dumps (strict JSON, summary recomputable from per_seed, population values recomputed independently, worker
    pool equals inline), the stop-rule path
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import itertools
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import binom, norm

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts" / "20_analysis"
sys.path.insert(0, str(SCRIPTS))

import cc_a1_fixed_sequence as A1  # noqa: E402
import cc_s8_fs_levels as S8  # noqa: E402
import cc_s17_frontier_gap as S17  # noqa: E402
import cc_s32_budget_certificate as S32  # noqa: E402
import cc_s35_design_validity as S35  # noqa: E402

SEEDS = [0, 1]
N = (300, 250, 150)                        # dev, cal, test sizes of the synthetic dumps


# ------------------------------------------------------------------------------------- fixtures and helpers
def _synth(rng, m):
    q = np.where(rng.random(m) < 0.5, rng.beta(0.15, 0.4, m), rng.uniform(0.1, 0.6, m)).clip(1e-6, 1 - 1e-6)
    return np.stack([1 - q, q], 1), (rng.random(m) < q).astype(np.int8)


def _dump(path: Path, s: int):
    rng = np.random.default_rng(700 + s)
    arrays = {"seed": np.array(s)}
    for name, m in zip(("dev", "cal", "test"), N):
        arrays[f"p_exact_{name}"], arrays[f"y_{name}"] = _synth(rng, m)
    np.savez(path, **arrays)


@pytest.fixture(scope="module")
def dumps(tmp_path_factory):
    rd = tmp_path_factory.mktemp("s35") / "res"
    (rd / "instances").mkdir(parents=True)
    for s in SEEDS:
        _dump(rd / "instances" / f"cc_sb_ts_seed{s}.npz", s)
    return rd


@pytest.fixture(autouse=True)
def small_plan(monkeypatch):
    monkeypatch.setitem(S35.TAG_SEEDS, "sb_ts", list(SEEDS))


def _run(rd, od, *extra, workers="1"):
    return S35.main(["--tag", "sb_ts", "--results-dir", str(rd), "--out-dir", str(od), "--workers", workers,
                     "--min-free-gb", "0", *extra])


def _strict(path):
    def no_const(x):
        raise ValueError(f"non-finite constant {x}")
    return json.loads(Path(path).read_text(encoding="utf-8"), parse_constant=no_const)


def _pop_from_columns(acc_cols, err_cols, y_pool, J, n_class, alpha=0.1, su=None, ladder_cost=None):
    """Population from per-configuration unit columns [360, N_u] (unit u = j N_p + i)."""
    return S35.make_population(np.ascontiguousarray(np.asarray(acc_cols).T), np.ascontiguousarray(np.asarray(err_cols).T),
                               y_pool, J, n_class, alpha, ladder_cost=ladder_cost, su_u=su)


def _rows(pop, K, g=1, seed=0, designs=S35.DESIGNS):
    """A per-seed record in the JSON layout (summarise reads only these keys)."""
    rec = {"seed": seed, "K": K, "alpha": pop["alpha"]}
    rec.update(S35.population_record(pop))
    rec["designs"] = {d: S35.simulate_design(pop, d, g, seed, K) for d in designs}
    return [rec]


def _random_population(rng, N_p, J, a_cols, r_cols, y_share=0.3):
    """Units with acceptance Bern(a_c) and error Bern(r_c) among accepted, independent of the class."""
    y = (rng.random(N_p) < y_share).astype(int)
    Nu = N_p * J
    acc = rng.random((Nu, S35.L_JOINT)) < np.asarray(a_cols)[None, :]
    err = acc & (rng.random((Nu, S35.L_JOINT)) < np.asarray(r_cols)[None, :])
    return y, acc, err


# ------------------------------------------------------------------------------------- population quantities
def test_population_risk_and_acceptance_hand_case():
    assert S35.population_risk([0, 3, 5, 2], [0, 1, 5, 0]).tolist() == [0.0, 1 / 3, 1.0, 0.0]
    N_p, J = 25, 2
    Nu = N_p * J
    y = np.zeros(N_p, int)
    y[:10] = 1                                                  # pool rows 0..9 class 1
    acc = np.zeros((S35.L_JOINT, Nu), bool)
    err = np.zeros((S35.L_JOINT, Nu), bool)
    # c0: 3 accepted (rows 0, 1 of record 0 and row 0 of record 1), 1 wrong (row 0 record 0)  -> a = 3/50, R = 1/3
    acc[0, [0, 1, N_p + 0]] = True
    err[0, 0] = True
    # c1: nothing accepted -> R = 0 by definition, not evaluated
    # c2: everything accepted and wrong -> R = 1, not evaluated
    acc[2], err[2] = True, True
    # c3: 2 accepted (row 12 rec 0, row 13 rec 1), 1 wrong -> a = 2/50 = 0.04 < 0.05, R = 1/2
    acc[3, [12, N_p + 13]] = True
    err[3, N_p + 13] = True
    # c4: one accepted unit, right -> R = 0, not evaluated
    acc[4, 7] = True
    # the rest: every class-0 unit accepted, half of them (record 0) wrong
    for c in range(5, S35.L_JOINT):
        acc[c] = np.tile(y == 0, J)
        err[c, :N_p] = (y == 0)
    pop = _pop_from_columns(acc, err, y, J, (3, 2), alpha=0.3)
    assert pop["N_u"] == 50 and pop["n_cal"] == 5 and pop["N_y"] == [15, 10]
    assert pop["m"][:5].tolist() == [3, 0, 50, 2, 1] and pop["k"][:5].tolist() == [1, 0, 50, 1, 0]
    assert pop["a"][:5].tolist() == [3 / 50, 0.0, 1.0, 2 / 50, 1 / 50]
    assert pop["R"][:5].tolist() == [1 / 3, 0.0, 1.0, 0.5, 0.0]
    assert pop["ev"][:5].tolist() == [True, False, False, True, False] and pop["ev"][5:].all()
    assert np.flatnonzero(pop["band"][0]).tolist() == [3]                     # a < 0.05
    assert pop["band"][1][0] and pop["band"][1][5:].all() and not pop["band"][1][3]
    assert pop["null"][:5].tolist() == [True, False, True, True, False]       # R > 0.3
    # class-wise: c0 class 1 has 3 accepted (rows 0, 1 in class 1), 1 wrong; class 0 none
    assert pop["m_y"][1][0] == 3 and pop["k_y"][1][0] == 1 and pop["m_y"][0][0] == 0
    # v_c by hand for c0 and for the class-split configurations
    pi = [15 / 25, 10 / 25]
    a0, R0 = 3 / 50, 1 / 3
    mu = [(0 - R0 * 0) / (2 * 15), (1 - R0 * 3) / (2 * 10)]
    v0 = 1 - sum(p * u * u for p, u in zip(pi, mu)) / (a0 * R0 * (1 - R0))
    assert pop["v"][0] == pytest.approx(v0, abs=1e-15)
    a5, R5 = 30 / 50, 0.5                                                      # class 0 always accepted, half wrong
    mu5 = [(15 - R5 * 30) / 30, 0.0]
    assert pop["v"][5] == pytest.approx(1 - pi[0] * mu5[0] ** 2 / (a5 * R5 * (1 - R5)), abs=1e-15)
    assert pop["v"][5] == pytest.approx(1.0, abs=1e-15)                        # no within-class mean shift here
    assert math.isnan(pop["v"][1]) and math.isnan(pop["v"][2])
    t = 0.05
    assert pop["approx"]["0.05"][0] == pytest.approx(norm.cdf(norm.ppf(t) / math.sqrt(v0)), rel=1e-12)
    assert S35.normal_approx(np.array([0.0, -1e-18, 1.0, np.nan]), t)[:3].tolist() == [0.0, 0.0, pytest.approx(t)]
    # exact sizes are stored for the evaluated configurations only
    rec = S35.population_record(pop)
    assert rec["exact_size"]["0.05"][1] is None and rec["exact_size"]["0.05"][0] is not None
    assert rec["evaluated"] == [0, 3] + list(range(5, 360)) and rec["population"]["v"][1] is None


# ------------------------------------------------------------------------------------- designs
def _design_ctx():
    N_p, J = 60, 8
    y = np.zeros(N_p, int)
    y[np.random.default_rng(5).choice(N_p, 20, replace=False)] = 1
    rows = [np.flatnonzero(y == 0), np.flatnonzero(y == 1)]
    return N_p, J, y, rows, (20, 10)


def test_four_designs_sizes_classes_repeats_and_keys():
    N_p, J, y, rows, n_class = _design_ctx()
    n_cal = sum(n_class)
    rep_rows = {d: 0 for d in S35.DESIGNS}
    for d in S35.DESIGNS:
        G = S35.design_rng(1, d, 3)
        for _ in range(200):
            u = S35.draw_units(G, d, N_p, J, n_cal, rows, n_class)
            assert u.shape == (n_cal,) and u.min() >= 0 and u.max() < J * N_p
            r, rec = u % N_p, u // N_p
            assert rec.min() >= 0 and rec.max() < J
            if d in ("strat", "strat_wr"):
                assert [int((y[r] == c).sum()) for c in (0, 1)] == list(n_class)
            if d in ("srs", "strat"):
                assert len(np.unique(r)) == n_cal                         # no repeated rows
            rep_rows[d] += int(len(np.unique(r)) < n_cal)
    assert rep_rows["iid"] > 0 and rep_rows["strat_wr"] > 0 and rep_rows["srs"] == 0 and rep_rows["strat"] == 0
    # fixed keys and the documented draw order
    g, s = 2, 7
    for d in S35.DESIGNS:
        got = [S35.draw_units(S35.design_rng(g, d, s), d, N_p, J, n_cal, rows, n_class) for _ in range(1)]
        G = np.random.default_rng([35200, g, S35.DESIGNS.index(d), s])
        if d == "iid":
            exp = G.integers(0, J * N_p, size=n_cal)
        else:
            if d == "srs":
                rr = G.choice(N_p, size=n_cal, replace=False)
            elif d == "strat":
                r0 = G.choice(rows[0], size=n_class[0], replace=False)
                r1 = G.choice(rows[1], size=n_class[1], replace=False)
                rr = np.concatenate([r0, r1])
            else:
                i0 = G.integers(0, len(rows[0]), size=n_class[0])
                i1 = G.integers(0, len(rows[1]), size=n_class[1])
                rr = np.concatenate([rows[0][i0], rows[1][i1]])
            exp = G.integers(0, J, size=n_cal) * N_p + rr
        assert np.array_equal(got[0], exp)
    assert [S35.DESIGNS.index(d) for d in ("iid", "srs", "strat", "strat_wr")] == [0, 1, 2, 3]
    a = S35.draw_units(S35.design_rng(0, "iid", 0), "iid", N_p, J, n_cal, rows, n_class)
    b = S35.draw_units(S35.design_rng(1, "iid", 0), "iid", N_p, J, n_cal, rows, n_class)
    assert not np.array_equal(a, b)                                   # g enters the key
    assert S35.SEED_DESIGN == 35200 and S35.SEED_UNITS == 35100 and S35.J == 8 and S35.K_PLAN == 10000
    assert S35.TAG_INDEX == {"q12_ts": 0, "sb_ts": 1, "mg_ts": 2, "q12_ts_cf": 3, "sb_ts_cf": 4}


def test_unit_order_is_numpy_tile():
    p = np.array([[0.9, 0.1], [0.2, 0.8], [0.5, 0.5]])
    y = np.array([0, 1, 1])
    pu, yu, acc, err, cost = S35.unit_arrays(p, y, 0)
    assert np.array_equal(pu, np.tile(p, (8, 1))) and np.array_equal(yu, np.tile(y, 8))
    acc2, err2, cost2 = A1.config_decisions(np.tile(p, (8, 1)), np.tile(y, 8), 35100, 0)
    assert np.array_equal(acc, acc2) and np.array_equal(err, err2) and np.array_equal(cost, cost2)


# ------------------------------------------------------------------------------------- exact size
def _brute_size(n, a, R, t):
    tot = 0.0
    for m in range(n + 1):
        pm = math.comb(n, m) * a ** m * (1 - a) ** (n - m)
        for k in range(m + 1):
            pk = math.comb(m, k) * R ** k * (1 - R) ** (m - k)
            if m > 0 and binom.cdf(k, m, R) <= t:
                tot += pm * pk
    return tot


@pytest.mark.parametrize("n,a,R", [(6, 0.4, 0.3), (9, 0.85, 0.12), (12, 0.2, 0.55), (7, 1.0, 0.5)])
def test_exact_size_against_brute_force(n, a, R):
    levels = (("x", 0.2), ("y", 0.05), ("z", 0.01), ("w", 0.5))
    av, Rv = np.array([0.3, a]), np.array([0.2, R])
    s, dropped, nterm = S35.exact_sizes(n, av, Rv, [1], levels)
    for lk, t in levels:
        assert s[lk][1] == pytest.approx(_brute_size(n, a, R, t), abs=1e-13)
        assert s[lk][0] == 0.0                                          # not requested
        assert s[lk][1] <= t + 1e-15                                    # an exact test is never above its level
    assert dropped < 1e-26 and nterm >= 1


def test_kstar_against_direct_search():
    rng = np.random.default_rng(3)
    m = rng.integers(0, 400, 300)
    R = rng.uniform(0.01, 0.99, 300)
    for t in (S35.DELTA / 360, 0.05, 0.3):
        ks = S35.kstar(m, R, t)
        for mi, Ri, ki in zip(m[:120], R[:120], ks[:120]):
            direct = max([k for k in range(mi + 1) if binom.cdf(k, mi, Ri) <= t], default=-1)
            assert ki == direct


# ------------------------------------------------------------------------------------- Monte Carlo behaviour
@pytest.fixture(scope="module")
def homogeneous():
    rng = np.random.default_rng(11)
    N_p, J, n_cal = 10000, 2, 400                                       # pool 25 x n_cal
    a_cols = np.tile(np.array([0.02, 0.04, 0.1, 0.3, 0.6, 0.9]), 60)
    r_cols = np.repeat(np.linspace(0.05, 0.45, 60), 6)
    y, acc, err = _random_population(rng, N_p, J, a_cols, r_cols)
    n1 = int(round(n_cal * y.mean()))
    pop = S35.make_population(acc, err, y, J, (n_cal - n1, n1), 0.2)
    return S35.summarise(_rows(pop, 3000), 3000), pop


def test_homogeneous_population_iid_matches_exact_and_designs_at_most_reference(homogeneous):
    sm, pop = homogeneous
    assert np.nanmin(pop["v"]) > 0.97                                   # no class difference
    for lk, _t in S35.M1_LEVELS:
        for b in S35.BANDS:
            c = sm["M1"]["iid"][lk][b]
            assert c["status"] == "computed" and c["n_configurations"] == 60 * (2 if b == "acc_lt_0.05" else 4)
            assert c["within_3se_of_reference"], (lk, b, c)
            # strat_wr: with replacement inside a class and no class difference, the sample is i.i.d. in distribution
            x = sm["M1"]["strat_wr"][lk][b]
            assert x["at_most_reference_plus_3se"], ("strat_wr", lk, b, x)
            assert abs(x["pooled_frequency"] - x["pooled_reference"]) <= 4 * x["se"], ("strat_wr", lk, b, x)
            # srs and strat: sampling without replacement from a finite pool is conservative, so the frequency may fall clearly
            # below the exact i.i.d. size (no lower bound is asserted); it must not exceed the reference by more than 3 SE
            for d in ("srs", "strat"):
                x = sm["M1"][d][lk][b]
                assert x["at_most_reference_plus_3se"], (d, lk, b, x)
                assert x["pooled_frequency"] <= x["pooled_reference"] + 3 * x["se"], (d, lk, b, x)
    assert S35.stop_rule(sm["M1"]["iid"])["pass"]
    q = S35.readings({**sm})
    assert q["Q1"]["holds"]


def _split_population(N_p, J, share1, err1, err0, rng):
    y = np.zeros(N_p, int)
    y[: int(round(share1 * N_p))] = 1
    y = y[rng.permutation(N_p)]
    Nu = N_p * J
    yu = np.tile(y, J)
    acc = np.ones((Nu, S35.L_JOINT), bool)
    e = np.where(yu == 1, rng.random(Nu) < err1, rng.random(Nu) < err0)
    err = np.repeat(e[:, None], S35.L_JOINT, axis=1)
    return y, acc, err


def test_class_split_strat_wr_far_below_iid():
    rng = np.random.default_rng(21)
    N_p, J, n_cal = 5000, 2, 500
    y, acc, err = _split_population(N_p, J, 0.3, 1.0, 0.0, rng)       # class 1 always wrong, class 0 always right
    pop = S35.make_population(acc, err, y, J, (350, 150), 0.1)
    assert np.allclose(pop["v"][pop["ev"]], 0.0, atol=1e-12)
    # All 360 configurations are identical here, so one replication stream is counted 360 times (perfectly correlated
    # configurations): at the small levels the exact i.i.d. size is a handful of rejections per 1000 replications (0.0043 at
    # delta/18), and when none is observed the independence-based SE floor of the plan is 360 times too small for this degenerate
    # population. The comparison with iid is therefore made at t = 0.05 (about 0.04 x K expected rejections); at every level
    # strat_wr must be exactly 0 (k = 0.3 m for every sample, so P is never below t < 1/2).
    K = 800
    sm = S35.summarise(_rows(pop, K, designs=S35.DESIGNS), K)
    iid = sm["M1"]["iid"]["0.05"]["acc_ge_0.05"]
    swr = sm["M1"]["strat_wr"]["0.05"]["acc_ge_0.05"]
    assert iid["pooled_frequency"] > 0.4 * iid["t"] and iid["within_3se_of_reference"]
    assert swr["pooled_frequency"] == 0.0 and swr["pooled_frequency"] < 0.1 * iid["pooled_frequency"]
    for lk, _t in S35.M1_LEVELS:
        assert sm["M1"]["strat_wr"][lk]["acc_ge_0.05"]["pooled_frequency"] == 0.0
        assert sm["M1"]["iid"][lk]["acc_ge_0.05"]["pooled_frequency"] <= sm["M1"]["iid"][lk]["acc_ge_0.05"]["pooled_reference"] + \
            3 * sm["M1"]["iid"][lk]["acc_ge_0.05"]["se"]
        assert sm["M1_normal_approximation_strat_wr"][lk]["acc_ge_0.05"]["normal_approx_over_t_mean"] == 0.0


def test_misallocated_design_is_detected():
    rng = np.random.default_rng(22)
    N_p, J, n_cal = 5000, 2, 500
    y, acc, err = _split_population(N_p, J, 0.3, 0.5, 0.05, rng)       # class 1 is the high-error class
    good = S35.make_population(acc, err, y, J, (350, 150), 0.1)
    bad = S35.make_population(acc, err, y, J, (400, 100), 0.1)         # class-1 share 0.2 < deployment share 0.3
    sg = S35.summarise(_rows(good, 600, designs=S35.DESIGNS), 600)
    sb = S35.summarise(_rows(bad, 600, designs=S35.DESIGNS), 600)
    for lk, t in S35.M1_LEVELS:
        cb = sb["M1"]["strat_wr"][lk]["acc_ge_0.05"]
        cg = sg["M1"]["strat_wr"][lk]["acc_ge_0.05"]
        assert cb["pooled_frequency"] > t + 3 * cb["se"] and not cb["at_most_reference_plus_3se"], (lk, cb)
        assert cg["at_most_reference_plus_3se"], (lk, cg)
    assert not S35.readings(sb)["Q1"]["holds"] and ["strat_wr", "0.05", "acc_ge_0.05"] in S35.readings(sb)["Q1"]["failing_cells"]


# ------------------------------------------------------------------------------------- certification and slow replay
def test_batch_certification_equals_A1_S8():
    rng = np.random.default_rng(4)
    p = rng.random((60, 18, 20)) ** 12
    p[rng.random(p.shape) < 0.1] = 0.0
    p[rng.random(p.shape) < 0.1] = 1.0
    o = A1.primary_order(A1.LAMBDA_GRID)
    batch = S35.certify_batch(p)
    for i in range(p.shape[0]):
        for name in S35.PROCS:
            assert np.array_equal(batch[name][i], S8.certify(p[i], name, o, None))
            if S8.PROCEDURES[name][0] == "fs":
                assert np.array_equal(batch[name][i], A1.fixed_sequence_reject(p[i], o, S8.level_of(name)))
            else:
                assert np.array_equal(batch[name][i], A1.single_config_reject(p[i], S8.level_of(name)))
            if S8.PROCEDURES[name][0] == "fs":
                hand = np.zeros((18, 20), bool)
                for c in range(18):
                    for h in o[c]:
                        if p[i, c, h] <= S8.level_of(name):
                            hand[c, h] = True
                        else:
                            break
                assert np.array_equal(batch[name][i], hand)
            else:
                assert np.array_equal(batch[name][i], p[i] <= A1.DELTA_FWER / 360)
        assert np.array_equal(batch[S35.PC][i], A1.single_config_reject(p[i], A1.DELTA_FWER))
        assert np.array_equal(batch[S35.PC][i], p[i] <= 0.1)
    k = rng.integers(0, 50, (40, 360))
    m = k + rng.integers(0, 60, (40, 360))
    m[:, :5] = 0
    k[:, :5] = 0
    R = rng.uniform(0.01, 0.6, 360)
    bp = S35.boundary_pvalues(k, m, R)
    for c in range(0, 360, 7):
        assert np.array_equal(bp[:, c], A1.binom_pvalues(k[:, c], m[:, c], R[c]))
    assert (bp[:, :5] == 1.0).all()
    assert np.array_equal(A1.binom_pvalues(k, m, 0.2), np.stack([A1.binom_pvalues(k[i], m[i], 0.2) for i in range(40)]))


def test_simulation_counters_equal_slow_replay():
    rng = np.random.default_rng(8)
    N_p, J = 300, 8
    y = (rng.random(N_p) < 0.35).astype(int)
    Nu = N_p * J
    yu = np.tile(y, J)
    a_cols = rng.uniform(0.02, 0.95, 360)
    r0, r1 = rng.uniform(0.0, 0.3, 360), rng.uniform(0.1, 0.6, 360)
    acc = rng.random((Nu, 360)) < a_cols
    err = acc & (rng.random((Nu, 360)) < np.where(yu[:, None] == 1, r1, r0))
    acc[:, 7] = False
    err[:, 7] = False                                                   # an unaccepted configuration
    su = rng.choice(np.array([0, 1, 3, 7, 15], np.uint8), size=(Nu, 60), p=[0.4, 0.2, 0.2, 0.1, 0.1])
    su[:, 3] = 0                                                        # B = 64: left out of M3
    n_class = (60, 30)
    pop = S35.make_population(acc, err, y, J, n_class, 0.12, su_u=su)
    assert not pop["m3"][3] and pop["m3"].sum() == 59 and not pop["ev"][7]
    K, g, seed = 60, 2, 5
    o = A1.primary_order(A1.LAMBDA_GRID)
    for d in S35.DESIGNS:
        res = S35.simulate_design(pop, d, g, seed, K, chunk=17)          # chunk does not divide K
        G = np.random.default_rng([35200, g, S35.DESIGNS.index(d), seed])
        rej = np.zeros((4, 360), int)
        fw = {n: 0 for n in S35.PROCS + (S35.PC,)}
        ncert = {n: 0 for n in fw}
        rej3 = np.zeros((3, 60), int)
        for _ in range(K):
            u = S35.draw_units(G, d, N_p, J, 90, pop["class_rows"], n_class)
            m = acc[u].sum(0)
            k = err[u].sum(0)
            sumu = su[u].astype(int).sum(0)
            for li, (_lk, t) in enumerate(S35.M1_LEVELS):
                for c in range(360):
                    P = 1.0 if m[c] == 0 else binom.cdf(k[c], m[c], pop["R"][c])
                    rej[li, c] += P <= t
            p = A1.binom_pvalues(k, m, 0.12).reshape(18, 20)
            certs = {n: S8.certify(p, n, o, None) for n in S35.PROCS}
            certs[S35.PC] = A1.single_config_reject(p, A1.DELTA_FWER)
            for n, cert in certs.items():
                fw[n] += bool((cert.reshape(360) & (pop["R"] > 0.12)).any())
                ncert[n] += int(cert.sum())
            for li, (_lk, t) in enumerate(S35.M3_LEVELS):
                for j in np.flatnonzero(pop["m3"]):
                    rej3[li, j] += S32.cost_pvalue(int(sumu[j]), 90, float(pop["B"][j]))[0] <= t
        for li, (lk, _t) in enumerate(S35.M1_LEVELS):
            assert res["M1"]["rejections"][lk] == rej[li].tolist(), (d, lk)
        for n in fw:
            assert res["M2"][n]["fwer_reps"] == fw[n] and res["M2"][n]["n_certified_sum"] == ncert[n], (d, n)
        for li, (lk, _t) in enumerate(S35.M3_LEVELS):
            assert res["M3"]["rejections"][lk] == rej3[li].tolist(), (d, lk)
    assert pop["B"][0] == pytest.approx(float((64.0 * (1 + su[:, 0].astype(float))).mean()))


# ------------------------------------------------------------------------------------- budget test shortcut
@pytest.mark.parametrize("n", [20, 250, 1500])
def test_cost_shortcut_equals_S32(n):
    rng = np.random.default_rng(n)
    for B in (64.5, 100.0, 233.7, 511.0, 1023.9):
        for _lk, t in S35.M3_LEVELS:
            cs = S35.crit_sum(n, B, t)
            assert -1 <= cs <= 15 * n
            sus = set(rng.integers(0, 15 * n + 1, 40).tolist()) | {0, 15 * n} | {cs + d for d in range(-5, 6) if 0 <= cs + d <= 15 * n}
            for su in sus:
                assert (S32.cost_pvalue(su, n, B)[0] <= t) == (su <= cs), (n, B, t, su, cs)


# ------------------------------------------------------------------------------------- SE floor, empty band, rules
def test_se_floor_empty_band_and_rules():
    K = 100
    # every replication rejects the same 2 configurations of 4: zero Monte Carlo variance, the floor is used
    c = S35.pooled_stats([np.array([K, K, 0, 0])], [np.array([0.01, 0.02, 0.03, 0.04])], [2 * K], [4 * K], K, 0.05)
    floor = math.sqrt(sum(s * (1 - s) for s in (0.01, 0.02, 0.03, 0.04)) / K) / 4
    assert c["se_monte_carlo"] == 0.0 and c["se"] == pytest.approx(floor) and c["se_floor_used"]
    assert c["pooled_frequency"] == 0.5 and c["pooled_reference"] == pytest.approx(0.025)
    # Monte Carlo SE: two seeds, sums of squares
    x1, x2 = np.array([0, 1, 2, 1]), np.array([3, 0, 0, 1])
    c2 = S35.pooled_stats([np.array([2, 2]), np.array([2, 2])], [np.array([0.5, 0.5]), np.array([0.5, 0.5])],
                          [x1.sum(), x2.sum()], [(x1 ** 2).sum(), (x2 ** 2).sum()], 4, 0.5)
    se_mc = math.sqrt((np.var(x1, ddof=1) + np.var(x2, ddof=1)) / 4) / 4
    assert c2["se_monte_carlo"] == pytest.approx(se_mc)
    with pytest.raises(SystemExit, match="do not sum"):
        S35.pooled_stats([np.array([1])], [np.array([0.1])], [2], [4], 4, 0.1)
    e = S35.pooled_stats([np.zeros(0), np.zeros(0)], [np.zeros(0), np.zeros(0)], [0, 0], [0, 0], K, 0.05)
    assert e["status"] == "no configurations"
    # the empty band is left out of the stop rule and of Q1
    ok = S35.pooled_stats([np.array([5])], [np.array([0.05])], [5], [5], K, 0.05)
    bad = S35.pooled_stats([np.array([40])], [np.array([0.05])], [40], [40], K, 0.05)
    m1 = {lk: {"acc_lt_0.05": e, "acc_ge_0.05": ok} for lk, _t in S35.M1_LEVELS}
    st = S35.stop_rule(m1)
    assert st["pass"] and st["cells"]["0.05"]["acc_lt_0.05"]["status"].startswith("no configurations")
    m1b = {lk: {"acc_lt_0.05": e, "acc_ge_0.05": bad} for lk, _t in S35.M1_LEVELS}
    assert not S35.stop_rule(m1b)["pass"] and S35.stop_rule(m1b)["outcome"].startswith("STOP")


# ------------------------------------------------------------------------------------- ladder check
def test_ladder_unit_shots_check_and_tamper():
    rng = np.random.default_rng(2)
    p, y = _synth(rng, 120)
    pu, _yu, acc, err, cost = S35.unit_arrays(p, y.astype(int), 4)
    su, rec = S35.ladder_unit_shots(pu, 4, acc, cost)
    assert rec["acceptance_equal"] and su.shape == (960, 60) and np.isin(su, (0, 1, 3, 7, 15)).all()
    traj = A1.ladder_sim(pu, np.random.default_rng(35104))
    _a, _p, sh = A1.ladder_decide(traj, A1.LAMBDA_GRID[5], A1.DSHOT_GRID[1])
    assert np.array_equal(su[:, 1 * 20 + 5], (sh.astype(int) - 64) // 64)
    bad = cost.copy()
    bad[16, 3] += 1e-9
    with pytest.raises(SystemExit, match="REGRESSION FAILED.*mean shots"):
        S35.ladder_unit_shots(pu, 4, acc, bad)
    acc2 = acc.copy()
    acc2[17, 0, 0] = ~acc2[17, 0, 0]
    with pytest.raises(SystemExit, match="REGRESSION FAILED.*acceptance"):
        S35.ladder_unit_shots(pu, 4, acc2, cost)


# ------------------------------------------------------------------------------------- refusals
def test_refusals(dumps, tmp_path, monkeypatch):
    od = tmp_path / "o"
    with pytest.raises(SystemExit, match="needs --label"):
        _run(dumps, od, "--seeds", "0")
    with pytest.raises(SystemExit, match="needs --label"):
        _run(dumps, od, "--reps", "50")
    with pytest.raises(SystemExit, match="letters and digits"):
        _run(dumps, od, "--label", "a-b", "--reps", "50")
    with pytest.raises(SystemExit, match="1 to 4"):
        _run(dumps, od, "--label", "x", "--reps", "50", workers="5")
    with pytest.raises(SystemExit, match="subset of the plan seeds"):
        _run(dumps, od, "--label", "x", "--seeds", "0,7", "--reps", "50")
    od.mkdir()
    (od / "cc_s35_design_validity_sb_ts_x.json").write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit, match="REFUSED: output .* already exists"):
        _run(dumps, od, "--label", "x", "--reps", "50")
    assert (od / "cc_s35_design_validity_sb_ts_x.json").read_text(encoding="utf-8") == "{}"
    (od / "log_s35_design_validity_sb_ts_y.txt").write_text("old", encoding="utf-8")
    with pytest.raises(SystemExit, match="REFUSED: log .* already exists"):
        _run(dumps, od, "--label", "y", "--reps", "50")
    assert (od / "log_s35_design_validity_sb_ts_y.txt").read_text(encoding="utf-8") == "old"
    monkeypatch.setattr(S35, "PLAN_SHA256", "0" * 64)
    with pytest.raises(SystemExit, match="REFUSED: plan file SHA-256"):
        _run(dumps, od, "--label", "z", "--reps", "50")
    assert not (od / "cc_s35_design_validity_sb_ts_z.json").exists() and not (od / "log_s35_design_validity_sb_ts_z.txt").exists()


# ------------------------------------------------------------------------------------- end to end
def _strip_timing(rows):
    out = json.loads(json.dumps(rows))
    for r in out:
        r.pop("timing", None)
        for d in r["designs"].values():
            d.pop("elapsed_sec", None)
    return out


def test_end_to_end_main(dumps, tmp_path):
    K = 200
    od = tmp_path / "out"
    code = _run(dumps, od, "--label", "e2e", "--reps", str(K))
    assert code in (0, 2)
    outp = od / "cc_s35_design_validity_sb_ts_e2e.json"
    logp = od / "log_s35_design_validity_sb_ts_e2e.txt"
    blob = _strict(outp)
    assert set(blob) == {"config", "provenance", "regression", "summary", "per_seed"}
    assert blob["summary"]["partial"] is True and blob["config"]["partial"] is True and blob["config"]["K"] == K
    pv = blob["provenance"]
    assert pv["plan_sha256"] == S35.PLAN_SHA256 == pv["plan_sha256_embedded"]
    assert pv["non_finite_values_converted_to_null"] >= 0 and set(pv["dumps_sha256"]) == {f"cc_sb_ts_seed{s}.npz" for s in SEEDS}
    assert blob["regression"]["ladder_unit_shots_equal_config_decisions"]["pass"] is True
    assert blob["regression"]["frozen_files_sha256"]["all_equal_D21_before_and_after"] is True
    assert (code == 0) == blob["regression"]["iid_stop_rule"]["pass"]
    log_text = logp.read_text(encoding="utf-8")
    assert "seed  0 done" in log_text and "seed  1 done" in log_text and "wrote" in log_text
    # the summary is recomputable from per_seed
    re_sum = json.loads(json.dumps(S35.clean(S35.summarise(blob["per_seed"], K))))
    for key in ("M1", "M1_per_configuration", "M1_per_chain", "M2", "M3", "M1_normal_approximation_strat_wr"):
        assert re_sum[key] == blob["summary"][key], key
    rd = blob["summary"]["readings"]
    assert set(rd["Q1"]) >= {"holds", "cells", "failing_cells"} and isinstance(rd["Q2"]["holds"], bool)
    assert isinstance(rd["Q4"]["holds"], bool) and rd["valid"] == (code == 0)
    # population values recomputed independently
    for row in blob["per_seed"]:
        s = row["seed"]
        d = np.load(dumps / "instances" / f"cc_sb_ts_seed{s}.npz")
        pp = np.concatenate([d["p_exact_cal"], d["p_exact_test"]])
        yp = np.concatenate([d["y_cal"], d["y_test"]]).astype(int)
        acc, err, cost = A1.config_decisions(np.tile(pp, (8, 1)), np.tile(yp, 8), 35100, s)
        m, k = acc.reshape(360, -1).sum(1), err.reshape(360, -1).sum(1)
        assert row["population"]["m"] == m.tolist() and row["population"]["k"] == k.tolist()
        assert row["population"]["acceptance"] == (m / (8 * len(yp))).tolist()
        assert row["population"]["risk"] == [float(kk / mm) if mm else 0.0 for kk, mm in zip(k, m)]
        assert row["ladder"]["B"] == cost[15:].reshape(60).tolist()
        assert row["alpha"] == A1.alpha_from_dev(d) and row["n_cal"] == N[1] and row["N_u"] == 8 * (N[1] + N[2])
        assert row["n_cal_class"] == {"0": int((d["y_cal"] == 0).sum()), "1": int((d["y_cal"] == 1).sum())}
        ev = row["evaluated"]
        assert ev == [c for c in range(360) if m[c] > 0 and 0 < k[c] / m[c] < 1]
        for lk, _t in S35.M1_LEVELS:
            for dn in S35.DESIGNS:
                rj = row["designs"][dn]["M1"]["rejections"][lk]
                assert sum(rj[c] for c in range(360) if c not in set(ev)) == 0
    n_ev = sum(len(r["bands"]["acc_ge_0.05"]) for r in blob["per_seed"])
    assert n_ev > 0 and blob["summary"]["M1"]["iid"]["0.05"]["acc_ge_0.05"]["n_configurations"] == n_ev
    assert sum(len(r["ladder"]["m3_evaluated"]) for r in blob["per_seed"]) > 0
    # refusal to overwrite, worker pool equals inline
    b1 = outp.read_bytes()
    with pytest.raises(SystemExit, match="REFUSED: output .* already exists"):
        _run(dumps, od, "--label", "e2e", "--reps", str(K))
    assert outp.read_bytes() == b1
    _run(dumps, od, "--label", "e2e2", "--reps", str(K), workers="2")
    blob2 = _strict(od / "cc_s35_design_validity_sb_ts_e2e2.json")
    assert _strip_timing(blob2["per_seed"]) == _strip_timing(blob["per_seed"])
    for key in ("M1", "M2", "M3", "readings"):
        assert blob2["summary"][key] == blob["summary"][key]


def test_main_argv_none_reads_sys_argv_and_output_names(dumps, tmp_path, monkeypatch):
    """Interface of the plan: main(argv=None) reads sys.argv; --tag --workers --out-dir --label --seeds --reps; the JSON and the
    log are named cc_s35_design_validity_<tag>_<label>.json / log_s35_design_validity_<tag>_<label>.txt in --out-dir and both are
    created exclusively (a second run is refused and leaves both files unchanged)."""
    od = tmp_path / "argv"
    argv = ["cc_s35_design_validity.py", "--tag", "sb_ts", "--results-dir", str(dumps), "--out-dir", str(od), "--workers", "1",
            "--min-free-gb", "0", "--label", "argv1", "--seeds", "0", "--reps", "20"]
    monkeypatch.setattr(sys, "argv", argv)
    code = S35.main()
    outp, logp = od / "cc_s35_design_validity_sb_ts_argv1.json", od / "log_s35_design_validity_sb_ts_argv1.txt"
    assert code in (0, 2) and outp.is_file() and logp.is_file()
    assert sorted(p.name for p in od.iterdir()) == [outp.name, logp.name]
    blob = _strict(outp)
    assert blob["config"]["seeds"] == [0] and blob["config"]["K"] == 20 and blob["config"]["tag"] == "sb_ts"
    assert blob["provenance"]["command_line"][1:] == argv[1:] and blob["provenance"]["workers"] == 1
    before = (outp.read_bytes(), logp.read_bytes())
    with pytest.raises(SystemExit, match="REFUSED"):
        S35.main()
    assert (outp.read_bytes(), logp.read_bytes()) == before
    # the log alone is enough to refuse (no JSON yet)
    outp.unlink()
    with pytest.raises(SystemExit, match="REFUSED: log .* already exists"):
        S35.main()
    assert not outp.exists() and logp.read_bytes() == before[1]
    # a full run (default K = 10000) and the default seed list do not need --label, but a partial one does
    with pytest.raises(SystemExit, match="needs --label"):
        S35.main(["--tag", "sb_ts", "--results-dir", str(dumps), "--out-dir", str(od), "--reps", "20"])


def test_seeds_subset_and_stop_rule_path(dumps, tmp_path, monkeypatch):
    real = S35.exact_sizes

    def zero_sizes(*args, **kw):
        s, dropped, n = real(*args, **kw)
        return {lk: np.zeros_like(v) for lk, v in s.items()}, dropped, n

    monkeypatch.setattr(S35, "exact_sizes", zero_sizes)
    od = tmp_path / "stop"
    code = _run(dumps, od, "--label", "stop", "--seeds", "1", "--reps", "300")
    blob = _strict(od / "cc_s35_design_validity_sb_ts_stop.json")
    assert code == 2 and blob["summary"]["status"] == "stopped by the iid stop rule"
    assert blob["regression"]["iid_stop_rule"]["pass"] is False and blob["summary"]["readings"]["valid"] is False
    assert [r["seed"] for r in blob["per_seed"]] == [1] and blob["config"]["seeds"] == [1]
    assert blob["per_seed"][0]["designs"]["iid"]["M1"]["rejections"]["0.05"]
    assert "STOP" in (od / "log_s35_design_validity_sb_ts_stop.txt").read_text(encoding="utf-8")


def test_import_changes_no_frozen_file_and_plan_hash():
    before = {n: S17.sha256_file(SCRIPTS / n) for n in S17.FROZEN_EXPECTED}
    assert before == S17.FROZEN_EXPECTED
    code = "import sys; sys.path.insert(0, %r); import cc_s35_design_validity" % str(SCRIPTS)
    subprocess.run([sys.executable, "-c", code], check=True, cwd=str(ROOT))
    assert {n: S17.sha256_file(SCRIPTS / n) for n in S17.FROZEN_EXPECTED} == before
    assert S35.PLAN_SHA256 == "d88054db3e48eaf125fe7657fc617a39647fe20c15646b1da41fa5b1686b855f"
    assert S17.sha256_file(ROOT / S35.PLAN_REL) == S35.PLAN_SHA256
    assert [t for _k, t in S35.M1_LEVELS] == [0.1 / 360, 0.1 / 54, 0.1 / 18, 0.05]
    assert [t for _k, t in S35.M3_LEVELS] == [0.01 / 60, 0.1 / 60, 0.05]
    assert S35.NOMINAL == {"fs_d18": 0.1, "fs_d54": 0.1 / 3, "bonf_d360": 0.1} and S35.Q2_ALPHA == 0.05 / 720
