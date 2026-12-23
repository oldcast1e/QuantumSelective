# -*- coding: utf-8 -*-
"""Tests for scripts/20_analysis/cc_s23_sequential_baselines.py (S23, plan v14 section 2.4 and appendix A).

Synthetic probabilities only (no project dump, no stored project result is read).
  (i)   the general stopping function reproduces `E2.ladder_decide` on the original increments for all 84 configurations
        (plan regression (ga)); `certify_grid` reproduces `E2.certify` on the 84 grid
  (ii)  exhaustive containment of k/t in every CP table (Q0p, Q1, Q2, Q4a per time) and every confidence-sequence table
        (Q3), and of H/t in every Q4b interval, with the expected case counts; table values equal an independent
        recomputation (cp_bounds, cs_table); the Q4b end convention (value outside I, bracket width <= 1e-12);
        Q4a schedule: the 27 times regenerated from the integer rule equal the appendix list, the eta_k sum is 27/32
  (iii) Monte Carlo coverage, appendix A settings: p in {0.5, 0.6, 0.75, 0.9, 0.97}, 20,000 records each,
        delta_shot = 0.1; the frequency of p ever leaving the family's interval at its check times must be <= 0.1
        (tolerance 0: the comparison is frequency <= delta_shot); for Q4a, Q4b leaving the running intersection is
        the same event (checked equal)
  (iv)  faithfulness event rate per input <= delta_shot for every family on synthetic inputs placed just inside the
        acceptance boundary (|2p - 1| < lambda, so every acceptance is an event) and at p = 1/2
  (v)   the worker pool gives the same numbers as inline (synthetic end to end)
  (vi)  monotonicity: on a shared record, a family whose check times are a superset with the same interval type and
        per-time level never stops later (CP at a common eta; the confidence sequence at 61 vs 5 times)
  plus: an artificial record with L > 1/2 > U defers without acceptance and stops there; an empty intersection reached
  by a count path defers at that time; matched-cost pool rules on hand-built records; the reading rule branches;
  synthetic end to end with stored S11 / A5 inputs produced by the project's own functions (regressions pass, values
  equal a direct recomputation, tampered inputs abort without output, output once, --regression-only writes nothing);
  importing the script changes no frozen file.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import copy
import hashlib
import json
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts" / "20_analysis"
sys.path.insert(0, str(SCRIPTS))

import cc_a5_theory_checks as A5  # noqa: E402
import cc_e1_joint_grid as E1  # noqa: E402
import cc_e2_heterogeneity as E2  # noqa: E402
import cc_risk_control as RC  # noqa: E402
import cc_s10_vq_ladder as S10  # noqa: E402
import cc_s11_fine_fixed as S11  # noqa: E402
import cc_s17_frontier_gap as S17  # noqa: E402
import cc_s23_sequential_baselines as S23  # noqa: E402

DELTA_MC = 0.1
P_MC = [0.5, 0.6, 0.75, 0.9, 0.97]
N_MC = 20_000


@pytest.fixture(scope="session")
def tables():
    return S23.build_tables(workers=4, log=lambda m: None)


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _synthetic_p(n, seed):
    rng = np.random.default_rng(seed)
    q = np.concatenate([rng.beta(0.4, 0.4, n - n // 4), rng.uniform(0.3, 0.7, n // 4)]).clip(1e-6, 1 - 1e-6)
    return np.stack([1 - q, q], 1)


# ----------------------------------------------------------------------------------- schedule and budget
def test_q4a_schedule_and_budget():
    assert S23.q4a_times_from_rule() == S23.Q4A_TIMES_APPENDIX
    assert len(S23.Q4A_TIMES_APPENDIX) == 27
    ts = S23.Q4A_TIMES_APPENDIX
    for a, b in zip(ts[:-2], ts[1:-1]):              # every step but the truncated last one: the integer rule
        assert b % 16 == 0 and 10 * b >= 11 * a and b > a
        assert not any(10 * c >= 11 * a and c > a for c in range(16, b, 16))
    assert ts[-1] == 1024 and ts[-2] == 1008
    assert S23.q4a_eta_sum_fraction() == Fraction(27, 32)
    for d in S23.DSHOTS:
        assert sum(S23.q4a_eta(k, d) for k in range(1, 28)) <= d
        assert [S23.family_level("Q4a", d, k) for k in (1, 2)] == [5 * d / 30, 5 * d / 42]


# ----------------------------------------------------------------------------------- (i) stop_decide == ladder_decide
def test_stop_decide_reproduces_ladder_decide_all_84(tables):
    n_cmp = 0
    for seed in (0, 1):
        p = _synthetic_p(2000, 300 + seed)
        for base in (1000, 2000):
            traj = E2.ladder_sim(p, np.random.default_rng(base + seed))
            mats = S23.family_mats(tables, "Q0", traj)
            for dsh in RC.DSHOT_GRID:
                for lam in E2.LAMBDA_GRID:
                    a1, p1, s1 = E2.ladder_decide(traj, lam, dsh)
                    a2, p2, s2, e2 = S23.stop_decide(mats[float(dsh)], lam)
                    assert np.array_equal(a1, a2) and np.array_equal(p1[a1], p2[a2]) and np.array_equal(s1, s2)
                    assert not e2.any()
                    n_cmp += 1
    assert n_cmp == 2 * 2 * 84


def test_certify_grid_equals_e2_certify(tables):
    p = _synthetic_p(1500, 11)
    y = (np.random.default_rng(12).random(len(p)) < p[:, 1]).astype(int)
    traj = E2.ladder_sim(p, np.random.default_rng(1011))
    mats = S23.family_mats(tables, "Q0", traj)
    dec = lambda lam, dsh: S23.stop_decide(mats[float(dsh)], lam)[:2]   # noqa: E731
    for alpha in (0.02, 0.05, 0.1):
        b_ref = E2.certify(dec, y, alpha)
        b, n_cert = S23.certify_grid(dec, y, alpha, E2.LAMBDA_GRID, RC.DSHOT_GRID, RC.DELTA_FWER / E2.L_FAMILY)
        assert b == b_ref


# ----------------------------------------------------------------------------------- (ii) containment
def test_containment_counts_and_zero_violations(tables):
    c = S23.containment(tables)
    expect = {"Q0p": 1989 * 3, "Q1": 10_299, "Q2": 99_735, "Q3": 99_735, "Q4b": 100_032,
              "Q4a": 3 * sum(t + 1 for t in S23.Q4A_TIMES_APPENDIX)}
    for F, n in expect.items():
        assert c[F]["n_cases"] == n and c[F]["violations"] == 0, F
    assert c["Q4b"]["violations_defining_inequality_at_H_over_t"] == 0
    assert c["new_cp_cases_Q1_Q2"] == 110_034


def test_tables_equal_independent_recomputation(tables):
    for F, div in (("Q0p", 5), ("Q1", 9), ("Q2", 61)):
        for d in S23.DSHOTS:
            for s, t in enumerate(tables[F]["times"]):
                k = np.arange(t + 1, dtype=float)
                lo, hi = RC.cp_bounds(k, t, d / div)
                assert np.array_equal(lo, tables[F]["by_dsh"][d]["lo"][s])
                assert np.array_equal(hi, tables[F]["by_dsh"][d]["hi"][s])
    for d in S23.DSHOTS:
        for s, t in enumerate(S23.Q4A_TIMES_APPENDIX):
            lo, hi = RC.cp_bounds(np.arange(t + 1, dtype=float), t, 5 * d / ((s + 5) * (s + 6)))
            assert np.array_equal(lo, tables["Q4a"]["by_dsh"][d]["lo"][s])
    for t, d in ((64, 0.01), (400, 0.05), (1024, 0.1)):
        tb = A5.cs_table(t, d, 256)
        s = S23.TIMES_Q2.index(t)
        assert np.array_equal(tb["lo"], tables["Q3"]["by_dsh"][d]["lo"][s])
        assert np.array_equal(tb["hi"], tables["Q3"]["by_dsh"][d]["hi"][s])


def test_q4b_end_convention(tables):
    """Ends are outside I, within 1e-12 of a point of I; H = 0 -> 0 and H = t -> 1; H/t inside I."""
    for d in S23.DSHOTS:
        for s, t in enumerate(S23.TIMES_Q4B):
            lo, hi = tables["Q4b"]["by_dsh"][d]["lo"][s], tables["Q4b"]["by_dsh"][d]["hi"][s]
            H = np.arange(t + 1, dtype=float)
            lq = S23.kt_logq(t)
            ph = H / t
            assert lo[0] == 0.0 and hi[-1] == 1.0
            assert S23.kt_inside(ph, H, t, lq, d).all()
            assert not S23.kt_inside(lo[1:], H[1:], t, lq[1:], d).any()
            assert not S23.kt_inside(hi[:-1], H[:-1], t, lq[:-1], d).any()
            assert S23.kt_inside(np.minimum(lo[1:] + 2e-12, ph[1:]), H[1:], t, lq[1:], d).all()
            assert S23.kt_inside(np.maximum(hi[:-1] - 2e-12, ph[:-1]), H[:-1], t, lq[:-1], d).all()
    # threshold is log(1/delta), not log(1/(2 delta)): a narrower interval would come from the latter
    tb1 = S23.kt_table(256, 0.1)
    tb2 = S23.kt_table(256, 0.2)                  # log(1/(2 * 0.1)) = log(1/0.2)
    assert np.all(tb1["lo"] <= tb2["lo"]) and np.all(tb1["hi"] >= tb2["hi"]) and np.any(tb1["lo"] < tb2["lo"])


# ----------------------------------------------------------------------------------- (iii) Monte Carlo coverage
@pytest.mark.parametrize("F", ["Q0p", "Q1", "Q2", "Q3", "Q4a", "Q4b"])
def test_mc_time_uniform_coverage(tables, F):
    T = tables[F]
    for j, p in enumerate(P_MC):
        rec = S23.grid16_record(np.full(N_MC, p), np.random.default_rng([7700, j, len(F)]))
        counts = S23.counts_at(rec, T["times"])
        miss = np.zeros(N_MC, bool)
        for s, t in enumerate(T["times"]):
            ki = counts[s].astype(np.int64)
            lo, hi = T["by_dsh"][DELTA_MC]["lo"][s][ki], T["by_dsh"][DELTA_MC]["hi"][s][ki]
            miss |= (p < lo) | (p > hi)
        freq = miss.mean()
        assert freq <= DELTA_MC, (F, p, freq)
        if T["intersect"]:
            m = S23.build_mats(T["times"], T["by_dsh"][DELTA_MC], counts, True)
            miss_int = np.any((p < m["L"]) | (p > m["U"]), axis=0)
            assert np.array_equal(miss_int, miss)


# ----------------------------------------------------------------------------------- (iv) faithfulness
@pytest.mark.parametrize("F", ["Q0p", "Q1", "Q2", "Q3", "Q4a", "Q4b"])
def test_faithfulness_event_rate(tables, F):
    T = tables[F]
    j = 0
    for d in (0.01, 0.1):
        for lam in (0.1, 0.3, 0.6):
            for p1v in ((1 + lam) / 2 - 1e-9, (1 - lam) / 2 + 1e-9, 0.5):
                p1 = np.full(N_MC, p1v)
                rec = S23.grid16_record(p1, np.random.default_rng([7800, j, len(F)]))
                j += 1
                m = S23.build_mats(T["times"], T["by_dsh"][d], S23.counts_at(rec, T["times"]), T["intersect"])
                ac, pr, _sh, _e = S23.stop_decide(m, lam)
                fa = S10.faithfulness(ac, pr, p1, lam)
                assert fa["n_iii"] == fa["n_accepted"] or p1v == 0.5      # every acceptance is an event here
                assert fa["n_iii"] / N_MC <= d, (F, d, lam, p1v, fa)


# ----------------------------------------------------------------------------------- (vi) monotonicity
def test_superset_of_check_times_never_stops_later(tables):
    p = _synthetic_p(3000, 21)
    rec = S23.grid16_record(p[:, 1], np.random.default_rng(2021))
    eta = 0.1 / 5
    t1, t2 = S23.TIMES_LADDER, S23.TIMES_Q2
    tab1 = {k: [S23.cp_table(t, eta)[k] for t in t1] for k in ("lo", "hi", "und", "ove")}
    tab2 = {k: [S23.cp_table(t, eta)[k] for t in t2] for k in ("lo", "hi", "und", "ove")}
    m1 = S23.build_mats(t1, tab1, S23.counts_at(rec, t1), False)
    m2 = S23.build_mats(t2, tab2, S23.counts_at(rec, t2), False)
    q3 = tables["Q3"]
    idx = [q3["times"].index(t) for t in t1]
    sub = {k: [q3["by_dsh"][0.05][k][i] for i in idx] for k in ("lo", "hi", "und", "ove")}
    c1 = S23.build_mats(t1, sub, S23.counts_at(rec, t1), False)
    c2 = S23.build_mats(t2, q3["by_dsh"][0.05], S23.counts_at(rec, t2), False)
    strictly_earlier = 0
    for lam in E2.LAMBDA_GRID:
        for a, b in ((m1, m2), (c1, c2)):
            s1 = S23.stop_decide(a, lam)[2]
            s2 = S23.stop_decide(b, lam)[2]
            assert np.all(s2 <= s1)
            strictly_earlier += int(np.sum(s2 < s1))
    assert strictly_earlier > 0


# ----------------------------------------------------------------------------------- empty intersection
def test_artificial_record_l_above_half_above_u_defers():
    # intervals [0.3, 0.95], [0.505, 0.97], [0.1, 0.45]: running [L, U] = [0.3, 0.95], [0.505, 0.95], then
    # L = 0.505 > 1/2 > U = 0.45 (empty). Before that no acceptance is possible on the grid (und 0 and 0.01 < 0.02).
    times = [16, 32, 48]
    tab = {"lo": [np.full(t + 1, v) for t, v in zip(times, (0.3, 0.505, 0.1))],
           "hi": [np.full(t + 1, v) for t, v in zip(times, (0.95, 0.97, 0.45))]}
    tab["und"], tab["ove"] = [None] * 3, [None] * 3
    counts = [np.full(5, 8.0), np.full(5, 17.0), np.full(5, 20.0)]
    m = S23.build_mats(times, tab, counts, True)
    assert m["L"][2, 0] == 0.505 and m["U"][2, 0] == 0.45 and m["L"][2, 0] > 0.5 > m["U"][2, 0]
    assert m["empty"][2].all() and not m["empty"][:2].any()
    n_empty = 0
    for lam in E2.LAMBDA_GRID:
        ac, _pr, sh, emp = S23.stop_decide(m, lam)
        assert not ac.any()
        if lam <= m["ove"][0, 0]:                          # no early deferral at 16 or 32
            assert np.all(sh == 48) and emp.all()
            n_empty += 1
        else:
            assert np.all(sh == 16) and not emp.any()
    assert n_empty >= 25


def test_count_path_empty_intersection_defers_at_that_time(tables):
    # a genuine count path: half ones for 64 shots, then all ones; the running intersection eventually empties
    rec = np.cumsum([8.0] * 4 + [16.0] * 60)[:, None]
    for F in ("Q4a", "Q4b"):
        T = tables[F]
        m = S23.build_mats(T["times"], T["by_dsh"][0.1], S23.counts_at(rec, T["times"]), True)
        assert m["empty"][:, 0].any()
        s_e = int(np.argmax(m["empty"][:, 0]))
        t_e = T["times"][s_e]
        # a lambda with no acceptance and no early deferral before t_e: und <= lambda <= ove at every earlier time
        lo_w, hi_w = float(m["und"][:s_e, 0].max()), float(m["ove"][:s_e, 0].min())
        assert lo_w < hi_w
        lam_star = 0.5 * (lo_w + hi_w)
        ac, _pr, sh, emp = S23.stop_decide(m, lam_star)
        assert not ac[0] and sh[0] == t_e and emp[0]
        for lam in np.linspace(0.0, 0.99, 199):
            ac, _pr, sh, emp = S23.stop_decide(m, lam)
            if emp[0]:
                assert not ac[0] and sh[0] == t_e
            else:
                assert sh[0] < t_e                      # stopped before the intersection emptied


def test_intersection_label_is_side_of_half(tables):
    p = _synthetic_p(4000, 31)
    rec = S23.grid16_record(p[:, 1], np.random.default_rng(31))
    for F in ("Q4a", "Q4b"):
        T = tables[F]
        m = S23.build_mats(T["times"], T["by_dsh"][0.05], S23.counts_at(rec, T["times"]), True)
        for lam in (0.02, 0.3, 0.7):
            ac, pr, sh, emp = S23.stop_decide(m, lam)
            assert ac.any() and not np.any(ac & emp)
            s_idx = np.array([T["times"].index(int(x)) for x in sh[ac]])
            L, U = m["L"][s_idx, np.flatnonzero(ac)], m["U"][s_idx, np.flatnonzero(ac)]
            assert np.all((L > 0.5) | (U < 0.5)) and np.all(L <= U)
            assert np.array_equal(pr[ac], (L > 0.5).astype(np.int8))


# ----------------------------------------------------------------------------------- matched cost on hand records
def _fx(cert, cal=0, cov=0.0):
    return {"certified": cert, **({"lambda": 0.3, "dshot": 0.05, "cal_accepted": cal, "test_cov": cov,
                                   "test_risk": 0.0, "test_risk_held": True} if cert else {})}


def test_matched_cost_rules():
    fixed9 = {"64": _fx(True, 900, 0.70), "96": _fx(True, 950, 0.69), "128": _fx(True, 950, 0.72),
              "192": _fx(True, 940, 0.75), "256": _fx(False), "384": _fx(True, 990, 0.80), "512": _fx(False),
              "768": _fx(False), "1024": _fx(False)}
    row = {"fixed9": fixed9, "M_star": 200, "M_star_record": _fx(True, 945, 0.74)}
    calls = []

    def star_fn(M):
        calls.append(M)
        return {200: _fx(True, 945, 0.74), 128: fixed9["128"], 150: _fx(True, 960, 0.60)}[M]

    rec = {"certified": True, "c_s": 200.7, "test_cov": 0.73}
    out = S23.matched_cost(rec, row, star_fn, "t")
    assert out["M_star"] == 200 and out["pool"] == [64, 96, 128, 192, 200]
    assert out["comparator_cal"] == 96 and out["g_match_cal"] == pytest.approx(0.73 - 0.69)   # tie 950: smaller M
    assert out["comparator_test"] == 192 and out["g_match_test"] == pytest.approx(0.73 - 0.75)
    assert out["M_star_checked_against"] == ["stored M_star_record"]
    out = S23.matched_cost({"certified": True, "c_s": 128.2, "test_cov": 0.73}, row, star_fn, "t")
    assert out["pool"] == [64, 96, 128] and out["M_star_checked_against"] == ["stored fixed9[128]"]
    out = S23.matched_cost({"certified": True, "c_s": 150.0, "test_cov": 0.5}, row, star_fn, "t")
    assert out["comparator_cal"] == 150 and out["g_match_cal"] == pytest.approx(0.5 - 0.60)
    out = S23.matched_cost({"certified": True, "c_s": 40.0, "test_cov": 0.5},
                           row, lambda M: _fx(False), "t")
    assert out["pool"] == [] and out["g_match_cal"] == 0.5 and out["comparator_cal"] is None
    out = S23.matched_cost({"certified": False}, row, star_fn, "t")
    assert out["comparator_cal"] == 384 and out["g_match_cal"] == pytest.approx(-0.80)
    assert out["g_match_test"] == pytest.approx(-0.80)
    bad_row = copy.deepcopy(row)
    bad_row["M_star_record"]["test_cov"] = 0.7400001
    with pytest.raises(SystemExit):
        S23.matched_cost(rec, bad_row, star_fn, "t")


# ----------------------------------------------------------------------------------- reading rule
def _paired(cov, cov_ci, rel, rel_ci):
    return {"coverage_difference_all_seeds": {"mean": cov, "ci95_t": cov_ci},
            "relative_shot_change_both_certified": {"mean": rel, "ci95_t": rel_ci, "n": 20},
            "criteria": {"coverage_lower_above_minus_0.005": cov_ci[0] > -0.005,
                         "shot_change_upper_below_0": rel_ci[1] < 0}}


def _rule(spec):
    by = {}
    for tag in S23.MAIN_TAGS:
        by[tag] = {F: _paired(*spec[F][tag]) for F in S23.COMPARED}
    return S23.reading_rule(by)


def test_reading_rule_branches():
    none_ = ((0.0, [-0.01, 0.01], 0.05, [0.01, 0.09]),) * 2
    base = {F: dict(zip(S23.MAIN_TAGS, none_)) for F in S23.COMPARED}
    r = _rule(base)
    assert r["branch"] == "da" and r["n_families_meeting_ga"] == 0 and r["family_named"] == "Q1"
    spec = copy.deepcopy(base)
    spec["Q3"] = dict(zip(S23.MAIN_TAGS, ((0.0, [-0.004, 0.004], -0.10, [-0.12, -0.08]),
                                          (0.0, [-0.003, 0.004], -0.05, [-0.07, -0.03]))))
    spec["Q4b"] = dict(zip(S23.MAIN_TAGS, ((0.0, [-0.004, 0.004], -0.20, [-0.22, -0.18]),
                                           (0.0, [-0.003, 0.004], -0.10, [-0.12, -0.08]))))
    r = _rule(spec)
    assert r["branch"] == "ga" and r["family_named"] == "Q4b" and r["n_families_meeting_ga"] == 2
    assert r["families_meeting_ga"] == ["Q3", "Q4b"]
    spec["Q4b"][S23.MAIN_TAGS[0]] = (-0.02, [-0.03, -0.01], -0.20, [-0.22, -0.18])
    r = _rule(spec)
    assert r["branch"] == "ga" and r["family_named"] == "Q3" and r["n_families_meeting_ga"] == 1
    spec["Q3"][S23.MAIN_TAGS[1]] = (-0.02, [-0.03, -0.01], -0.05, [-0.07, -0.03])
    r = _rule(spec)
    assert r["branch"] == "na" and r["family_named"] == "Q4b" and r["families_meeting_na_shot_condition"] == ["Q3", "Q4b"]
    spec["Q4b"][S23.MAIN_TAGS[1]] = (0.0, [-0.003, 0.004], -0.10, [-0.12, 0.01])
    spec["Q3"][S23.MAIN_TAGS[1]] = (0.0, [-0.003, 0.004], -0.05, [-0.07, 0.01])
    r = _rule(spec)
    assert r["branch"] == "da" and r["family_named"] == "Q4b" and not r["union_bound_phrase_allowed_for_named_family"]
    assert S23.reading_rule({S23.MAIN_TAGS[0]: {}})["status"] == "pending"


# ----------------------------------------------------------------------------------- synthetic end to end
TAGS_E2E = ("zz_a", "zz_b")
SEEDS_E2E = [0, 1]


def _dump(path: Path, s: int, off: int, n=(500, 1500, 1000)):
    rng = np.random.default_rng(off + s)
    arrays = {"seed": np.array(s)}
    for name, m in zip(("dev", "cal", "test"), n):
        q = np.concatenate([rng.beta(0.35, 0.35, m - m // 5), rng.uniform(0.35, 0.65, m // 5)]).clip(1e-6, 1 - 1e-6)
        arrays[f"p_exact_{name}"] = np.stack([1 - q, q], 1)
        arrays[f"y_{name}"] = (rng.random(m) < q).astype(np.int8)
    np.savez(path, **arrays)


@pytest.fixture(scope="session")
def e2e_dir(tables, tmp_path_factory):
    rd = tmp_path_factory.mktemp("s23_e2e")
    (rd / "instances").mkdir()
    a5 = {"cs": {"settings": {"tstar_main": 256}, "ladder": {}}}
    q3 = tables["Q3"]
    idx = [q3["times"].index(t) for t in S23.TIMES_LADDER]
    tabs_by_dsh = {d: [(q3["by_dsh"][d]["lo"][i], q3["by_dsh"][d]["hi"][i], q3["by_dsh"][d]["und"][i],
                        q3["by_dsh"][d]["ove"][i]) for i in idx] for d in S23.DSHOTS}
    for ti, tag in enumerate(TAGS_E2E):
        rows, a5rows = [], []
        for s in SEEDS_E2E:
            f = rd / "instances" / f"cc_{tag}_seed{s}.npz"
            _dump(f, s, 5000 + 100 * ti)
            d = np.load(f)
            rows.append(S11.analyse_seed(d))
            yd, yc, yt = d["y_dev"].astype(int), d["y_cal"].astype(int), d["y_test"].astype(int)
            alpha = 0.8 * float((d["p_exact_dev"].argmax(1) != yd).mean())
            trc = E1.ladder_sim(d["p_exact_cal"], np.random.default_rng(1000 + s))
            trt = E1.ladder_sim(d["p_exact_test"], np.random.default_rng(2000 + s))
            best, n_cert, _cfg = A5._ltt_ladder(trc, trt, yc, yt, alpha, tabs_by_dsh)
            a5rows.append({"seed": s, "alpha": alpha, "n_certified": n_cert, "best": best})
        (rd / f"cc_s11_fine_fixed_{tag}.json").write_text(
            json.dumps({"config": {"seeds": SEEDS_E2E}, "per_seed": rows}), encoding="utf-8")
        a5["cs"]["ladder"][tag] = {"per_seed": {"cs_t256": a5rows}}
    (rd / S23.A5_FILE).write_text(json.dumps(a5), encoding="utf-8")
    return rd


@pytest.fixture()
def plan_e2e(monkeypatch):
    monkeypatch.setattr(S23, "TAG_SEEDS", {t: list(SEEDS_E2E) for t in TAGS_E2E})
    monkeypatch.setattr(S23, "DATASET", {t: "syn" for t in TAGS_E2E})
    monkeypatch.setattr(S23, "MAIN_TAGS", TAGS_E2E)
    monkeypatch.setattr(S23, "A5_REGRESSION_TAGS", TAGS_E2E)


def _run(rd, od, tag, tables, workers=1, extra=()):
    return S23.main(["--tag", tag, "--results-dir", str(rd), "--out-dir", str(od), "--workers", str(workers),
                     *extra], tables=tables)


def _strip(o):
    o = copy.deepcopy(o)
    o.pop("provenance")
    o["config"].pop("workers")
    return o


def test_end_to_end(e2e_dir, tables, plan_e2e, tmp_path):
    od = tmp_path / "out"
    assert _run(e2e_dir, od, "zz_a", tables, extra=("--regression-only",))["regression"]
    assert not od.exists() or not any(od.iterdir())
    o1 = _run(e2e_dir, od, "zz_a", tables)
    assert o1["reading_rule"]["status"] == "pending"
    reg = o1["regression"]
    assert reg["ga_stop_decide_equals_E2_ladder_decide"]["n_mismatch"] == 0
    assert reg["ga_stop_decide_equals_E2_ladder_decide"]["n_comparisons"] == 2 * 84 * len(SEEDS_E2E)
    assert reg["na_cs_ladder_equals_stored_A5"]["pass"] and reg["Q0_vs_stored_S11"]["pass"]
    assert not reg["record16_vs_original_increments"]["bitwise_equal_all_seeds"]
    with pytest.raises(SystemExit):
        _run(e2e_dir, od, "zz_a", tables)
    # per-seed values equal a direct recomputation
    d = np.load(e2e_dir / "instances" / "cc_zz_a_seed1.npz")
    yd, yc, yt = d["y_dev"].astype(int), d["y_cal"].astype(int), d["y_test"].astype(int)
    alpha = 0.8 * float((d["p_exact_dev"].argmax(1) != yd).mean())
    rc = S23.grid16_record(d["p_exact_cal"][:, 1], np.random.default_rng(1001))
    rt = S23.grid16_record(d["p_exact_test"][:, 1], np.random.default_rng(2001))
    for F in ("Q0p", "Q2", "Q4a"):
        mc, mt = S23.family_mats(tables, F, rc), S23.family_mats(tables, F, rt)
        b = E2.certify(lambda lam, dsh: S23.stop_decide(mc[float(dsh)], lam)[:2], yc, alpha)
        rec = o1["per_seed"][1]["families"][F]
        assert rec["certified"] == (b is not None)
        if b is not None:
            ac, _pr, sh, emp = S23.stop_decide(mt[float(b[2])], b[1])
            assert rec["lambda"] == float(b[1]) and rec["dshot"] == float(b[2]) and rec["cal_accepted"] == b[0]
            assert rec["test_cov"] == float(ac.mean()) and rec["test_shots"] == float(sh.mean())
            assert rec["n_empty_intersection_deferred"]["test"] == int(emp.sum())
    # Q0p on the 16-shot record follows the 5-stage tables at delta/5
    assert o1["config"]["families"]["Q0p"]["times"] == [64, 128, 256, 512, 1024]
    # second main tag computes the reading rule from both outputs
    o2 = _run(e2e_dir, od, "zz_b", tables)
    assert o2["reading_rule"]["status"] == "computed" and o2["reading_rule"]["branch"] in ("ga", "na", "da")
    assert list(o2["reading_rule"]["read_files_sha256"]) == ["cc_s23_sequential_baselines_zz_a.json"]
    s = o2["summary"]
    for F in S23.COMPARED:
        pv = s["paired_vs_Q0p"][F]
        assert pv["coverage_difference_all_seeds"]["n"] == len(SEEDS_E2E)
    json.dumps(o2, allow_nan=False)


def test_worker_pool_equals_inline(e2e_dir, tables, plan_e2e, tmp_path):
    o1 = _run(e2e_dir, tmp_path / "a", "zz_a", tables, workers=1)
    o2 = _run(e2e_dir, tmp_path / "b", "zz_a", tables, workers=2)
    assert _strip(o1) == _strip(o2)


@pytest.mark.parametrize("what", ["s11_ladder", "s11_mstar", "a5_best"])
def test_tampered_stored_inputs_abort_without_output(e2e_dir, tables, plan_e2e, tmp_path, what):
    import shutil
    rd = tmp_path / "rd"
    shutil.copytree(e2e_dir, rd)
    p11 = rd / "cc_s11_fine_fixed_zz_a.json"
    s11 = json.loads(p11.read_text(encoding="utf-8"))
    a5 = json.loads((rd / S23.A5_FILE).read_text(encoding="utf-8"))
    if what == "s11_ladder":
        s11["per_seed"][0]["ladder"]["test_cov"] += 1e-9
    elif what == "s11_mstar":
        r = s11["per_seed"][0]
        assert r["M_star_record"]["certified"]
        r["M_star_record"]["test_cov"] += 1e-9
    else:
        row = a5["cs"]["ladder"]["zz_a"]["per_seed"]["cs_t256"][1]
        assert row["best"] is not None
        row["best"]["test_shots"] += 1e-6
    p11.write_text(json.dumps(s11), encoding="utf-8")
    (rd / S23.A5_FILE).write_text(json.dumps(a5), encoding="utf-8")
    od = tmp_path / "out"
    with pytest.raises(SystemExit, match="REGRESSION FAILED"):
        _run(rd, od, "zz_a", tables)
    assert not (od / "cc_s23_sequential_baselines_zz_a.json").exists()


def test_import_changes_no_frozen_file():
    before = {n: _sha(SCRIPTS / n) for n in S17.FROZEN_EXPECTED}
    code = f"import sys; sys.path.insert(0, r'{SCRIPTS}'); import cc_s23_sequential_baselines"
    subprocess.run([sys.executable, "-c", code], check=True, cwd=str(ROOT))
    after = {n: _sha(SCRIPTS / n) for n in S17.FROZEN_EXPECTED}
    assert before == after == dict(S17.FROZEN_EXPECTED)
