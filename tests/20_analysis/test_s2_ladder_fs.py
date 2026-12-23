# -*- coding: utf-8 -*-
"""Tests for scripts/20_analysis/cc_s2_ladder_fs.py (S2, plan v08 section 3.2) plus light unit tests
of the companion scripts cc_s3_confirm_summary.py (C2 rule) and cc_s5_raw_classical.py (metrics).

Part 1 (cheap, no result file): chain construction (3 chains of 20, decreasing thresholds), levels,
          the shared testing function, tie-breaking of the selection, overwrite refusal.
Part 2 (regression, reads the real dumps and stored results READ-ONLY, writes nothing under results/):
          the Bonferroni column of S2 reproduces
            * results/cc_compare_cw.json     (base deployment, tags q12 and sb)
            * results/cc_e6_ceiling_q12.json (savings ceiling)
            * results/cc_e3_drift_q12.json   (symmetric drift sweep, 7 levels)
          Tolerance: 1e-12 absolute on every continuous value, exact equality on counts, flags and the
          NaN pattern. The ACTUAL maximum differences are printed (run pytest with -s) and asserted.
          A1 regression: chain_prefix_len of the three ladder chains at level delta/18 (stored in
          results/cc_a1_fixed_sequence_<tag>.json) is <= the S2 prefix length at level delta/3.
Part 2 recomputes all 20 seeds of q12 and sb (about 3 minutes, CPU, at most 2 threads).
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

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "20_analysis"))

import cc_a1_fixed_sequence as a1  # noqa: E402
import cc_s2_ladder_fs as s2  # noqa: E402
import cc_s3_confirm_summary as s3  # noqa: E402
import cc_s5_raw_classical as s5  # noqa: E402
from cc_e1_joint_grid import ladder_sim, ladder_decide  # noqa: E402
from cc_risk_control import simulate_trajectory, apply_rule, LAMBDA_GRID, DSHOT_GRID, DELTA_FWER  # noqa: E402

RESULTS = ROOT / "results"
TOL = 1e-12


# =========================================================================================
# Part 1: construction, levels, testing function, selection, overwrite refusal
# =========================================================================================
def test_three_chains_of_twenty_and_sixty_configurations():
    assert s2.N_CHAINS == 3 and s2.N_LAM == 20
    assert s2.N_CHAINS * s2.N_LAM == 60 == s2.L_GRID
    assert s2.LADDER_LABELS == [f"ladder|dshot={x}" for x in DSHOT_GRID]
    assert list(DSHOT_GRID) == [0.01, 0.05, 0.10]               # one chain per interval budget


def test_order_is_lambda_decreasing_in_every_chain_and_depends_only_on_lambda():
    o = s2.ladder_order()
    assert o.shape == (3, 20)
    for c in range(3):
        assert sorted(o[c].tolist()) == list(range(20))          # a permutation of the 20 thresholds
        lam = LAMBDA_GRID[o[c]]
        assert np.all(np.diff(lam) < 0), "thresholds must be tested in decreasing order"
        assert lam[0] == LAMBDA_GRID.max() and lam[-1] == LAMBDA_GRID.min()   # 0.60 first, 0.02 last
    assert np.array_equal(o, a1.primary_order(LAMBDA_GRID, n_chains=3))


def test_levels():
    assert s2.LEVEL_FS == DELTA_FWER / 3
    assert s2.LEVEL_BONF == DELTA_FWER / 60
    assert s2.LEVEL_BONF == DELTA_FWER / s2.L_GRID
    # the level of the joint grid A1 for the same chains is delta/18
    assert a1.LEVEL_FS == DELTA_FWER / 18
    # union bound of the two procedures (plan 3.2, disclosure): 3 (delta/3 + 19 delta/60) = 1.95 delta
    assert 3 * (DELTA_FWER / 3 + 19 * DELTA_FWER / 60) == pytest.approx(1.95 * DELTA_FWER, rel=1e-12)


def test_uses_the_a1_testing_function():
    assert s2.fixed_sequence_reject is a1.fixed_sequence_reject
    assert s2.single_config_reject is a1.single_config_reject


def test_fixed_sequence_stops_at_first_non_rejection_in_decreasing_lambda_order():
    p = np.zeros((3, 20))
    p[0, 10] = 0.9                       # chain 0: lambda index 10 fails
    p[1, 19] = 0.9                       # chain 1: the very first tested threshold (0.60) fails
    cert = s2.certify(p, "fixed_sequence")
    # chain 0: indices 19..11 rejected (9 of them), 10 fails, the rest never tested
    assert cert[0].sum() == 9 and cert[0, 11:].all() and not cert[0, :11].any()
    assert cert[1].sum() == 0
    assert cert[2].all()
    # Bonferroni is elementwise at delta/60: p = 0.9 fails, p = 0 passes, nothing is stopped early
    bonf = s2.certify(p, "bonferroni")
    assert bonf.sum() == 60 - 2 and not bonf[0, 10] and not bonf[1, 19]


def test_level_boundary_is_inclusive_and_levels_differ():
    p = np.full((3, 20), s2.LEVEL_BONF)              # exactly at the Bonferroni level: rejected (p <= level)
    assert s2.certify(p, "bonferroni").all() and s2.certify(p, "fixed_sequence").all()
    p2 = np.full((3, 20), s2.LEVEL_FS)               # exactly at delta/3: only fixed sequence rejects
    assert s2.certify(p2, "fixed_sequence").all() and not s2.certify(p2, "bonferroni").any()
    p3 = np.full((3, 20), a1.LEVEL_FS * 1.0000001)   # just above delta/18: still rejected at delta/3
    assert s2.certify(p3, "fixed_sequence").all()


def test_select_config_ties_go_to_first_in_dshot_then_lambda_order():
    m = np.zeros((3, 20), dtype=np.int64)
    cert = np.zeros((3, 20), dtype=bool)
    m[0, 5], m[1, 2], m[2, 0], m[2, 9] = 100, 100, 100, 100
    cert[0, 5] = cert[1, 2] = cert[2, 0] = cert[2, 9] = True
    assert s2.select_config(cert, m) == (100, 0, 5)       # first certified maximum: dshot 0.01 chain, lambda ascending
    cert[0, 5] = False
    assert s2.select_config(cert, m) == (100, 1, 2)
    m[2, 9] = 101
    assert s2.select_config(cert, m) == (101, 2, 9)
    assert s2.select_config(np.zeros((3, 20), dtype=bool), m) is None


def test_ladder_decision_code_of_the_original_analyses_agree():
    """apply_rule (cc_risk_control; used by base, E3, E6) and ladder_decide (E1/A1) are the same rule."""
    rng = np.random.default_rng(5)
    p1 = rng.random(400)
    p = np.stack([1 - p1, p1], axis=1)
    y = (rng.random(400) < p1).astype(int)
    t_a = simulate_trajectory(p, np.random.default_rng(1000))
    t_b = ladder_sim(p, np.random.default_rng(1000))
    for x, z in zip(t_a, t_b):
        assert np.array_equal(x, z)
    for dsh in DSHOT_GRID:
        for lam in LAMBDA_GRID[::4]:
            a_acc, a_pred, a_sh = apply_rule(t_a, lam, dsh)
            b_acc, b_pred, b_sh = ladder_decide(t_b, lam, dsh)
            assert np.array_equal(a_acc, b_acc) and np.array_equal(a_sh, b_sh)
            assert np.array_equal(a_pred[a_acc], b_pred[b_acc])


def test_overwrite_is_refused_before_any_computation(tmp_path):
    (tmp_path / "cc_s2_ladder_fs_q12.json").write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit, match="REFUSED"):
        s2.run_base("q12", RESULTS, tmp_path)
    (tmp_path / "cc_s2_drift_fs_q12.json").write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit, match="REFUSED"):
        s2.run_drift("q12", RESULTS, tmp_path)


def test_drift_mode_is_refused_for_spambase_tags(tmp_path):
    with pytest.raises(SystemExit, match="Credit Card"):
        s2.run_drift("sb", RESULTS, tmp_path)


# ---- companion scripts (light unit tests) ------------------------------------------------
def test_s3_c2_rule_cases():
    assert s3.c2_for_budget([0.01, 0.02])["status"].startswith("not satisfied (n < 3)")
    assert s3.c2_for_budget([0.01, 0.01, 0.01])["status"].startswith("not satisfied (standard deviation 0")
    c = s3.c2_for_budget([0.01, 0.02, 0.03, 0.05])
    d = np.array([0.01, 0.02, 0.03, 0.05])
    from scipy.stats import t
    half = t.ppf(0.975, 3) * d.std(ddof=1) / math.sqrt(4)
    assert c["status"] == "computed" and c["n"] == 4
    assert c["ci_low"] == pytest.approx(d.mean() - half) and c["ci_high"] == pytest.approx(d.mean() + half)
    assert c["ci_lower_above_0"] is True
    assert s3.c2_for_budget([-0.02, 0.0, 0.01, 0.02])["ci_lower_above_0"] is False


def test_s5_metrics_and_split_function_signature():
    p = np.array([[0.9, 0.1], [0.2, 0.8], [0.6, 0.4], [0.4, 0.6]])
    y = np.array([0, 1, 1, 1])
    m = s5.metrics(p, y)
    assert m["test_acc"] == pytest.approx(3 / 4)
    assert m["test_bacc"] == pytest.approx((1.0 + 2 / 3) / 2)
    assert m["test_nll"] == pytest.approx(-(math.log(0.9) + math.log(0.8) + math.log(0.4) + math.log(0.6)) / 4)
    # probabilities of exactly 0 for the true class are clipped, never infinite
    assert math.isfinite(s5.metrics(np.array([[1.0, 0.0]]), np.array([1]))["test_nll"])


# =========================================================================================
# Part 2: regression against the stored ladder-only analyses (all 20 seeds, read-only)
# =========================================================================================
@pytest.fixture(scope="module")
def computed():
    out = {}
    for tag in ("q12", "sb"):
        if not (RESULTS / "instances" / f"cc_{tag}_seed0.npz").exists():
            pytest.skip(f"dumps for {tag} not available")
        dumps = s2.load_dumps(tag)
        cal, rows = {}, []
        for d in dumps:
            cs = s2.calibration_stats(d)
            cal[cs["seed"]] = cs
            rows.append(s2.analyse_seed_base(d, cs))
        out[tag] = {"dumps": dumps, "cal": cal, "rows": rows}
    return out


def _maxdiff(a, b):
    a = np.array([np.nan if x is None else x for x in a], float)
    b = np.array([np.nan if x is None else x for x in b], float)
    assert a.shape == b.shape
    assert np.array_equal(np.isnan(a), np.isnan(b)), "NaN pattern differs"
    both = ~np.isnan(a)
    return float(np.max(np.abs(a[both] - b[both]))) if both.any() else 0.0


@pytest.mark.parametrize("tag", ["q12", "sb"])
def test_bonferroni_column_reproduces_cc_compare_cw(computed, tag):
    stored = json.loads((RESULTS / "cc_compare_cw.json").read_text(encoding="utf-8"))[tag]["theorem1"]
    mine = {r["seed"]: r for r in computed[tag]["rows"]}
    seeds = [int(x["seed"]) for x in stored]
    assert sorted(seeds) == sorted(mine)
    worst = 0.0
    n_uncert = 0
    for x in stored:
        r = mine[int(x["seed"])]
        dep = r["procedures"]["bonferroni"]["deployed"]
        worst = max(worst, abs(r["alpha"] - x["alpha"]))
        if dep is None:                      # not certified: the original left NaN and held = False
            n_uncert += 1
            assert math.isnan(x["vqc_cov"]) and x["held"] is False
            continue
        assert not math.isnan(x["vqc_cov"])
        worst = max(worst, abs(dep["test_cov"] - x["vqc_cov"]), abs(dep["savings"] - x["savings"]))
        if dep["test_risk"] is not None:
            worst = max(worst, abs(dep["test_risk"] - x["vqc_risk"]))
        assert dep["held_original"] == x["held"]
    print(f"\n[regression compare_cw {tag}] tolerance {TOL:.0e}; actual max |difference| = {worst:.3e}; "
          f"uncertified seeds (Bonferroni) = {n_uncert}")
    assert worst <= TOL


def test_bonferroni_column_reproduces_cc_e6_ceiling_q12(computed):
    st = json.loads((RESULTS / "cc_e6_ceiling_q12.json").read_text(encoding="utf-8"))
    order = [int(d["seed"]) for d in computed["q12"]["dumps"]]          # glob order, as the original
    dep = {r["seed"]: r["procedures"]["bonferroni"]["deployed"] for r in computed["q12"]["rows"]}
    seeds = [s for s in order if dep[s] is not None]
    assert len(seeds) == st["n_seeds"] == 20
    d_cp = _maxdiff([dep[s]["savings"] for s in seeds], st["per_seed_cp"])
    d_nm = _maxdiff([dep[s]["ceiling_savings"] for s in seeds], st["per_seed_ceiling"])
    d_a = abs(float(np.mean([dep[s]["savings"] for s in seeds])) - st["cp_savings"])
    d_b = abs(float(np.mean([dep[s]["ceiling_savings"] for s in seeds])) - st["ceiling_savings"])
    print(f"\n[regression e6 q12] tolerance {TOL:.0e}; actual max |difference| per seed cp {d_cp:.3e}, ceiling {d_nm:.3e}; "
          f"means {d_a:.3e}, {d_b:.3e}")
    assert max(d_cp, d_nm, d_a, d_b) <= TOL


def test_bonferroni_column_reproduces_cc_e3_drift_q12(computed):
    st = json.loads((RESULTS / "cc_e3_drift_q12.json").read_text(encoding="utf-8"))
    out = s2.run_drift("q12", RESULTS, Path("."), dry_run=True, cal_cache=computed["q12"]["cal"])
    worst, n_cells = 0.0, 0
    for eps in s2.EPS_GRID:
        key = str(eps)
        a, b = out["by_eps"]["bonferroni"][key], st["by_eps"][key]
        assert a["n"] == b["n"] and a["violations"] == b["violations"]
        ra = sorted(a["rows"], key=lambda r: r["seed"])
        rb = sorted(b["rows"], key=lambda r: r["seed"])
        assert [r["seed"] for r in ra] == [r["seed"] for r in rb]
        for fld in ("cov", "risk", "alpha"):
            worst = max(worst, _maxdiff([r[fld] for r in ra], [r[fld] for r in rb]))
        assert [r["violated"] for r in ra] == [r["violated"] for r in rb]
        for fld in ("mean_cov", "mean_risk", "max_gap"):
            worst = max(worst, _maxdiff([a[fld]], [b[fld]]))
        n_cells += len(ra)
    print(f"\n[regression e3 q12] tolerance {TOL:.0e}; 7 eps x {n_cells // 7} seeds; actual max |difference| = {worst:.3e}")
    assert worst <= TOL
    assert out["regression"]["R2_e3_drift"]["pass"]


@pytest.mark.parametrize("tag", ["q12", "sb"])
def test_a1_ladder_prefix_is_not_longer_than_s2_prefix(computed, tag):
    a1_json = json.loads((RESULTS / f"cc_a1_fixed_sequence_{tag}.json").read_text(encoding="utf-8"))
    a1_rows = {int(r["seed"]): r for r in a1_json["per_seed"]}
    n = gains = 0
    for r in computed[tag]["rows"]:
        a1p = a1_rows[r["seed"]]["procedures"]["primary"]["chain_prefix_len"]
        for lab in s2.LADDER_LABELS:
            n += 1
            stored, s2_len = int(a1p[lab]), r["procedures"]["fixed_sequence"]["chain_prefix_len"][lab]
            assert stored <= s2_len, f"seed {r['seed']} {lab}: A1 {stored} > S2 {s2_len}"
            # same p-values: recomputing the joint-grid level delta/18 on the S2 p-values reproduces A1's value
            assert r["a1_level_prefix_len"][lab] == stored
            gains += int(s2_len > stored)
    print(f"\n[regression a1 prefix {tag}] {n} seed-chain pairs, A1 <= S2 in all; S2 longer in {gains}")
    assert n == 60


@pytest.mark.parametrize("tag", ["q12", "sb"])
def test_written_result_files_are_consistent_with_recomputation(computed, tag):
    """If the S2 outputs were already written, their Bonferroni/fixed-sequence deployments equal the recomputation."""
    f = RESULTS / f"cc_s2_ladder_fs_{tag}.json"
    if not f.exists():
        pytest.skip("S2 output not written yet")
    written = {r["seed"]: r for r in json.loads(f.read_text(encoding="utf-8"))["per_seed"]}
    for r in computed[tag]["rows"]:
        for proc in s2.PROCEDURES:
            a, b = r["procedures"][proc]["deployed"], written[r["seed"]]["procedures"][proc]["deployed"]
            assert (a is None) == (b is None)
            if a is not None:
                for k in ("lambda", "dshot", "test_cov", "savings", "ceiling_savings", "mean_test_shots"):
                    assert abs(a[k] - b[k]) <= TOL
