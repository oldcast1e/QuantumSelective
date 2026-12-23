# -*- coding: utf-8 -*-
"""Tests for scripts/20_analysis/cc_s35_resplit.py (S35a, plan v17 sections 2, 4 (Q3) and 5) and run_s35.py.

Synthetic dumps and a stored S8 file built by the project's own S8.analyse_seed only (no real result file is read).
  * partitions: both designs partition the pool with n_cal calibration rows; `bin` puts exactly c1 class-1 rows in the
    calibration split, calls the generator in the specified order (binomial draws, class-0 permutation, class-1 permutation;
    independent replication with Generator.shuffle and literal indices of a small case; the swapped order differs), draws
    the class-1 count again while infeasible; `srs` equals perm[:n_cal], perm[n_cal:] of default_rng([35002, g, s, r])
  * shot streams of a re-draw r > 0 are 1000 + s + 100 r and 2000 + s + 100 r (a spy on numpy's default_rng, and the
    unmodified S8.analyse_seed with the seed field s + 100 r gives the same values while the field s does not)
  * regression (1) and (2) pass on synthetic data and stop the run when a stored value or the S8 reference is perturbed
  * the class-reweighted coverage and risk on a hand-computed case; undeployed coverage counts as 0 in every mean, interval
    and difference; the Q3 booleans on constructed inputs
  * end to end: strict JSON with the five blocks, values equal an independent recomputation, log file, refusals (existing
    output or log, --seeds without --label, plan hash), a partial run in a worker pool equals the full inline run
  * the runner calls main once per tag in order and stops at the first failure
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json
import shutil
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts" / "20_analysis"
sys.path.insert(0, str(SCRIPTS))

import cc_a1_fixed_sequence as A1  # noqa: E402
import cc_s8_fs_levels as S8  # noqa: E402
import cc_s17_frontier_gap as S17  # noqa: E402
import cc_s35_resplit as S35  # noqa: E402
import run_s35 as RUN  # noqa: E402

TAG = "sb_ts"                              # tag index g = 1
G_TAG = 1
SEEDS = [0, 1]
N = (150, 300, 200)                        # dev, cal, test sizes of the synthetic dumps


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
    rows = []
    for s in seeds:
        f = inst / f"cc_{tag}_seed{s}.npz"
        _dump(f, s)
        with np.load(f) as d:
            rows.append(S8.analyse_seed(d, procs=tuple(S8.PROCEDURES)))
    (rd / f"cc_s8_fs_levels_{tag}.json").write_text(json.dumps({"per_seed": rows}, default=float), encoding="utf-8")
    return rd


def _strict(path):
    def no_const(x):
        raise ValueError(f"non-finite constant {x}")
    return json.loads(Path(path).read_text(encoding="utf-8"), parse_constant=no_const)


@pytest.fixture(scope="module")
def stored(tmp_path_factory):
    return _make_inputs(tmp_path_factory.mktemp("s35"), TAG, SEEDS)


@pytest.fixture(autouse=True)
def small_plan(monkeypatch):
    monkeypatch.setitem(S35.TAG_SEEDS, TAG, list(SEEDS))


@pytest.fixture(scope="module")
def full(stored, tmp_path_factory):
    od = tmp_path_factory.mktemp("full_out")
    with pytest.MonkeyPatch.context() as mp:
        mp.setitem(S35.TAG_SEEDS, TAG, list(SEEDS))
        rc = S35.main(["--tag", TAG, "--results-dir", str(stored), "--out-dir", str(od), "--workers", "1"])
    assert rc == 0
    return od, _strict(od / f"cc_s35_resplit_{TAG}.json")


def _run(rd, od, *extra, workers="1"):
    return S35.main(["--tag", TAG, "--results-dir", str(rd), "--out-dir", str(od), "--workers", workers, *extra])


def _load(rd, s):
    with np.load(rd / "instances" / f"cc_{TAG}_seed{s}.npz") as d:
        return {k: d[k] for k in d.files}


# ------------------------------------------------------------------------------------- independent partitions
def _indep_bin(y, n_cal, g, s, r, swap=False):
    """Plan section 2 design `bin`, written out with Generator.shuffle on copies (not the module's code)."""
    y = np.asarray(y).astype(int)
    n_p, n_1 = len(y), int(y.sum())
    G = np.random.default_rng([35001, g, s, r])
    c1 = int(G.binomial(n_cal, n_1 / n_p))
    extra = 0
    while c1 > n_1 or n_cal - c1 > n_p - n_1:
        c1 = int(G.binomial(n_cal, n_1 / n_p))
        extra += 1
    i0 = np.array([i for i in range(n_p) if y[i] == 0], dtype=np.int64)
    i1 = np.array([i for i in range(n_p) if y[i] == 1], dtype=np.int64)
    if swap:
        G.shuffle(i1)
        G.shuffle(i0)
    else:
        G.shuffle(i0)
        G.shuffle(i1)
    cal = list(i0[:n_cal - c1]) + list(i1[:c1])
    test = [i for i in range(n_p) if i not in set(cal)]
    return c1, extra, [int(i) for i in cal], test


def _indep_srs(n_p, n_cal, g, s, r):
    perm = np.random.default_rng([35002, g, s, r]).permutation(n_p)
    return [int(i) for i in perm[:n_cal]], [int(i) for i in perm[n_cal:]]


Y_SMALL = np.array([0, 1, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0])


@pytest.mark.parametrize("design", S35.DESIGNS)
def test_partitions_are_partitions_with_the_right_sizes(design):
    rng = np.random.default_rng(5)
    for n_p, n_cal in ((50, 20), (37, 36), (12, 5), (40, 0), (40, 40)):
        y = (rng.random(n_p) < 0.3).astype(np.int8)
        y[0], y[1] = 0, 1
        for g, s, r in ((0, 0, 0), (1, 3, 2), (4, 39, 9), (2, 17, 5)):
            cal, test, info = S35.partition(design, y, n_cal, g, s, r)
            both = np.concatenate([cal, test])
            assert len(cal) == n_cal and len(test) == n_p - n_cal
            assert np.array_equal(np.sort(both), np.arange(n_p)) and len(set(both.tolist())) == n_p
            if design == "bin":
                assert int(y[cal].sum()) == info["c1"]
                assert (y[cal[:n_cal - info["c1"]]] == 0).all() and (y[cal[n_cal - info["c1"]:]] == 1).all()
                assert np.array_equal(test, np.sort(test))                  # ascending pool index
            else:
                assert info["c1"] is None and info["extra_draws"] is None


def test_bin_generator_call_order_and_literal_indices():
    for r in range(4):
        cal, test, info = S35.partition_bin(Y_SMALL, 5, 1, 3, r)
        c1, extra, cal_i, test_i = _indep_bin(Y_SMALL, 5, 1, 3, r)
        assert (info["c1"], info["extra_draws"], cal.tolist(), test.tolist()) == (c1, extra, cal_i, test_i)
        assert int(Y_SMALL[cal].sum()) == c1
        # class 1 permuted before class 0 would give another calibration split: the test detects the call order
        assert _indep_bin(Y_SMALL, 5, 1, 3, r, swap=True)[2] != cal.tolist()
    cal, test, info = S35.partition_bin(Y_SMALL, 5, 1, 3, 2)          # literal values, computed independently once
    assert info == {"c1": 2, "extra_draws": 0}
    assert cal.tolist() == [8, 3, 9, 10, 1] and test.tolist() == [0, 2, 4, 5, 6, 7, 11]
    cal0, _t, _i = S35.partition_bin(Y_SMALL, 5, 1, 3, 0)
    assert cal0.tolist() == [9, 7, 11, 8, 2]                           # c1 = 0 at r = 0
    # the key is [35001, g, s, r]: another g, s or r gives another split
    assert S35.partition_bin(Y_SMALL, 5, 0, 3, 2)[0].tolist() != cal.tolist() or \
        S35.partition_bin(Y_SMALL, 5, 1, 4, 2)[0].tolist() != cal.tolist()


def test_bin_draws_c1_again_while_infeasible():
    y = np.zeros(10, dtype=np.int8)
    y[7] = 1                                                           # N_1 = 1, n_cal = 9: c1 must be 0 or 1
    cal, test, info = S35.partition_bin(y, 9, 4, 0, 2)
    assert info == {"c1": 1, "extra_draws": 1}
    assert cal.tolist() == [5, 6, 9, 2, 8, 0, 4, 3, 7] and test.tolist() == [1]
    seen_extra = 0
    for r in range(30):
        cal, test, info = S35.partition_bin(y, 9, 4, 0, r)
        c1, extra, cal_i, test_i = _indep_bin(y, 9, 4, 0, r)
        assert (info["c1"], info["extra_draws"], cal.tolist(), test.tolist()) == (c1, extra, cal_i, test_i)
        assert info["c1"] in (0, 1)
        seen_extra += info["extra_draws"] > 0
    assert seen_extra > 0


def test_srs_indices_match_the_specification():
    cal, test, _i = S35.partition_srs(Y_SMALL, 5, 1, 3, 2)
    assert cal.tolist() == [3, 0, 2, 11, 7] and test.tolist() == [9, 4, 5, 1, 8, 6, 10]   # test keeps the perm order
    for g, s, r in ((0, 0, 0), (2, 7, 9), (4, 33, 4)):
        cal, test, _i = S35.partition_srs(Y_SMALL, 5, g, s, r)
        assert (cal.tolist(), test.tolist()) == _indep_srs(len(Y_SMALL), 5, g, s, r)
    with pytest.raises(ValueError):
        S35.partition("other", Y_SMALL, 5, 0, 0, 0)


# ------------------------------------------------------------------------------------- shot streams
def _partition_inputs(rd, s, design, r):
    d = _load(rd, s)
    p_pool = np.concatenate([d["p_exact_cal"], d["p_exact_test"]])
    y_pool = np.concatenate([d["y_cal"], d["y_test"]])
    cal, test, _info = S35.partition(design, y_pool, len(d["y_cal"]), G_TAG, s, r)
    return d, p_pool[cal], y_pool[cal], p_pool[test], y_pool[test]


def _nine(by):
    return {B: (None if x is None or not x.get("deployed", True) else {k: x[k] for k in S35.A1_KEYS}) for B, x in by.items()}


def test_shot_streams_of_a_redraw_are_1000_and_2000_plus_s_plus_100r(stored, monkeypatch):
    s, r = SEEDS[1], 3
    d, pc, yc, pt, yt = _partition_inputs(stored, s, "bin", r)
    alpha = A1.alpha_from_dev(d)
    o_pri, o_dev, _dp, _dc = A1.compute_orders(d, s, alpha)
    calls = []
    real = np.random.default_rng

    def spy(*args, **kw):
        calls.append(args[0] if args else kw.get("seed"))
        return real(*args, **kw)
    monkeypatch.setattr(np.random, "default_rng", spy)
    raw = S35.analyse_partition(pc, yc, pt, yt, s, r, alpha, o_pri, o_dev)
    aug = S35.augment(raw, pt, yt, s, r, alpha, [0.6, 0.4])
    monkeypatch.setattr(np.random, "default_rng", real)
    assert set(calls) == {1000 + s + 100 * r, 2000 + s + 100 * r}
    assert calls.count(1000 + s + 100 * r) == len(A1.POLICIES)          # a fresh calibration generator per policy
    # the unmodified S8 code with the seed field s + 100 r gives the same values (the dev order is not used by these
    # procedures); the seed field s (the stream of r = 0) gives other values
    dc = dict(d)
    dc.update({"p_exact_cal": pc, "y_cal": yc, "p_exact_test": pt, "y_test": yt, "seed": np.array(s + 100 * r)})
    ref = S8.analyse_seed(dc, procs=S35.PROCS)
    dc0 = dict(dc, seed=np.array(s))
    ref0 = S8.analyse_seed(dc0, procs=S35.PROCS)
    n_dep, n_diff = 0, 0
    for name in S35.PROCS:
        assert _nine(aug[name]["by_budget"]) == ref["procedures"][name]["by_budget"]
        assert raw[name]["n_certified"] == ref["procedures"][name]["n_certified"]
        n_dep += sum(x["deployed"] for x in aug[name]["by_budget"].values())
        n_diff += ref0["procedures"][name]["by_budget"] != ref["procedures"][name]["by_budget"]
    assert n_dep > 0 and n_diff > 0


# ------------------------------------------------------------------------------------- reweighting
def test_reweighted_metrics_hand_case():
    cov, risk = S35.reweighted([6, 4], [3, 2], [1, 1], [0.7, 0.3])
    assert cov == pytest.approx(0.7 * 3 / 6 + 0.3 * 2 / 4) == pytest.approx(0.5)
    assert risk == pytest.approx((0.7 * 1 / 6 + 0.3 * 1 / 4) / 0.5) == pytest.approx(0.38333333333333336)
    assert S35.reweighted([6, 4], [0, 0], [0, 0], [0.7, 0.3]) == (0.0, None)
    assert S35.reweighted([6, 0], [3, 0], [1, 0], [0.7, 0.3]) == (None, None)
    acc = np.array([1, 1, 0, 1, 0, 1, 1, 0, 0, 1], bool)
    pred = np.array([0, 1, 0, 0, 1, 1, 0, 0, 1, 1], np.int8)
    y = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1])
    n, a, e = S35.class_counts(acc, pred, y)       # class 0: accepted rows 0, 1, 3, 5, wrong 1 and 5; class 1: 6, 9, wrong 6
    assert (n, a, e) == ([6, 4], [4, 2], [2, 1])
    cw, rw = S35.reweighted(n, a, e, [0.5, 0.5])
    assert cw == pytest.approx(0.5 * 4 / 6 + 0.5 * 2 / 4) and rw == pytest.approx((0.5 * 2 / 6 + 0.5 * 1 / 4) / cw)


# ------------------------------------------------------------------------------------- summaries on constructed rows
def _r(cov=None, risk=0.05, alpha=0.1, covw=None, riskw=None):
    if cov is None:
        return {"deployed": False}
    covw = cov if covw is None else covw
    riskw = risk if riskw is None else riskw
    return {"deployed": True, "policy": "M256", "lambda": 0.3, "dshot": 0.05, "cal_cov": cov, "cal_cost": 256.0,
            "test_cov": cov, "test_risk": risk, "test_cost": 256.0, "held": risk <= alpha,
            "test_risk_above_alpha": risk > alpha, "test_cov_w": covw, "test_risk_w": riskw,
            "test_risk_w_above_alpha": riskw > alpha}


def _rows(fn, stored_fn, seeds=(0, 1, 2, 3), n_r=3):
    rows = []
    for s in seeds:
        designs = {d: [{"r": r, "c1": 10 + r, "extra_draws": int(r == 1), "n_cal_class1": 10 + r + s,
                        "procedures": {p: {"n_certified": 1, "by_budget": {str(B): fn(d, s, r, p, B) for B in S35.BUDGETS}}
                                       for p in S35.PROCS}} for r in range(n_r)] for d in S35.DESIGNS}
        rows.append({"seed": s, "alpha": 0.1, "designs": designs,
                     "stored_split": {"n_cal_class1": 9 + s,
                                      "procedures": {p: {"n_certified": 1, "by_budget": {str(B): stored_fn(s, p, B)
                                                                                         for B in S35.BUDGETS}}
                                                     for p in S35.PROCS}}})
    return rows


def _base_cov(s, r, p):
    return {"fs_d54": 0.6 + 0.01 * s + 0.001 * r, "bonf_d360": 0.5 + 0.01 * s, "fs_d18": 0.55}[p]


def test_undeployed_coverage_counts_as_zero():
    undep = {("bin", 1, 0), ("bin", 2, 1)}

    def fn(d, s, r, p, B):
        if p == "fs_d54" and B == 256 and (d, s, r) in undep:
            return _r(None)
        return _r(_base_cov(s, r, p), risk=0.2 if (p == "bonf_d360" and s == 0) else 0.05)

    def st(s, p, B):
        if p == "fs_d54" and B == 256 and s == 3:
            return _r(None)
        return _r(_base_cov(s, 0, p))
    rows = _rows(fn, st)
    sm = S35.summarise(rows, TAG)
    b = sm["designs"]["bin"]["by_budget"]["256"]
    cov54 = {s: [0.0 if ("bin", s, r) in undep else _base_cov(s, r, "fs_d54") for r in range(3)] for s in range(4)}
    i1 = b["item1_r0"]["procedures"]["fs_d54"]
    assert i1["deployed_seeds"] == 3 and i1["undeployed_seeds"] == [1]
    assert i1["test_cov_all_seeds_undeployed_as_0"]["mean"] == pytest.approx(np.mean([cov54[s][0] for s in range(4)]))
    assert i1["test_cov_all_seeds_undeployed_as_0"]["n"] == 4
    assert i1["reweighted"]["test_cov_all_seeds_undeployed_as_0"]["mean"] == pytest.approx(i1["test_cov_all_seeds_undeployed_as_0"]["mean"])
    gain = [cov54[s][0] - _base_cov(s, 0, "bonf_d360") for s in range(4)]
    g = b["item1_r0"]["paired_minus_bonf_d360"]["fs_d54"]["raw"]
    assert g["n"] == 4 and g["mean"] == pytest.approx(np.mean(gain))
    sd = np.std(gain, ddof=1)
    from scipy import stats
    h = stats.t.ppf(0.975, 3) * sd / 2
    assert g["ci95_t"] == [pytest.approx(np.mean(gain) - h), pytest.approx(np.mean(gain) + h)]
    assert b["item1_r0"]["procedures"]["bonf_d360"]["n_test_risk_above_alpha"] == 1
    assert b["item1_r0"]["procedures"]["bonf_d360"]["seeds_test_risk_above_alpha"] == [0]
    i2 = b["item2_redraw_average"]["procedures"]["fs_d54"]
    avg = [np.mean(cov54[s]) for s in range(4)]
    stv = [0.6, 0.61, 0.62, 0.0]
    assert i2["seed_mean_of_redraw_average"]["mean"] == pytest.approx(np.mean(avg))
    assert i2["difference_redraw_average_minus_stored"]["mean"] == pytest.approx(np.mean(np.subtract(avg, stv)))
    assert i2["difference_redraw_average_minus_stored"]["n"] == 4
    ga = b["item2_redraw_average"]["gain_minus_bonf_d360"]["fs_d54"]
    g_avg = [np.mean([cov54[s][r] - _base_cov(s, r, "bonf_d360") for r in range(3)]) for s in range(4)]
    g_st = [stv[s] - _base_cov(s, 0, "bonf_d360") for s in range(4)]
    assert ga["difference_redraw_average_minus_stored"]["mean"] == pytest.approx(np.mean(np.subtract(g_avg, g_st)))
    i3 = b["item3_redraw_range_and_counts"]["procedures"]["fs_d54"]
    means = [np.mean([cov54[s][r] for s in range(4)]) for r in range(3)]
    assert i3["redraw_mean_test_cov"]["by_redraw"] == pytest.approx(means)
    assert i3["redraw_mean_test_cov"]["min"] == pytest.approx(min(means)) and i3["redraw_mean_test_cov"]["max"] == pytest.approx(max(means))
    assert i3["n_cases"] == 12 and i3["n_undeployed"] == 2 and i3["n_test_risk_above_alpha"] == 0
    assert b["item3_redraw_range_and_counts"]["procedures"]["bonf_d360"]["n_test_risk_above_alpha"] == 3   # seed 0, 3 re-draws
    assert b["item3_redraw_range_and_counts"]["procedures"]["bonf_d360"]["n_test_risk_above_alpha_reweighted"] == 3
    # the srs design has no undeployed case
    assert sm["designs"]["srs"]["by_budget"]["256"]["item3_redraw_range_and_counts"]["procedures"]["fs_d54"]["n_undeployed"] == 0
    i4 = sm["designs"]["bin"]["item4_calibration_class1_count"]
    assert (i4["min"], i4["max"], i4["n_cases"]) == (10, 15, 12)
    assert i4["extra_binomial_draws_total"] == 4 and i4["cases_with_extra_draws"] == 4
    assert i4["stored_split_n_cal_class1"] == {"min": 9, "max": 12}
    assert "extra_binomial_draws_total" not in sm["designs"]["srs"]["item4_calibration_class1_count"]


def _q3_rows(kind="ok"):
    def fn(d, s, r, p, B):
        if d == "srs":
            return _r(None)                                            # the srs design never enters Q3
        if kind == "i" and p == "fs_d54" and B == 64 and s == 2 and r == 0:
            return _r(None)
        if p == "fs_d54":
            return _r(0.6 + 0.01 * s + 0.002 * r)
        if p == "bonf_d360":
            if kind == "ii":
                return _r(0.6 + 0.01 * s + 0.002 * r - (0.01 if s % 2 == 0 else -0.012))
            return _r(0.5 + 0.013 * s)
        return _r(0.55)

    shift = {"ok": -0.005, "i": -0.005, "ii": -0.005, "iii_pos": -0.011, "iii_neg": 0.011, "iii_edge": 0.009}[kind]

    def st(s, p, B):
        if p == "fs_d54":
            return _r(0.6 + 0.01 * s + 0.002 + shift)                  # the mean over r = 0, 1, 2 of 0.002 r is 0.002
        return _r(0.5)
    return _rows(fn, st, seeds=(0, 1, 2, 3, 4))


@pytest.mark.parametrize("kind,expect", [("ok", (True, True, True)), ("i", (False, True, True)),
                                         ("ii", (True, False, True)), ("iii_pos", (True, True, False)),
                                         ("iii_neg", (True, True, False)), ("iii_edge", (True, True, True))])
def test_q3_booleans_on_constructed_inputs(kind, expect):
    q = S35.summarise(_q3_rows(kind), "mg_ts")["q3"]
    got = (q["i_fs_d54_deploys_every_seed_at_every_budget_r0"]["holds"],
           q["ii_r0_B256_fs_d54_minus_bonf_d360_interval_above_0"]["holds"],
           q["iii_B256_fs_d54_abs_mean_redraw_average_minus_stored_at_most_0.01"]["holds"])
    assert got == expect and q["holds"] == all(expect)
    assert q["applies_to_reading_rule"] is True and q["design"] == "bin" and q["n_seeds"] == 5
    iii = q["iii_B256_fs_d54_abs_mean_redraw_average_minus_stored_at_most_0.01"]
    assert iii["mean_difference"] == pytest.approx({"ok": 0.005, "i": 0.005, "ii": 0.005, "iii_pos": 0.011,
                                                    "iii_neg": -0.011, "iii_edge": -0.009}[kind])
    ii = q["ii_r0_B256_fs_d54_minus_bonf_d360_interval_above_0"]
    if kind == "ii":
        assert ii["ci95_t"][0] <= 0 <= ii["ci95_t"][1]
    else:
        assert ii["ci95_t"][0] > 0
    dep = q["i_fs_d54_deploys_every_seed_at_every_budget_r0"]["deployed_seeds_by_budget"]
    assert dep == {str(B): (4 if (kind == "i" and B == 64) else 5) for B in S35.BUDGETS}
    assert S35.summarise(_q3_rows(kind), "sb_ts_cf")["q3"]["applies_to_reading_rule"] is False


def test_q3_ii_needs_an_interval():
    rows = _q3_rows("ok")[:1]                                          # one seed: no interval, (ii) does not hold
    q = S35.summarise(rows, "q12_ts")["q3"]
    assert q["ii_r0_B256_fs_d54_minus_bonf_d360_interval_above_0"]["ci95_t"] is None
    assert q["ii_r0_B256_fs_d54_minus_bonf_d360_interval_above_0"]["holds"] is False and q["holds"] is False


# ------------------------------------------------------------------------------------- regression helpers
def test_compare_procedures_detects_a_perturbed_value(stored):
    s = SEEDS[0]
    d = _load(stored, s)
    st = {r_["seed"]: r_ for r_ in json.loads((stored / f"cc_s8_fs_levels_{TAG}.json").read_text())["per_seed"]}[s]
    alpha = A1.alpha_from_dev(d)
    o_pri, o_dev, _dp, _dc = A1.compute_orders(d, s, alpha)
    raw = S35.analyse_partition(d["p_exact_cal"], d["y_cal"], d["p_exact_test"], d["y_test"], s, 0, alpha, o_pri, o_dev)
    assert S35.compare_procedures(raw, st["procedures"], check_level=True) == []
    B = next(str(B) for B in S35.BUDGETS if raw["fs_d54"]["by_budget"][str(B)] is not None)
    for key, delta in (("test_cov", 1e-15), ("test_risk", 1e-15), ("cal_cost", 1.0), ("lambda", 1e-4)):
        bad = json.loads(json.dumps(raw, default=float))
        x = bad["fs_d54"]["by_budget"][B]
        if x[key] is None:
            continue
        x[key] = x[key] + (delta if x[key] < 1 or key == "cal_cost" else -delta)
        assert S35.compare_procedures(bad, st["procedures"])
    bad = json.loads(json.dumps(raw, default=float))
    bad["bonf_d360"]["n_certified"] += 1
    assert any("n_certified" in m for m in S35.compare_procedures(bad, st["procedures"]))
    bad = json.loads(json.dumps(raw, default=float))
    bad["fs_d18"]["chain_prefix_len"][A1.CHAIN_LABELS[0]] += 1
    assert any("chain_prefix_len" in m for m in S35.compare_procedures(bad, st["procedures"]))
    bad = json.loads(json.dumps(raw, default=float))
    bad["fs_d54"]["by_budget"][B] = None
    assert any("deployed" in m for m in S35.compare_procedures(bad, st["procedures"]))


# ------------------------------------------------------------------------------------- end to end
def test_end_to_end_values_equal_an_independent_recomputation(full, stored):
    od, blob = full
    assert set(blob) == {"config", "provenance", "regression", "summary", "per_seed", "partial"}
    assert blob["partial"] is False and blob["config"]["partial"] is False and blob["summary"]["partial"] is False
    pv = blob["provenance"]
    assert pv["plan_sha256"] == pv["plan_sha256_embedded"] == S35.PLAN_SHA256
    assert pv["frozen_modules"]["all_equal_D21_before_and_after"] is True
    assert set(pv["dumps_sha256"]) == {f"cc_{TAG}_seed{s}.npz" for s in SEEDS}
    assert pv["non_finite_values_converted_to_null"] == 0 and pv["script_sha256"] == S17.sha256_file(SCRIPTS / "cc_s35_resplit.py")
    assert blob["regression"]["1_stored_split_equals_stored_S8"]["pass"] is True
    assert blob["regression"]["2_r0_partitions_equal_unmodified_S8_analyse_seed"]["pass"] is True
    assert blob["config"]["tag_index_g"] == G_TAG and blob["config"]["n_redraws"] == 10
    st8 = {r_["seed"]: r_ for r_ in json.loads((stored / f"cc_s8_fs_levels_{TAG}.json").read_text())["per_seed"]}
    n_dep = 0
    for row in blob["per_seed"]:
        s = row["seed"]
        d = _load(stored, s)
        y_pool = np.concatenate([d["y_cal"], d["y_test"]]).astype(int)
        assert (row["N_p"], row["N_1"], row["n_cal"]) == (len(y_pool), int(y_pool.sum()), N[1])
        assert row["pool_class_share"]["1"] == pytest.approx(y_pool.mean())
        for name in S35.PROCS:                                         # the stored split is the stored S8 file
            assert _nine(row["stored_split"]["procedures"][name]["by_budget"]) == st8[s]["procedures"][name]["by_budget"]
        for design in S35.DESIGNS:
            assert len(row["designs"][design]) == 10
            for r, rec in enumerate(row["designs"][design]):
                assert rec["r"] == r and rec["streams"] == {"cal": 1000 + s + 100 * r, "test": 2000 + s + 100 * r}
                if design == "bin":
                    c1, extra, cal, test = _indep_bin(y_pool, N[1], G_TAG, s, r)
                    assert (rec["c1"], rec["extra_draws"], rec["n_cal_class1"]) == (c1, extra, c1)
                else:
                    cal, test = _indep_srs(len(y_pool), N[1], G_TAG, s, r)
                    assert rec["n_cal_class1"] == int(y_pool[cal].sum())
                assert rec["n_test_class"] == [int((y_pool[test] == c).sum()) for c in (0, 1)]
                for name in S35.PROCS:
                    for B, x in rec["procedures"][name]["by_budget"].items():
                        if not x["deployed"]:
                            continue
                        n_dep += 1
                        assert x["test_n_class"] == rec["n_test_class"]
                        cw, rw = S35.reweighted(x["test_n_class"], x["test_accepted_class"], x["test_errors_class"],
                                                [1 - y_pool.mean(), y_pool.mean()])
                        assert x["test_cov_w"] == pytest.approx(cw, abs=1e-15)
                        assert x["test_risk_above_alpha"] == (x["test_risk"] is not None and x["test_risk"] > row["alpha"])
                        assert sum(x["test_accepted_class"]) == round(x["test_cov"] * len(test))
                if (design, r) in (("bin", 0), ("srs", 0), ("bin", 4), ("srs", 9)):
                    # independent: the unmodified S8 code on the independently drawn split with the seed field s + 100 r
                    p_pool = np.concatenate([d["p_exact_cal"], d["p_exact_test"]])
                    yy = np.concatenate([d["y_cal"], d["y_test"]])
                    dc = dict(d)
                    dc.update({"p_exact_cal": p_pool[cal], "y_cal": yy[cal], "p_exact_test": p_pool[test],
                               "y_test": yy[test], "seed": np.array(s + 100 * r)})
                    ref = S8.analyse_seed(dc, procs=S35.PROCS)
                    for name in S35.PROCS:
                        assert _nine(rec["procedures"][name]["by_budget"]) == ref["procedures"][name]["by_budget"]
                        assert rec["procedures"][name]["n_certified"] == ref["procedures"][name]["n_certified"]
    assert n_dep > 0
    # summary values from the per-seed rows
    sm = blob["summary"]
    for design in S35.DESIGNS:
        b = sm["designs"][design]["by_budget"]["256"]
        rows = blob["per_seed"]
        covs = [S35.cov0(rw_["designs"][design][0]["procedures"]["fs_d54"]["by_budget"]["256"]) for rw_ in rows]
        assert b["item1_r0"]["procedures"]["fs_d54"]["test_cov_all_seeds_undeployed_as_0"]["mean"] == \
            pytest.approx(np.mean(covs), abs=1e-15)
        avg = [np.mean([S35.cov0(rw_["designs"][design][r]["procedures"]["fs_d54"]["by_budget"]["256"]) for r in range(10)])
               for rw_ in rows]
        stx = [st8[rw_["seed"]]["procedures"]["fs_d54"]["by_budget"]["256"] for rw_ in rows]
        stc = [0.0 if x is None else x["test_cov"] for x in stx]                 # stored, undeployed as 0
        dd = b["item2_redraw_average"]["procedures"]["fs_d54"]["difference_redraw_average_minus_stored"]
        assert dd["mean"] == pytest.approx(np.mean(np.subtract(avg, stc)), abs=1e-15)
        c = [rec["n_cal_class1"] for rw_ in rows for rec in rw_["designs"][design]]
        assert (sm["designs"][design]["item4_calibration_class1_count"]["min"],
                sm["designs"][design]["item4_calibration_class1_count"]["max"]) == (min(c), max(c))
    q3 = sm["q3"]
    assert q3["applies_to_reading_rule"] is True and isinstance(q3["holds"], bool) and q3["n_seeds"] == len(SEEDS)
    log = (od / f"log_s35_resplit_{TAG}.txt").read_text(encoding="utf-8")
    assert log.startswith(f"S35a [{TAG}]") and "PASS regression (1)" in log and "PASS regression (2)" in log
    assert "wrote" in log and all(f"seed {s:>2}:" in log for s in SEEDS) and "Q3 (bin" in log


def test_refuses_existing_output_or_log(full, stored, tmp_path):
    od, _blob = full
    outp = od / f"cc_s35_resplit_{TAG}.json"
    b1 = outp.read_bytes()
    with pytest.raises(SystemExit, match="REFUSED: output .* already exists"):
        _run(stored, od)
    assert outp.read_bytes() == b1
    od2 = tmp_path / "o2"
    od2.mkdir()
    (od2 / f"log_s35_resplit_{TAG}_x1.txt").write_text("earlier run\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="REFUSED: log .* already exists"):
        _run(stored, od2, "--label", "x1")
    assert not (od2 / f"cc_s35_resplit_{TAG}_x1.json").exists()


def test_partial_seed_subset_in_a_worker_pool_equals_the_full_run(full, stored, tmp_path):
    _od, blob = full
    od = tmp_path / "smoke"
    assert _run(stored, od, "--seeds", str(SEEDS[1]), "--label", "smoke", workers="2") == 0
    part = _strict(od / f"cc_s35_resplit_{TAG}_smoke.json")
    assert part["partial"] is True and part["config"]["partial"] is True and part["summary"]["partial"] is True
    assert part["config"]["seeds"] == [SEEDS[1]] and part["summary"]["n_seeds"] == 1
    assert part["per_seed"] == [r_ for r_ in blob["per_seed"] if r_["seed"] == SEEDS[1]]
    assert (od / f"log_s35_resplit_{TAG}_smoke.txt").exists()


@pytest.mark.parametrize("extra,msg", [(("--seeds", "0"), "only together with --label"),
                                       (("--label", "a_b"), "letters and digits"),
                                       (("--label", "x", "--seeds", "0,7"), "must be distinct seeds of the plan"),
                                       (("--label", "x", "--seeds", "0,0"), "must be distinct seeds of the plan")])
def test_argument_refusals(stored, tmp_path, extra, msg):
    with pytest.raises(SystemExit, match=msg):
        _run(stored, tmp_path / "o", *extra)
    assert not (tmp_path / "o").exists()
    with pytest.raises(SystemExit, match="1 to 4 worker"):
        _run(stored, tmp_path / "o", workers="5")


def test_plan_hash_refusal(stored, tmp_path, monkeypatch):
    monkeypatch.setattr(S35, "PLAN_SHA256", "0" * 64)
    with pytest.raises(SystemExit, match="REFUSED: plan file SHA-256"):
        _run(stored, tmp_path / "o")
    assert not (tmp_path / "o").exists()


def test_regression_1_stops_on_a_perturbed_stored_value(stored, tmp_path):
    rd = tmp_path / "res"
    shutil.copytree(stored, rd)
    f = rd / f"cc_s8_fs_levels_{TAG}.json"
    b = json.loads(f.read_text())
    by = b["per_seed"][0]["procedures"]["bonf_d360"]["by_budget"]
    B = next(k for k, v in by.items() if v is not None)
    by[B]["test_cov"] += 1e-15 if by[B]["test_cov"] < 1 else -1e-15
    f.write_text(json.dumps(b), encoding="utf-8")
    od = tmp_path / "out"
    with pytest.raises(SystemExit, match=r"REGRESSION \(1\) FAILED seed 0"):
        _run(rd, od)
    assert not (od / f"cc_s35_resplit_{TAG}.json").exists()
    assert "ABORTED" in (od / f"log_s35_resplit_{TAG}.txt").read_text(encoding="utf-8")


def test_regression_2_stops_when_the_S8_reference_differs(stored, tmp_path, monkeypatch):
    real = S8.analyse_seed

    def perturbed(d, procs=tuple(S8.PROCEDURES), stored_row=None):
        row = real(d, procs, stored_row)
        for name in procs:
            for x in row["procedures"][name]["by_budget"].values():
                if x is not None:
                    x["test_cost"] = x["test_cost"] + 1.0
                    return row
        return row
    monkeypatch.setattr(S8, "analyse_seed", perturbed)
    od = tmp_path / "out"
    with pytest.raises(SystemExit, match=r"REGRESSION \(2\) FAILED seed 0 design bin"):
        _run(stored, od)
    assert not (od / f"cc_s35_resplit_{TAG}.json").exists()


# ------------------------------------------------------------------------------------- runner
def test_runner_calls_main_per_tag_in_order_and_stops_at_the_first_failure(monkeypatch):
    calls = []
    fake = types.ModuleType("fake_s35_analysis")

    def fake_main(argv=None):
        calls.append(list(argv))
        tag = argv[argv.index("--tag") + 1]
        if tag == "mg_ts":
            raise SystemExit("REGRESSION FAILED (fake)")
        return 2 if tag == "sb_ts_cf" else 0
    fake.main = fake_main
    monkeypatch.setitem(sys.modules, "fake_s35_analysis", fake)
    monkeypatch.setitem(RUN.MODULES, "resplit", "fake_s35_analysis")
    assert RUN.main(["--analysis", "resplit", "--tags", "q12_ts", "sb_ts", "--workers", "4", "--out-dir", "D"]) == 0
    assert calls == [["--tag", "q12_ts", "--workers", "4", "--out-dir", "D"], ["--tag", "sb_ts", "--workers", "4", "--out-dir", "D"]]
    calls.clear()
    with pytest.raises(SystemExit, match="fake"):
        RUN.main(["--analysis", "resplit", "--tags", "q12_ts", "mg_ts", "sb_ts", "--workers", "2"])
    assert [c[1] for c in calls] == ["q12_ts", "mg_ts"] and calls[0] == ["--tag", "q12_ts", "--workers", "2"]
    calls.clear()
    with pytest.raises(SystemExit, match="returned 2"):
        RUN.main(["--analysis", "resplit", "--tags", "sb_ts_cf,q12_ts"])
    assert [c[1] for c in calls] == ["sb_ts_cf"]
    for bad in (["--analysis", "resplit", "--tags", "xx"], ["--analysis", "resplit", "--tags", "q12_ts", "--workers", "5"],
                ["--analysis", "resplit", "--tags", "q12_ts", "q12_ts"]):
        with pytest.raises(SystemExit):
            RUN.main(bad)
    monkeypatch.setattr(RUN, "PLAN_SHA256", "0" * 64)
    with pytest.raises(SystemExit, match="plan SHA-256"):
        RUN.main(["--analysis", "resplit", "--tags", "q12_ts"])
    assert RUN.MODULES["design"] == "cc_s35_design_validity"


def test_import_changes_no_frozen_file_and_constants():
    before = {n: S17.sha256_file(SCRIPTS / n) for n in S17.FROZEN_EXPECTED}
    assert before == S17.FROZEN_EXPECTED
    code = "import sys; sys.path.insert(0, %r); import cc_s35_resplit, run_s35" % str(SCRIPTS)
    subprocess.run([sys.executable, "-c", code], check=True, cwd=str(ROOT))
    assert {n: S17.sha256_file(SCRIPTS / n) for n in S17.FROZEN_EXPECTED} == before
    assert S35.PLAN_SHA256 == RUN.PLAN_SHA256 == "d88054db3e48eaf125fe7657fc617a39647fe20c15646b1da41fa5b1686b855f"
    assert S17.sha256_file(ROOT / S35.PLAN_REL) == S35.PLAN_SHA256
    assert S35.TAG_INDEX == {"q12_ts": 0, "sb_ts": 1, "mg_ts": 2, "q12_ts_cf": 3, "sb_ts_cf": 4}
    assert S35.DESIGN_KEY == {"bin": 35001, "srs": 35002} and S35.N_REDRAWS == 10 and S35.STREAM_STEP == 100
    assert S35.PROCS == ("fs_d54", "bonf_d360", "fs_d18") and S35.BUDGETS == [64, 128, 256, 512, 1024]
    assert S35.TAG_SEEDS["mg_ts"] == list(range(20)) and S35.TAG_SEEDS["sb_ts_cf"] == list(range(20, 40))
