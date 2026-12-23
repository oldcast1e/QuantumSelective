# -*- coding: utf-8 -*-
"""Tests for scripts/20_analysis/cc_s26_early_deferral_family.py (S26, plan v14c section 2).

Synthetic dumps and stored files built by the project's own S6 / S8 / S11 / S20 / S21 functions only (no real result file is read):
  * ED: same record as the ladder (A1.ladder_sim == E2.ladder_sim); on all 60 configurations the ED acceptance set is a subset of the
    ladder's, with the same labels and never more shots per input (and the check stops on a violation); the ED chain counts equal a
    hand recomputation
  * the 21-chain deployment reproduces A1.select_and_deploy exactly when the ED chains are marked uncertified, at delta/54 and at
    delta/63 (random certification masks and real p-values); tie rule: ladder before ED, fixed before both, inside a policy the
    smaller delta_shot then the smaller lambda; ED deployed when strictly larger; test decisions of ED use decide_C
  * reading rules of plan 2.1 and 2.2 (all branches, boundary values), budget cell against a hand example, nested comparison
  * end to end for both modes: output once, refusal to overwrite, --checks-only writes nothing, the result equals an independent
    recomputation, a tampered stored value aborts without output, the worker pool equals inline, plan-hash and frozen-hash refusal,
    a tag registered by a runner (third dataset), importing changes no frozen file
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts" / "20_analysis"
sys.path.insert(0, str(SCRIPTS))

import cc_a1_fixed_sequence as A1  # noqa: E402
import cc_e2_heterogeneity as E2  # noqa: E402
import cc_s6_early_deferral as S6  # noqa: E402
import cc_s8_fs_levels as S8  # noqa: E402
import cc_s11_fine_fixed as S11  # noqa: E402
import cc_s17_frontier_gap as S17  # noqa: E402
import cc_s20_cal_selected_comparator as S20  # noqa: E402
import cc_s21_fixed_only_grid as S21  # noqa: E402
import cc_s23_sequential_baselines as S23  # noqa: E402
import cc_s26_early_deferral_family as S26  # noqa: E402

SEEDS = [0, 1, 2]
N = (300, 1500, 800)                       # dev, cal, test sizes of the synthetic dumps


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _dump(path: Path, s: int):
    rng = np.random.default_rng(900 + s)
    arrays = {"seed": np.array(s)}
    for name, m in zip(("dev", "cal", "test"), N):
        q = np.where(rng.random(m) < 0.5, rng.beta(0.12, 0.12, m), rng.uniform(0.2, 0.8, m)).clip(1e-6, 1 - 1e-6)
        arrays[f"p_exact_{name}"] = np.stack([1 - q, q], 1)
        arrays[f"y_{name}"] = (rng.random(m) < q).astype(np.int8)
    np.savez(path, **arrays)


def _write(path: Path, rows):
    path.write_text(json.dumps({"per_seed": rows}, default=float), encoding="utf-8")


def _make_inputs(root: Path, tag: str, seeds):
    rd = root / f"res_{tag}"
    inst = rd / "instances"
    inst.mkdir(parents=True)
    s6_rows, s11_rows, s20_rows, s8_rows, s21_rows = [], [], [], [], []
    for s in seeds:
        f = inst / f"cc_{tag}_seed{s}.npz"
        _dump(f, s)
        with np.load(f) as d:
            s6_rows.append(S6.analyse_seed(d))
            r11 = S11.analyse_seed(d)
            s11_rows.append(r11)
            s20_rows.append({"seed": s, **S20.cal_selected_row(r11)})
            s8_rows.append(S8.analyse_seed(d, procs=("fs_d54",)))
        s21_rows.append(S21.seed_task({"tag": tag, "h": "-", "seed": s, "dump": str(f), "fixed_only": True}))
    _write(rd / f"cc_s6_early_deferral_{tag}.json", s6_rows)
    _write(rd / f"cc_s11_fine_fixed_{tag}.json", s11_rows)
    _write(rd / f"cc_s20_cal_selected_{tag}.json", s20_rows)
    _write(rd / f"cc_s8_fs_levels_{tag}.json", s8_rows)
    _write(rd / f"cc_s21_fixed_only_grid_{tag}.json", s21_rows)
    return rd


@pytest.fixture(scope="module")
def stored(tmp_path_factory):
    return _make_inputs(tmp_path_factory.mktemp("s26"), "sb_ts", SEEDS)


@pytest.fixture(autouse=True)
def small_plan(monkeypatch):
    monkeypatch.setitem(S26.TAG_SEEDS, "sb_ts", SEEDS)
    monkeypatch.setitem(S26.TAG_SEEDS, "q12_ts", SEEDS)


def _run(rd, od, mode, *extra, tag="sb_ts", workers="1"):
    return S26.main(["--tag", tag, "--mode", mode, "--results-dir", str(rd), "--out-dir", str(od), "--workers", workers,
                     "--min-free-gb", "0", *extra])


def _copy(src, tmp_path, name="res"):
    rd = tmp_path / name
    shutil.copytree(src, rd)
    return rd


def _synth_p(n, seed):
    rng = np.random.default_rng(seed)
    q = np.where(rng.random(n) < 0.5, rng.beta(0.12, 0.12, n), rng.uniform(0.2, 0.8, n)).clip(1e-6, 1 - 1e-6)
    return np.stack([1 - q, q], 1), (rng.random(n) < q).astype(int)


# ----------------------------------------------------------------------------------- constants and ED
def test_constants_define_21_chains_and_the_delta_over_63_level():
    assert S26.N_CHAINS7 == 21 and 3 * S26.N_CHAINS7 == S26.EXT_DIVISOR == 63 and S26.JOINT_DIVISOR == 54
    assert S26.POLICIES7 == ["M64", "M128", "M256", "M512", "M1024", "ladder", "ED"]
    assert S26.LEVEL_EXT == A1.DELTA_FWER / 63 and S26.LEVEL_JOINT == A1.DELTA_FWER / 54
    assert S26.CHAIN_LABELS7[:18] == list(A1.CHAIN_LABELS) and S26.CHAIN_LABELS7[18:] == [
        f"ED|dshot={d}" for d in A1.DSHOT_GRID]
    assert S26.PLAN_SHA256 == "56aaf207794b11a4ca6eb741ac50b5af1897f051fe9080a2eb397831c055de4b"
    assert _sha(ROOT / S26.PLAN_REL) == S26.PLAN_SHA256


def test_ed_uses_the_ladders_shot_record():
    p, _ = _synth_p(400, 3)
    ta = A1.ladder_sim(p, np.random.default_rng(1005))
    te = E2.ladder_sim(p, np.random.default_rng(1005))
    assert all(np.array_equal(a, b) for a, b in zip(ta, te))


def test_ed_acceptance_subset_labels_and_shots_on_all_60_configurations():
    for seed in (1, 2):
        p, _ = _synth_p(1200, 10 + seed)
        traj = A1.ladder_sim(p, np.random.default_rng(1000 + seed))
        n_cfg, n_bad = S26.ed_vs_ladder_property(traj)
        assert (n_cfg, n_bad) == (60, 0)
        strict_shots = strict_acc = 0                                   # the property is not vacuous
        for dsh in A1.DSHOT_GRID:
            for lam in A1.LAMBDA_GRID:
                a_l, _, s_l = A1.ladder_decide(traj, lam, dsh)
                a_e, _, s_e = S6.decide_C(traj, lam, dsh)
                strict_shots += int((s_e < s_l).any())
                strict_acc += int((a_e.sum() < a_l.sum()))
        assert strict_shots > 0 and strict_acc >= 0


def test_ed_property_check_detects_a_violation(monkeypatch):
    p, _ = _synth_p(600, 5)
    traj = A1.ladder_sim(p, np.random.default_rng(7))
    real = S6.decide_C

    def bad_more_shots(tr, lam, dsh):
        a, pr, s = real(tr, lam, dsh)
        return a, pr, s + 1.0

    def bad_extra_accept(tr, lam, dsh):
        a, pr, s = real(tr, lam, dsh)
        return np.ones_like(a), pr, s

    def bad_label(tr, lam, dsh):
        a, pr, s = real(tr, lam, dsh)
        return a, (1 - pr).astype(np.int8), s

    for bad in (bad_more_shots, bad_extra_accept, bad_label):
        monkeypatch.setattr(S6, "decide_C", bad)
        n_cfg, n_bad = S26.ed_vs_ladder_property(traj)
        assert n_cfg == 60 and n_bad > 0


def test_ed_chain_counts_equal_a_hand_recomputation():
    p, y = _synth_p(900, 21)
    m, k, cost, traj = S26.ed_chain_counts(p, y, 1000, 4)
    ref = E2.ladder_sim(p, np.random.default_rng(1004))
    assert all(np.array_equal(a, b) for a, b in zip(traj, ref))
    for j, dsh in enumerate(A1.DSHOT_GRID):
        for h, lam in enumerate(A1.LAMBDA_GRID):
            a, pred, sh = S6.decide_C(ref, float(lam), float(dsh))
            assert m[j, h] == a.sum() and k[j, h] == int(((pred != y) & a).sum()) and cost[j, h] == sh.mean()


# ----------------------------------------------------------------------------------- the 7-policy deployment
def _grid_arrays(rng):
    """Random counts and costs for 21 chains: fixed chains cost M, the ladder and ED chains a random mean shot count."""
    m = rng.integers(0, 1400, size=(21, 20))
    cost = np.zeros((21, 20))
    for c in range(21):
        pol = S26.POLICIES7[c // 3]
        cost[c] = float(pol[1:]) if pol.startswith("M") else rng.uniform(70, 1100, 20)
    return m, cost


def test_new_deploy_equals_A1_when_ED_chains_are_uncertified_random_masks():
    pt, yt = _synth_p(200, 31)
    rng = np.random.default_rng(32)
    for trial in range(12):
        m21, cost21 = _grid_arrays(rng)
        cert18 = rng.random((18, 20)) < 0.25
        masked = np.zeros((21, 20), bool)
        masked[:18] = cert18
        c_new, by_new, ties = S26.select_and_deploy7(masked, m21, 1500, cost21, pt, yt, 3, 0.07)
        c_a1, by_a1 = A1.select_and_deploy(cert18, m21[:18], 1500, cost21[:18], pt, yt, 3, 0.07)
        assert c_new == c_a1 and by_new == by_a1
        assert set(ties) == set(by_new) and all((ties[B] is None) == (by_new[B] is None) for B in by_new)


@pytest.mark.parametrize("div", [54, 63])
def test_new_deploy_equals_A1_on_real_pvalues_at_both_levels(div):
    p_cal, y_cal = _synth_p(1500, 41)
    p_test, y_test = _synth_p(800, 42)
    alpha = 0.06
    acc, err, cost18 = A1.config_decisions(p_cal, y_cal, A1.SEED_CAL, 2)
    m18, k18 = acc.sum(-1), err.sum(-1)
    p18 = A1.binom_pvalues(k18, m18, alpha)
    m_ed, k_ed, cost_ed, _ = S26.ed_chain_counts(p_cal, y_cal, A1.SEED_CAL, 2)
    m21 = np.concatenate([m18, m_ed])
    cost21 = np.concatenate([cost18, cost_ed])
    order18 = A1.primary_order(A1.LAMBDA_GRID)
    cert18 = A1.fixed_sequence_reject(p18, order18, A1.DELTA_FWER / div)
    assert cert18.any()
    masked = np.zeros((21, 20), bool)
    masked[:18] = cert18
    c_new, by_new, _ = S26.select_and_deploy7(masked, m21, len(y_cal), cost21, p_test, y_test, 2, alpha)
    c_a1, by_a1 = A1.select_and_deploy(cert18, m18, len(y_cal), cost18, p_test, y_test, 2, alpha)
    assert c_new == c_a1 and by_new == by_a1 and any(v is not None for v in by_new.values())


def test_tie_rule_ladder_before_ED_and_fixed_before_both():
    pt, yt = _synth_p(300, 51)
    m = np.zeros((21, 20), dtype=int)
    cost = np.full((21, 20), 100.0)
    cert = np.zeros((21, 20), bool)
    lad, ed0, ed1 = 15, 18, 19                         # chains: ladder dshot 0.01, ED dshot 0.01, ED dshot 0.05
    cert[lad, 5] = cert[ed0, 5] = True
    m[lad, 5] = m[ed0, 5] = 900                        # equal calibration coverage
    _, by, ties = S26.select_and_deploy7(cert, m, 1500, cost, pt, yt, 0, 0.1)
    assert all(by[str(B)]["policy"] == "ladder" for B in A1.BUDGETS if by[str(B)] is not None)
    assert by["128"]["policy"] == "ladder" and by["64"] is None and by["1024"]["policy"] == "ladder"
    assert ties["256"] == {"n_tied": 2, "tied_policies": ["ladder", "ED"]}
    m[ed0, 5] = 901                                    # ED strictly larger: ED is deployed
    _, by, ties = S26.select_and_deploy7(cert, m, 1500, cost, pt, yt, 0, 0.1)
    assert by["256"]["policy"] == "ED" and by["256"]["cal_cov"] == 901 / 1500 and ties["256"]["n_tied"] == 1
    m[ed0, 5] = 900
    cert[2 * 3, 7] = True                              # M256 chain 6 (dshot 0.01), same coverage: fixed before ladder and ED
    m[6, 7] = 900
    cost[6, 7] = 100.0
    _, by, ties = S26.select_and_deploy7(cert, m, 1500, cost, pt, yt, 0, 0.1)
    assert by["256"]["policy"] == "M256" and ties["256"]["tied_policies"] == ["M256", "ladder", "ED"]
    # inside ED: a smaller delta_shot chain precedes a larger one at equal coverage, then a smaller lambda
    cert[:] = False
    cert[ed1, 3] = cert[ed0, 9] = cert[ed0, 4] = True
    m[:] = 0
    m[ed1, 3] = m[ed0, 9] = m[ed0, 4] = 700
    _, by, _ = S26.select_and_deploy7(cert, m, 1500, cost, pt, yt, 0, 0.1)
    assert (by["256"]["dshot"], by["256"]["lambda"]) == (0.01, float(A1.LAMBDA_GRID[4]))
    # the budget filter uses cost <= B + 1e-9
    cost[ed0, 4] = 256.0 + 5e-10
    _, by, _ = S26.select_and_deploy7(cert, m, 1500, cost, pt, yt, 0, 0.1)
    assert by["256"]["lambda"] == float(A1.LAMBDA_GRID[4]) and by["128"]["lambda"] == float(A1.LAMBDA_GRID[9])
    cost[ed0, 4] = 256.0 + 5e-9
    _, by, _ = S26.select_and_deploy7(cert, m, 1500, cost, pt, yt, 0, 0.1)
    assert by["256"]["lambda"] == float(A1.LAMBDA_GRID[9])


def test_ED_test_decisions_are_decide_C_on_the_test_record():
    pt, yt = _synth_p(500, 61)
    cert = np.zeros((21, 20), bool)
    cert[19, 6] = True
    m = np.zeros((21, 20), dtype=int)
    m[19, 6] = 800
    cost = np.full((21, 20), 90.0)
    _, by, _ = S26.select_and_deploy7(cert, m, 1500, cost, pt, yt, 5, 0.2)
    e = by["128"]
    assert e["policy"] == "ED"
    a, pred, sh = S6.decide_C(A1.ladder_sim(pt, np.random.default_rng(2005)), float(A1.LAMBDA_GRID[6]), float(A1.DSHOT_GRID[1]))
    assert e["test_cov"] == float(a.mean()) and e["test_cost"] == float(sh.mean())
    risk = float((pred[a] != yt[a]).mean()) if a.any() else None
    assert e["test_risk"] == risk and e["held"] == (risk is not None and risk <= 0.2)


def test_new_deploy_rejects_an_18_chain_array_instead_of_truncating():
    pt, yt = _synth_p(100, 71)
    with pytest.raises(ValueError, match="shape"):
        S26.select_and_deploy7(np.zeros((18, 20), bool), np.zeros((18, 20)), 10, np.zeros((18, 20)), pt, yt, 0, 0.1)


# ----------------------------------------------------------------------------------- reading rules and statistics
def _stats(lo, hi, mean=None):
    return {"ci95_t": [lo, hi], "mean": (lo + hi) / 2 if mean is None else mean}


def test_matched_reading_rule_branches():
    assert S26.matched_branch(_stats(0.001, 0.03)) == "above"
    assert S26.matched_branch(_stats(-0.02, 0.03, mean=0.005)) == "within_0.01"
    assert S26.matched_branch(_stats(-0.02, 0.03, mean=-0.01)) == "within_0.01"
    assert S26.matched_branch(_stats(-0.02, 0.03, mean=0.0101)) == "supplement_only"
    assert S26.matched_branch(_stats(-0.05, -0.001, mean=-0.003)) == "supplement_only"     # below 0
    assert S26.matched_branch(_stats(0.0, 0.02, mean=0.01)) == "within_0.01"               # lower end 0 contains 0
    assert set(S26.MATCHED_READING) == {"above", "within_0.01", "supplement_only"}


def test_extended_reading_rule_branches():
    assert S26.extended_branch(_stats(0.001, 0.05)) == "above"
    assert S26.extended_branch(_stats(-0.004, 0.02)) == "no_loss"
    assert S26.extended_branch(_stats(-0.005, 0.02)) == "supplement_only"                  # lower end exactly -0.005
    assert S26.extended_branch(_stats(-0.02, 0.02)) == "supplement_only"
    assert S26.extended_branch(_stats(-0.05, -0.001)) == "supplement_only"
    assert set(S26.EXT_READING) == {"above", "no_loss", "supplement_only"}


def _dep(policy, cal_cov, test_cov, test_cost):
    return {"policy": policy, "lambda": 0.3, "dshot": 0.05, "cal_cov": cal_cov, "cal_cost": test_cost, "test_cov": test_cov,
            "test_risk": 0.05, "test_cost": test_cost, "held": True}


def _xrow(seed, ext, joint, fixed, ties=None):
    return {"seed": seed, "by_budget": ext, "joint_fs_d54": joint, "fixed_only_d45": fixed,
            "ties": ties or {k: None for k in ext}, "n_certified": 1,
            "n_certified_by_policy": {p: 0 for p in S26.POLICIES7}}


def test_budget_cell_hand_example():
    B = "256"
    rows = [_xrow(0, {B: _dep("ED", .8, .80, 200.0)}, {B: _dep("ladder", .7, .75, 240.0)}, {B: _dep("M128", .6, .70, 128.0)},
                  {B: {"n_tied": 1, "tied_policies": ["ED"]}}),
            _xrow(1, {B: _dep("ladder", .8, .72, 250.0)}, {B: _dep("ladder", .8, .72, 250.0)}, {B: _dep("M256", .5, .60, 256.0)},
                  {B: {"n_tied": 2, "tied_policies": ["ladder", "ED"]}}),
            _xrow(2, {B: _dep("M256", .6, .65, 256.0)}, {B: _dep("M256", .6, .65, 256.0)}, {B: None}),
            _xrow(3, {B: None}, {B: _dep("M64", .3, .30, 64.0)}, {B: None}),
            _xrow(4, {B: None}, {B: None}, {B: None})]
    c = S26.budget_cell(rows, 256)
    a_f = [.80 - .70, .72 - .60, .65 - 0.0, 0.0 - 0.0, 0.0]
    a_j = [.80 - .75, 0.0, 0.0, 0.0 - .30, 0.0]
    cf, cj = c["vs_fixed_only"]["coverage_difference"], c["vs_joint"]["coverage_difference"]
    assert cf["mean"] == pytest.approx(np.mean(a_f)) and cj["mean"] == pytest.approx(np.mean(a_j))
    lo, hi = stats.t.interval(0.95, 4, loc=np.mean(a_f), scale=stats.sem(a_f))
    assert cf["ci95_t"][0] == pytest.approx(lo) and cf["ci95_t"][1] == pytest.approx(hi)
    assert (cf["n_positive"], cf["n_negative"], cf["n_zero"]) == (3, 0, 2) and cj["n_negative"] == 1
    assert c["n_seeds_extended_undeployed"] == 2 and c["seeds_extended_undeployed"] == [3, 4]
    assert c["n_seeds_joint_undeployed"] == 1 and c["n_seeds_fixed_only_undeployed"] == 3
    assert c["vs_fixed_only"]["test_shots_difference"]["n_both_deployed"] == 2
    assert c["vs_fixed_only"]["test_shots_difference"]["mean"] == pytest.approx(np.mean([200 - 128, 250 - 256]))
    assert c["vs_joint"]["test_shots_difference"]["n_both_deployed"] == 3
    assert (c["n_extended_deploys_ED"], c["n_extended_deploys_ladder"], c["n_extended_deploys_ED_or_ladder"],
            c["n_extended_deploys_fixed"]) == (1, 1, 2, 1)
    assert c["extended_policy_counts"] == {"ED": 1, "ladder": 1, "M256": 1, "none": 2}
    assert c["n_seeds_ladder_and_ED_tied_at_the_maximum"] == 1
    assert c["mean_test_cov_extended"] == pytest.approx(np.mean([.80, .72, .65, 0, 0]))


def test_compare_nested_tolerance_keys_and_types():
    a = {"x": 1.0, "y": [1, 2], "z": {"k": None, "b": True, "s": "ab"}}
    assert S26.compare_nested(json.loads(json.dumps(a)), a) == ([], 0.0)
    b = json.loads(json.dumps(a))
    b["x"] += 5e-13
    bad, mx = S26.compare_nested(b, a)
    assert bad == [] and 0 < mx <= 1e-12
    b["x"] += 1e-9
    assert S26.compare_nested(b, a)[0]
    c = json.loads(json.dumps(a))
    c["z"]["b"] = False
    assert S26.compare_nested(c, a)[0]
    d = json.loads(json.dumps(a))
    del d["z"]["s"]
    assert S26.compare_nested(d, a)[0]
    e = json.loads(json.dumps(a))
    e["y"] = [1]
    assert S26.compare_nested(e, a)[0]
    f = json.loads(json.dumps(a))
    f["z"]["k"] = 0.0
    assert S26.compare_nested(f, a)[0]
    assert S26.compare_nested(5, 5.0) == ([], 0.0)


# ----------------------------------------------------------------------------------- frozen files
def test_import_changes_no_frozen_file():
    before = {n: _sha(SCRIPTS / n) for n in S17.FROZEN_EXPECTED}
    assert before == S17.FROZEN_EXPECTED
    code = "import sys; sys.path.insert(0, %r); import cc_s26_early_deferral_family" % str(SCRIPTS)
    subprocess.run([sys.executable, "-c", code], check=True, cwd=str(ROOT))
    assert {n: _sha(SCRIPTS / n) for n in S17.FROZEN_EXPECTED} == before


# ----------------------------------------------------------------------------------- end to end: matched cost
def test_matched_end_to_end_values_equal_an_independent_recomputation(stored, tmp_path):
    od = tmp_path / "out"
    assert "regression" in _run(stored, od, "matched", "--checks-only") and not od.exists()
    out = _run(stored, od, "matched")
    outp = od / "cc_s26_ed_matched_cost_sb_ts.json"
    blob = json.loads(outp.read_text(encoding="utf-8"))
    assert set(blob) == {"config", "provenance", "regression", "summary", "per_seed"}
    pv = blob["provenance"]
    assert pv["plan_sha256"] == S26.PLAN_SHA256 == pv["plan_sha256_expected"] and len(pv["dumps_sha256"]) == len(SEEDS)
    assert blob["regression"]["frozen_files_sha256"]["all_equal_D21_before_and_after"] is True
    assert set(pv["stored_file_sha256"]) == {"cc_s6_early_deferral_sb_ts.json", "cc_s11_fine_fixed_sb_ts.json",
                                              "cc_s20_cal_selected_sb_ts.json"}
    for r in blob["regression"].values():
        if isinstance(r, dict) and "pass" in r:
            assert r["pass"] is True
    g_cal, g_tst = [], []
    for row in blob["per_seed"]:
        s = row["seed"]
        d = np.load(stored / "instances" / f"cc_sb_ts_seed{s}.npz")
        pc, pt, yc, yt = d["p_exact_cal"], d["p_exact_test"], d["y_cal"].astype(int), d["y_test"].astype(int)
        s6 = S6.analyse_seed(d)
        C = s6["policies"]["C"]
        assert row["ED"]["certified"] == C["certified"]
        if C["certified"]:
            trc = E2.ladder_sim(pc, np.random.default_rng(1000 + s))
            c_s = float(S6.decide_C(trc, C["lambda"], C["dshot"])[2].mean())
            assert row["ED"]["c_s"] == c_s and row["ED"]["test_cov"] == C["test_cov"]
            row11 = json.loads((stored / "cc_s11_fine_fixed_sb_ts.json").read_text(encoding="utf-8"))
            st11 = {int(r["seed"]): r for r in row11["per_seed"]}[s]
            m = S23.matched_cost({**C, "c_s": c_s}, st11, S23._star_cache(pc, pt, yc, yt, s, s6["alpha"]), "t")
            assert row["ED"]["matched"]["g_match_cal"] == m["g_match_cal"]
            assert row["ED"]["matched"]["g_match_cal"] >= row["ED"]["matched"]["g_match_test"]
        g_cal.append(row["ED"]["matched"]["g_match_cal"])
        g_tst.append(row["ED"]["matched"]["g_match_test"])
    sm = blob["summary"]
    assert sm["g_match_cal"]["ED"]["mean"] == pytest.approx(np.mean(g_cal), abs=1e-15)
    assert sm["g_match_test_selected"]["ED"]["mean"] == pytest.approx(np.mean(g_tst), abs=1e-15)
    lad = [r["ladder_s20"]["g_cal_selected"] for r in blob["per_seed"]]
    assert sm["g_match_cal"]["ladder_S20"]["mean"] == pytest.approx(np.mean(lad), abs=1e-15)
    assert sm["g_match_cal"]["ED_minus_ladder_same_seed"]["mean"] == pytest.approx(np.mean(np.array(g_cal) - lad), abs=1e-15)
    assert sm["reading_rule"]["branch"] == S26.matched_branch(sm["g_match_cal"]["ED"])
    assert out["summary"]["n_seeds"] == len(SEEDS)
    b1 = outp.read_bytes()
    with pytest.raises(SystemExit, match="REFUSED: output .* already exists"):
        _run(stored, od, "matched")
    assert outp.read_bytes() == b1


@pytest.mark.parametrize("which", ["s6_C", "s6_E", "s11_cs", "s20_g"])
def test_matched_tampered_stored_value_aborts_without_output(stored, tmp_path, which):
    rd = _copy(stored, tmp_path)
    name = {"s6_C": "cc_s6_early_deferral", "s6_E": "cc_s6_early_deferral", "s11_cs": "cc_s11_fine_fixed",
            "s20_g": "cc_s20_cal_selected"}[which]
    pth = rd / f"{name}_sb_ts.json"
    st = json.loads(pth.read_text(encoding="utf-8"))
    row = st["per_seed"][0]
    if which == "s6_C":
        rec = row["policies"]["C"]
        if rec["certified"]:
            rec["test_cov"] += 1e-9
        else:
            rec["certified"] = True
    elif which == "s6_E":
        rec = row["policies"]["E"]
        if rec["certified"]:
            rec["cal_accepted"] += 1
        else:
            rec["certified"] = True
    elif which == "s11_cs":
        row["c_s_ladder_cal_shots"] = (row["c_s_ladder_cal_shots"] or 100.0) + 1e-9
    else:
        row["g_match"]["g_cal_selected"] += 1e-9
    pth.write_text(json.dumps(st), encoding="utf-8")
    od = tmp_path / "out"
    with pytest.raises(SystemExit, match="REGRESSION FAILED"):
        _run(rd, od, "matched")
    assert not od.exists() or not list(od.iterdir())


# ----------------------------------------------------------------------------------- end to end: extended grid
def _hand_fixed_sequence(p_row, order_row, level):
    rej = np.zeros(len(p_row), dtype=bool)
    for idx in order_row:
        if p_row[idx] <= level:
            rej[idx] = True
        else:
            break
    return rej


def test_extended_end_to_end_values_equal_an_independent_recomputation(stored, tmp_path):
    od = tmp_path / "out"
    assert "regression" in _run(stored, od, "extended", "--checks-only") and not od.exists()
    out = _run(stored, od, "extended")
    outp = od / "cc_s26_extended_grid_sb_ts.json"
    blob = json.loads(outp.read_text(encoding="utf-8"))
    assert set(blob) == {"config", "provenance", "regression", "summary", "per_seed"}
    reg = blob["regression"]
    for k in ("new_deploy_with_ED_uncertified_equals_A1_select_and_deploy", "joint_delta54_equals_stored_S8_fs_d54",
              "ED_acceptance_contained_in_ladder_same_labels_not_more_shots", "alpha_and_n_cal_equal_stored_S8_and_S21",
              "extended_deploys_fixed_or_ladder_only_where_stored_grids_deploy_with_not_smaller_cal_cov"):
        assert reg[k]["pass"] is True
    assert reg["ED_acceptance_contained_in_ladder_same_labels_not_more_shots"]["n_configurations_checked"] == len(SEEDS) * 120
    assert reg["ED_acceptance_contained_in_ladder_same_labels_not_more_shots"]["n_violations"] == 0
    assert reg["frozen_files_sha256"]["all_equal_D21_before_and_after"] is True
    assert blob["provenance"]["plan_sha256"] == S26.PLAN_SHA256
    assert set(blob["provenance"]["stored_file_sha256"]) == {"cc_s8_fs_levels_sb_ts.json", "cc_s21_fixed_only_grid_sb_ts.json"}
    assert blob["config"]["level_per_chain"] == A1.DELTA_FWER / 63 and blob["config"]["n_configurations"] == 420
    order = A1.primary_order(A1.LAMBDA_GRID, n_chains=21)
    n_ed = n_lad = 0
    for row in blob["per_seed"]:
        s = row["seed"]
        d = np.load(stored / "instances" / f"cc_sb_ts_seed{s}.npz")
        pc, pt, yc, yt = d["p_exact_cal"], d["p_exact_test"], d["y_cal"].astype(int), d["y_test"].astype(int)
        alpha = A1.alpha_from_dev(d)
        acc, err, cost = A1.config_decisions(pc, yc, A1.SEED_CAL, s)
        m18, k18, c18 = acc.sum(-1), err.sum(-1), cost
        trc = E2.ladder_sim(pc, np.random.default_rng(1000 + s))           # E2's generator: the same record as the ladder's
        m = np.zeros((21, 20), dtype=int)
        k = np.zeros((21, 20), dtype=int)
        cst = np.zeros((21, 20))
        m[:18], k[:18], cst[:18] = m18, k18, c18
        for j, dsh in enumerate(E2.DSHOT_GRID):
            for h, lam in enumerate(A1.LAMBDA_GRID):
                a, pr, sh = S6.decide_C(trc, float(lam), float(dsh))
                m[18 + j, h], k[18 + j, h], cst[18 + j, h] = a.sum(), (a & (pr != yc)).sum(), sh.mean()
        p = A1.binom_pvalues(k, m, alpha)
        cert = np.stack([_hand_fixed_sequence(p[c], order[c], A1.DELTA_FWER / 63) for c in range(21)])
        assert row["n_certified"] == int(cert.sum())
        assert row["chain_prefix_len"] == {S26.CHAIN_LABELS7[c]: int(cert[c].sum()) for c in range(21)}
        for B in A1.BUDGETS:
            cands = [(c, h) for c in range(21) for h in range(20) if cert[c, h] and cst[c, h] <= B + 1e-9]
            got = row["by_budget"][str(B)]
            if not cands:
                assert got is None
                continue
            best = max(m[c, h] for c, h in cands)
            c, h = next((c, h) for c, h in cands if m[c, h] == best)           # first in the fixed enumeration order
            pol = S26.POLICIES7[c // 3]
            assert got["policy"] == pol and got["lambda"] == float(A1.LAMBDA_GRID[h]) and got["cal_cov"] == best / len(yc)
            lam, dsh = float(A1.LAMBDA_GRID[h]), float(A1.DSHOT_GRID[c % 3])
            rt = np.random.default_rng(2000 + s)
            if pol == "ED":
                a, pr, sh = S6.decide_C(E2.ladder_sim(pt, rt), lam, dsh)
                assert got["test_cov"] == float(a.mean()) and got["test_cost"] == float(sh.mean())
            elif pol == "ladder":
                a, pr, sh = E2.ladder_decide(E2.ladder_sim(pt, rt), lam, dsh)
                assert got["test_cov"] == float(a.mean())
            n_ed += pol == "ED"
            n_lad += pol == "ladder"
    cell = blob["summary"]["by_budget"]
    assert sum(cell[str(B)]["n_extended_deploys_ED"] for B in A1.BUDGETS) == n_ed
    assert sum(cell[str(B)]["n_extended_deploys_ladder"] for B in A1.BUDGETS) == n_lad
    c = cell["256"]["vs_fixed_only"]["coverage_difference"]
    a = []
    for row in blob["per_seed"]:
        e = row["by_budget"]["256"]
        f = row["fixed_only_d45"]["256"]
        a.append((e["test_cov"] if e else 0.0) - (f["test_cov"] if f else 0.0))
    assert c["mean"] == pytest.approx(np.mean(a), abs=1e-15)
    assert blob["summary"]["primary"]["mean"] == c["mean"] and blob["summary"]["primary"]["branch"] == S26.extended_branch(c)
    assert out["summary"]["n_seeds"] == len(SEEDS)
    b1 = outp.read_bytes()
    with pytest.raises(SystemExit, match="REFUSED: output .* already exists"):
        _run(stored, od, "extended")
    assert outp.read_bytes() == b1


@pytest.mark.parametrize("which", ["s8_budget", "s8_ncert", "s21_alpha", "s8_ncal"])
def test_extended_tampered_stored_value_aborts_without_output(stored, tmp_path, which):
    rd = _copy(stored, tmp_path)
    if which.startswith("s8"):
        pth = rd / "cc_s8_fs_levels_sb_ts.json"
        st = json.loads(pth.read_text(encoding="utf-8"))
        row = st["per_seed"][0]
        if which == "s8_budget":
            tgt = next(b for b in row["procedures"]["fs_d54"]["by_budget"].values() if b)
            tgt["test_cov"] += 1e-9
        elif which == "s8_ncert":
            row["procedures"]["fs_d54"]["n_certified"] += 1
        else:
            row["n_cal"] += 1
    else:
        pth = rd / "cc_s21_fixed_only_grid_sb_ts.json"
        st = json.loads(pth.read_text(encoding="utf-8"))
        st["per_seed"][0]["alpha"] += 1e-9
    pth.write_text(json.dumps(st), encoding="utf-8")
    od = tmp_path / "out"
    with pytest.raises(SystemExit, match="REGRESSION FAILED"):
        _run(rd, od, "extended")
    assert not od.exists() or not list(od.iterdir())


def test_extended_stops_when_the_extended_grid_deploys_what_the_stored_grid_does_not(stored, tmp_path):
    """Empty the stored fixed-only deployments: the structural check (c) must stop wherever the extended grid deploys a fixed policy."""
    rd = _copy(stored, tmp_path)
    ok = _run(rd, tmp_path / "probe", "extended")
    deploys_fixed = any(r["by_budget"][str(B)] is not None and r["by_budget"][str(B)]["policy"].startswith("M")
                        for r in ok["per_seed"] for B in A1.BUDGETS)
    pth = rd / "cc_s21_fixed_only_grid_sb_ts.json"
    st = json.loads(pth.read_text(encoding="utf-8"))
    for r in st["per_seed"]:
        for lv in r["levels"].values():
            lv["fixed_only"]["by_budget"] = {k: None for k in lv["fixed_only"]["by_budget"]}
    pth.write_text(json.dumps(st), encoding="utf-8")
    od = tmp_path / "out"
    if deploys_fixed:
        with pytest.raises(SystemExit, match="REGRESSION FAILED.*fixed-only"):
            _run(rd, od, "extended")
        assert not od.exists() or not list(od.iterdir())
    else:
        pytest.skip("the synthetic extended grid deploys no fixed policy")


# ----------------------------------------------------------------------------------- refusals, pool, third dataset
def test_missing_inputs_and_seed_mismatches_refuse(stored, tmp_path):
    rd = _copy(stored, tmp_path)
    (rd / "instances" / "cc_sb_ts_seed1.npz").unlink()
    with pytest.raises(SystemExit, match="REFUSED: dump seeds"):
        _run(rd, tmp_path / "o1", "matched")
    rd2 = _copy(stored, tmp_path, "res2")
    (rd2 / "cc_s6_early_deferral_sb_ts.json").unlink()
    with pytest.raises(SystemExit, match="is missing"):
        _run(rd2, tmp_path / "o2", "matched")
    rd3 = _copy(stored, tmp_path, "res3")
    pth = rd3 / "cc_s8_fs_levels_sb_ts.json"
    st = json.loads(pth.read_text(encoding="utf-8"))
    st["per_seed"][0]["seed"] = 77
    pth.write_text(json.dumps(st), encoding="utf-8")
    with pytest.raises(SystemExit, match="stored seeds .* differ"):
        _run(rd3, tmp_path / "o3", "extended")


def test_plan_hash_frozen_hash_and_memory_refusals(stored, tmp_path, monkeypatch):
    monkeypatch.setattr(S26, "PLAN_SHA256", "0" * 64)
    with pytest.raises(SystemExit, match="REFUSED: plan file SHA-256"):
        _run(stored, tmp_path / "o1", "matched")
    monkeypatch.undo()
    monkeypatch.setitem(S26.TAG_SEEDS, "sb_ts", SEEDS)
    bad = dict(S17.FROZEN_EXPECTED)
    bad["cc_risk_control.py"] = "0" * 64
    monkeypatch.setattr(S17, "FROZEN_EXPECTED", bad)
    with pytest.raises(SystemExit, match="REFUSED: a frozen file differs"):
        _run(stored, tmp_path / "o2", "extended")
    monkeypatch.undo()
    monkeypatch.setitem(S26.TAG_SEEDS, "sb_ts", SEEDS)
    monkeypatch.setattr(S26, "free_memory_gb", lambda: 0.1)
    with pytest.raises(SystemExit, match="free memory"):
        S26.main(["--tag", "sb_ts", "--mode", "matched", "--results-dir", str(stored), "--out-dir", str(tmp_path / "o3")])
    assert not (tmp_path / "o1").exists() and not (tmp_path / "o2").exists() and not (tmp_path / "o3").exists()


@pytest.mark.parametrize("mode", ["matched", "extended"])
def test_worker_pool_gives_the_same_numbers_as_inline(stored, tmp_path, mode):
    a = _run(stored, tmp_path / "inline", mode)
    b = _run(stored, tmp_path / "pool", mode, workers="2")
    assert a["per_seed"] == b["per_seed"] and a["summary"] == b["summary"]
    assert b["config"]["workers"] == 2 and a["config"]["workers"] == 1


@pytest.mark.parametrize("mode", ["matched", "extended"])
def test_third_dataset_tag_registered_by_a_runner(stored, tmp_path, monkeypatch, mode):
    rd = _copy(stored, tmp_path)
    for f in list(rd.glob("*sb_ts*.json")) + list((rd / "instances").glob("*sb_ts*.npz")):
        f.rename(f.with_name(f.name.replace("sb_ts", "mg_ts")))
    monkeypatch.setitem(S26.TAG_SEEDS, "mg_ts", SEEDS)
    out = _run(rd, tmp_path / "out", mode, tag="mg_ts")
    assert out["config"]["tag"] == "mg_ts" and out["summary"]["n_seeds"] == len(SEEDS)
    stem = "cc_s26_ed_matched_cost_mg_ts.json" if mode == "matched" else "cc_s26_extended_grid_mg_ts.json"
    assert (tmp_path / "out" / stem).exists()
