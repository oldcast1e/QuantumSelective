# -*- coding: utf-8 -*-
"""Tests for scripts/20_analysis/cc_s37_regime_map.py (S37, plan v18 section 3 and section 6, audit R9).

Synthetic arrays and dumps only; the stored S8, S21, S29 inputs of the end-to-end tests are built by the project's own functions on
synthetic dumps (no real result file is read).
  * ladder_sim_g / ladder_decide_g equal A1.ladder_sim / A1.ladder_decide at A1.STAGES; stage level delta_shot / number of stages;
    a one-stage ladder (M,) equals A1.fixed_decide in acceptance, prediction and shots; rounds
  * L3, L2, L2lo, L2s, L3s against a10.ladder_table (exact expectations) within four standard errors (200,000 inputs per
    probability grid point, lambda three x delta_shot three)
  * select_and_deploy_g equals A1.select_and_deploy on the six main policies; the cost formula (fixed budgets do not depend on chi);
    the answer-everything p-values and marks; the R37-1 classification
  * end to end: checks-only writes nothing, a full run writes once and refuses a second time, a tampered stored S29 or S21 value
    aborts without output, regression 2 trips on a changed reference
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import binom

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts" / "20_analysis"
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(ROOT / "scripts" / "90_spike"))

import cc_a1_fixed_sequence as A1  # noqa: E402
import cc_s8_fs_levels as S8  # noqa: E402
import cc_s21_fixed_only_grid as S21  # noqa: E402
import cc_s29_round_charge as S29  # noqa: E402
import cc_s37_regime_map as S37  # noqa: E402
import a10_spike_shot_limited_regime as a10  # noqa: E402
from cc_risk_control import cp_bounds, margin_interval  # noqa: E402

LAM, DSH = A1.LAMBDA_GRID, A1.DSHOT_GRID


def _dump(path: Path, s: int, n=(400, 1500, 1200)):
    rng = np.random.default_rng(900 + s)
    arrays = {"seed": np.array(s)}
    for name, m in zip(("dev", "cal", "test"), n):
        q = np.where(rng.random(m) < 0.55, rng.beta(0.15, 0.15, m), rng.uniform(0.25, 0.75, m)).clip(1e-6, 1 - 1e-6)
        arrays[f"p_exact_{name}"] = np.stack([1 - q, q], 1)
        arrays[f"y_{name}"] = (rng.random(m) < q).astype(np.int8)
    np.savez(path, **arrays)


def _probs(n, seed=0):
    rng = np.random.default_rng(seed)
    q = np.where(rng.random(n) < 0.5, rng.beta(0.2, 0.2, n), rng.uniform(0.2, 0.8, n))
    return np.stack([1 - q, q], 1), (rng.random(n) < q).astype(int)


# ------------------------------------------------------------------------------------- general ladder functions
def test_ladder_g_equals_A1_at_main_stages():
    p, _y = _probs(3000, 1)
    t1 = A1.ladder_sim(p, np.random.default_rng(55))
    t2 = S37.ladder_sim_g(p, np.random.default_rng(55), A1.STAGES)
    assert len(t1) == len(t2) and all(np.array_equal(a, b) for a, b in zip(t1, t2))
    for dsh in DSH:
        tabs = S37.stage_tables(A1.STAGES, dsh)
        for lam in LAM:
            a1, p1, s1 = A1.ladder_decide(t1, lam, dsh)
            a2, p2, s2 = S37.ladder_decide_g(t2, lam, dsh, A1.STAGES, tabs)
            assert np.array_equal(a1, a2) and np.array_equal(p1, p2) and np.array_equal(s1, s2)
            a3, p3, s3 = S37.ladder_decide_g(t2, lam, dsh, A1.STAGES)          # tables built inside
            assert np.array_equal(a1, a3) and np.array_equal(p1, p3) and np.array_equal(s1, s3)
            assert np.array_equal(S37.rounds_of(s2, A1.STAGES), S29.ladder_rounds(s1))


def _decide_direct(traj, lam, dsh, stages):
    """Per-input Clopper-Pearson bounds (no table) at the stage level dsh / len(stages)."""
    n = len(traj[0])
    acc, pred = np.zeros(n, bool), np.zeros(n, np.int8)
    shots, done = np.full(n, float(stages[-1])), np.zeros(n, bool)
    eta = dsh / len(stages)
    for M, k in zip(stages, traj):
        lo, hi = cp_bounds(k, M, eta)
        und, ove = margin_interval(lo, hi)
        a = (~done) & (und > lam)
        d = (~done) & (ove < lam)
        acc[a] = True
        pred[a] = (k[a] / M >= 0.5).astype(np.int8)
        shots[a | d] = M
        done |= a | d
    return acc, pred, shots


@pytest.mark.parametrize("stages", [(64, 256, 1024), (64, 1024), (32, 512), (64, 128), (64, 128, 256)])
def test_stage_level_by_number_of_stages(stages):
    p, _y = _probs(2500, 2)
    traj = S37.ladder_sim_g(p, np.random.default_rng(7), stages)
    for dsh in DSH:
        tabs = S37.stage_tables(stages, dsh)
        for (und, ove), M in zip(tabs, stages):
            lo, hi = cp_bounds(np.arange(M + 1, dtype=float), M, dsh / len(stages))
            u2, o2 = margin_interval(lo, hi)
            assert np.array_equal(und, u2) and np.array_equal(ove, o2)
        for lam in LAM[::3]:
            got = S37.ladder_decide_g(traj, lam, dsh, stages, tabs)
            exp = _decide_direct(traj, lam, dsh, stages)
            assert all(np.array_equal(a, b) for a, b in zip(got, exp))


def test_increments_and_rounds():
    p = np.tile([[0.5, 0.5]], (5000, 1))
    traj = S37.ladder_sim_g(p, np.random.default_rng(3), (32, 512))
    assert traj[0].max() <= 32 and traj[1].max() <= 512 and np.all(traj[1] >= traj[0])
    assert abs(traj[1].mean() - 256) < 3
    assert S37.rounds_of([32.0, 512.0, 512.0], (32, 512)).tolist() == [1, 2, 2]
    assert S37.rounds_of([64, 256, 1024], (64, 256, 1024)).tolist() == [1, 2, 3]
    with pytest.raises(ValueError):
        S37.rounds_of([100.0], (64, 1024))
    with pytest.raises(ValueError):
        S37.ladder_sim_g(p, np.random.default_rng(0), (64, 64))
    with pytest.raises(ValueError):
        S37.ladder_decide_g([np.array([0.5])], 0.1, 0.05, (64,))


def test_one_stage_ladder_equals_fixed_decide():
    p, _y = _probs(4000, 4)
    for M in (32, 64, 256):
        k = A1.fixed_sim(p, M, np.random.default_rng(11))
        traj = S37.ladder_sim_g(p, np.random.default_rng(11), (M,))
        assert np.array_equal(traj[0], k)
        for dsh in DSH:
            for lam in LAM[::2]:
                a1, p1 = A1.fixed_decide(k, M, lam, dsh)
                a2, p2, sh = S37.ladder_decide_g(traj, lam, dsh, (M,))
                assert np.array_equal(a1, a2) and np.array_equal(p1[a1], p2[a2]) and np.all(sh == M)
                assert np.array_equal(p1.astype(np.int8)[a1], p2[a2])


# ------------------------------------------------------------------------------------- against a10.ladder_table (audit R9)
A10_POINTS = (300, 550, 800)                                    # PG grid points 0.30, 0.55, 0.80
A10_N = 200_000


@pytest.mark.parametrize("name,stages", [("L3", (64, 256, 1024)), ("L2", (64, 1024)), ("L2lo", (32, 512)),
                                         ("L2s", (64, 128)), ("L3s", (64, 128, 256))])
def test_against_a10_ladder_table(name, stages):
    lams = (float(LAM[0]), float(LAM[9]), float(LAM[19]))
    worst = 0.0
    trajs = {}
    for gi in A10_POINTS:
        pg = float(a10.PG[gi])
        p = np.tile([[1 - pg, pg]], (A10_N, 1))
        trajs[gi] = S37.ladder_sim_g(p, np.random.default_rng([37, gi, len(stages), stages[0]]), stages)
    for dsh in DSH:
        tabs = S37.stage_tables(stages, dsh)
        for lam in lams:
            table = a10.ladder_table(list(stages), lam, float(dsh))
            for gi in A10_POINTS:
                ex_a, _a1, ex_n, ex_r = (float(x[gi]) for x in table)
                acc, _pred, sh = S37.ladder_decide_g(trajs[gi], lam, dsh, stages, tabs)
                rnd = S37.rounds_of(sh, stages)
                for obs, exact, se in ((acc.mean(), ex_a, np.sqrt(max(ex_a * (1 - ex_a), 0.0) / A10_N)),
                                       (sh.mean(), ex_n, sh.std(ddof=1) / np.sqrt(A10_N)),
                                       (rnd.mean(), ex_r, rnd.std(ddof=1) / np.sqrt(A10_N))):
                    if se == 0:
                        assert abs(obs - exact) <= 1e-9 * max(1.0, abs(exact)), (name, gi, dsh, lam, obs, exact)
                    else:
                        z = abs(obs - exact) / se
                        worst = max(worst, z)
                        assert z <= 4, (name, gi, dsh, lam, obs, exact, se)
    assert worst < 4


# ------------------------------------------------------------------------------------- selection and costs
def test_select_and_deploy_g_equals_A1(tmp_path):
    _dump(tmp_path / "d.npz", 3)
    d = np.load(tmp_path / "d.npz")
    seed = 3
    pc, pt, yc, yt = d["p_exact_cal"], d["p_exact_test"], d["y_cal"].astype(int), d["y_test"]
    acc, err, cost = A1.config_decisions(pc, yc, A1.SEED_CAL, seed)
    m, k = acc.sum(-1), err.sum(-1)
    alpha = A1.alpha_from_dev(d)
    p = A1.binom_pvalues(k, m, alpha)
    rng = np.random.default_rng(5)
    masks = [A1.fixed_sequence_reject(p, A1.primary_order(LAM), lv) for lv in (A1.DELTA_FWER / 54, 0.1, 0.5)]
    masks += [rng.random((18, 20)) < 0.3 for _ in range(4)] + [np.zeros((18, 20), bool), np.ones((18, 20), bool)]
    cache = {}
    for mk in masks:
        c1, b1 = A1.select_and_deploy(mk, m, len(yc), cost, pt, yt, seed, alpha)
        c2, b2, ch = S37.select_and_deploy_g(mk, m, len(yc), cost, pt, yt, seed, alpha, S37.RESTRICTED6, A1.BUDGETS, cache)
        assert c1 == c2
        assert json.dumps(b1) == json.dumps(b2)
        for B, x in b2.items():
            if x is not None:
                c, h = ch[B]
                assert mk[c, h] and A1.POLICIES[c // 3] == x["policy"] and float(LAM[h]) == x["lambda"]


def test_grid_arrays_cost_and_regression_trip(tmp_path):
    _dump(tmp_path / "d.npz", 4, n=(300, 600, 300))
    d = np.load(tmp_path / "d.npz")
    pc, yc = d["p_exact_cal"], d["y_cal"].astype(int)
    ref = A1.config_decisions(pc, yc, A1.SEED_CAL, 4)
    arr = S37.grid_arrays(pc, yc, 4, S37.POLICIES, ref18=ref)
    assert arr["checks"]["n_configs_equal_A1"] == 360 and arr["checks"]["n_L5_round_arrays_equal_S29"] == 60
    fixed = np.arange(45) < 33
    for chi in (0, 16, 64):
        s = S29.shifted_cost(arr["cost"], arr["rounds"], chi)
        assert np.array_equal(s[fixed], arr["cost"][fixed])
        assert np.all(s[~fixed] >= arr["cost"][~fixed])
        assert np.array_equal(arr["cost"][fixed], np.repeat(np.array(S37.FIXED_MS37, float), 3)[:, None] * np.ones((1, 20)))
    assert np.all(arr["rounds"][fixed] == 1.0) and np.all(arr["rounds"][~fixed] >= 1.0)
    acc, err, cost = ref
    bad = (acc.copy(), err, cost)
    bad[0][17, 5, 0] = ~bad[0][17, 5, 0]
    with pytest.raises(SystemExit, match="REGRESSION FAILED"):
        S37.grid_arrays(pc, yc, 4, S37.POLICIES, ref18=bad)


def test_certifications_structure():
    rng = np.random.default_rng(9)
    for _ in range(50):
        p = np.where(rng.random((45, 20)) < 0.6, rng.random((45, 20)) * 0.003, rng.random((45, 20)))
        cr = S37.certifications(p)
        assert not (cr["all"][:33] & ~cr["fix"][:33]).any() and not cr["fix"][33:].any()
        for B, spec in S37.FIXB.items():
            n = spec["n_chains"]
            assert not (cr["fix"][:n] & ~cr["fixB"][B][:n]).any() and not cr["fixB"][B][n:].any()
        assert np.array_equal(cr["fix_same"] | cr["ladder_same"], cr["all"])
        assert not cr["fixL5_same"][36:].any() and np.array_equal(cr["fixL5_same"][:36], cr["all"][:36])


def test_all_answer_pvalues_and_marks():
    n = 800
    rng = np.random.default_rng(12)
    y = rng.integers(0, 2, n)
    k_fixed = {M: rng.binomial(M, np.where(y == 1, 0.7, 0.3)).astype(float) for M in S37.FIXED_MS37}
    alphas = {0.8: 0.2, 0.9: 0.225, 1.0: 0.25}
    pt, yt = _probs(500, 3)
    aa = S37.all_answer(k_fixed, y, n, alphas, pt, yt, 6)
    for M in S37.FIXED_MS37:
        E = int(((k_fixed[M] / M >= 0.5).astype(int) != y).sum())
        assert aa["E_M"][M] == E
        for rho, al in alphas.items():
            assert aa["p"][rho][M] == float(binom.cdf(E, n, al))
            assert aa["marks"][rho]["d"][M] == (aa["p"][rho][M] <= 0.1)
            assert aa["marks"][rho]["d3"][M] == (aa["p"][rho][M] <= 0.1 / 3)
            assert aa["marks"][rho]["bonf_d33"][M] == (aa["p"][rho][M] <= 0.1 / 33)
    assert aa["test"][256]["M"] == 256 and aa["test"][512]["M"] == 512
    kt = A1.fixed_sim(pt, 256, np.random.default_rng(A1.SEED_TEST + 6))
    assert aa["test"][256]["error"] == float(((kt / 256 >= 0.5).astype(np.int8) != yt).mean())


def test_r37_1_classification():
    def ps(vals):
        return S37.S33.paired_summary(vals)
    assert S37.r37_1_class(ps([0.02] * 15 + [0.001, 0.002, 0.003, -0.001, 0.0]))["class"] == "advantage"
    assert S37.r37_1_class(ps([0.05] * 14 + [0.0] * 6))["class"] == "above_seed_rule_not_met"
    assert S37.r37_1_class(ps([0.01, -0.01] * 10))["class"] == "contains_0"
    assert S37.r37_1_class(ps([-0.02, -0.03] * 10))["class"] == "below"
    assert S37.r37_1_class(ps([0.0] * 20))["class"] == "all_seeds_zero"
    assert S37.r37_1_class(ps([0.01] * 20))["class"] == "advantage"
    assert S37.r37_1_class(ps([0.01] * 7 + [0.02] * 2 + [0.0]))["class"] == "advantage"           # 9 of 10 >= 7.5
    assert S37.r37_1_class(ps([0.03] * 7 + [0.0] * 3))["positive_needed"] == 8
    assert S37.r37_1_class(ps([]))["class"] == "no_seeds"


# ------------------------------------------------------------------------------------- end to end
def _make_inputs(root: Path, tag: str, seeds):
    inst = root / "instances"
    inst.mkdir(parents=True)
    r8, r21, r29 = [], [], []
    for s in seeds:
        f = inst / f"cc_{tag}_seed{s}.npz"
        _dump(f, s)
        d = np.load(f)
        row8 = json.loads(json.dumps(S8.analyse_seed(d, procs=("fs_d54",)), allow_nan=False))
        r8.append(row8)
        r21.append(json.loads(json.dumps(S21.seed_task({"dump": str(f), "seed": s, "fixed_only": True}), allow_nan=False)))
        r29.append(json.loads(json.dumps(S29.main_part(d, s, row8), allow_nan=False)))
    for name, rows in ((f"cc_s8_fs_levels_{tag}.json", r8), (f"cc_s21_fixed_only_grid_{tag}.json", r21),
                       (f"cc_s29_round_charge_{tag}.json", r29)):
        (root / name).write_text(json.dumps({"per_seed": rows}), encoding="utf-8")


@pytest.fixture(scope="module")
def e2e_inputs(tmp_path_factory):
    root = tmp_path_factory.mktemp("s37_inputs")
    _make_inputs(root, "sb_ts", [0, 1])
    return root


def _copy_inputs(src: Path, dst: Path):
    dst.mkdir()
    (dst / "instances").mkdir()
    for f in src.iterdir():
        if f.is_file():
            (dst / f.name).write_bytes(f.read_bytes())
    for f in (src / "instances").iterdir():
        (dst / "instances" / f.name).write_bytes(f.read_bytes())


def test_end_to_end(e2e_inputs, tmp_path, monkeypatch):
    monkeypatch.setitem(S37.TAG_SEEDS, "sb_ts", [0, 1])
    out = tmp_path / "out"
    args = ["--tag", "sb_ts", "--results-dir", str(e2e_inputs), "--out-dir", str(out), "--workers", "1", "--min-free-gb", "0"]
    r = S37.main(args + ["--checks-only"])
    assert r["regression"]["n_seeds"] == 2 and not out.exists()
    assert r["regression"]["2_main_chains_equal_A1_config_decisions"]["n_configurations"] == 720
    S37.main(args)
    blob = json.loads((out / "cc_s37_regime_map_sb_ts.json").read_text(encoding="utf-8"))
    assert (out / "log_s37_sb_ts.txt").exists()
    assert set(blob) == {"config", "provenance", "regression", "summary", "per_seed"}
    assert len(blob["summary"]["cells"]) == 12
    row = blob["per_seed"][0]
    for k, c in row["cells"].items():
        for g, (x, y) in S37.GAPS.items():
            cx = c["deploy"][x]["test_cov"] if c["deploy"][x] else 0.0
            cy = c["deploy"][y]["test_cov"] if c["deploy"][y] else 0.0
            assert abs(c[g] - (cx - cy)) < 1e-15
        for v in S37.VARIANTS:
            x = c["deploy"][v]
            if x is not None:
                assert x["cal_shifted_cost_s_chi"] <= c["B"] + 1e-9
                if v in ("fix", "fixB", "fix_same"):
                    assert x["policy"].startswith("M")
                if v == "ladder_same":
                    assert x["policy"] in S37.LADDERS
                if v == "fixL5_same":
                    assert x["policy"] not in S37.SHORT_LADDERS
    cell = blob["summary"]["cells"]["rho=1.0|chi=0|B=256"]
    assert {"g1", "g1B", "g2", "g3", "coverage", "n_AA", "ladder_deployments_all"} <= set(cell)
    assert cell["g1"]["r37_1"]["class"] in {"advantage", "above_seed_rule_not_met", "contains_0", "below", "all_seeds_zero",
                                            "no_interval"}
    with pytest.raises(SystemExit):
        S37.main(args)


@pytest.mark.parametrize("which", ["s29", "s21", "s8"])
def test_tampered_stored_aborts(e2e_inputs, tmp_path, monkeypatch, which):
    monkeypatch.setitem(S37.TAG_SEEDS, "sb_ts", [0, 1])
    root = tmp_path / "in"
    _copy_inputs(e2e_inputs, root)
    name = {"s29": "cc_s29_round_charge_sb_ts.json", "s21": "cc_s21_fixed_only_grid_sb_ts.json",
            "s8": "cc_s8_fs_levels_sb_ts.json"}[which]
    blob = json.loads((root / name).read_text(encoding="utf-8"))
    row = blob["per_seed"][1]
    if which == "s29":
        x = next(v for v in row["by_kappa"]["64"].values() if v is not None)
        x["cal_mean_rounds"] += 1e-9
    elif which == "s21":
        row["levels"]["delta_over_3"]["fixed_only"]["n_certified"] += 1
    else:
        x = next(v for v in row["procedures"]["fs_d54"]["by_budget"].values() if v is not None)
        x["test_cov"] += 1e-12
    (root / name).write_text(json.dumps(blob), encoding="utf-8")
    out = tmp_path / "out"
    with pytest.raises(SystemExit, match="REGRESSION FAILED"):
        S37.main(["--tag", "sb_ts", "--results-dir", str(root), "--out-dir", str(out), "--workers", "1", "--min-free-gb", "0",
                  "--checks-only"])
    assert not out.exists()


def test_refusals(tmp_path, monkeypatch):
    (tmp_path / "cc_s37_regime_map_q12_ts.json").write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit, match="already exists"):
        S37.main(["--tag", "q12_ts", "--results-dir", str(tmp_path), "--out-dir", str(tmp_path)])
    with pytest.raises(SystemExit, match="needs --label"):
        S37.main(["--tag", "q12_ts", "--results-dir", str(tmp_path), "--out-dir", str(tmp_path), "--seeds", "0"])
    monkeypatch.setattr(S37.S36, "PLAN_SHA256", "0" * 64)
    with pytest.raises(SystemExit, match="REFUSED"):
        S37.main(["--tag", "q12_ts", "--results-dir", str(tmp_path), "--out-dir", str(tmp_path / "o"), "--checks-only"])
