# -*- coding: utf-8 -*-
"""Tests for scripts/20_analysis/cc_s32_budget_certificate.py (S32, plan v16 section 1 and section 4).

Synthetic dumps and a stored S8 file built by the project's own S8 function only (no real result file is read).
  * p-value: the formula against a direct computation in exact rational arithmetic; b = 0 (B = 64) and b = 1 (B = 1024) by
    convention; the all-64 and all-1024 records; monotonicity in B; the integer ceiling (cases where a float ceiling differs)
  * level on boundary distributions (five atoms, E[N] = B): rejection rate at most the level at B and at smaller budgets
  * selection: the cost test switched off reproduces A1.select_and_deploy; the cost test on equals a brute force; candidate sets
    are nested (delta_B 0.01 within 0.1, cost-certified at B within cost-certified at a larger budget, cost on within cost off)
  * per-seed analysis on synthetic seeds (regression and structural checks), the structural check catching a tampered input
  * end to end: checks-only writes nothing, output once with allow_nan=False, refusal to overwrite, a tampered stored S8 aborts
    without output, plan-hash refusal, worker pool equals inline, a runner-registered third tag with its run log
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json
import math
import shutil
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts" / "20_analysis"
sys.path.insert(0, str(SCRIPTS))

import cc_a1_fixed_sequence as A1  # noqa: E402
import cc_s8_fs_levels as S8  # noqa: E402
import cc_s17_frontier_gap as S17  # noqa: E402
import cc_s32_budget_certificate as S32  # noqa: E402

SEEDS = [0, 1, 2]
N = (400, 1500, 1200)
U_ATOMS = np.array([0, 1, 3, 7, 15])
ATOMS = np.array([64, 128, 256, 512, 1024])


# ------------------------------------------------------------------------------------- fixtures
def _dump(path: Path, s: int):
    rng = np.random.default_rng(800 + s)
    arrays = {"seed": np.array(s)}
    for name, m in zip(("dev", "cal", "test"), N):
        q = np.where(rng.random(m) < 0.55, rng.beta(0.15, 0.15, m), rng.uniform(0.25, 0.75, m)).clip(1e-6, 1 - 1e-6)
        arrays[f"p_exact_{name}"] = np.stack([1 - q, q], 1)
        arrays[f"y_{name}"] = (rng.random(m) < q).astype(np.int8)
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
            rows.append(S8.analyse_seed(d, procs=("fs_d54",)))
    (rd / f"cc_s8_fs_levels_{tag}.json").write_text(json.dumps({"per_seed": rows}, default=float), encoding="utf-8")
    return rd


@pytest.fixture(scope="module")
def stored(tmp_path_factory):
    return _make_inputs(tmp_path_factory.mktemp("s32"), "sb_ts", SEEDS)


@pytest.fixture(autouse=True)
def small_plan(monkeypatch):
    monkeypatch.setitem(S32.TAG_SEEDS, "sb_ts", SEEDS)


def _run(rd, od, *extra, tag="sb_ts", workers="1"):
    return S32.main(["--tag", tag, "--results-dir", str(rd), "--out-dir", str(od), "--workers", workers,
                     "--min-free-gb", "0", *extra])


def _seed_inputs(stored, s):
    d = np.load(stored / "instances" / f"cc_sb_ts_seed{s}.npz")
    yc = d["y_cal"].astype(int)
    alpha = A1.alpha_from_dev(d)
    acc, err, cost = A1.config_decisions(np.asarray(d["p_exact_cal"]), yc, A1.SEED_CAL, s)
    m, k = acc.sum(-1), err.sum(-1)
    p = A1.binom_pvalues(k, m, alpha)
    cert = A1.fixed_sequence_reject(p, A1.primary_order(A1.LAMBDA_GRID), S32.LEVEL)
    su = S32.ladder_sum_u(np.asarray(d["p_exact_cal"]), s, acc, cost)
    return d, yc, alpha, cost, m, cert, su


# ------------------------------------------------------------------------------------- the p-value
def direct_pvalue(su: int, n: int, B: int) -> float:
    """Direct computation of p_c(B) in exact rational arithmetic (zhat, b, the ceiling and the binomial distribution function)."""
    b = Fraction(B - 64, 960)
    zhat = Fraction(su, 15 * n)
    a = min(zhat, b)
    h = (a * math.log(float(a / b)) if a > 0 else 0.0) + float(1 - a) * math.log(float((1 - a) / (1 - b)))
    t1 = math.exp(-n * h)
    c = math.ceil(Fraction(su, 15))                     # ceil(n zhat) exactly
    cdf = sum(Fraction(math.comb(n, j)) * b ** j * (1 - b) ** (n - j) for j in range(0, min(c, n) + 1))
    t2 = math.e * float(cdf)
    return min(t1, t2)


def test_pvalue_equals_direct_computation():
    rng = np.random.default_rng(5)
    checked = {"hoeffding": 0, "bentkus": 0}
    for n in (20, 60, 150):
        for _ in range(40):
            su = int(rng.integers(0, 15 * n + 1))
            for B in (128, 256, 512):
                p, which = S32.cost_pvalue(su, n, B)
                ref = direct_pvalue(su, n, B)
                assert p == pytest.approx(ref, rel=1e-9, abs=1e-300)
                assert 0.0 <= p <= 1.0 and which in ("hoeffding", "bentkus", "tie")
                if which in checked:
                    checked[which] += 1
    assert checked["hoeffding"] > 0 and checked["bentkus"] > 0     # both terms are exercised


def test_edge_budgets_by_convention():
    for n in (1, 50, 1500):
        for su in (0, 7, 15 * n):
            assert S32.cost_pvalue(su, n, 64) == (1.0, "convention")
            assert S32.cost_pvalue(su, n, 1024) == (0.0, "convention")
    with pytest.raises(ZeroDivisionError):               # the formula is undefined at b = 0 and b = 1; the convention
        S32.h1(0.0, 0.0)                                 # is applied before it is evaluated
    with pytest.raises(ZeroDivisionError):
        S32.h1(0.5, 1.0)
    # every input stopped at 64 shots: p = (1 - b)^n; every input at 1024 shots: p = 1 below B = 1024
    n = 300
    for B in (128, 256, 512):
        b = (B - 64) / 960
        assert S32.cost_pvalue(0, n, B)[0] == pytest.approx((1 - b) ** n, rel=1e-12)
        assert S32.cost_pvalue(15 * n, n, B)[0] == 1.0
    assert S32.h1(0.0, 0.2) == pytest.approx(-math.log(0.8), rel=1e-15) and S32.h1(0.2, 0.2) == 0.0


def test_monotone_in_budget():
    rng = np.random.default_rng(6)
    for n in (10, 500, 1500, 6000, 10000):
        for su in list(rng.integers(0, 15 * n + 1, size=60)) + [0, 1, 15 * n]:
            ps = [S32.cost_pvalue(int(su), n, B)[0] for B in S32.BUDGETS]
            assert all(ps[i + 1] <= ps[i] for i in range(len(ps) - 1)), (n, su, ps)
    pv = {B: np.full((3, 20), 0.5) for B in S32.BUDGETS}
    assert S32.monotone_problems(pv) == []
    pv[512] = pv[512].copy()
    pv[512][1, 4] = 0.6
    assert len(S32.monotone_problems(pv)) == 1


def test_integer_ceiling():
    mismatch = 0
    for n in (1500, 6000, 10000):
        for su in range(0, 15 * 400):
            exact = math.ceil(Fraction(su, 15))
            assert S32.ceil_n_zhat(su) == exact
            if math.ceil(n * (su / (15 * n))) != exact:
                mismatch += 1
                if mismatch <= 25:                   # the module's Bentkus term uses the exact ceiling
                    p, _w = S32.cost_pvalue(su, n, 512)
                    b = (512 - 64) / 960
                    t1 = math.exp(-n * S32.h1(min(su / (15 * n), b), b))
                    t2 = math.e * float(S32.binom.cdf(exact, n, b))
                    assert p == min(t1, t2)
    assert mismatch > 0                              # a float ceiling would differ on some records
    assert S32.sum_u([64, 128, 256, 512, 1024]) == 26 and S32.sum_u(np.full(7, 1024.0)) == 105
    with pytest.raises(SystemExit):
        S32.sum_u([64, 100])


# ------------------------------------------------------------------------------------- boundary distributions
def _boundary_distributions(B: int) -> list:
    """Five-atom distributions with E[N] = B exactly: the {64, 1024} two-point law, the point mass at B, and the two-point law
    on the neighbouring stages (weight 1/3 on the upper one) mixed half and half with the first."""
    i = int(np.flatnonzero(ATOMS == B)[0])
    q = (B - 64) / 960
    two = np.zeros(5)
    two[0], two[4] = 1 - q, q
    point = np.zeros(5)
    point[i] = 1.0
    nb = np.zeros(5)
    nb[i - 1], nb[i + 1] = 2 / 3, 1 / 3
    return [two, point, 0.5 * two + 0.5 * nb]


@pytest.mark.parametrize("B", [128, 256, 512])
def test_rejection_rate_at_most_level_on_boundary(B):
    rng = np.random.default_rng(B)
    R, n = 2000, 300
    for probs in _boundary_distributions(B):
        assert float(probs @ ATOMS) == pytest.approx(B, abs=1e-9)
        su = rng.multinomial(n, probs, size=R) @ U_ATOMS
        for B2 in [x for x in S32.BUDGETS if 64 < x <= B]:        # H: E[N] > B2 is true for every B2 <= B
            ps = np.array([S32.cost_pvalue(int(s), n, B2)[0] for s in su])
            for level in (0.1, 0.02, 0.1 / 60):
                rate = float((ps <= level).mean())
                assert rate <= level + 3 * math.sqrt(level * (1 - level) / R), (B, B2, probs, level, rate)


# ------------------------------------------------------------------------------------- selection
def test_cost_test_off_equals_existing_selection_and_brute_force(stored):
    for s in SEEDS:
        d, yc, alpha, cost, m, cert, su = _seed_inputs(stored, s)
        pt, yt = np.asarray(d["p_exact_test"]), d["y_test"]
        off = S32.cost_array(cost, np.ones((3, 20), bool))
        assert np.array_equal(off, cost)
        assert A1.select_and_deploy(cert, m, len(yc), off, pt, yt, s, alpha) == \
            A1.select_and_deploy(cert, m, len(yc), cost, pt, yt, s, alpha)
        pv, _w = S32.pvalue_table(su, len(yc))
        for dB in S32.DELTA_BS:
            for B in S32.BUDGETS:
                passed = pv[B] <= dB / 60
                cB = S32.cost_array(cost, passed)
                assert np.array_equal(cB[:15], cost[:15])
                assert np.isinf(cB[15:][~passed]).all() and np.array_equal(cB[15:][passed], cost[15:][passed])
                by = A1.select_and_deploy(cert, m, len(yc), cB, pt, yt, s, alpha)[1][str(B)]
                cands = [(c, h) for c in range(18) for h in range(20) if cert[c, h] and
                         (cost[c, h] <= B + 1e-9 if c < 15 else (passed[c - 15, h] and cost[c, h] <= B + 1e-9))]
                if not cands:
                    assert by is None
                    continue
                c, h = S32.config_index(by["policy"], by["lambda"], by["dshot"])
                assert m[c, h] == max(m[x] for x in cands) and (c, h) == [x for x in cands if m[x] == m[c, h]][0]


def test_candidate_sets_are_nested(stored):
    for s in SEEDS:
        d, yc, alpha, cost, m, cert, su = _seed_inputs(stored, s)
        pv, _w = S32.pvalue_table(su, len(yc))
        for B in S32.BUDGETS:
            off = S32.candidate_mask(cert, cost, B)
            c01 = S32.candidate_mask(cert, S32.cost_array(cost, pv[B] <= 0.01 / 60), B)
            c1 = S32.candidate_mask(cert, S32.cost_array(cost, pv[B] <= 0.1 / 60), B)
            assert not (c01 & ~c1).any() and not (c1 & ~off).any()
        for dB in S32.DELTA_BS:
            for a, b in zip(S32.BUDGETS[:-1], S32.BUDGETS[1:]):
                assert not ((pv[a] <= dB / 60) & ~(pv[b] <= dB / 60)).any()
        assert not (pv[64] <= 0.1 / 60).any() and (pv[1024] <= 0.01 / 60).all()


def test_analyse_seed_on_synthetic_seeds(stored):
    st8 = {r["seed"]: r for r in json.loads((stored / "cc_s8_fs_levels_sb_ts.json").read_text())["per_seed"]}
    for s in SEEDS:
        with np.load(stored / "instances" / f"cc_sb_ts_seed{s}.npz") as d:
            row = S32.analyse_seed(d, s, st8[s])
        assert len(row["ladder"]) == 60 and row["n_certified"] == st8[s]["procedures"]["fs_d54"]["n_certified"]
        for x in row["ladder"]:
            assert x["min_term"]["64"] == "convention" and x["min_term"]["1024"] == "convention"
            assert x["p"]["64"] == 1.0 and x["p"]["1024"] == 0.0
        for dB in S32.DELTA_BS:
            blk = row["by_delta_B"][str(dB)]
            for B in S32.BUDGETS:
                x = blk["by_budget"][str(B)]
                assert x is not None
                assert x["cal_mean_shots"] <= B + 1e-9 and x["test_mean_shots_at_or_below_B"] == (x["test_mean_shots"] <= B)
                if x["policy"] == "ladder":
                    assert x["p_cost"] <= dB / 60
                else:
                    assert x["p_cost"] is None and x["test_mean_shots"] == float(x["policy"][1:])
            assert blk["n_cost_certified_ladder"]["64"] == 0 and blk["n_cost_certified_ladder"]["1024"] == 60
        assert row["by_delta_B"]["0.01"]["by_budget"]["1024"]["same_configuration_as_stored_fs_d54"]


def test_tampered_ladder_cost_and_stored_values_stop(stored):
    d, yc, alpha, cost, m, cert, su = _seed_inputs(stored, 0)
    bad = cost.copy()
    bad[16, 3] += 1e-9
    with pytest.raises(SystemExit):
        S32.ladder_sum_u(np.asarray(d["p_exact_cal"]), 0, None, bad)
    st8 = {r["seed"]: r for r in json.loads((stored / "cc_s8_fs_levels_sb_ts.json").read_text())["per_seed"]}
    row = json.loads(json.dumps(st8[1]))
    x = row["procedures"]["fs_d54"]["by_budget"]["256"]
    x["cal_cov"] = x["cal_cov"] - 1e-15
    with np.load(stored / "instances" / "cc_sb_ts_seed1.npz") as dd:
        with pytest.raises(SystemExit):
            S32.analyse_seed(dd, 1, row)


def test_paired_summary():
    z = S32.paired_summary([0.0, 0.0, 0.0])
    assert z["ci95_t"] is None and z["status"] == "all seeds: difference 0"
    same = S32.paired_summary([0.1, 0.1, 0.1])
    assert same["ci95_t"] is None and same["status"].startswith("all seeds: the same difference") and same["sd"] == 0.0
    c = S32.paired_summary([0.01, -0.02, 0.03, 0.0])
    assert c["status"] == "computed" and c["ci95_t"][0] < c["mean"] < c["ci95_t"][1] and c["n_zero"] == 1
    assert S32.paired_summary([])["n"] == 0 and S32.paired_summary([0.5])["ci95_t"] is None


def test_json_safe():
    obj, n = S32.json_safe({"a": [1.0, float("inf"), {"b": float("nan")}], "c": None, "d": 2})
    assert obj == {"a": [1.0, None, {"b": None}], "c": None, "d": 2} and n == 2


# ------------------------------------------------------------------------------------- end to end
def _reject_constant(x):
    raise ValueError(f"non-finite constant {x} in the output")


def test_end_to_end(stored, tmp_path):
    od = tmp_path / "out"
    r = _run(stored, od, "--checks-only")
    assert r["regression"]["structural"]["pass"]
    assert not od.exists() or not any(od.iterdir())
    out = _run(stored, od)
    p = od / "cc_s32_budget_certificate_sb_ts.json"
    blob = json.loads(p.read_text(encoding="utf-8"), parse_constant=_reject_constant)
    pv = blob["provenance"]
    assert pv["plan_sha256"] == S32.PLAN_SHA256 and pv["audit_sha256_embedded"] == S32.AUDIT_SHA256
    assert pv["thread_env"] == {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    assert set(pv["dumps_sha256"]) == {f"cc_sb_ts_seed{s}.npz" for s in SEEDS}
    assert blob["regression"]["frozen_files_sha256"]["all_equal_D21_before_and_after"]
    with pytest.raises(SystemExit):
        _run(stored, od)
    st8 = {r["seed"]: r for r in json.loads((stored / "cc_s8_fs_levels_sb_ts.json").read_text())["per_seed"]}
    sm = out["summary"]
    for dB in S32.DELTA_BS:
        for B in S32.BUDGETS:
            b = sm["by_delta_B"][str(dB)]["by_budget"][str(B)]
            st = [st8[s]["procedures"]["fs_d54"]["by_budget"][str(B)] for s in SEEDS]
            assert b["stored_fs_d54"]["n_ladder"] == sum(x is not None and x["policy"] == "ladder" for x in st)
            assert b["n_test_mean_shots_at_or_below_B"] == sum(
                r["by_delta_B"][str(dB)]["by_budget"][str(B)]["test_mean_shots"] <= B for r in blob["per_seed"])
        f5 = sm["by_delta_B"][str(dB)]["five_budgets"]
        assert f5["deployed_seeds_five_budgets"] == 5 * len(SEEDS)
        assert sm["by_delta_B"][str(dB)]["by_budget"]["1024"]["test_cov_difference_vs_stored_fs_d54_all_seeds"]["status"] \
            == "all seeds: difference 0"
    _run(stored, od, "--label", "rerun")
    assert (od / "cc_s32_budget_certificate_sb_ts_rerun.json").exists()


def test_tampered_stored_s8_aborts_without_output(stored, tmp_path):
    rd = tmp_path / "res"
    shutil.copytree(stored, rd)
    f = rd / "cc_s8_fs_levels_sb_ts.json"
    b = json.loads(f.read_text())
    x = b["per_seed"][2]["procedures"]["fs_d54"]["by_budget"]["512"]
    x["test_cov"] = x["test_cov"] + (1e-15 if x["test_cov"] < 1 else -1e-15)
    f.write_text(json.dumps(b), encoding="utf-8")
    od = tmp_path / "out"
    with pytest.raises(SystemExit):
        _run(rd, od)
    assert not (od / "cc_s32_budget_certificate_sb_ts.json").exists()


def test_plan_hash_refusal(stored, tmp_path, monkeypatch):
    monkeypatch.setattr(S32, "PLAN_SHA256", "0" * 64)
    with pytest.raises(SystemExit):
        _run(stored, tmp_path / "o")
    assert not (tmp_path / "o").exists()


def test_worker_pool_equals_inline(stored, tmp_path):
    a = _run(stored, tmp_path / "a", workers="1")
    b = _run(stored, tmp_path / "b", workers="2")
    assert a["summary"] == b["summary"] and a["per_seed"] == b["per_seed"]


def test_runner_registered_third_tag_and_log(stored, tmp_path, monkeypatch):
    import run_s32_s33 as RUN
    rd = tmp_path / "res3"
    shutil.copytree(stored, rd)
    for s in SEEDS:
        shutil.copy(rd / "instances" / f"cc_sb_ts_seed{s}.npz", rd / "instances" / f"cc_mg_ts_seed{s}.npz")
    shutil.copy(rd / "cc_s8_fs_levels_sb_ts.json", rd / "cc_s8_fs_levels_mg_ts.json")
    monkeypatch.setattr(RUN, "THIRD_SEEDS", SEEDS)
    monkeypatch.delitem(S32.TAG_SEEDS, "mg_ts", raising=False)
    monkeypatch.delitem(S32.DATASET, "mg_ts", raising=False)
    od = tmp_path / "o3"
    args = ["--analyses", "s32", "--tags", "mg_ts", "--workers", "1", "--min-free-gb", "0", "--results-dir", str(rd),
            "--out-dir", str(od)]
    with pytest.raises(SystemExit):
        RUN.main(args + ["--checks-only", "--write-logs"])
    RUN.main(args + ["--checks-only"])
    assert not od.exists() or not any(od.iterdir())
    written = RUN.main(args + ["--write-logs"])
    assert [p.name for p in written] == ["cc_s32_budget_certificate_mg_ts.json"]
    out = json.loads(written[0].read_text(encoding="utf-8"))
    assert out["config"]["role"].startswith("third dataset") and out["config"]["dataset"] == "mg"
    log = (od / "log_s32_budget_certificate.txt").read_text(encoding="utf-8")
    assert "PASS cost test off equals the stored S8 fs_d54" in log and "SHA-256 cc_s32_budget_certificate_mg_ts.json" in log
    with pytest.raises(SystemExit):                  # the log (and the output) exist: nothing is overwritten
        RUN.main(args + ["--write-logs"])
    assert (od / "log_s32_budget_certificate.txt").read_text(encoding="utf-8") == log


def test_import_changes_no_frozen_file():
    assert all(v["match"] for v in S17.frozen_state().values())
    assert S32.PLAN_SHA256 == "c6e6656e95525ad95985266d388503c49fad023b8c30d2413d089e533ca21616"
    assert S32.LEVEL == A1.DELTA_FWER / 54 and S32.DELTA_BS == (0.01, 0.1) and S32.N_LADDER == 60
