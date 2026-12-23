# -*- coding: utf-8 -*-
"""Tests for scripts/20_analysis/cc_s29_round_charge.py (S29, plan v15 section 1 and section 4).

Synthetic dumps and stored files built by the project's own S6 / S8 / S11 / S23 functions only (no real result file is read).
The S23 tables are a light version for speed: the real CP tables (Q0p, Q1, Q2, Q4a) and KT betting tables (Q4b), and for Q3 a CP
table at delta_shot / 61 on the same 61 check times (the real confidence-sequence tables take minutes); the synthetic stored S23
file is produced with the same tables by S23.family_task, so the digest regression is exercised as in the real run.
  * rounds: ladder stage index; family rounds from np.searchsorted(times, shots, side='right') for an accepted input, an input
    deferred at the last time, an unresolved input and an empty-intersection deferral (side='left' would count one less); on
    every family the unresolved inputs count all check times
  * cost selection: s_0 equals the calibration cost exactly and kappa = 0 reproduces A1.select_and_deploy; the deployment at every
    kappa is the largest calibration coverage among certified configurations with s_kappa <= B (brute force); fixed chains keep
    s_kappa = M; calibration rounds equal a hand count and a tampered cost stops the run
  * structural properties (fixed deployments invariant in kappa, calibration coverage not increasing in kappa) on real seeds and
    the check catching crafted violations; paired summary with sd 0; the plan section 5 sentence filled from result dicts
  * end to end: checks-only writes nothing, output once, refusal to overwrite, the family rounds equal an independent
    recomputation, tampered stored values (S8, S23, S6, S26, table digest) abort without output, worker pool equals inline,
    plan-hash refusal, a runner-registered third tag, importing changes no frozen file
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts" / "20_analysis"
sys.path.insert(0, str(SCRIPTS))

import cc_a1_fixed_sequence as A1  # noqa: E402
import cc_e2_heterogeneity as E2  # noqa: E402
import cc_s6_early_deferral as S6  # noqa: E402
import cc_s8_fs_levels as S8  # noqa: E402
import cc_s11_fine_fixed as S11  # noqa: E402
import cc_s17_frontier_gap as S17  # noqa: E402
import cc_s23_sequential_baselines as S23  # noqa: E402
import cc_s29_round_charge as S29  # noqa: E402

SEEDS = [0, 1, 2]
N = (400, 1500, 1200)


# ------------------------------------------------------------------------------------- fixtures
def light_tables() -> dict:
    tables = {}
    for F in ("Q0p", "Q1", "Q2", "Q4a"):
        times = S23.family_times(F)
        by = {}
        for dsh in S23.DSHOTS:
            levels = [S23.family_level(F, dsh, i + 1) for i in range(len(times))]
            tabs = [S23.cp_table(t, eta) for t, eta in zip(times, levels)]
            by[dsh] = {k: [tb[k] for tb in tabs] for k in ("lo", "hi", "und", "ove")}
            by[dsh]["level"] = levels
        tables[F] = {"times": list(times), "intersect": S23.INTERSECT[F], "by_dsh": by, "kind": "cp"}
    by = {}
    for dsh in S23.DSHOTS:
        tabs = [S23.cp_table(t, dsh / 61) for t in S23.TIMES_Q2]
        by[dsh] = {k: [tb[k] for tb in tabs] for k in ("lo", "hi", "und", "ove")}
        by[dsh]["level"] = [dsh / 61] * 61
    tables["Q3"] = {"times": list(S23.TIMES_Q2), "intersect": False, "by_dsh": by, "kind": "cp-substitute (test only)"}
    by = {}
    for dsh in S23.DSHOTS:
        tabs = [S23.kt_table(t, dsh) for t in S23.TIMES_Q4B]
        by[dsh] = {k: [tb[k] for tb in tabs] for k in ("lo", "hi", "und", "ove")}
        by[dsh]["level"] = [dsh] * len(S23.TIMES_Q4B)
    tables["Q4b"] = {"times": list(S23.TIMES_Q4B), "intersect": True, "by_dsh": by, "kind": "kt"}
    tables["Q0"] = tables["Q0p"]
    return tables


@pytest.fixture(scope="module")
def tables():
    return light_tables()


def _dump(path: Path, s: int):
    rng = np.random.default_rng(800 + s)
    arrays = {"seed": np.array(s)}
    for name, m in zip(("dev", "cal", "test"), N):
        q = np.where(rng.random(m) < 0.55, rng.beta(0.15, 0.15, m), rng.uniform(0.25, 0.75, m)).clip(1e-6, 1 - 1e-6)
        arrays[f"p_exact_{name}"] = np.stack([1 - q, q], 1)
        arrays[f"y_{name}"] = (rng.random(m) < q).astype(np.int8)
    np.savez(path, **arrays)


def _write(path: Path, blob):
    path.write_text(json.dumps(blob, default=float), encoding="utf-8")


def _make_inputs(root: Path, tag: str, seeds, tables):
    rd = root / f"res_{tag}"
    inst = rd / "instances"
    inst.mkdir(parents=True)
    s6, s8, s11, s23, s26 = [], [], [], [], []
    S23._init_worker(tables)
    for s in seeds:
        f = inst / f"cc_{tag}_seed{s}.npz"
        _dump(f, s)
        with np.load(f) as d:
            r6 = S6.analyse_seed(d)
            r11 = S11.analyse_seed(d)
            s8.append(S8.analyse_seed(d, procs=("fs_d54",)))
            pc = np.asarray(d["p_exact_cal"])
        s6.append(r6)
        s11.append(r11)
        fam = S23.family_task({"seed": s, "dump": str(f), "stored_s11": {k: r11[k] for k in ("fixed9", "M_star", "M_star_record")}})
        s23.append({"seed": s, "families": fam["families"]})
        C = r6["policies"]["C"]
        c_s = None
        if C["certified"]:
            trc = E2.ladder_sim(pc, np.random.default_rng(1000 + s))
            c_s = float(S6.decide_C(trc, C["lambda"], C["dshot"])[2].mean())
        s26.append({"seed": s, "ED": {"c_s": c_s}})
    _write(rd / f"cc_s6_early_deferral_{tag}.json", {"per_seed": s6})
    _write(rd / f"cc_s11_fine_fixed_{tag}.json", {"per_seed": s11})
    _write(rd / f"cc_s8_fs_levels_{tag}.json", {"per_seed": s8})
    _write(rd / f"cc_s23_sequential_baselines_{tag}.json",
           {"provenance": {"tables": {"digest_sha256": S23.table_digest(tables)}}, "per_seed": s23})
    _write(rd / f"cc_s26_ed_matched_cost_{tag}.json", {"per_seed": s26})
    # the other main tag: the same synthetic S8 rows (only its ladder count is read)
    shutil.copy(rd / f"cc_s8_fs_levels_{tag}.json", rd / "cc_s8_fs_levels_q12_ts.json")
    return rd


@pytest.fixture(scope="module")
def stored(tmp_path_factory, tables):
    return _make_inputs(tmp_path_factory.mktemp("s29"), "sb_ts", SEEDS, tables)


def _ladder_k0(rd, tag="sb_ts"):
    rows = json.loads((rd / f"cc_s8_fs_levels_{tag}.json").read_text())["per_seed"]
    return sum(1 for r in rows for B in ("256", "512", "1024")
               if (r["procedures"]["fs_d54"]["by_budget"][B] or {}).get("policy") == "ladder")


@pytest.fixture(autouse=True)
def small_plan(monkeypatch, stored):
    monkeypatch.setitem(S29.TAG_SEEDS, "sb_ts", SEEDS)
    monkeypatch.setitem(S29.TAG_SEEDS, "q12_ts", SEEDS)
    monkeypatch.setattr(S29, "EXPECTED_MAIN_LADDER_K0", 2 * _ladder_k0(stored))


def _run(rd, od, tables, *extra, tag="sb_ts", workers="1"):
    return S29.main(["--tag", tag, "--results-dir", str(rd), "--out-dir", str(od), "--workers", workers,
                     "--min-free-gb", "0", *extra], tables=tables)


def _synth(n, seed):
    rng = np.random.default_rng(seed)
    q = np.where(rng.random(n) < 0.5, rng.beta(0.12, 0.12, n), rng.uniform(0.2, 0.8, n)).clip(1e-6, 1 - 1e-6)
    return np.stack([1 - q, q], 1), (rng.random(n) < q).astype(int)


# ------------------------------------------------------------------------------------- rounds
def test_ladder_rounds():
    assert list(S29.ladder_rounds([64, 128, 256, 512, 1024])) == [1, 2, 3, 4, 5]
    with pytest.raises(SystemExit):
        S29.ladder_rounds([100])


def test_family_rounds_artificial_record():
    times = [16, 512, 1024]
    # inputs: 0 accepted at 16, 1 deferred at the last time, 2 unresolved, 3 empty intersection at 512, 4 accepted at 512
    und = np.array([[0.9, 0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0, 0.9], [0.0, 0.0, 0.0, 0.0, 0.0]])
    ove = np.array([[1.0, 1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0, 1.0], [1.0, 0.1, 1.0, 1.0, 1.0]])
    empty = np.zeros((3, 5), bool)
    empty[1, 3] = True
    m = {"times": times, "und": und, "ove": ove, "lab": np.ones((3, 5), np.int8), "empty": empty}
    acc, _pred, shots, emp = S23.stop_decide(m, 0.5)
    assert list(acc) == [True, False, False, False, True] and list(emp) == [False, False, False, True, False]
    assert list(shots) == [16, 1024, 1024, 512, 512]
    r = S29.family_rounds(times, shots)
    assert list(r) == [1, 3, 3, 2, 2]
    assert list(np.searchsorted(times, shots, side="left")) == [0, 2, 2, 1, 1]       # side='left' undercounts
    with pytest.raises(SystemExit):
        S29.family_rounds(times, [100.0])


def test_family_rounds_on_every_family(tables):
    p, y = _synth(2500, 3)
    rec = S23.grid16_record(p[:, 1], np.random.default_rng(9))
    for F in S23.FAMILIES:
        times = tables[F]["times"]
        mats = S23.family_mats(tables, F, rec)
        for lam in (0.02, 0.3, 0.9):
            acc, _p, sh, emp = S23.stop_decide(mats[0.05], lam)
            r = S29.family_rounds(times, sh)
            assert r.min() >= 1 and r.max() <= S29.N_TIMES[F] == len(times)
            assert np.array_equal(r, np.array([int(np.sum(np.asarray(times) <= x)) for x in sh]))
            unresolved = (~acc) & (sh == 1024)
            assert (r[unresolved] == S29.N_TIMES[F]).all()
            if emp.any():
                assert (r[emp] == np.searchsorted(times, sh[emp]) + 1).all()


# ------------------------------------------------------------------------------------- cost selection
def _seed_inputs(stored, s):
    d = np.load(stored / "instances" / f"cc_sb_ts_seed{s}.npz")
    yc = d["y_cal"].astype(int)
    alpha = A1.alpha_from_dev(d)
    acc, err, cost = A1.config_decisions(np.asarray(d["p_exact_cal"]), yc, A1.SEED_CAL, s)
    m, k = acc.sum(-1), err.sum(-1)
    p = A1.binom_pvalues(k, m, alpha)
    cert = A1.fixed_sequence_reject(p, A1.primary_order(A1.LAMBDA_GRID), S29.LEVEL)
    return d, yc, alpha, cost, m, cert


def test_kappa0_equals_existing_selection_and_brute_force(stored):
    for s in SEEDS:
        d, yc, alpha, cost, m, cert = _seed_inputs(stored, s)
        rounds = S29.calibration_rounds(np.asarray(d["p_exact_cal"]), s, cost)
        assert (rounds[:15] == 1.0).all() and (rounds[15:] >= 1.0).all() and (rounds[15:] <= 5.0).all()
        s0 = S29.shifted_cost(cost, rounds, 0)
        assert np.array_equal(s0, cost)
        pt, yt = np.asarray(d["p_exact_test"]), d["y_test"]
        assert A1.select_and_deploy(cert, m, len(yc), s0, pt, yt, s, alpha) == \
            A1.select_and_deploy(cert, m, len(yc), cost, pt, yt, s, alpha)
        for kappa in S29.KAPPAS:
            sk = S29.shifted_cost(cost, rounds, kappa)
            assert np.array_equal(sk[:15], cost[:15])
            _c, by = A1.select_and_deploy(cert, m, len(yc), sk, pt, yt, s, alpha)
            for B in S29.BUDGETS:
                cands = [(c, h) for c in range(18) for h in range(20) if cert[c, h] and sk[c, h] <= B + 1e-9]
                if not cands:
                    assert by[str(B)] is None
                    continue
                best = max(m[c, h] for c, h in cands)
                c, h = S29.config_index(by[str(B)]["policy"], by[str(B)]["lambda"], by[str(B)]["dshot"])
                assert m[c, h] == best and sk[c, h] <= B + 1e-9 and by[str(B)]["cal_cost"] == sk[c, h]


def test_calibration_rounds_hand_count_and_tamper(stored):
    d, yc, alpha, cost, m, cert = _seed_inputs(stored, 0)
    pc = np.asarray(d["p_exact_cal"])
    rounds = S29.calibration_rounds(pc, 0, cost)
    traj = A1.ladder_sim(pc, np.random.default_rng(1000))
    _a, _p, sh = A1.ladder_decide(traj, A1.LAMBDA_GRID[7], A1.DSHOT_GRID[1])
    hand = np.mean([{64: 1, 128: 2, 256: 3, 512: 4, 1024: 5}[int(x)] for x in sh])
    assert rounds[16, 7] == pytest.approx(hand, abs=0)
    bad = cost.copy()
    bad[16, 7] += 1e-9
    with pytest.raises(SystemExit):
        S29.calibration_rounds(pc, 0, bad)


def test_structural_properties_on_real_seeds(stored):
    st8 = {r["seed"]: r for r in json.loads((stored / "cc_s8_fs_levels_sb_ts.json").read_text())["per_seed"]}
    for s in SEEDS:
        with np.load(stored / "instances" / f"cc_sb_ts_seed{s}.npz") as d:
            row = S29.main_part(d, s, st8[s])
        assert S29.structural_problems(row["by_kappa"], s) == []
        for B in S29.BUDGETS:
            x0 = row["by_kappa"]["0"][str(B)]
            for k in S29.KAPPAS:
                x = row["by_kappa"][str(k)][str(B)]
                assert x["cal_shifted_cost_s_kappa"] <= B + 1e-9
                assert x["cal_cost_kappa"] == pytest.approx(x["cal_mean_shots"] + k * x["cal_mean_rounds"])
                assert x["test_cost_kappa"] == pytest.approx(x["test_mean_shots"] + k * x["test_mean_rounds"])
                if x["policy"] != "ladder":
                    assert x["cal_mean_rounds"] == 1.0 and x["test_mean_rounds"] == 1.0
                if x0["policy"] != "ladder":
                    assert (x["policy"], x["lambda"], x["dshot"]) == (x0["policy"], x0["lambda"], x0["dshot"])


def _dep(pol, cov, lam=0.1, dsh=0.05):
    return {"policy": pol, "lambda": lam, "dshot": dsh, "cal_cov": cov}


def test_structural_check_catches_violations():
    ok = {str(k): {str(B): _dep("M64", 0.5) for B in S29.BUDGETS} for k in S29.KAPPAS}
    assert S29.structural_problems(ok, 0) == []
    moved = json.loads(json.dumps(ok))
    moved["64"]["256"] = _dep("M128", 0.5)
    assert any("fixed deployment" in x for x in S29.structural_problems(moved, 0))
    up = {str(k): {str(B): _dep("ladder", 0.5) for B in S29.BUDGETS} for k in S29.KAPPAS}
    up["256"]["512"] = _dep("ladder", 0.6)
    assert any("increases" in x for x in S29.structural_problems(up, 0))
    gone = json.loads(json.dumps(ok))
    gone["16"]["64"] = None
    assert any("no deployment" in x for x in S29.structural_problems(gone, 0))


def test_paired_summary():
    z = S29.paired_summary([0.0, 0.0, 0.0])
    assert z["ci95_t"] is None and z["status"] == "all seeds: difference 0"
    c = S29.paired_summary([0.01, -0.02, 0.03, 0.0])
    assert c["status"] == "computed" and c["ci95_t"][0] < c["mean"] < c["ci95_t"][1] and c["n_zero"] == 1
    assert S29.paired_summary([])["n"] == 0 and S29.paired_summary([0.5])["ci95_t"] is None


def _fake_out(alpha, deps):
    """deps[kappa][B] = (policy, risk) per seed: list of seeds."""
    rows = []
    for i, a in enumerate(alpha):
        bk = {}
        for k in S29.KAPPAS:
            bk[str(k)] = {}
            for B in S29.BUDGETS:
                pol, risk = deps[str(k)][str(B)][i]
                bk[str(k)][str(B)] = None if pol is None else {"policy": pol, "test_risk": risk}
        rows.append({"seed": i, "alpha": a, "by_kappa": bk})
    return {"per_seed": rows}


def test_sentence_values():
    def deps(lad_at_64):
        out = {}
        for k in S29.KAPPAS:
            out[str(k)] = {}
            for B in S29.BUDGETS:
                if k == 64:
                    out[str(k)][str(B)] = [("ladder" if (B in (256, 512, 1024) and lad_at_64) else "M64", 0.05), ("M128", None)]
                else:
                    out[str(k)][str(B)] = [("ladder", 0.2), ("M64", 0.09)]
        return out
    o1 = _fake_out([0.1, 0.1], deps(True))
    o2 = _fake_out([0.1, 0.1], deps(False))
    v = S29.sentence_values({"q12_ts": o1, "sb_ts": o2})
    r = v["by_kappa"]["64"]
    assert r == {"n_ladder_B_ge_256": 3, "n_cases_B_ge_256": 12, "D_deployments": 20, "m_test_risk_at_or_below_alpha": 10}
    assert v["by_kappa"]["0"]["n_ladder_B_ge_256"] == 6 and v["by_kappa"]["0"]["m_test_risk_at_or_below_alpha"] == 10
    assert "deploys the ladder in 3 of the $120$ cases" in v["sentence"] and "in 10 of the 20 deployments" in v["sentence"]
    assert v["fixed_text_consistent"] is False                     # 12 cases, not 120
    with pytest.raises(ValueError):
        S29.sentence_values({"q12_ts": o1})


# ------------------------------------------------------------------------------------- end to end
def test_end_to_end(stored, tables, tmp_path):
    od = tmp_path / "out"
    r = _run(stored, od, tables, "--checks-only")
    assert r["regression"]["structural"]["pass"] and r["regression"]["families_part_b"]["table_digest"]["equal"]
    assert not od.exists() or not any(od.iterdir())
    out = _run(stored, od, tables)
    p = od / "cc_s29_round_charge_sb_ts.json"
    blob = json.loads(p.read_text(encoding="utf-8"))
    assert blob["provenance"]["plan_sha256"] == S29.PLAN_SHA256 and blob["provenance"]["tables"]["injected_by_caller"]
    with pytest.raises(SystemExit):
        _run(stored, od, tables)
    # kappa = 0 equals the stored S8 by_budget (selected keys) and every kappa has 5 x 3 deployments
    st8 = {r["seed"]: r for r in json.loads((stored / "cc_s8_fs_levels_sb_ts.json").read_text())["per_seed"]}
    for r in blob["per_seed"]:
        for B in S29.BUDGETS:
            x, y = r["by_kappa"]["0"][str(B)], st8[r["seed"]]["procedures"]["fs_d54"]["by_budget"][str(B)]
            assert (x["policy"], x["lambda"], x["dshot"], x["test_cov"]) == (y["policy"], y["lambda"], y["dshot"], y["test_cov"])
            assert x["cal_shifted_cost_s_kappa"] == y["cal_cost"]
    # family rounds equal an independent recomputation (Q1 and C on seed 1)
    st23 = {r["seed"]: r for r in json.loads((stored / "cc_s23_sequential_baselines_sb_ts.json").read_text())["per_seed"]}
    st6 = {r["seed"]: r for r in json.loads((stored / "cc_s6_early_deferral_sb_ts.json").read_text())["per_seed"]}
    with np.load(stored / "instances" / "cc_sb_ts_seed1.npz") as d:
        pt = np.asarray(d["p_exact_test"])
    fr = {r["seed"]: r for r in blob["families"]["per_seed"]}[1]
    q1 = st23[1]["families"]["Q1"]
    if q1["certified"]:
        rt = S23.grid16_record(pt[:, 1], np.random.default_rng(2001))
        _a, _p, sh, _e = S23.stop_decide(S23.family_mats(tables, "Q1", rt)[q1["dshot"]], q1["lambda"])
        assert fr["Q1"]["test_mean_rounds"] == pytest.approx(np.mean([sum(t <= x for t in S23.TIMES_Q1) for x in sh]))
    C = st6[1]["policies"]["C"]
    if C["certified"]:
        _a, _p, sh = S6.decide_C(E2.ladder_sim(pt, np.random.default_rng(2001)), C["lambda"], C["dshot"])
        assert fr["C"]["test_mean_rounds"] == pytest.approx(np.mean([S29.STAGES.index(int(x)) + 1 for x in sh]))
    fs = out["families"]["summary"]
    assert set(fs["families"]) == set(S29.FAMILIES_B) and set(fs["paired_same_seed"]) == set(S29.FAMILY_BASE)
    for kappa in S29.KAPPAS:
        assert out["summary"][str(kappa)]["n_deployments_five_budgets"] == 5 * len(SEEDS)
    _run(stored, od, tables, "--label", "rerun")
    assert (od / "cc_s29_round_charge_sb_ts_rerun.json").exists()


def _tamper(rd, what):
    if what == "s8":
        f = rd / "cc_s8_fs_levels_sb_ts.json"
        b = json.loads(f.read_text())
        x = b["per_seed"][0]["procedures"]["fs_d54"]["by_budget"]["256"]
        x["test_cov"] = x["test_cov"] + (1e-15 if x["test_cov"] < 1 else -1e-15)
    elif what == "s23":
        f = rd / "cc_s23_sequential_baselines_sb_ts.json"
        b = json.loads(f.read_text())
        fam = [F for F in S23.FAMILIES if b["per_seed"][2]["families"][F]["certified"]][0]
        b["per_seed"][2]["families"][fam]["test_shots"] += 1e-9
    elif what == "s6":
        f = rd / "cc_s6_early_deferral_sb_ts.json"
        b = json.loads(f.read_text())
        P = "C" if b["per_seed"][1]["policies"]["C"]["certified"] else "E"
        b["per_seed"][1]["policies"][P]["stop_stage_not_accepted"]["1024"] += 1
    elif what == "s26":
        f = rd / "cc_s26_ed_matched_cost_sb_ts.json"
        b = json.loads(f.read_text())
        r = [x for x in b["per_seed"] if x["ED"]["c_s"] is not None][0]
        r["ED"]["c_s"] += 1e-9
    else:
        f = rd / "cc_s23_sequential_baselines_sb_ts.json"
        b = json.loads(f.read_text())
        b["provenance"]["tables"]["digest_sha256"] = "0" * 64
    f.write_text(json.dumps(b), encoding="utf-8")


@pytest.mark.parametrize("what", ["s8", "s23", "s6", "s26", "digest"])
def test_tampered_stored_inputs_abort_without_output(stored, tables, tmp_path, what):
    rd = tmp_path / "res"
    shutil.copytree(stored, rd)
    _tamper(rd, what)
    od = tmp_path / "out"
    with pytest.raises(SystemExit):
        _run(rd, od, tables)
    assert not (od / "cc_s29_round_charge_sb_ts.json").exists()


def test_main_tag_count_check(stored, tables, tmp_path, monkeypatch):
    monkeypatch.setattr(S29, "EXPECTED_MAIN_LADDER_K0", S29.EXPECTED_MAIN_LADDER_K0 + 1)
    with pytest.raises(SystemExit):
        _run(stored, tmp_path / "o", tables, "--checks-only")


def test_worker_pool_equals_inline(stored, tables, tmp_path):
    a = _run(stored, tmp_path / "a", tables, workers="1")
    b = _run(stored, tmp_path / "b", tables, workers="2")
    assert a["summary"] == b["summary"] and a["per_seed"] == b["per_seed"] and a["families"] == b["families"]


def test_plan_hash_refusal(stored, tables, tmp_path, monkeypatch):
    monkeypatch.setattr(S29, "PLAN_SHA256", "0" * 64)
    with pytest.raises(SystemExit):
        _run(stored, tmp_path / "o", tables)
    assert not (tmp_path / "o").exists()


def test_runner_registered_third_tag(stored, tables, tmp_path, monkeypatch):
    import run_s29_s31 as RUN
    rd = tmp_path / "res3"
    shutil.copytree(stored, rd)
    for s in SEEDS:
        shutil.copy(rd / "instances" / f"cc_sb_ts_seed{s}.npz", rd / "instances" / f"cc_mg_ts_seed{s}.npz")
    for stem in ("cc_s6_early_deferral", "cc_s11_fine_fixed", "cc_s8_fs_levels", "cc_s23_sequential_baselines",
                 "cc_s26_ed_matched_cost"):
        shutil.copy(rd / f"{stem}_sb_ts.json", rd / f"{stem}_mg_ts.json")
    monkeypatch.setattr(RUN, "THIRD_SEEDS", SEEDS)
    monkeypatch.delitem(S29.TAG_SEEDS, "mg_ts", raising=False)
    RUN.register(S29)
    out = _run(rd, tmp_path / "o3", tables, tag="mg_ts")
    assert out["config"]["role"].startswith("third dataset")
    assert out["regression"]["structural"]["main_tags_kappa0_ladder_B_ge_256"]["total"] == S29.EXPECTED_MAIN_LADDER_K0
    monkeypatch.delitem(S29.TAG_SEEDS, "mg_ts", raising=False)


def test_import_changes_no_frozen_file():
    assert all(v["match"] for v in S17.frozen_state().values())
    assert S29.PLAN_SHA256 == "e7df56e7a9242bbbd05deffc5569f7db2efdfa3bb765d5dcf399729e401cc4b3"
