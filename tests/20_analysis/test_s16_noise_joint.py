# -*- coding: utf-8 -*-
"""Tests for scripts/20_analysis/cc_s16_noise_joint.py (S16, plan v11 section 3.6).

Synthetic inputs, plus the code-path regression against STORED A1 values on one real seed:
  * lookup-table decisions == cc_a1_fixed_sequence.config_decisions on all 360 configurations
  * selection and deployment == A1 (analyse_seed / select_and_deploy) with the A1 streams, all five budgets;
    a tampered stored value makes the regression fail
  * streams: calibration policy j <- default_rng([6100+seed, r, j]), test <- default_rng([6200+seed, r, j]),
    N3 blocks <- default_rng([6000+seed, r, 1])
  * cause-decomposition cells F, L, H by hand; e_c, E and the branch by hand
  * settings order = A3 settings_grid(); reference tags only N0 and N2 (kappa 2, (0.02, 0.10))
  * driver: part files per setting, resume with the same code, refusal of a part written by other code,
    refusal to overwrite the output, --label, the timing check writes nothing, regression failure aborts
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "20_analysis"))

import cc_a1_fixed_sequence as A1  # noqa: E402
import cc_a3_readout_noise as A3  # noqa: E402
import cc_e1_joint_grid as E1  # noqa: E402
import cc_s16_noise_joint as S16  # noqa: E402
from cc_risk_control import LAMBDA_GRID, DSHOT_GRID  # noqa: E402

RESULTS = ROOT / "results"


def _p1(n, seed, a=1.3, b=0.7):
    rng = np.random.default_rng(seed)
    return 0.5 + 0.5 * rng.beta(a, b, n) * rng.choice([-1, 1], n)


def _write_dump(path: Path, seed, n=(200, 600, 500)):
    rng = np.random.default_rng(700 + seed)
    arrays = {"seed": np.array(seed)}
    for name, m in zip(("dev", "cal", "test"), n):
        p1 = 0.5 + 0.5 * rng.beta(1.4, 0.6, m) * rng.choice([-1, 1], m)
        arrays[f"p_exact_{name}"] = np.stack([1 - p1, p1], 1)
        arrays[f"y_{name}"] = (rng.random(m) < p1).astype(int)
    np.savez(path, **arrays)


def _make_tag(rd: Path, tag: str, seeds):
    inst = rd / "instances"
    inst.mkdir(parents=True, exist_ok=True)
    per_seed = []
    for s in seeds:
        f = inst / f"cc_{tag}_seed{s}.npz"
        _write_dump(f, s)
        per_seed.append(A1.analyse_seed(np.load(f), procedures=("primary", "bonferroni")))
    (rd / f"cc_a1_fixed_sequence_{tag}.json").write_text(
        json.dumps({"per_seed": per_seed}, default=float), encoding="utf-8")


# ----------------------------------------------------------------------------------- lookup tables
@pytest.mark.parametrize("seed", [0, 5])
def test_lookup_equals_config_decisions_all_360(seed):
    p1 = _p1(1500, 11 + seed)
    y = (np.random.default_rng(seed).random(1500) < p1).astype(int)
    P = np.stack([1 - p1, p1], 1)
    a_ref, e_ref, c_ref = A1.config_decisions(P, y, 1000, seed)
    a, e, c = S16.grid_decisions(p1, y, lambda j: np.random.default_rng(1000 + seed))
    assert a.shape == (18, 20, 1500) and np.array_equal(a, a_ref)
    assert np.array_equal(e, e_ref)
    assert np.array_equal(c, c_ref)
    assert S16.lookup_equals_config_decisions(p1, y, seed)["pass"]


def test_deploy_config_equals_e1_functions():
    p1 = _p1(900, 3)
    P = np.stack([1 - p1, p1], 1)
    for pi in range(6):
        for j, dsh in enumerate(DSHOT_GRID):
            for h in (0, 7, 19):
                lam = LAMBDA_GRID[h]
                acc, pred, cost = S16.deploy_config(p1, pi, j, h, np.random.default_rng(55))
                if pi < 5:
                    M = E1.FIXED_MS[pi]
                    a_ref, p_ref = E1.fixed_decide(E1.fixed_sim(P, M, np.random.default_rng(55)), M, lam, dsh)
                    c_ref = float(M)
                else:
                    a_ref, p_ref, sh = E1.ladder_decide(E1.ladder_sim(P, np.random.default_rng(55)), lam, dsh)
                    c_ref = float(sh.mean())
                assert np.array_equal(acc, a_ref) and np.array_equal(pred[acc], p_ref[a_ref]) and cost == c_ref


# ----------------------------------------------------------------------------------- A1 code path
def test_regression_reproduces_a1_and_detects_tampering(tmp_path):
    _make_tag(tmp_path, "sb_ts", [0, 1])
    insts = [A3.Instance(tmp_path / "instances" / f"cc_sb_ts_seed{s}.npz", "wire0") for s in (0, 1)]
    a1 = json.loads((tmp_path / "cc_a1_fixed_sequence_sb_ts.json").read_text(encoding="utf-8"))
    reg = S16.regression_a1(insts, a1)
    assert reg["pass"], reg["mismatches"]
    assert any(r["procedures"]["primary"]["by_budget"].get("256") for r in a1["per_seed"])
    # tamper one deployed record
    for r in a1["per_seed"]:
        bb = r["procedures"]["primary"]["by_budget"]
        B = next((b for b in bb if bb[b]), None)
        if B:
            bb[B]["test_cov"] += 1e-9
            break
    reg = S16.regression_a1(insts, a1)
    assert not reg["pass"] and any("test_cov" in x for x in reg["mismatches"])


def test_select_equals_a1_select_and_deploy():
    rng = np.random.default_rng(9)
    p1t = _p1(700, 21)
    yt = (rng.random(700) < p1t).astype(int)
    m = rng.integers(0, 400, size=(18, 20))
    cost = np.tile(np.array([64, 128, 256, 512, 1024] + [0])[:, None, None], (1, 3, 20)).reshape(18, 20).astype(float)
    cost[15:] = rng.uniform(70, 600, size=(3, 20))
    cert = rng.random((18, 20)) < 0.3
    certified, by_budget = A1.select_and_deploy(cert, m, 400, cost, np.stack([1 - p1t, p1t], 1), yt, 4, 0.1)
    mine_cert, sel = S16.select(cert, m, 400, cost, A1.BUDGETS)
    assert len(mine_cert) == len(certified)
    for B in A1.BUDGETS:
        ref = by_budget[str(B)]
        if ref is None:
            assert sel[B] is None
            continue
        c, h, ccov, ccost = sel[B]
        pi, j = divmod(c, 3)
        assert (A1.POLICIES[pi], float(LAMBDA_GRID[h]), float(DSHOT_GRID[j])) == (ref["policy"], ref["lambda"],
                                                                                   ref["dshot"])
        assert ccov == ref["cal_cov"] and ccost == ref["cal_cost"]
        acc, pred, tc = S16.deploy_config(p1t, pi, j, h, np.random.default_rng(2004))
        assert float(acc.mean()) == ref["test_cov"] and tc == ref["test_cost"]


@pytest.mark.parametrize("tag", ["sb_ts"])
def test_regression_on_one_real_seed_against_stored_a1(tag):
    stored = RESULTS / f"cc_a1_fixed_sequence_{tag}.json"
    if not stored.exists():
        pytest.skip("stored A1 result missing")
    a1 = json.loads(stored.read_text(encoding="utf-8"))
    inst = A3.Instance(RESULTS / "instances" / f"cc_{tag}_seed0.npz", A3.TAGS[tag])
    reg = S16.regression_a1([inst], a1)
    assert reg["pass"], reg["mismatches"]


# ----------------------------------------------------------------------------------- streams
def test_streams_definition(tmp_path):
    _write_dump(tmp_path / "d.npz", 3)
    inst = A3.Instance(tmp_path / "d.npz", "wire0")
    st = {"name": "N3_mu0.02_0.1_c0.5", "model": "N3", "mu01": 0.02, "mu10": 0.10, "cv": 0.5}
    rows = S16.run_setting([inst], st, n_reps=2)
    assert [(r["seed"], r["rep"]) for r in rows] == [(3, 0), (3, 1)]
    r = 1
    row = S16.run_one(inst, st, lambda j: np.random.default_rng([6103, r, j]),
                      lambda j: np.random.default_rng([6203, r, j]), np.random.default_rng([6003, r, 1]))
    assert {k: v for k, v in rows[1].items() if k not in ("seed", "rep")} == row
    # N3 noise of replicate 1 comes from default_rng([6003, 1, 1]) (dev, cal, test order)
    errs = A3.noise_for(st, inst, np.random.default_rng([6003, 1, 1]))
    p = {s: inst.noisy_p1(s, *errs[s]) for s in A3.SPLITS}
    assert row["alpha"] == 0.8 * float((np.stack([1 - p["dev"], p["dev"]], 1).argmax(1) != inst.y["dev"]).mean())
    # calibration of policy 0 (M = 64) uses default_rng([6103, 1, 0]); test of the deployed policy [6203, 1, j]
    a, e, c = S16.grid_decisions(p["cal"], inst.y["cal"], lambda j: np.random.default_rng([6103, 1, j]))
    k64 = np.random.default_rng([6103, 1, 0]).binomial(64, p["cal"]).astype(float)
    for jd, dsh in enumerate(DSHOT_GRID):
        for h in (0, 10, 19):
            acc, _ = E1.fixed_decide(k64, 64, LAMBDA_GRID[h], dsh)
            assert np.array_equal(acc, a[jd, h])
    traj = E1.ladder_sim(np.stack([1 - p["cal"], p["cal"]], 1), np.random.default_rng([6103, 1, 5]))
    acc, _, _ = E1.ladder_decide(traj, LAMBDA_GRID[4], DSHOT_GRID[1])
    assert np.array_equal(acc, a[16, 4])
    rec = row["fixed_sequence"]["by_budget"]["1024"]
    if rec is not None:
        pi = A1.POLICIES.index(rec["policy"])
        j, h = list(DSHOT_GRID).index(rec["dshot"]), list(LAMBDA_GRID).index(rec["lambda"])
        acc, pred, cost = S16.deploy_config(p["test"], pi, j, h, np.random.default_rng([6203, 1, pi]))
        assert float(acc.mean()) == rec["test_cov"] and cost == rec["test_cost"]
    # replicates differ
    assert rows[0]["alpha"] != rows[1]["alpha"] or rows[0] != rows[1]


# ----------------------------------------------------------------------------------- decomposition
def test_cells_by_hand():
    p_clean = np.array([0.52, 0.55, 0.58, 0.9, 0.3, 0.45, 0.62])
    p_noisy = A3.single_wire_noisy(p_clean, 0.04, 0.20)        # 0.04 + 0.76 p
    # flips (F): 0.52, 0.55, 0.58 (noisy below 1/2); 0.62 -> 0.5112 stays; L: 0.45 (margin 0.1); H: 0.9, 0.3, 0.62
    acc = np.array([True, True, False, True, True, True, True])
    y = np.array([1, 0, 1, 1, 0, 1, 1])
    pred = np.array([1, 1, 1, 1, 1, 0, 1])
    c = S16.cells(acc, pred, y, p_clean, p_noisy)
    assert c == {"F": {"m": 2, "k": 1}, "L": {"m": 1, "k": 1}, "H": {"m": 3, "k": 1}}


def _row(alpha, cells):
    return {"alpha": alpha, "fixed_sequence": {"by_budget": {
        "256": {"cells": {k: {"m": m, "k": k_} for k, (m, k_) in cells.items()}},
        "1024": None}}}


def test_decomposition_by_hand():
    rows = [_row(0.1, {"F": (10, 6), "L": (20, 3), "H": (70, 2)}),
            _row(0.2, {"F": (5, 4), "L": (10, 2), "H": (85, 10)})]
    d = S16.decomposition(rows)["256"]
    # e_F = (6 - 1) + (4 - 1) = 8; e_L = (3 - 2) + (2 - 2) = 1; e_H = (2 - 7) + (10 - 17) = -12; E = -3
    assert d["cells"]["F"]["e"] == pytest.approx(8) and d["cells"]["L"]["e"] == pytest.approx(1)
    assert d["cells"]["H"]["e"] == pytest.approx(-12) and d["E"] == pytest.approx(-3)
    assert d["branch"] == "mechanism_not_isolated"
    assert d["cells"]["F"]["share_of_accepted"] == pytest.approx(15 / 200)
    assert d["cells"]["F"]["error_rate"] == pytest.approx(10 / 15)
    rows = [_row(0.1, {"F": (10, 8), "L": (20, 3), "H": (70, 7)})]   # e = 7, 1, 0 -> E = 8, F 7/8
    d = S16.decomposition(rows)["256"]
    assert d["branch"] == "majority_from_F" and d["cells"]["F"]["e_over_E"] == pytest.approx(7 / 8)
    rows = [_row(0.1, {"F": (10, 3), "L": (20, 4), "H": (70, 9)})]   # e = 2, 2, 2 -> no cell above E/2
    assert S16.decomposition(rows)["256"]["branch"] == "mechanism_not_isolated"
    assert S16.decomposition(rows)["1024"]["deployed_runs"] == 0


# ----------------------------------------------------------------------------------- settings
def test_settings_order_and_targets():
    names = [s["name"] for s in A3.settings_grid()]
    assert len(names) == 29 and names[0] == "N0"
    assert [s["name"] for s in S16.target_settings("sb_ts")] == names
    assert [s["name"] for s in S16.target_settings("q12_ts")] == names
    assert [s["name"] for s in S16.target_settings("sb")] == ["N0", "N2_mu0.02_0.1_k2.0"]
    assert [s["name"] for s in S16.target_settings("q12")] == ["N0", "N2_mu0.02_0.1_k2.0"]
    st = A3.settings_grid()[names.index(S16.CAUSE_SETTING)]
    assert st["model"] == "N2" and st["kappa"] == 2.0 and (st["mu01"], st["mu10"]) == (0.02, 0.10)
    assert S16.N_REPS == 3 and S16.SEEDS == list(range(20)) and S16.BUDGETS == (256, 1024)


# ----------------------------------------------------------------------------------- driver
SMALL = ["N0", "N2_mu0.02_0.1_k2.0", "N3_mu0.005_0.02_c1.0"]


def _small_settings(tag):
    return [s for s in A3.settings_grid() if s["name"] in SMALL]


def test_driver_parts_resume_refusals(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(S16, "SEEDS", [0, 1])
    monkeypatch.setattr(S16, "N_REPS", 2)
    monkeypatch.setattr(S16, "target_settings", _small_settings)
    rd, od, pd = tmp_path / "res", tmp_path / "out", tmp_path / "parts"
    _make_tag(rd, "sb_ts", [0, 1])
    od.mkdir()
    args = ["--tag", "sb_ts", "--results-dir", str(rd), "--out-dir", str(od), "--parts-dir", str(pd)]
    out = S16.main(args)
    f = od / "cc_s16_noise_joint_sb_ts.json"
    b1 = f.read_bytes()
    names = sorted(p.name for p in (pd / "sb_ts").glob("*.json"))
    assert names == ["00_N0.json", "16_N2_mu0.02_0.1_k2.0.json", "19_N3_mu0.005_0.02_c1.0.json"]
    assert out["checks"]["code_path_regression_a1"]["pass"]
    assert set(out["cause_decomposition"]) == {"N0", "N2_mu0.02_0.1_k2.0"}
    assert set(out["provenance"]["script_and_modules_sha256"]) == set(S16.MODULES)
    for name in SMALL:
        s = out["summary"][name]
        for proc in S16.PROCS:
            for B in ("256", "1024"):
                assert s[proc][B]["runs"] == 4 and s[proc][B]["deployed"] <= 4
    # the console carries no analysis value before the output is written
    txt = capsys.readouterr().out
    assert "computed and saved" in txt and "exceed" not in txt.lower()
    # refusal to overwrite
    with pytest.raises(SystemExit, match="REFUSED: output"):
        S16.main(args)
    assert f.read_bytes() == b1
    # resume: with the output moved away, every setting is loaded from its part file (nothing recomputed)
    f.rename(od / "first.json")
    monkeypatch.setattr(S16, "run_setting", lambda *a, **k: (_ for _ in ()).throw(AssertionError("recomputed")))
    S16.main(args)
    assert f.read_bytes() == b1
    assert "loaded from part file" in capsys.readouterr().out
    # --label writes a new name and uses its own part folder
    monkeypatch.undo()
    monkeypatch.setattr(S16, "SEEDS", [0, 1])
    monkeypatch.setattr(S16, "N_REPS", 2)
    monkeypatch.setattr(S16, "target_settings", _small_settings)
    S16.main(args + ["--label", "rerun1"])
    assert (od / "cc_s16_noise_joint_sb_ts_rerun1.json").exists() and (pd / "sb_ts_rerun1").is_dir()
    # a part written by other code is refused
    f.rename(od / "second.json")
    p = pd / "sb_ts" / "00_N0.json"
    d = json.loads(p.read_text(encoding="utf-8"))
    d["code_sha256"]["cc_s16_noise_joint.py"] = "0" * 64
    p.write_text(json.dumps(d), encoding="utf-8")
    with pytest.raises(SystemExit, match="different code"):
        S16.main(args)
    assert not f.exists()


def test_driver_regression_failure_aborts(tmp_path, monkeypatch):
    monkeypatch.setattr(S16, "SEEDS", [0, 1])
    monkeypatch.setattr(S16, "N_REPS", 1)
    monkeypatch.setattr(S16, "target_settings", _small_settings)
    rd, od = tmp_path / "res", tmp_path / "out"
    _make_tag(rd, "sb_ts", [0, 1])
    p = rd / "cc_a1_fixed_sequence_sb_ts.json"
    a1 = json.loads(p.read_text(encoding="utf-8"))
    a1["per_seed"][0]["alpha"] += 1e-6
    p.write_text(json.dumps(a1), encoding="utf-8")
    with pytest.raises(SystemExit, match="code-path regression failed"):
        S16.main(["--tag", "sb_ts", "--results-dir", str(rd), "--out-dir", str(od), "--parts-dir",
                  str(tmp_path / "parts")])
    assert not (od / "cc_s16_noise_joint_sb_ts.json").exists()
    assert not list((tmp_path / "parts" / "sb_ts").glob("*.json"))


def test_timing_check_writes_nothing(tmp_path, monkeypatch, capsys):
    rd, od, pd = tmp_path / "res", tmp_path / "out", tmp_path / "parts"
    _make_tag(rd, "sb_ts", [0])
    monkeypatch.setattr(S16, "SEEDS", [0])
    before = sorted(str(x) for x in tmp_path.rglob("*"))
    S16.main(["--timing-check", "--tag", "sb_ts", "--results-dir", str(rd), "--out-dir", str(od),
              "--parts-dir", str(pd)])
    assert sorted(str(x) for x in tmp_path.rglob("*")) == before
    lines = [x for x in capsys.readouterr().out.splitlines() if x.strip()]
    assert len(lines) == 1 and lines[0].startswith("timing [sb_ts] one run")


def test_dump_seed_set_refused(tmp_path):
    with pytest.raises(SystemExit, match="REFUSED: dump seeds"):
        S16.main(["--tag", "sb", "--results-dir", str(tmp_path), "--out-dir", str(tmp_path),
                  "--parts-dir", str(tmp_path / "p")])
