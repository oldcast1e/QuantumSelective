# -*- coding: utf-8 -*-
"""Tests for scripts/20_analysis/cc_s18_equal_coverage_shots.py (S18, plan v13b sections 2 and 6, R1 to R3).

  * M_eq is the FIRST integer M (every integer from 1) whose exact fixed-read coverage reaches c_lad: hand example with
    p in {0, 1} (M_eq = 9 for lambda 0.3, delta_shot 0.05), brute force against an independent pmf sum, the non-monotone
    sawtooth of the synthetic coverage curve, the "not reached" rule at the cap
  * r = B / M_eq, saving 1 - r, per-tag summary against scipy (mean of r is not the ratio of the means)
  * synthetic end to end (inline, one worker), main tag: stored S7 inputs produced by the project's own functions, the
    regression checks pass, values equal a direct recomputation; confirmation tag: c_lad and B from analyse_seed
  * tampered stored inputs abort without output (S7 cov_exact, S11 / S6 configuration, an uncertified ladder)
  * output once and refusal to overwrite, --checks-only writes nothing, the worker pool gives the same numbers as inline
  * importing the script changes no frozen file
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import hashlib
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import stats
from scipy.stats import binom

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts" / "20_analysis"
sys.path.insert(0, str(SCRIPTS))

import cc_ladder_dp as DP  # noqa: E402
import cc_risk_control as RC  # noqa: E402
import cc_s7_cost_diagnostics as S7  # noqa: E402
import cc_s17_frontier_gap as S17  # noqa: E402
import cc_s18_equal_coverage_shots as S18  # noqa: E402

SEEDS_MAIN = [0, 1]
SEEDS_CF = [20, 21]
LAM, DSH = 0.55, 0.05


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _cov_curve_direct(p1, lam, dsh, m_max):
    """Independent route: pmf sums over the accept set, one M at a time (no chunking, no DP module function)."""
    out = []
    for M in range(1, m_max + 1):
        k = np.arange(M + 1, dtype=float)
        lo, hi = RC.cp_bounds(k, M, dsh)
        und, _ = RC.margin_interval(lo, hi)
        ks = np.arange(M + 1)[und > lam]
        cov = binom.pmf(ks[None, :], M, p1[:, None]).sum(axis=1).mean() if len(ks) else 0.0
        out.append(float(cov))
    return out


# ----------------------------------------------------------------------------------- the definition
def test_hand_example_all_certain_inputs():
    p1 = np.array([0.0, 1.0] * 20)
    # k = M: lower bound (0.025)^(1/M); margin 2 lo - 1 > 0.3 first holds at M = 9 (M = 8 gives 0.261, M = 9 gives 0.327)
    res = S18.find_m_eq(p1, 0.3, 0.05, 1.0)
    assert res["reached"] is True and res["M_eq"] == 9 and res["n_evaluated"] == 9
    assert res["cov_fixed_at_M_eq"] == 1.0 and res["cov_fixed_at_M_eq_minus_1"] == 0.0
    a = S7.analyse_seed(p1, 0.3, 0.05)
    assert a["b_U"]["ladder_E"]["cov_exact"] == 1.0 and a["d_shots"]["B_expected_shots"] == 64.0
    rf = S18.ratio_fields(64.0, res["M_eq"])
    assert math.isclose(rf["r"], 64 / 9) and math.isclose(rf["saving_1_minus_r"], 1 - 64 / 9)


def _synthetic_p(seed=7, n=300):
    return np.random.default_rng(seed).beta(0.3, 0.3, n).clip(1e-6, 1 - 1e-6)


def test_first_crossing_equals_brute_force_and_curve_is_not_monotone():
    p1 = _synthetic_p()
    curve = _cov_curve_direct(p1, LAM, DSH, 120)
    # the acceptance set sits on integer thresholds, so the coverage curve is a sawtooth
    assert any(curve[i + 1] < curve[i] - 1e-12 for i in range(len(curve) - 1))
    lad = S7.analyse_seed(p1, LAM, DSH)["b_U"]["ladder_E"]["cov_exact"]
    for c in (lad, max(curve[:40]), curve[17], min(curve[30:60]), 0.5 * (curve[10] + curve[11])):
        first = next((M for M, v in enumerate(curve, 1) if v >= c), None)
        res = S18.find_m_eq(p1, LAM, DSH, c, m_cap=120)
        if first is None:
            assert res["reached"] is False
        else:
            assert res["reached"] is True and res["M_eq"] == first
            assert math.isclose(res["cov_fixed_at_M_eq"], curve[first - 1], abs_tol=1e-12)
            assert all(v < c for v in curve[:first - 1])            # no smaller M reaches c_lad
    # a first crossing is not the last one: a target at a sawtooth peak is crossed again later and the first M is kept
    peak = int(np.argmax(curve[:40])) + 1
    res = S18.find_m_eq(p1, LAM, DSH, curve[peak - 1], m_cap=120)
    assert res["M_eq"] <= peak


def test_not_reached_rule_and_progress_callback():
    p1 = _synthetic_p()
    calls = []
    res = S18.find_m_eq(p1, LAM, DSH, 2.0, m_cap=70, progress=lambda M, sec: calls.append(M))
    assert res["reached"] is False and res["M_eq"] == 70 and res["n_evaluated"] == 70
    assert res["max_cov_scanned"] < 1.0 and 1 <= res["M_at_max_cov_scanned"] <= 70
    assert calls == [32, 64]


# ----------------------------------------------------------------------------------- summary
def test_summary_against_scipy_and_ratio_of_means_is_a_different_number():
    B = [200.0, 250.0, 300.0, 280.0]
    M = [100, 500, 600, 700]
    rows = [{"seed": i, "B": b, "M_eq": m, "c_lad": 0.8, "reached": True, **S18.ratio_fields(b, m)}
            for i, (b, m) in enumerate(zip(B, M))]
    rows[2]["reached"] = False
    s = S18.summarise_tag(rows)
    r = np.array(B) / np.array(M)
    assert math.isclose(s["r"]["mean"], r.mean()) and math.isclose(s["r"]["median"], float(np.median(r)))
    lo, hi = stats.t.interval(0.95, len(r) - 1, loc=r.mean(), scale=stats.sem(r))
    assert math.isclose(s["r"]["ci95_t"][0], lo) and math.isclose(s["r"]["ci95_t"][1], hi)
    sav = 1 - r
    assert math.isclose(s["saving_1_minus_r"]["mean"], sav.mean())
    lo2, hi2 = stats.t.interval(0.95, len(r) - 1, loc=sav.mean(), scale=stats.sem(sav))
    assert math.isclose(s["saving_1_minus_r"]["ci95_t"][0], lo2) and math.isclose(s["saving_1_minus_r"]["ci95_t"][1], hi2)
    assert s["M_eq"]["mean"] == np.mean(M) and s["M_eq"]["min"] == 100 and s["M_eq"]["max"] == 700
    assert s["B"]["mean"] == np.mean(B)
    rom = s["ratio_of_means"]["mean_B_over_mean_M_eq"]
    assert math.isclose(rom, np.mean(B) / np.mean(M)) and not math.isclose(rom, r.mean())
    assert s["seeds_not_reached_at_m_cap"] == [2] and s["n_reached"] == 3 and s["n_seeds"] == 4


# ----------------------------------------------------------------------------------- frozen files
def test_import_changes_no_frozen_file():
    before = {n: _sha(SCRIPTS / n) for n in S17.FROZEN_EXPECTED}
    assert before == S17.FROZEN_EXPECTED
    code = "import sys; sys.path.insert(0, %r); import cc_s18_equal_coverage_shots" % str(SCRIPTS)
    subprocess.run([sys.executable, "-c", code], check=True, cwd=str(ROOT))
    assert {n: _sha(SCRIPTS / n) for n in S17.FROZEN_EXPECTED} == before


# ----------------------------------------------------------------------------------- synthetic end to end
def _dump(path: Path, s: int, n=(120, 200, 260)):
    rng = np.random.default_rng(900 + s)
    arrays = {"seed": np.array(s)}
    for name, m in zip(("dev", "cal", "test"), n):
        q = rng.beta(0.3, 0.3, m).clip(1e-6, 1 - 1e-6)
        arrays[f"p_exact_{name}"] = np.stack([1 - q, q], 1)
        arrays[f"y_{name}"] = (rng.random(m) < q).astype(np.int8)
    np.savez(path, **arrays)


def _make_inputs(root: Path, tag: str, seeds, main: bool):
    rd = root / f"res_{tag}"
    inst = rd / "instances"
    inst.mkdir(parents=True)
    ladders, s7_rows = [], []
    for s in seeds:
        f = inst / f"cc_{tag}_seed{s}.npz"
        _dump(f, s)
        lam, dsh = (0.55, 0.05) if s % 2 == 0 else (0.45, 0.10)
        ladders.append({"seed": s, "ladder": {"certified": True, "lambda": lam, "dshot": dsh, "cal_accepted": 100,
                                              "test_cov": 0.6, "test_shots": 150.0 + s, "test_risk": 0.1,
                                              "test_risk_held": True}})
        if main:
            rec = S7.analyse_seed(np.asarray(np.load(f)["p_exact_test"])[:, 1], lam, dsh)
            rec.update({"seed": s, "a2_ladder_test_cov_one_draw": 0.6, "a2_ladder_test_shots_one_draw": 150.0})
            s7_rows.append(rec)
    (rd / f"cc_s11_fine_fixed_{tag}.json").write_text(json.dumps(
        {"config": {"seeds": list(seeds)}, "per_seed": ladders}), encoding="utf-8")
    if main:
        (rd / f"cc_s7_cost_diagnostics_{tag}.json").write_text(json.dumps(
            {"config": {"skipped_seeds_ladder_not_certified": []}, "per_seed": s7_rows}), encoding="utf-8")
    else:
        (rd / f"cc_s6_early_deferral_{tag}.json").write_text(json.dumps(
            {"per_seed": [{"seed": r["seed"], "policies": {"E": {"lambda": r["ladder"]["lambda"],
                                                                 "dshot": r["ladder"]["dshot"]}}}
                          for r in ladders]}), encoding="utf-8")
    return rd


@pytest.fixture(scope="module")
def stored_main(tmp_path_factory):
    return _make_inputs(tmp_path_factory.mktemp("main"), "sb_ts", SEEDS_MAIN, True)


@pytest.fixture(scope="module")
def stored_cf(tmp_path_factory):
    return _make_inputs(tmp_path_factory.mktemp("cf"), "sb_ts_cf", SEEDS_CF, False)


@pytest.fixture(autouse=True)
def small_plan(monkeypatch):
    monkeypatch.setattr(S18, "TAG_SEEDS", {"sb_ts": SEEDS_MAIN, "sb_ts_cf": SEEDS_CF})
    monkeypatch.setattr(S18, "M_CAP", 1500)


def _run(tag, rd, od, *extra, workers="1"):
    return S18.main(["--tag", tag, "--results-dir", str(rd), "--out-dir", str(od), "--workers", workers, *extra])


def _copy(src, tmp_path):
    rd = tmp_path / "res"
    shutil.copytree(src, rd)
    return rd


def test_end_to_end_main_tag(stored_main, tmp_path):
    od = tmp_path / "out"
    assert _run("sb_ts", stored_main, od, "--checks-only") is None
    assert not od.exists() or not list(od.iterdir())
    out = _run("sb_ts", stored_main, od)
    p = od / "cc_s18_equal_coverage_shots_sb_ts.json"
    blob = json.loads(p.read_text(encoding="utf-8"))
    assert set(blob) == {"config", "provenance", "regression", "summary", "per_seed"}
    reg = blob["regression"]
    assert reg["fixed_read_coverage_equals_stored_S7_cov_exact"]["pass"] is True
    assert reg["fixed_read_coverage_equals_stored_S7_cov_exact"]["n_compared"] == len(SEEDS_MAIN) * 5
    assert reg["configuration_sources_agree"]["pass"] is True
    assert reg["frozen_files_sha256"]["all_equal_D21_before_and_after"] is True
    s7 = json.loads((stored_main / "cc_s7_cost_diagnostics_sb_ts.json").read_text(encoding="utf-8"))
    assert len(blob["provenance"]["dumps_sha256"]) == len(SEEDS_MAIN)
    for row, st in zip(blob["per_seed"], s7["per_seed"]):
        assert row["seed"] == st["seed"] and row["lambda"] == st["lambda"] and row["dshot"] == st["dshot"]
        assert row["c_lad"] == st["b_U"]["ladder_E"]["cov_exact"] and row["B"] == st["d_shots"]["B_expected_shots"]
        d = np.load(stored_main / "instances" / f"cc_sb_ts_seed{row['seed']}.npz")
        p1 = np.asarray(d["p_exact_test"])[:, 1]
        curve = _cov_curve_direct(p1, row["lambda"], row["dshot"], S18.M_CAP)
        first = next((M for M, v in enumerate(curve, 1) if v >= row["c_lad"]), None)
        if first is None:
            assert row["reached"] is False and row["M_eq"] == S18.M_CAP
        else:
            assert row["reached"] is True and row["M_eq"] == first
        assert math.isclose(row["r"], row["B"] / row["M_eq"]) and math.isclose(row["saving_1_minus_r"], 1 - row["r"])
    assert blob["summary"]["n_seeds"] == len(SEEDS_MAIN)
    assert blob["summary"]["n_reached"] == len(SEEDS_MAIN) and all(r["reached"] for r in blob["per_seed"])
    b1 = p.read_bytes()
    with pytest.raises(SystemExit, match="REFUSED: output .* already exists"):
        _run("sb_ts", stored_main, od)
    assert p.read_bytes() == b1
    assert out["summary"]["ratio_of_means"]["note"].startswith("ratio of the two means")


def test_end_to_end_cap_not_reached_is_recorded(stored_main, tmp_path, monkeypatch):
    monkeypatch.setattr(S18, "M_CAP", 100)
    out = _run("sb_ts", stored_main, tmp_path / "out")
    assert [r["reached"] for r in out["per_seed"]] == [False, False]
    assert all(r["M_eq"] == 100 and r["n_evaluated"] == 100 for r in out["per_seed"])
    assert all(math.isclose(r["r"], r["B"] / 100) for r in out["per_seed"])
    assert out["summary"]["seeds_not_reached_at_m_cap"] == SEEDS_MAIN and out["summary"]["n_reached"] == 0
    assert out["config"]["m_cap"] == 100


def test_end_to_end_confirmation_tag_computes_c_lad_and_b(stored_cf, tmp_path):
    od = tmp_path / "out"
    assert _run("sb_ts_cf", stored_cf, od, "--checks-only") is None
    assert not od.exists() or not list(od.iterdir())
    _run("sb_ts_cf", stored_cf, od)
    blob = json.loads((od / "cc_s18_equal_coverage_shots_sb_ts_cf.json").read_text(encoding="utf-8"))
    assert blob["regression"]["configuration_sources_agree"]["pass"] is True
    assert blob["regression"]["analyse_seed_propA_identity"]["pass"] is True
    assert "fixed_read_coverage_equals_stored_S7_cov_exact" not in blob["regression"]
    s11 = json.loads((stored_cf / "cc_s11_fine_fixed_sb_ts_cf.json").read_text(encoding="utf-8"))
    for row, st in zip(blob["per_seed"], s11["per_seed"]):
        L = st["ladder"]
        assert row["lambda"] == L["lambda"] and row["dshot"] == L["dshot"]
        d = np.load(stored_cf / "instances" / f"cc_sb_ts_cf_seed{row['seed']}.npz")
        a = S7.analyse_seed(np.asarray(d["p_exact_test"])[:, 1], L["lambda"], L["dshot"])
        assert row["c_lad"] == a["b_U"]["ladder_E"]["cov_exact"] and row["B"] == a["d_shots"]["B_expected_shots"]
        assert row["one_draw_test_cov_stored_S11"] == L["test_cov"]
        assert row["c_lad_B_source"].startswith("computed")


@pytest.mark.parametrize("what", ["cov_exact", "s11_lambda", "uncertified", "s7_skipped"])
def test_tampered_main_inputs_abort_without_output(stored_main, tmp_path, what):
    rd = _copy(stored_main, tmp_path)
    if what == "cov_exact":
        pth = rd / "cc_s7_cost_diagnostics_sb_ts.json"
        st = json.loads(pth.read_text(encoding="utf-8"))
        st["per_seed"][1]["b_U"]["fixed_M256"]["cov_exact"] += 1e-9
        match = "REGRESSION FAILED"
    elif what == "s11_lambda":
        pth = rd / "cc_s11_fine_fixed_sb_ts.json"
        st = json.loads(pth.read_text(encoding="utf-8"))
        st["per_seed"][0]["ladder"]["lambda"] += 1e-9
        match = "REGRESSION FAILED"
    elif what == "uncertified":
        pth = rd / "cc_s11_fine_fixed_sb_ts.json"
        st = json.loads(pth.read_text(encoding="utf-8"))
        st["per_seed"][0]["ladder"]["certified"] = False
        match = "STOP"
    else:
        pth = rd / "cc_s7_cost_diagnostics_sb_ts.json"
        st = json.loads(pth.read_text(encoding="utf-8"))
        st["config"]["skipped_seeds_ladder_not_certified"] = [3]
        match = "STOP"
    pth.write_text(json.dumps(st), encoding="utf-8")
    od = tmp_path / "out"
    with pytest.raises(SystemExit, match=match):
        _run("sb_ts", rd, od)
    assert not (od / "cc_s18_equal_coverage_shots_sb_ts.json").exists()


def test_tampered_s6_configuration_aborts(stored_cf, tmp_path):
    rd = _copy(stored_cf, tmp_path)
    pth = rd / "cc_s6_early_deferral_sb_ts_cf.json"
    st = json.loads(pth.read_text(encoding="utf-8"))
    st["per_seed"][1]["policies"]["E"]["dshot"] = 0.01
    pth.write_text(json.dumps(st), encoding="utf-8")
    with pytest.raises(SystemExit, match="REGRESSION FAILED"):
        _run("sb_ts_cf", rd, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_frozen_hash_mismatch_refuses(stored_main, tmp_path, monkeypatch):
    bad = dict(S17.FROZEN_EXPECTED)
    bad["cc_risk_control.py"] = "0" * 64
    monkeypatch.setattr(S17, "FROZEN_EXPECTED", bad)
    with pytest.raises(SystemExit, match="REFUSED: a frozen file differs"):
        _run("sb_ts", stored_main, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_missing_dump_refuses(stored_main, tmp_path):
    rd = _copy(stored_main, tmp_path)
    (rd / "instances" / "cc_sb_ts_seed1.npz").unlink()
    with pytest.raises(SystemExit, match="REFUSED: dump seeds"):
        _run("sb_ts", rd, tmp_path / "out")


def test_worker_pool_gives_the_same_numbers_as_inline(stored_main, tmp_path):
    a = _run("sb_ts", stored_main, tmp_path / "inline")
    b = _run("sb_ts", stored_main, tmp_path / "pool", workers="2")
    strip = lambda rows: [{k: v for k, v in r.items() if k != "elapsed_sec"} for r in rows]   # noqa: E731
    assert strip(a["per_seed"]) == strip(b["per_seed"])
    assert a["summary"] == b["summary"]
    assert b["config"]["workers"] == 2 and a["config"]["workers"] == 1
