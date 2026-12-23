# -*- coding: utf-8 -*-
"""Tests for scripts/20_analysis/cc_s11_fine_fixed.py (S11, plan v11 section 3.2).

  * hand examples of g_fine, g_cal, g_match (pools, comparators, ratio to the ladder's test shots), the empty-pool
    case, the uncertified-ladder convention (-max over the nine, 0 if none), and M*_s handling
  * g_fine equals cc_e2r_perseed.gain_from_records on the nine budgets
  * fixed_record / ladder_record reproduce cc_a2_real_task_gain.analyze_seed on a synthetic dump
  * regression on real dumps (five budgets, ladder, g only): in process and against the stored A2 / S6 files
  * synthetic end-to-end run for a main tag and a confirmation tag: refusal to overwrite, --label, --dry-run,
    stored mismatch aborts without output
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "20_analysis"))

import cc_a2_real_task_gain as A2  # noqa: E402
import cc_s6_early_deferral as S6  # noqa: E402
import cc_s11_fine_fixed as S11  # noqa: E402
from cc_e2r_perseed import gain_from_records  # noqa: E402

RESULTS = ROOT / "results"


def _fx(cov):
    if cov is None:
        return {"certified": False}
    return {"certified": True, "lambda": 0.3, "dshot": 0.05, "cal_accepted": 10, "test_cov": cov,
            "test_risk": 0.01, "test_risk_held": True}


NINE = {64: 0.60, 96: 0.66, 128: 0.70, 192: 0.74, 256: 0.78, 384: 0.80, 512: 0.82, 768: 0.83, 1024: 0.84}


def _fixed9(covs=NINE):
    return {M: _fx(c) for M, c in covs.items()}


def _lad(cov, shots):
    return {"certified": True, "lambda": 0.3, "dshot": 0.05, "cal_accepted": 10, "test_cov": cov,
            "test_shots": shots, "test_risk": 0.01, "test_risk_held": True}


# ----------------------------------------------------------------------------------- hand examples
def test_three_definitions_hand():
    lad = _lad(0.80, 250.0)          # t_s = 250
    c_s = 241.7                      # M* = 241
    star = _fx(0.77)
    g = S11.gains(lad, c_s, _fixed9(), star, 241)
    # g_fine: pool M <= 250 -> {64, 96, 128, 192}, best 0.74 at 192
    assert g["g_fine"]["pool"] == [64, 96, 128, 192] and g["g_fine"]["comparator"] == 192
    assert math.isclose(g["g_fine"]["g"], 0.80 - 0.74)
    assert math.isclose(g["g_fine"]["comparator_over_ladder_test_shots"], 192 / 250.0)
    # g_cal: pool M <= 241.7 -> same four budgets
    assert g["g_cal"]["pool"] == [64, 96, 128, 192] and math.isclose(g["g_cal"]["g"], 0.06)
    # g_match: g_cal pool plus M* = 241 (0.77) -> comparator 241
    assert g["g_match"]["pool"] == [64, 96, 128, 192, 241] and g["g_match"]["comparator"] == 241
    assert math.isclose(g["g_match"]["g"], 0.80 - 0.77)
    assert math.isclose(g["g_match"]["comparator_over_ladder_test_shots"], 241 / 250.0)
    # g_fine is A2's definition with nine budgets
    assert g["g_fine"]["g"] == gain_from_records({str(M): v for M, v in _fixed9().items()}, lad)[0]


def test_cal_pool_smaller_than_test_pool():
    lad = _lad(0.80, 260.0)          # t_s = 260 -> 256 enters g_fine
    g = S11.gains(lad, 250.2, _fixed9(), _fx(0.775), 250)
    assert g["g_fine"]["comparator"] == 256 and math.isclose(g["g_fine"]["g"], 0.80 - 0.78)
    assert g["g_cal"]["comparator"] == 192 and math.isclose(g["g_cal"]["g"], 0.80 - 0.74)
    assert g["g_match"]["comparator"] == 250 and math.isclose(g["g_match"]["g"], 0.80 - 0.775)


def test_uncertified_family_and_empty_pool():
    covs = dict(NINE)
    covs[96] = None                  # 96 not certified: never in a pool
    covs[192] = None
    lad = _lad(0.75, 200.0)
    g = S11.gains(lad, 199.0, _fixed9(covs), _fx(None), 199)   # M* not certified
    assert g["g_fine"]["pool"] == [64, 128] and math.isclose(g["g_fine"]["g"], 0.75 - 0.70)
    assert g["g_match"]["pool"] == g["g_cal"]["pool"] == [64, 128]
    assert g["g_match"]["g"] == g["g_cal"]["g"]
    # empty pool -> g = ladder coverage (comparator None, ratio None)
    covs = {M: None for M in NINE}
    g = S11.gains(_lad(0.5, 300.0), 280.0, _fixed9(covs), _fx(None), 280)
    for name in S11.DEFS:
        assert g[name]["g"] == 0.5 and g[name]["comparator"] is None
        assert g[name]["comparator_over_ladder_test_shots"] is None


def test_uncertified_ladder_convention():
    lad = {"certified": False}
    g = S11.gains(lad, None, _fixed9(), None, None)
    for name in S11.DEFS:
        assert g[name]["g"] == -0.84 and g[name]["comparator"] == 1024
        assert g[name]["comparator_over_ladder_test_shots"] is None
    assert g["g_fine"]["g"] == gain_from_records({str(M): v for M, v in _fixed9().items()}, lad)[0]
    # no certified budget -> 0
    g = S11.gains(lad, None, _fixed9({M: None for M in NINE}), None, None)
    assert all(g[n]["g"] == 0.0 for n in S11.DEFS)
    # best certified coverage 0 -> 0.0 (gain_from_records convention)
    covs = {M: None for M in NINE}
    covs[64] = 0.0
    g = S11.gains(lad, None, _fixed9(covs), None, None)
    assert all(g[n]["g"] == 0.0 for n in S11.DEFS)
    assert gain_from_records({str(M): v for M, v in _fixed9(covs).items()}, lad)[0] == 0.0


def test_comparator_tie_smallest_budget():
    covs = dict(NINE)
    covs[128] = 0.74                  # tie with 192
    g = S11.gains(_lad(0.8, 250.0), 245.0, _fixed9(covs), _fx(None), 245)
    assert g["g_fine"]["comparator"] == 128 and math.isclose(g["g_fine"]["g"], 0.06)


def test_summary_rule_branches():
    def rows_from(vals):
        out = []
        for i, (a, b, c) in enumerate(vals):
            out.append({"seed": i, "g5": a, "ladder": {"certified": True, "test_cov": 0.8}, "t_s_ladder_test_shots": 250.0,
                        "c_s_ladder_cal_shots": 249.0, "M_star": 249, "M_star_record": {"certified": True},
                        "fixed9": {str(M): {"certified": True} for M in S11.FINE_MS},
                        "gains": {"g_fine": {"g": a, "comparator": 192, "comparator_over_ladder_test_shots": 0.768},
                                  "g_cal": {"g": b, "comparator": 192, "comparator_over_ladder_test_shots": 0.768},
                                  "g_match": {"g": c, "comparator": 249, "comparator_over_ladder_test_shots": 0.996}}})
        return out
    up = [(0.02 + 0.001 * i, 0.03 + 0.001 * i, 0.01 + 0.001 * i) for i in range(5)]
    assert S11.summarise(rows_from(up))["wording_rule"]["branches_applying"] == ["1"]
    mixed = [(0.02 + 0.001 * i, 0.03 + 0.001 * i, (-1) ** i * 0.01) for i in range(5)]
    assert S11.summarise(rows_from(mixed))["wording_rule"]["branches_applying"] == ["2"]
    down = [(0.02 + 0.001 * i, (-1) ** i * 0.01, -0.01 - 0.001 * i) for i in range(5)]
    r = S11.summarise(rows_from(down))["wording_rule"]
    assert r["branches_applying"] == ["2", "3"] and r["any_below_0"] and r["any_contains_0"]


# ----------------------------------------------------------------------------------- A2 equivalence (synthetic)
def _synthetic_dump(path: Path, s: int, n=(300, 500, 400)):
    rng = np.random.default_rng(800 + s)
    arrays = {"seed": np.array(s)}
    for name, m in zip(("dev", "cal", "test"), n):
        p1 = 0.5 + 0.5 * rng.beta(1.6, 0.6, m) * rng.choice([-1, 1], m)
        arrays[f"p_exact_{name}"] = np.stack([1 - p1, p1], 1)
        arrays[f"y_{name}"] = (rng.random(m) < p1).astype(int)
    np.savez(path, **arrays)
    return np.load(path)


def test_records_equal_analyze_seed_synthetic(tmp_path):
    d = _synthetic_dump(tmp_path / "cc_x_seed3.npz", 3)
    ref = A2.analyze_seed(d)
    pc, pt = d["p_exact_cal"], d["p_exact_test"]
    yc, yt = d["y_cal"].astype(int), d["y_test"].astype(int)
    for M in S11.BASE_MS:
        assert S11.fixed_record(pc, pt, yc, yt, M, 3, ref["alpha"]) == ref["fixed"][str(M)]
    lad, c_s = S11.ladder_record(pc, pt, yc, yt, 3, ref["alpha"])
    assert lad == ref["ladder"]
    if lad["certified"]:
        assert 64.0 <= c_s <= 1024.0
    row = S11.analyse_seed(d)
    assert row["g5"] == ref["g"] and row["fixed5"] == ref["fixed"]
    assert set(row["fixed9"]) == {str(M) for M in S11.FINE_MS}


# ----------------------------------------------------------------------------------- regression (real dumps)
@pytest.mark.parametrize("tag,seeds", [("sb_ts", [0, 1]), ("sb_ts_cf", [20])])
def test_regression_real(tag, seeds):
    sp = S11.stored_path(RESULTS, tag)
    stored = {int(r["seed"]): r for r in json.loads(sp.read_text(encoding="utf-8"))["per_seed"]}
    for s in seeds:
        d = np.load(RESULTS / "instances" / f"cc_{tag}_seed{s}.npz")
        row = S11.analyse_seed(d, regression_only=True)      # raises on an in-process mismatch
        assert "gains" not in row and "fixed9" not in row     # no new quantity computed here
        assert S11.check_stored(tag, row["fixed5"], row["ladder"], row["g5"], stored[s]) == []


# ----------------------------------------------------------------------------------- synthetic end-to-end
def _make(rd: Path, tag: str, seeds):
    inst = rd / "instances"
    inst.mkdir(parents=True, exist_ok=True)
    rows = []
    for s in seeds:
        d = _synthetic_dump(inst / f"cc_{tag}_seed{s}.npz", s)
        rows.append(S6.analyse_seed(d) if tag.endswith("_cf") else A2.analyze_seed(d))
    S11.stored_path(rd, tag).write_text(json.dumps({"per_seed": rows}), encoding="utf-8")


@pytest.mark.parametrize("tag", ["sb_ts", "q12_ts_cf"])
def test_end_to_end(tag, tmp_path, monkeypatch):
    seeds = [20, 21, 22] if tag.endswith("_cf") else [0, 1, 2]
    monkeypatch.setitem(S11.TAG_SEEDS, tag, seeds)
    rd, od = tmp_path / "res", tmp_path / "out"
    _make(rd, tag, seeds)
    assert S11.main(["--tag", tag, "--results-dir", str(rd), "--out-dir", str(od), "--dry-run"]) is None
    assert not od.exists() or not list(od.iterdir())
    out = S11.main(["--tag", tag, "--results-dir", str(rd), "--out-dir", str(od)])
    p = od / f"cc_s11_fine_fixed_{tag}.json"
    blob = json.loads(p.read_text(encoding="utf-8"))
    assert set(blob) == {"config", "provenance", "regression", "summary", "per_seed"}
    assert set(blob["summary"]["gain"]) == {"g5", "g_fine", "g_cal", "g_match"}
    for r in out["per_seed"]:
        if r["ladder"]["certified"]:
            assert r["M_star"] == math.floor(r["c_s_ladder_cal_shots"])
            # pools nest: g_cal pool within the nine, g_match pool = g_cal pool (+ M*)
            assert set(r["gains"]["g_cal"]["pool"]) <= set(r["gains"]["g_match"]["pool"])
            assert r["gains"]["g_match"]["g"] <= r["gains"]["g_cal"]["g"] + 1e-15
    b1 = p.read_bytes()
    with pytest.raises(SystemExit, match="REFUSED: output .* already exists"):
        S11.main(["--tag", tag, "--results-dir", str(rd), "--out-dir", str(od)])
    assert p.read_bytes() == b1
    S11.main(["--tag", tag, "--label", "r2", "--results-dir", str(rd), "--out-dir", str(od)])
    assert (od / f"cc_s11_fine_fixed_{tag}_r2.json").exists()


def test_stored_mismatch_aborts(tmp_path, monkeypatch):
    monkeypatch.setitem(S11.TAG_SEEDS, "sb_ts", [0, 1])
    rd, od = tmp_path / "res", tmp_path / "out"
    _make(rd, "sb_ts", [0, 1])
    sp = S11.stored_path(rd, "sb_ts")
    st = json.loads(sp.read_text(encoding="utf-8"))
    st["per_seed"][0]["g"] += 1e-9
    sp.write_text(json.dumps(st), encoding="utf-8")
    with pytest.raises(SystemExit, match="REGRESSION FAILED seed 0"):
        S11.main(["--tag", "sb_ts", "--results-dir", str(rd), "--out-dir", str(od)])
    assert not (od / "cc_s11_fine_fixed_sb_ts.json").exists()
