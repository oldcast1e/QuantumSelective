# -*- coding: utf-8 -*-
"""Tests for scripts/20_analysis/cc_s13_common_target.py (S13, plan v11 section 3.4).

  * hand example of the pairing: value (i) with coverage 0 for an undeployed model (denominator = all seeds) and
    value (ii) over the seeds where both deployed; the "own" target; interval sides
  * certification at an explicit alpha equals A1.analyse_seed at the model's own alpha (synthetic)
  * a stricter common target can only shrink the certified set (synthetic)
  * regression on real dumps: own-target cells equal the stored A1 results (no common-target cell is computed)
  * synthetic end-to-end: output once, refusal to overwrite, --label, --dry-run, unplanned pair refused,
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
from scipy.stats import t as _t

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "20_analysis"))

import cc_a1_fixed_sequence as A1  # noqa: E402
import cc_s13_common_target as S13  # noqa: E402

RESULTS = ROOT / "results"


def _rec(cov_by_B, n_cert=1):
    return {"alpha": 0.1, "n_certified": n_cert,
            "by_budget": {str(B): (None if cov_by_B.get(B) is None else
                                   {"policy": "M64", "lambda": 0.3, "dshot": 0.05, "cal_cov": cov_by_B[B],
                                    "cal_cost": 64.0, "test_cov": cov_by_B[B], "test_risk": 0.05,
                                    "test_cost": 64.0, "held": True})
                          for B in S13.BUDGETS}}


def _row(seed, first_cov, main_cov, first_own=None, main_own=None):
    """Covs at B=256 under both procedures; first/main model at the common targets ("first", "main")."""
    def cells(cov_first_tgt, cov_main_tgt):
        return {"first": {p: _rec({256: cov_first_tgt}, 0 if cov_first_tgt is None else 1) for p in S13.PROCS},
                "main": {p: _rec({256: cov_main_tgt}, 0 if cov_main_tgt is None else 1) for p in S13.PROCS}}
    return {"seed": seed, "alpha": {"first": 0.1, "main": 0.08}, "same_test_labels": True,
            "cells": {"first": cells(first_cov[0], first_cov[1]), "main": cells(main_cov[0], main_cov[1])}}


def test_pairing_zero_convention_hand():
    # (first model cov at target first, at target main), (main model cov at target first, at target main)
    rows = [_row(0, (0.50, 0.40), (0.60, 0.55)),
            _row(1, (0.52, None), (0.58, 0.50)),        # first model undeployed at target "main"
            _row(2, (0.48, 0.45), (None, 0.52)),        # main model undeployed at target "first"
            _row(3, (0.55, 0.50), (0.57, 0.56))]
    pm = S13.paired(rows, "main", "fs_d18", 256)
    d_all = [0.55 - 0.40, 0.50 - 0.0, 0.52 - 0.45, 0.56 - 0.50]
    i = pm["i_all_seeds_zero_if_undeployed"]
    assert i["n"] == 4 and math.isclose(i["mean"], np.mean(d_all))
    sd = np.std(d_all, ddof=1)
    half = _t.ppf(0.975, 3) * sd / 2.0
    assert math.isclose(i["ci95_t"][0], np.mean(d_all) - half) and math.isclose(i["ci95_t"][1], np.mean(d_all) + half)
    ii = pm["ii_both_deployed"]
    assert ii["n"] == 3 and ii["seeds"] == [0, 2, 3]
    assert math.isclose(ii["mean"], np.mean([0.15, 0.07, 0.06]))
    pf = S13.paired(rows, "first", "fs_d18", 256)
    assert math.isclose(pf["i_all_seeds_zero_if_undeployed"]["mean"], np.mean([0.10, 0.06, -0.48, 0.02]))
    assert pf["ii_both_deployed"]["seeds"] == [0, 1, 3]
    # own target: main model at "main" minus first model at "first"
    po = S13.paired(rows, "own", "fs_d18", 256)
    assert math.isclose(po["i_all_seeds_zero_if_undeployed"]["mean"], np.mean([0.05, -0.02, 0.04, 0.01]))
    # budgets where nobody deploys: differences all 0, interval [0, 0] contains 0
    p64 = S13.paired(rows, "main", "fs_d18", 64)
    assert p64["i_all_seeds_zero_if_undeployed"]["mean"] == 0.0
    assert p64["i_all_seeds_zero_if_undeployed"]["interval_side"] == "contains_0"
    assert p64["ii_both_deployed"]["n"] == 0


def test_interval_side():
    assert S13.interval_side([0.01, 0.02]) == "above"
    assert S13.interval_side([-0.02, -0.01]) == "below"
    assert S13.interval_side([-0.01, 0.02]) == "contains_0"
    assert S13.interval_side([0.0, 0.02]) == "contains_0"
    assert S13.interval_side(None) is None


def test_wording_rule_cell_and_model_counts():
    rows = [_row(s, (0.5, 0.45), (0.55 + 0.01 * s, 0.5 + 0.01 * s)) for s in range(5)]
    s = S13.summarise(rows)
    w = s["wording_rule"]
    assert w["first"]["interval_side"] == "above" and w["main"]["interval_side"] == "above"
    assert w["two_common_targets_agree"]
    assert set(w["first"]["budgets_whose_interval_contains_0"]) == {64, 128, 512, 1024}
    t = s["models"]["first"]["main"]["fs_d18"]["by_budget"]["256"]
    assert t["deployed_seeds"] == 5 and math.isclose(t["mean_test_cov_zero_if_undeployed"], 0.45)


# ----------------------------------------------------------------------------------- synthetic certification
def _synthetic(path: Path, s: int, shift=0.0, n=(300, 500, 400)):
    rng = np.random.default_rng(600 + s)
    arrays = {"seed": np.array(s)}
    for name, m in zip(("dev", "cal", "test"), n):
        p1 = 0.5 + 0.5 * rng.beta(1.6 + shift, 0.6, m) * rng.choice([-1, 1], m)
        arrays[f"p_exact_{name}"] = np.stack([1 - p1, p1], 1)
        arrays[f"y_{name}"] = (rng.random(m) < p1).astype(int)
    np.savez(path, **arrays)
    return np.load(path)


def test_certify_at_own_alpha_equals_a1(tmp_path):
    d = _synthetic(tmp_path / "cc_a_seed4.npz", 4)
    ref = A1.analyse_seed(d, procedures=("primary", "bonferroni"))
    mc = S13.ModelCal(d)
    assert mc.own_alpha == ref["alpha"]
    for proc, (sproc, _) in S13.PROCS.items():
        ours = mc.certify(mc.own_alpha, proc)
        assert ours["n_certified"] == ref["procedures"][sproc]["n_certified"]
        assert ours["by_budget"] == ref["procedures"][sproc]["by_budget"]
    # a stricter target certifies a subset (counts never increase)
    for proc in S13.PROCS:
        assert mc.certify(0.5 * mc.own_alpha, proc)["n_certified"] <= mc.certify(mc.own_alpha, proc)["n_certified"]


# ----------------------------------------------------------------------------------- regression (real dumps)
def test_regression_real_sb_pair():
    stored = {}
    for role, tag in (("first", "sb"), ("main", "sb_ts")):
        stored[role] = {int(r["seed"]): r for r in json.loads(
            (RESULTS / f"cc_a1_fixed_sequence_{tag}.json").read_text(encoding="utf-8"))["per_seed"]}
    for s in (0, 1):
        dA = np.load(RESULTS / "instances" / f"cc_sb_seed{s}.npz")
        dT = np.load(RESULTS / "instances" / f"cc_sb_ts_seed{s}.npz")
        row = S13.analyse_seed(dA, dT, regression_only=True)
        assert set(row["cells"]["first"]) == {"first"} and set(row["cells"]["main"]) == {"main"}
        assert S13.regression_check(row, {"first": stored["first"][s], "main": stored["main"][s]}) == []


@pytest.mark.parametrize("ctl", ["sb_ctl", "sb_ctl4"])
def test_regression_real_ctl_pair(ctl):
    p = RESULTS / f"cc_a1_fixed_sequence_{ctl}.json"
    if not p.exists():
        pytest.skip(f"{p.name} not produced yet (S12a)")
    stA = {int(r["seed"]): r for r in json.loads(p.read_text(encoding="utf-8"))["per_seed"]}
    stT = {int(r["seed"]): r for r in json.loads(
        (RESULTS / "cc_a1_fixed_sequence_sb_ts.json").read_text(encoding="utf-8"))["per_seed"]}
    dA = np.load(RESULTS / "instances" / f"cc_{ctl}_seed0.npz")
    dT = np.load(RESULTS / "instances" / "cc_sb_ts_seed0.npz")
    row = S13.analyse_seed(dA, dT, regression_only=True)
    assert S13.regression_check(row, {"first": stA[0], "main": stT[0]}) == []


# ----------------------------------------------------------------------------------- synthetic end-to-end
def _make(rd: Path, tag: str, seeds, shift):
    inst = rd / "instances"
    inst.mkdir(parents=True, exist_ok=True)
    rows = [A1.analyse_seed(_synthetic(inst / f"cc_{tag}_seed{s}.npz", s, shift)) for s in seeds]
    (rd / f"cc_a1_fixed_sequence_{tag}.json").write_text(
        json.dumps({"per_seed": rows}, default=float, allow_nan=False), encoding="utf-8")


def test_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setattr(S13, "SEEDS", [0, 1, 2])
    rd, od = tmp_path / "res", tmp_path / "out"
    _make(rd, "sb", [0, 1, 2], 0.0)
    _make(rd, "sb_ts", [0, 1, 2], 0.4)
    assert S13.main(["--pair", "sb", "sb_ts", "--results-dir", str(rd), "--out-dir", str(od), "--dry-run"]) is None
    assert not od.exists() or not list(od.iterdir())
    S13.main(["--pair", "sb", "sb_ts", "--results-dir", str(rd), "--out-dir", str(od)])
    p = od / "cc_s13_common_target_sb_vs_sb_ts.json"
    blob = json.loads(p.read_text(encoding="utf-8"))
    assert set(blob["summary"]["paired_main_minus_first"]) == {"first", "main", "own"}
    assert set(blob["summary"]["wording_rule"]) >= {"first", "main", "own"}
    assert len(blob["provenance"]["dumps_sha256"]) == 6
    b1 = p.read_bytes()
    with pytest.raises(SystemExit, match="REFUSED: output .* already exists"):
        S13.main(["--pair", "sb", "sb_ts", "--results-dir", str(rd), "--out-dir", str(od)])
    assert p.read_bytes() == b1
    S13.main(["--pair", "sb", "sb_ts", "--label", "r2", "--results-dir", str(rd), "--out-dir", str(od)])
    assert (od / "cc_s13_common_target_sb_vs_sb_ts_r2.json").exists()
    with pytest.raises(SystemExit, match="REFUSED: pair"):
        S13.main(["--pair", "sb_ts", "sb", "--results-dir", str(rd), "--out-dir", str(od)])


def test_stored_mismatch_aborts(tmp_path, monkeypatch):
    monkeypatch.setattr(S13, "SEEDS", [0, 1])
    rd, od = tmp_path / "res", tmp_path / "out"
    _make(rd, "sb", [0, 1], 0.0)
    _make(rd, "sb_ts", [0, 1], 0.4)
    pth = rd / "cc_a1_fixed_sequence_sb.json"
    st = json.loads(pth.read_text(encoding="utf-8"))
    st["per_seed"][0]["alpha"] += 1e-12
    pth.write_text(json.dumps(st), encoding="utf-8")
    with pytest.raises(SystemExit, match="REGRESSION FAILED seed 0"):
        S13.main(["--pair", "sb", "sb_ts", "--results-dir", str(rd), "--out-dir", str(od)])
    assert not (od / "cc_s13_common_target_sb_vs_sb_ts.json").exists()
