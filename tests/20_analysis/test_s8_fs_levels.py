# -*- coding: utf-8 -*-
"""Tests for scripts/20_analysis/cc_s8_fs_levels.py (S8, plan v11 section 3.1).

  * levels: delta/18, delta/360 equal A1's constants exactly; delta/54 = (delta/3)/18, delta/1080 = (delta/3)/360
  * hand example of fixed-sequence rejection at the different levels and orders, and of Bonferroni
  * hand example of the S3 C2 paired difference and of the three wording-rule branches (plus the undetermined case)
  * regression on real dumps (stored-value procedures only; no new level is evaluated on real data)
  * synthetic end-to-end run: output written once, refusal to overwrite, --label, --dry-run writes nothing,
    a stored A1 mismatch aborts without output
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
import cc_s8_fs_levels as S8  # noqa: E402

RESULTS = ROOT / "results"


# ----------------------------------------------------------------------------------- levels
def test_levels():
    assert S8.level_of("fs_d18") == A1.LEVEL_FS
    assert S8.level_of("bonf_d360") == A1.LEVEL_BONF
    assert math.isclose(S8.level_of("fs_d54"), (0.1 / 3) / 18, rel_tol=1e-15)
    assert math.isclose(S8.level_of("fs_d36"), (0.1 / 2) / 18, rel_tol=1e-15)
    assert math.isclose(S8.level_of("bonf_d1080"), (0.1 / 3) / 360, rel_tol=1e-15)
    assert math.isclose(S8.level_of("dev_d54"), (0.1 / 3) / 18, rel_tol=1e-15)
    assert S8.PROCEDURES["dev_d54"][1] == "dev" and S8.PROCEDURES["fs_d54"][1] == "primary"
    assert S8.COVERING == "fs_d54" and S8.BASELINE == "bonf_d360"


# ----------------------------------------------------------------------------------- hand example
def test_hand_rejection_levels_and_orders():
    # one chain of 4 hypotheses; delta/54 = 0.001852, delta/36 = 0.002778, delta/18 = 0.005556,
    # delta/360 = 0.000278, delta/1080 = 0.0000926
    p = np.array([[0.00005, 0.003, 0.0015, 0.0001]])
    o_pri = np.array([[3, 2, 1, 0]])         # "lambda descending": h3 first
    o_dev = np.array([[0, 1, 2, 3]])
    # primary order: h3 (1e-4) ok, h2 (1.5e-3) ok, h1 (3e-3) fails at delta/54 and delta/36 -> h0 never tested
    assert S8.certify(p, "fs_d54", o_pri, o_dev).tolist() == [[False, False, True, True]]
    assert S8.certify(p, "fs_d36", o_pri, o_dev).tolist() == [[False, False, True, True]]
    assert S8.certify(p, "fs_d18", o_pri, o_dev).tolist() == [[True, True, True, True]]
    # dev order: h0 ok, h1 (3e-3) fails at delta/54 -> stop
    assert S8.certify(p, "dev_d54", o_pri, o_dev).tolist() == [[True, False, False, False]]
    assert S8.certify(p, "dev_d18", o_pri, o_dev).tolist() == [[True, True, True, True]]
    # Bonferroni: elementwise
    assert S8.certify(p, "bonf_d360", o_pri, o_dev).tolist() == [[True, False, False, True]]
    assert S8.certify(p, "bonf_d1080", o_pri, o_dev).tolist() == [[True, False, False, False]]


def _bb(cov, risk=0.01):
    return {"policy": "M64", "lambda": 0.3, "dshot": 0.05, "cal_cov": cov, "cal_cost": 64.0,
            "test_cov": cov, "test_risk": risk, "test_cost": 64.0, "held": True}


def _rows(cov_by_proc, n_cert=None, alpha=0.05):
    """cov_by_proc: {proc: [cov per seed or None]} at B=256 (other budgets None)."""
    n = len(next(iter(cov_by_proc.values())))
    rows = []
    for i in range(n):
        procs = {}
        for name in S8.PROCEDURES:
            covs = cov_by_proc.get(name, cov_by_proc["bonf_d360"])
            c = covs[i]
            nc = (n_cert or {}).get(name, [1] * n)[i] if c is not None else (n_cert or {}).get(name, [0] * n)[i]
            procs[name] = {"level": S8.level_of(name), "n_certified": nc,
                           "by_budget": {str(B): (_bb(c) if (c is not None and B == 256) else None) for B in S8.BUDGETS}}
        rows.append({"seed": i, "alpha": alpha, "n_cal": 100, "procedures": procs})
    return rows


def test_paired_difference_hand():
    rows = _rows({"bonf_d360": [0.5, 0.6, 0.7], "fs_d54": [0.51, 0.62, 0.73]})
    c = S8.paired_vs_baseline(rows, "fs_d54")["256"]
    assert c["n"] == 3 and math.isclose(c["mean"], 0.02, abs_tol=1e-12)
    assert math.isclose(c["sd"], 0.01, rel_tol=1e-9)
    half = _t.ppf(0.975, 2) * 0.01 / math.sqrt(3)
    assert math.isclose(c["ci_low"], 0.02 - half, rel_tol=1e-9) and math.isclose(c["ci_high"], 0.02 + half, rel_tol=1e-9)
    # a seed deployed by only one procedure is not in the paired set
    rows = _rows({"bonf_d360": [0.5, 0.6, 0.7, None], "fs_d54": [0.51, 0.62, 0.73, 0.9]})
    c = S8.paired_vs_baseline(rows, "fs_d54")["256"]
    assert c["n"] == 3 and c["seeds"] == [0, 1, 2]


def test_wording_rule_branches():
    base = [0.50, 0.60, 0.70, 0.55, 0.65]
    # branch 1: (a) and (b) hold
    s = S8.summarise(_rows({"bonf_d360": base, "fs_d54": [b + d for b, d in zip(base, [.01, .02, .03, .02, .015])]}))
    w = s["wording_rule"]
    assert w["a_holds"] and w["b_holds"] and w["branch"] == "1"
    # branch 2: (a) holds, interval contains 0
    s = S8.summarise(_rows({"bonf_d360": base, "fs_d54": [b + d for b, d in zip(base, [.02, -.02, .01, -.01, 0.0])]}))
    w = s["wording_rule"]
    assert w["a_holds"] and not w["b_holds"] and w["branch"] == "2"
    # branch 3 via the upper end below 0
    s = S8.summarise(_rows({"bonf_d360": base, "fs_d54": [b - d for b, d in zip(base, [.01, .02, .03, .02, .015])]}))
    assert s["wording_rule"]["branch"] == "3" and s["wording_rule"]["a_holds"]
    # branch 3 via (a): fs_d54 certifies fewer seeds (seed 4 not certified, not deployed)
    s = S8.summarise(_rows({"bonf_d360": base, "fs_d54": [.6, .7, .8, .65, None]}))
    w = s["wording_rule"]
    assert not w["a_holds"] and w["branch"] == "3"
    # (a) holds but no interval (n < 3): undetermined, reported as such
    s = S8.summarise(_rows({"bonf_d360": [0.5, 0.6], "fs_d54": [0.6, 0.7]}))
    assert s["wording_rule"]["branch"].startswith("undetermined")


def test_opposite_sign_budgets_listed():
    rows = _rows({"bonf_d360": [0.5, 0.6, 0.7, 0.55], "fs_d54": [0.52, 0.63, 0.71, 0.58]})
    # add B=1024 values where fs_d54 is clearly lower
    for r, (b, f) in zip(rows, [(0.8, 0.7), (0.85, 0.74), (0.9, 0.8), (0.82, 0.71)]):
        r["procedures"]["bonf_d360"]["by_budget"]["1024"] = _bb(b)
        r["procedures"]["fs_d54"]["by_budget"]["1024"] = _bb(f)
    w = S8.summarise(rows)["wording_rule"]
    assert w["branch"] == "1" and w["other_budgets_opposite_sign_interval_excluding_0"] == [1024]


def test_exceedance_counts():
    rows = _rows({"bonf_d360": [0.5, 0.6, 0.7]}, alpha=0.05)
    rows[1]["procedures"]["fs_d54"]["by_budget"]["256"]["test_risk"] = 0.08
    rows[1]["procedures"]["fs_d54"]["by_budget"]["256"]["held"] = False
    rows[2]["procedures"]["fs_d54"]["by_budget"]["256"]["test_risk"] = None   # nothing accepted on test
    rows[2]["procedures"]["fs_d54"]["by_budget"]["256"]["held"] = False
    b = S8.summarise(rows)["procedures"]["fs_d54"]["by_budget"]["256"]
    assert b["test_risk_above_alpha"] == 1 and b["seeds_test_risk_above_alpha"] == [1]
    assert b["a1_held_false"] == 2


# ----------------------------------------------------------------------------------- regression (real dumps)
@pytest.mark.parametrize("tag,seeds", [("sb_ts", [0, 1]), ("q12_ts_cf", [20])])
def test_regression_against_stored_a1(tag, seeds):
    stored = {int(r["seed"]): r for r in
              json.loads((RESULTS / f"cc_a1_fixed_sequence_{tag}.json").read_text(encoding="utf-8"))["per_seed"]}
    for s in seeds:
        d = np.load(RESULTS / "instances" / f"cc_{tag}_seed{s}.npz")
        row = S8.analyse_seed(d, tuple(S8.REGRESSION))
        assert set(row["procedures"]) == set(S8.REGRESSION)          # no new level computed here
        assert S8.regression_check(row, stored[s]) == []


# ----------------------------------------------------------------------------------- synthetic end-to-end
def _make_dumps(rd: Path, tag: str, seeds, n=(300, 500, 400)):
    inst = rd / "instances"
    inst.mkdir(parents=True, exist_ok=True)
    per_seed = []
    for s in seeds:
        rng = np.random.default_rng(700 + s)
        arrays = {"seed": np.array(s)}
        for name, m in zip(("dev", "cal", "test"), n):
            p1 = 0.5 + 0.5 * rng.beta(1.6, 0.6, m) * rng.choice([-1, 1], m)
            y = (rng.random(m) < p1).astype(int)
            arrays[f"p_exact_{name}"] = np.stack([1 - p1, p1], 1)
            arrays[f"y_{name}"] = y
        np.savez(inst / f"cc_{tag}_seed{s}.npz", **arrays)
        per_seed.append(A1.analyse_seed(np.load(inst / f"cc_{tag}_seed{s}.npz")))
    txt = json.dumps({"per_seed": per_seed}, default=float, allow_nan=False)
    (rd / f"cc_a1_fixed_sequence_{tag}.json").write_text(txt, encoding="utf-8")


def test_end_to_end_refusal_label_dryrun(tmp_path, monkeypatch):
    monkeypatch.setitem(S8.TAG_SEEDS, "sb_ts", [0, 1, 2])
    rd, od = tmp_path / "res", tmp_path / "out"
    _make_dumps(rd, "sb_ts", [0, 1, 2])
    # dry run: nothing written
    assert S8.main(["--tag", "sb_ts", "--results-dir", str(rd), "--out-dir", str(od), "--dry-run"]) is None
    assert not od.exists() or not list(od.iterdir())
    out = S8.main(["--tag", "sb_ts", "--results-dir", str(rd), "--out-dir", str(od)])
    p = od / "cc_s8_fs_levels_sb_ts.json"
    assert p.exists() and not list(od.glob("*.tmp"))
    blob = json.loads(p.read_text(encoding="utf-8"))
    assert set(blob) == {"config", "provenance", "regression", "summary", "per_seed"}
    assert set(blob["summary"]["procedures"]) == set(S8.PROCEDURES)
    assert "cc_s8_fs_levels.py" in blob["provenance"]["modules"]["sha256"]
    assert "cc_a1_fixed_sequence.py" in blob["provenance"]["modules"]["imported_project_modules"]
    assert set(blob["provenance"]["dumps_sha256"]) == {f"cc_sb_ts_seed{s}.npz" for s in (0, 1, 2)}
    # the fs_d18 summary equals what A1 itself reports for the same rows (certified seeds)
    st = json.loads((rd / "cc_a1_fixed_sequence_sb_ts.json").read_text(encoding="utf-8"))["per_seed"]
    assert blob["summary"]["procedures"]["fs_d18"]["certified_seeds"] == sum(
        r["procedures"]["primary"]["n_certified"] > 0 for r in st)
    # monotonicity of the rejection sets in the level
    for r in out["per_seed"]:
        n = {k: v["n_certified"] for k, v in r["procedures"].items()}
        assert n["fs_d54"] <= n["fs_d36"] <= n["fs_d18"]
        assert n["bonf_d1080"] <= n["bonf_d360"] and n["dev_d54"] <= n["dev_d18"]
    b1 = p.read_bytes()
    with pytest.raises(SystemExit, match="REFUSED: output .* already exists"):
        S8.main(["--tag", "sb_ts", "--results-dir", str(rd), "--out-dir", str(od)])
    with pytest.raises(SystemExit, match="REFUSED: output .* already exists"):
        S8.main(["--tag", "sb_ts", "--results-dir", str(rd), "--out-dir", str(od), "--dry-run"])
    assert p.read_bytes() == b1
    S8.main(["--tag", "sb_ts", "--label", "rerun1", "--results-dir", str(rd), "--out-dir", str(od)])
    assert (od / "cc_s8_fs_levels_sb_ts_rerun1.json").exists() and p.read_bytes() == b1


def test_stored_mismatch_aborts_without_output(tmp_path, monkeypatch):
    monkeypatch.setitem(S8.TAG_SEEDS, "sb_ts", [0, 1])
    rd, od = tmp_path / "res", tmp_path / "out"
    _make_dumps(rd, "sb_ts", [0, 1])
    pth = rd / "cc_a1_fixed_sequence_sb_ts.json"
    st = json.loads(pth.read_text(encoding="utf-8"))
    st["per_seed"][1]["procedures"]["dev_order"]["n_certified"] += 1
    pth.write_text(json.dumps(st), encoding="utf-8")
    with pytest.raises(SystemExit, match="REGRESSION FAILED seed 1"):
        S8.main(["--tag", "sb_ts", "--results-dir", str(rd), "--out-dir", str(od)])
    assert not (od / "cc_s8_fs_levels_sb_ts.json").exists()


def test_seed_set_refusal(tmp_path, monkeypatch):
    monkeypatch.setitem(S8.TAG_SEEDS, "sb_ts", [0, 1, 2])
    rd = tmp_path / "res"
    _make_dumps(rd, "sb_ts", [0, 1])
    with pytest.raises(SystemExit, match="REFUSED: dump seeds"):
        S8.main(["--tag", "sb_ts", "--results-dir", str(rd), "--out-dir", str(tmp_path / "o")])
