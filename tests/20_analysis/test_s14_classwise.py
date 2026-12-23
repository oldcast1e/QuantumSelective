# -*- coding: utf-8 -*-
"""Tests for scripts/20_analysis/cc_s14_classwise.py (S14, plan v11 section 3.5).

  * hand example of the class-wise split (coverage per true class, error rate among accepted inputs of a class,
    undefined when none is accepted) and of the seed means
  * the recomputed test decisions reproduce A1.select_and_deploy on a synthetic dump
  * regression on real dumps: overall coverage, risk and cost equal the stored A1 primary values
    (no class-wise value is computed on real data here)
  * synthetic end-to-end: output once, refusal to overwrite, --label, --dry-run, stored mismatch aborts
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

import cc_a1_fixed_sequence as A1  # noqa: E402
import cc_s14_classwise as S14  # noqa: E402

RESULTS = ROOT / "results"


def test_classwise_hand():
    y = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1])
    acc = np.array([1, 1, 1, 1, 0, 0, 1, 1, 0, 0], bool)
    pred = np.array([0, 0, 1, 0, 1, 1, 1, 0, 0, 1], np.int8)
    c = S14.classwise(acc, pred, y)
    assert c["0"] == {"n": 6, "n_accepted": 4, "n_errors_accepted": 1, "coverage": 4 / 6, "error_rate_accepted": 0.25}
    assert c["1"] == {"n": 4, "n_accepted": 2, "n_errors_accepted": 1, "coverage": 0.5, "error_rate_accepted": 0.5}
    cov, risk = S14.overall(acc, pred, y)
    assert cov == 0.6 and math.isclose(risk, 2 / 6)
    # weighted consistency: overall coverage and risk are the class mixtures
    assert math.isclose(cov, 0.6 * c["0"]["coverage"] + 0.4 * c["1"]["coverage"])
    # no accepted minority input -> error rate undefined
    c2 = S14.classwise(np.array([1, 0, 0], bool), np.array([0, 1, 1], np.int8), np.array([0, 1, 1]))
    assert c2["1"]["coverage"] == 0.0 and c2["1"]["error_rate_accepted"] is None
    assert S14.overall(np.zeros(3, bool), np.zeros(3, np.int8), np.array([0, 1, 1]))[1] is None


def test_summary_seed_means_hand():
    def rec(cov0, err0, cov1, err1, n=(10, 10)):
        return {"test_cov": (cov0 * n[0] + cov1 * n[1]) / sum(n), "test_risk": 0.1,
                "class": {"0": {"n": n[0], "n_accepted": int(cov0 * n[0]), "n_errors_accepted": 0,
                                "coverage": cov0, "error_rate_accepted": err0},
                          "1": {"n": n[1], "n_accepted": int(cov1 * n[1]), "n_errors_accepted": 0,
                                "coverage": cov1, "error_rate_accepted": err1}}}
    rows = [{"seed": 0, "positive_share_test": 0.5, "by_budget": {"256": rec(0.8, 0.1, 0.4, 0.3), "1024": None}},
            {"seed": 1, "positive_share_test": 0.5, "by_budget": {"256": rec(0.6, 0.2, 0.0, None), "1024": None}}]
    s = S14.summarise(rows)
    b = s["by_budget"]["256"]
    assert b["deployed_seeds"] == 2 and math.isclose(b["class"]["1"]["coverage_mean"], 0.2)
    assert b["class"]["1"]["error_rate_accepted_mean"] == 0.3 and b["class"]["1"]["n_seeds_error_rate_defined"] == 1
    assert math.isclose(b["class"]["0"]["error_rate_accepted_mean"], 0.15)
    assert s["by_budget"]["1024"]["deployed_seeds"] == 0 and s["by_budget"]["1024"]["undeployed_seeds"] == [0, 1]
    w = s["wording_rule_numbers_B256"]
    assert w["minority_class"] == 1 and math.isclose(w["minority_coverage_mean"], 0.2)


def _synthetic(path: Path, s: int, n=(300, 500, 400)):
    rng = np.random.default_rng(500 + s)
    arrays = {"seed": np.array(s)}
    for name, m in zip(("dev", "cal", "test"), n):
        p1 = 0.5 + 0.5 * rng.beta(1.6, 0.6, m) * rng.choice([-1, 1], m)
        arrays[f"p_exact_{name}"] = np.stack([1 - p1, p1], 1)
        arrays[f"y_{name}"] = (rng.random(m) < p1).astype(int)
    np.savez(path, **arrays)
    return np.load(path)


def test_test_decisions_match_select_and_deploy(tmp_path):
    d = _synthetic(tmp_path / "cc_x_seed2.npz", 2)
    ref = A1.analyse_seed(d, procedures=("primary",))
    for B, st in ref["procedures"]["primary"]["by_budget"].items():
        if st is None:
            continue
        acc, pred, cost = S14.test_decisions(np.asarray(d["p_exact_test"]), st["policy"], st["lambda"], st["dshot"], 2)
        cov, risk = S14.overall(acc, pred, np.asarray(d["y_test"]).astype(int))
        assert (cov, risk, cost) == (st["test_cov"], st["test_risk"], st["test_cost"])


@pytest.mark.parametrize("tag,seeds", [("q12_ts", [0, 1]), ("sb_ts", [0])])
def test_regression_real(tag, seeds):
    stored = {int(r["seed"]): r for r in json.loads(
        (RESULTS / f"cc_a1_fixed_sequence_{tag}.json").read_text(encoding="utf-8"))["per_seed"]}
    for s in seeds:
        d = np.load(RESULTS / "instances" / f"cc_{tag}_seed{s}.npz")
        row = S14.analyse_seed(d, stored[s], regression_only=True)   # raises on a mismatch
        for v in row["by_budget"].values():
            assert v is None or "class" not in v


def _make(rd: Path, tag: str, seeds):
    inst = rd / "instances"
    inst.mkdir(parents=True, exist_ok=True)
    rows = [A1.analyse_seed(_synthetic(inst / f"cc_{tag}_seed{s}.npz", s)) for s in seeds]
    (rd / f"cc_a1_fixed_sequence_{tag}.json").write_text(
        json.dumps({"per_seed": rows}, default=float, allow_nan=False), encoding="utf-8")


def test_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setitem(S14.TAG_SEEDS, "sb_ts", [0, 1, 2])
    rd, od = tmp_path / "res", tmp_path / "out"
    _make(rd, "sb_ts", [0, 1, 2])
    assert S14.main(["--tag", "sb_ts", "--results-dir", str(rd), "--out-dir", str(od), "--dry-run"]) is None
    assert not od.exists() or not list(od.iterdir())
    out = S14.main(["--tag", "sb_ts", "--results-dir", str(rd), "--out-dir", str(od)])
    p = od / "cc_s14_classwise_sb_ts.json"
    blob = json.loads(p.read_text(encoding="utf-8"))
    assert set(blob) == {"config", "provenance", "regression", "summary", "per_seed"}
    for r in out["per_seed"]:
        for v in r["by_budget"].values():
            if v is None:
                continue
            c = v["class"]
            n = c["0"]["n"] + c["1"]["n"]
            assert math.isclose(v["test_cov"], (c["0"]["n_accepted"] + c["1"]["n_accepted"]) / n)
            if v["test_risk"] is not None:
                na = c["0"]["n_accepted"] + c["1"]["n_accepted"]
                assert math.isclose(v["test_risk"], (c["0"]["n_errors_accepted"] + c["1"]["n_errors_accepted"]) / na)
    b1 = p.read_bytes()
    with pytest.raises(SystemExit, match="REFUSED: output .* already exists"):
        S14.main(["--tag", "sb_ts", "--results-dir", str(rd), "--out-dir", str(od)])
    assert p.read_bytes() == b1
    S14.main(["--tag", "sb_ts", "--label", "r2", "--results-dir", str(rd), "--out-dir", str(od)])
    assert (od / "cc_s14_classwise_sb_ts_r2.json").exists()


def test_stored_mismatch_aborts(tmp_path, monkeypatch):
    monkeypatch.setitem(S14.TAG_SEEDS, "sb_ts", [0, 1])
    rd, od = tmp_path / "res", tmp_path / "out"
    _make(rd, "sb_ts", [0, 1])
    pth = rd / "cc_a1_fixed_sequence_sb_ts.json"
    st = json.loads(pth.read_text(encoding="utf-8"))
    changed = False
    for r in st["per_seed"]:
        b = r["procedures"]["primary"]["by_budget"].get("256")
        if b is not None:
            b["test_cov"] += 1e-9
            changed = True
            break
    assert changed
    pth.write_text(json.dumps(st), encoding="utf-8")
    with pytest.raises(SystemExit, match="REGRESSION FAILED"):
        S14.main(["--tag", "sb_ts", "--results-dir", str(rd), "--out-dir", str(od)])
    assert not (od / "cc_s14_classwise_sb_ts.json").exists()
