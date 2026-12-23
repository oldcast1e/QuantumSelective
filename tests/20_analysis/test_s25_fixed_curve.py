# -*- coding: utf-8 -*-
"""Tests for scripts/20_analysis/cc_s25_fixed_curve.py (S25, plan v14 section 2.5, required change R12).

Synthetic dumps and stored S7 / S11 files produced by the project's own functions only:
  * the exact fixed-read coverage at every M of the plan's list equals an independent pmf-sum route
  * the five regression Ms equal the stored S7 cov_exact (tampering aborts without output); S7 and S11 configurations must agree
  * the M list, per-M mean / sd / interval against scipy, the ladder's stored c_lad and B are carried into the output
  * output once and refusal to overwrite, --checks-only computes only the five stored Ms and writes nothing, the worker pool gives
    the same numbers as inline, a tag registered by a runner is accepted, importing changes no frozen file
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

import cc_risk_control as RC  # noqa: E402
import cc_s7_cost_diagnostics as S7  # noqa: E402
import cc_s17_frontier_gap as S17  # noqa: E402
import cc_s25_fixed_curve as S25  # noqa: E402

SEEDS = [0, 1]


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _cov_direct(p1, M, lam, dsh):
    """Independent route: pmf sum over the accept set, no DP module function."""
    k = np.arange(M + 1, dtype=float)
    lo, hi = RC.cp_bounds(k, M, dsh)
    und, _ = RC.margin_interval(lo, hi)
    ks = np.arange(M + 1)[und > lam]
    return float(binom.pmf(ks[None, :], M, p1[:, None]).sum(axis=1).mean()) if len(ks) else 0.0


def _dump(path: Path, s: int, n=(120, 200, 260)):
    rng = np.random.default_rng(900 + s)
    arrays = {"seed": np.array(s)}
    for name, m in zip(("dev", "cal", "test"), n):
        q = rng.beta(0.3, 0.3, m).clip(1e-6, 1 - 1e-6)
        arrays[f"p_exact_{name}"] = np.stack([1 - q, q], 1)
        arrays[f"y_{name}"] = (rng.random(m) < q).astype(np.int8)
    np.savez(path, **arrays)


def _make_inputs(root: Path, tag: str, seeds):
    rd = root / f"res_{tag}"
    inst = rd / "instances"
    inst.mkdir(parents=True)
    ladders, s7_rows = [], []
    for s in seeds:
        f = inst / f"cc_{tag}_seed{s}.npz"
        _dump(f, s)
        lam, dsh = (0.55, 0.05) if s % 2 == 0 else (0.45, 0.10)
        ladders.append({"seed": s, "ladder": {"certified": True, "lambda": lam, "dshot": dsh}})
        with np.load(f) as d:
            rec = S7.analyse_seed(np.asarray(d["p_exact_test"])[:, 1], lam, dsh)
        rec.update({"seed": s, "a2_ladder_test_cov_one_draw": 0.6, "a2_ladder_test_shots_one_draw": 150.0})
        s7_rows.append(rec)
    (rd / f"cc_s11_fine_fixed_{tag}.json").write_text(json.dumps(
        {"config": {"seeds": list(seeds)}, "per_seed": ladders}), encoding="utf-8")
    (rd / f"cc_s7_cost_diagnostics_{tag}.json").write_text(json.dumps(
        {"config": {"skipped_seeds_ladder_not_certified": []}, "per_seed": s7_rows}), encoding="utf-8")
    return rd


@pytest.fixture(scope="module")
def stored(tmp_path_factory):
    return _make_inputs(tmp_path_factory.mktemp("s25"), "sb_ts", SEEDS)


@pytest.fixture(autouse=True)
def small_plan(monkeypatch):
    monkeypatch.setitem(S25.TAG_SEEDS, "sb_ts", SEEDS)


def _run(rd, od, *extra, tag="sb_ts", workers="1"):
    return S25.main(["--tag", tag, "--results-dir", str(rd), "--out-dir", str(od), "--workers", workers, *extra])


def _copy(src, tmp_path):
    rd = tmp_path / "res"
    shutil.copytree(src, rd)
    return rd


# ----------------------------------------------------------------------------------- the definition
def test_plan_m_list_and_check_ms():
    assert S25.M_LIST == [32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048]
    assert S25.CHECK_MS == (64, 128, 256, 512, 1024) and set(S25.CHECK_MS) <= set(S25.M_LIST)


def test_end_to_end_curve_equals_independent_pmf_sums(stored, tmp_path):
    od = tmp_path / "out"
    assert _run(stored, od, "--checks-only") is None
    assert not od.exists() or not list(od.iterdir())
    out = _run(stored, od)
    p = od / "cc_s25_fixed_curve_sb_ts.json"
    blob = json.loads(p.read_text(encoding="utf-8"))
    assert set(blob) == {"config", "provenance", "regression", "summary", "per_seed"}
    reg = blob["regression"]
    assert reg["fixed_read_coverage_equals_stored_S7_cov_exact"]["pass"] is True
    assert reg["fixed_read_coverage_equals_stored_S7_cov_exact"]["n_compared"] == len(SEEDS) * 5
    assert reg["configuration_sources_agree"]["pass"] is True
    assert reg["frozen_files_sha256"]["all_equal_D21_before_and_after"] is True
    assert blob["provenance"]["plan_file_sha256"]["sha256"] == _sha(S25.PLAN_FILE)
    s7 = json.loads((stored / "cc_s7_cost_diagnostics_sb_ts.json").read_text(encoding="utf-8"))
    for row, st in zip(blob["per_seed"], s7["per_seed"]):
        d = np.load(stored / "instances" / f"cc_sb_ts_seed{row['seed']}.npz")
        p1 = np.asarray(d["p_exact_test"])[:, 1]
        assert row["lambda"] == st["lambda"] and row["dshot"] == st["dshot"]
        assert row["c_lad"] == st["b_U"]["ladder_E"]["cov_exact"] and row["B"] == st["d_shots"]["B_expected_shots"]
        assert list(row["cov_fixed_by_M"]) == [str(M) for M in S25.M_LIST]
        for M in S25.M_LIST:
            assert math.isclose(row["cov_fixed_by_M"][str(M)], _cov_direct(p1, M, row["lambda"], row["dshot"]),
                                abs_tol=1e-12)
        for M in S25.CHECK_MS:
            assert math.isclose(row["cov_fixed_by_M"][str(M)], st["b_U"][f"fixed_M{M}"]["cov_exact"], abs_tol=1e-12)
    for M in S25.M_LIST:
        x = np.array([r["cov_fixed_by_M"][str(M)] for r in blob["per_seed"]])
        c = blob["summary"]["per_M"][str(M)]
        lo, hi = stats.t.interval(0.95, len(x) - 1, loc=x.mean(), scale=stats.sem(x))
        assert math.isclose(c["mean"], x.mean()) and math.isclose(c["ci95_t"][0], lo) and math.isclose(c["ci95_t"][1], hi)
        assert c["n"] == len(SEEDS) and c["min"] == x.min() and c["max"] == x.max()
    lad = blob["summary"]["ladder"]
    assert math.isclose(lad["c_lad"]["mean"], np.mean([r["c_lad"] for r in blob["per_seed"]]))
    assert math.isclose(lad["B"]["mean"], np.mean([r["B"] for r in blob["per_seed"]]))
    b1 = p.read_bytes()
    with pytest.raises(SystemExit, match="REFUSED: output .* already exists"):
        _run(stored, od)
    assert p.read_bytes() == b1 and out["config"]["M_list"] == S25.M_LIST


@pytest.mark.parametrize("what", ["cov_exact", "s11_lambda", "uncertified", "s7_skipped"])
def test_tampered_stored_inputs_abort_without_output(stored, tmp_path, what):
    rd = _copy(stored, tmp_path)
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
        _run(rd, od)
    assert not od.exists() or not list(od.iterdir())


def test_missing_dump_and_missing_input_refuse(stored, tmp_path):
    rd = _copy(stored, tmp_path)
    (rd / "instances" / "cc_sb_ts_seed1.npz").unlink()
    with pytest.raises(SystemExit, match="REFUSED: dump seeds"):
        _run(rd, tmp_path / "o1")
    rd2 = tmp_path / "res2"
    shutil.copytree(stored, rd2)
    (rd2 / "cc_s7_cost_diagnostics_sb_ts.json").unlink()
    with pytest.raises(SystemExit, match="is missing"):
        _run(rd2, tmp_path / "o2")


def test_frozen_hash_mismatch_refuses(stored, tmp_path, monkeypatch):
    bad = dict(S17.FROZEN_EXPECTED)
    bad["cc_risk_control.py"] = "0" * 64
    monkeypatch.setattr(S17, "FROZEN_EXPECTED", bad)
    with pytest.raises(SystemExit, match="REFUSED: a frozen file differs"):
        _run(stored, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_worker_pool_gives_the_same_numbers_as_inline(stored, tmp_path):
    a = _run(stored, tmp_path / "inline")
    b = _run(stored, tmp_path / "pool", workers="2")
    assert a["per_seed"] == b["per_seed"] and a["summary"] == b["summary"]
    assert b["config"]["workers"] == 2 and a["config"]["workers"] == 1


def test_tag_registered_by_a_runner(stored, tmp_path, monkeypatch):
    rd = tmp_path / "res"
    shutil.copytree(stored, rd)
    for f in list(rd.glob("*sb_ts*.json")) + list((rd / "instances").glob("*sb_ts*.npz")):
        f.rename(f.with_name(f.name.replace("sb_ts", "mg_ts")))
    monkeypatch.setitem(S25.TAG_SEEDS, "mg_ts", SEEDS)
    out = _run(rd, tmp_path / "out", tag="mg_ts")
    assert out["config"]["tag"] == "mg_ts"


def test_import_changes_no_frozen_file():
    before = {n: _sha(SCRIPTS / n) for n in S17.FROZEN_EXPECTED}
    assert before == S17.FROZEN_EXPECTED
    code = "import sys; sys.path.insert(0, %r); import cc_s25_fixed_curve" % str(SCRIPTS)
    subprocess.run([sys.executable, "-c", code], check=True, cwd=str(ROOT))
    assert {n: _sha(SCRIPTS / n) for n in S17.FROZEN_EXPECTED} == before
