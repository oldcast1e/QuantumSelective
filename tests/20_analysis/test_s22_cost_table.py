# -*- coding: utf-8 -*-
"""Tests for scripts/20_analysis/cc_s22_cost_table.py (S22, plan v14 section 2.3, required change R12).

Hand-built stored S8 / A1 style rows only (no result file is read):
  * the most shots one request can use: 1024 for the ladder, M for a fixed policy
  * per budget: mean calibration and test shots, the number of seeds above B, the largest excess ratio, policy counts
  * calibration cost n_cal x 1024 shots, the per-seed conversion to deployment requests at B = 256 (mean of the per-seed values,
    not the ratio of means), seeds without a B = 256 deployment left out and listed
  * stored sanity checks stop the run without output; output once and refusal to overwrite; --checks-only writes nothing;
    a tag registered by a runner is accepted; importing changes no frozen file
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts" / "20_analysis"
sys.path.insert(0, str(SCRIPTS))

import cc_a1_fixed_sequence as A1  # noqa: E402
import cc_s17_frontier_gap as S17  # noqa: E402
import cc_s22_cost_table as S22  # noqa: E402

SEEDS = [0, 1, 2, 3]


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def dep(policy, cal_cost, test_cost):
    return {"policy": policy, "lambda": 0.3, "dshot": 0.05, "cal_cov": 0.8, "cal_cost": cal_cost, "test_cov": 0.8,
            "test_risk": 0.05, "test_cost": test_cost, "held": True}


def stored_row(seed, by_budget, n_cal=10000, alpha=0.05, divisor=54):
    return {"seed": seed, "alpha": alpha, "n_cal": n_cal,
            "procedures": {"fs_d54": {"level": A1.DELTA_FWER / 54, "n_certified": 3, "by_budget": by_budget},
                           "primary": {"level": A1.DELTA_FWER / 18, "n_certified": 3, "by_budget": by_budget}}}


def make_rows():
    # B = 256: seed 0 ladder 240 (below), seed 1 ladder 270 (above B by 5.5%), seed 2 fixed M256, seed 3 nothing
    return {
        0: stored_row(0, {"64": dep("M64", 64.0, 64.0), "128": dep("M128", 128.0, 128.0), "256": dep("ladder", 250.0, 240.0),
                          "512": dep("ladder", 300.0, 310.0), "1024": dep("M1024", 1024.0, 1024.0)}),
        1: stored_row(1, {"64": dep("ladder", 60.0, 66.0), "128": dep("ladder", 120.0, 119.0), "256": dep("ladder", 255.0, 270.0),
                          "512": dep("M512", 512.0, 512.0), "1024": dep("ladder", 900.0, 1010.0)}),
        2: stored_row(2, {"64": dep("M64", 64.0, 64.0), "128": dep("M128", 128.0, 128.0), "256": dep("M256", 256.0, 256.0),
                          "512": dep("M512", 512.0, 512.0), "1024": dep("M1024", 1024.0, 1024.0)}),
        3: stored_row(3, {"64": None, "128": dep("M128", 128.0, 128.0), "256": None, "512": dep("ladder", 400.0, 380.0),
                          "1024": dep("ladder", 700.0, 700.0)}, n_cal=8000)}


# ----------------------------------------------------------------------------------- the definition
def test_max_request_shots_and_policy_names():
    assert S22.max_request_shots(dep("ladder", 200.0, 210.0)) == 1024 == S22.MMAX
    assert S22.max_request_shots(dep("M64", 64.0, 64.0)) == 64
    assert S22.max_request_shots(dep("M1024", 1024.0, 1024.0)) == 1024
    with pytest.raises(SystemExit, match="unknown policy"):
        S22.max_request_shots(dep("fixed", 1.0, 1.0))


def test_budget_block_hand_example():
    rows = make_rows()
    b = S22.budget_block(rows, "fs_d54", 256)
    assert b["n_deployed"] == 3 and b["undeployed_seeds"] == [3]
    assert b["mean_cal_shots"] == pytest.approx(np.mean([250.0, 255.0, 256.0]))
    assert b["mean_test_shots"] == pytest.approx(np.mean([240.0, 270.0, 256.0]))
    assert b["n_test_shots_above_B"] == 1 and b["seeds_test_shots_above_B"] == [1]
    assert b["max_excess_ratio"] == pytest.approx(270.0 / 256.0 - 1.0)
    assert b["max_test_shots_over_B"] == pytest.approx(270.0 / 256.0)
    assert b["policy_counts"] == {"ladder": 2, "M256": 1} and b["n_ladder_deployed"] == 2
    assert b["max_request_shots"]["counts"] == {"1024": 2, "256": 1} and b["max_request_shots"]["max"] == 1024
    assert b["max_request_shots"]["mean"] == pytest.approx((1024 + 1024 + 256) / 3)
    assert b["cal_shots"]["min"] == 250.0 and b["test_shots"]["max"] == 270.0
    # a budget with no seed above B has no excess ratio, a fixed budget never exceeds B
    b64 = S22.budget_block(rows, "fs_d54", 64)
    assert b64["n_deployed"] == 3 and b64["max_excess_ratio"] == pytest.approx(66.0 / 64.0 - 1.0)
    b1024 = S22.budget_block(rows, "fs_d54", 1024)
    assert b1024["n_test_shots_above_B"] == 0 and b1024["max_excess_ratio"] is None
    assert b1024["seeds_test_shots_above_B"] == []


def test_calibration_cost_is_n_cal_times_1024_and_converts_per_seed():
    rows = make_rows()
    c = S22.calibration_cost_block(rows, "fs_d54")
    assert c["n_cal_values"] == [8000, 10000] and c["calibration_record_shots_values"] == [8000 * 1024, 10000 * 1024]
    conv = [10000 * 1024 / 240.0, 10000 * 1024 / 270.0, 10000 * 1024 / 256.0]
    assert c["n_seeds_converted"] == 3 and c["seeds_without_B256_deployment"] == [3]
    assert c["request_equivalent"]["mean"] == pytest.approx(np.mean(conv))
    assert c["request_equivalent"]["min"] == pytest.approx(min(conv)) and c["request_equivalent"]["max"] == pytest.approx(max(conv))
    # the mean of the per-seed values is not the calibration cost over the mean test shots
    assert not math.isclose(c["request_equivalent"]["mean"], 10000 * 1024 / np.mean([240.0, 270.0, 256.0]), rel_tol=1e-9)
    assert [r["calibration_record_shots"] for r in c["per_seed"]] == [10240000, 10240000, 10240000, 8192000]
    assert c["per_seed"][3]["deployment_request_equivalent"] is None and "would suffice" in c["definition"]


# ----------------------------------------------------------------------------------- stored sanity checks
def _stored(rows):
    return {"s8": rows, "a1": json.loads(json.dumps({str(k): v for k, v in rows.items()}))}


def _stored_int(rows):
    a1 = json.loads(json.dumps(rows))
    return {"s8": rows, "a1": {int(k): v for k, v in a1.items()}}


def test_stored_checks_pass_and_stop_on_a_violation():
    rows = make_rows()
    ok = S22.stored_checks(_stored_int(rows), SEEDS)
    assert ok["pass"] is True and ok["n_deployments_checked"] == 2 * 18
    for mutate, match in (
            (lambda r: r[0]["procedures"]["fs_d54"]["by_budget"]["64"].update(cal_cost=70.0), "exceed the budget"),
            (lambda r: r[2]["procedures"]["fs_d54"]["by_budget"]["256"].update(test_cost=255.0), "differ from M"),
            (lambda r: r[1]["procedures"]["fs_d54"]["by_budget"]["1024"].update(test_cost=1030.0), "ladder shots exceed"),
            (lambda r: r[1]["procedures"]["fs_d54"].update(level=0.1 / 18), "is not delta/54")):
        bad = json.loads(json.dumps({str(k): v for k, v in rows.items()}))
        bad = {int(k): v for k, v in bad.items()}
        mutate(bad)
        with pytest.raises(SystemExit, match=match):
            S22.stored_checks({"s8": bad, "a1": _stored_int(rows)["a1"]}, SEEDS)
    other = _stored_int(rows)
    other["a1"][1]["n_cal"] = 9999
    with pytest.raises(SystemExit, match="n_cal"):
        S22.stored_checks(other, SEEDS)
    other = _stored_int(rows)
    other["a1"][2]["alpha"] = 0.06
    with pytest.raises(SystemExit, match="alpha differs"):
        S22.stored_checks(other, SEEDS)


# ----------------------------------------------------------------------------------- frozen files
def test_import_changes_no_frozen_file():
    before = {n: _sha(SCRIPTS / n) for n in S17.FROZEN_EXPECTED}
    assert before == S17.FROZEN_EXPECTED
    code = "import sys; sys.path.insert(0, %r); import cc_s22_cost_table" % str(SCRIPTS)
    subprocess.run([sys.executable, "-c", code], check=True, cwd=str(ROOT))
    assert {n: _sha(SCRIPTS / n) for n in S17.FROZEN_EXPECTED} == before


# ----------------------------------------------------------------------------------- end to end
def _write_inputs(rd: Path, tag: str, rows: dict):
    rd.mkdir(parents=True, exist_ok=True)
    s8 = [rows[s] for s in sorted(rows)]
    a1 = sorted(s8, key=lambda r: str(r["seed"]))                     # A1 stores its seeds in string order
    (rd / f"cc_s8_fs_levels_{tag}.json").write_text(json.dumps({"per_seed": s8}), encoding="utf-8")
    (rd / f"cc_a1_fixed_sequence_{tag}.json").write_text(json.dumps({"per_seed": a1}), encoding="utf-8")


@pytest.fixture(autouse=True)
def small_plan(monkeypatch):
    monkeypatch.setitem(S22.TAG_SEEDS, "q12_ts", SEEDS)


def test_end_to_end(tmp_path):
    rd, od = tmp_path / "res", tmp_path / "out"
    _write_inputs(rd, "q12_ts", make_rows())
    assert S22.main(["--tag", "q12_ts", "--results-dir", str(rd), "--out-dir", str(od), "--checks-only"]) is None
    assert not od.exists() or not list(od.iterdir())
    out = S22.main(["--tag", "q12_ts", "--results-dir", str(rd), "--out-dir", str(od)])
    p = od / "cc_s22_cost_table_q12_ts.json"
    blob = json.loads(p.read_text(encoding="utf-8"))
    assert set(blob) == {"config", "provenance", "regression", "summary"}
    assert set(blob["summary"]) == {"delta_over_3", "nominal"}
    assert blob["regression"]["frozen_files_sha256"]["all_equal_D21_before_and_after"] is True
    b = blob["summary"]["delta_over_3"]["by_budget"]["256"]
    assert b["n_deployed"] == 3 and b["n_test_shots_above_B"] == 1
    assert blob["summary"]["delta_over_3"]["calibration_cost"]["request_equivalent"]["mean"] == pytest.approx(
        np.mean([10000 * 1024 / 240.0, 10000 * 1024 / 270.0, 10000 * 1024 / 256.0]))
    assert blob["provenance"]["stored_file_sha256"]["cc_s8_fs_levels_q12_ts.json"] == _sha(rd / "cc_s8_fs_levels_q12_ts.json")
    assert blob["provenance"]["plan_file_sha256"]["sha256"] == _sha(S22.PLAN_FILE)
    b1 = p.read_bytes()
    with pytest.raises(SystemExit, match="REFUSED: output .* already exists"):
        S22.main(["--tag", "q12_ts", "--results-dir", str(rd), "--out-dir", str(od)])
    assert p.read_bytes() == b1 and out["config"]["no_new_draws"] is True


def test_tampered_stored_value_aborts_without_output(tmp_path):
    rd, od = tmp_path / "res", tmp_path / "out"
    rows = make_rows()
    rows[2]["procedures"]["fs_d54"]["by_budget"]["256"]["test_cost"] = 250.0         # a fixed policy must equal M
    _write_inputs(rd, "q12_ts", rows)
    with pytest.raises(SystemExit, match="STORED CHECK FAILED"):
        S22.main(["--tag", "q12_ts", "--results-dir", str(rd), "--out-dir", str(od)])
    assert not od.exists() or not list(od.iterdir())


def test_missing_input_and_seed_mismatch_refuse(tmp_path):
    rd = tmp_path / "res"
    with pytest.raises(SystemExit, match="is missing"):
        S22.main(["--tag", "q12_ts", "--results-dir", str(rd), "--out-dir", str(tmp_path / "o")])
    rows = make_rows()
    rows[3]["seed"] = 9
    _write_inputs(rd, "q12_ts", {s: r for s, r in rows.items()})
    with pytest.raises(SystemExit, match="stored seeds .* differ"):
        S22.main(["--tag", "q12_ts", "--results-dir", str(rd), "--out-dir", str(tmp_path / "o")])


def test_third_dataset_tag_registered_by_a_runner(tmp_path, monkeypatch):
    monkeypatch.setitem(S22.TAG_SEEDS, "mg_ts", SEEDS)
    rd = tmp_path / "res"
    _write_inputs(rd, "mg_ts", make_rows())
    out = S22.main(["--tag", "mg_ts", "--results-dir", str(rd), "--out-dir", str(tmp_path / "out")])
    assert out["config"]["tag"] == "mg_ts"


def test_frozen_hash_mismatch_refuses(tmp_path, monkeypatch):
    rd = tmp_path / "res"
    _write_inputs(rd, "q12_ts", make_rows())
    bad = dict(S17.FROZEN_EXPECTED)
    bad["cc_risk_control.py"] = "0" * 64
    monkeypatch.setattr(S17, "FROZEN_EXPECTED", bad)
    with pytest.raises(SystemExit, match="REFUSED: a frozen file differs"):
        S22.main(["--tag", "q12_ts", "--results-dir", str(rd), "--out-dir", str(tmp_path / "out")])
    assert not (tmp_path / "out").exists()
