# -*- coding: utf-8 -*-
"""Tests for scripts/20_analysis/cc_s21_fixed_only_grid.py (S21, plan v14 section 2.2, required change R3).

Synthetic dumps and stored files built by the project's own A1 / S8 functions only:
  * the fixed-only certification equals an independent hand-written fixed-sequence loop; each grid divides its own family level
    by its own number of chains (delta/54 vs delta/45, delta/18 vs delta/15); the ladder chains are never certified there
  * the fixed-only grid never deploys the ladder; the structural checks stop (no output) on a violation
  * a_B, shot difference, undeployed-grid convention (coverage 0 and a count), ladder-deployment count, primary value and the
    reading-rule branch against hand computations
  * end to end: the joint-grid regression against stored S8 fs_d54 and A1 primary passes; a tampered stored value aborts without
    output; output once, refusal to overwrite, --checks-only writes nothing and does not compute the fixed-only grid; the worker pool
    gives the same numbers as inline; a tag registered by a runner (third dataset) is accepted; importing changes no frozen file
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

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts" / "20_analysis"
sys.path.insert(0, str(SCRIPTS))

import cc_a1_fixed_sequence as A1  # noqa: E402
import cc_s8_fs_levels as S8  # noqa: E402
import cc_s17_frontier_gap as S17  # noqa: E402
import cc_s21_fixed_only_grid as S21  # noqa: E402

SEEDS = [0, 1, 2]
N = (300, 1500, 800)                       # dev, cal, test sizes of the synthetic dumps


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _dump(path: Path, s: int):
    rng = np.random.default_rng(900 + s)
    arrays = {"seed": np.array(s)}
    for name, m in zip(("dev", "cal", "test"), N):
        q = rng.beta(0.12, 0.12, m).clip(1e-6, 1 - 1e-6)
        arrays[f"p_exact_{name}"] = np.stack([1 - q, q], 1)
        arrays[f"y_{name}"] = (rng.random(m) < q).astype(np.int8)
    np.savez(path, **arrays)


def _make_inputs(root: Path, tag: str, seeds):
    rd = root / f"res_{tag}"
    inst = rd / "instances"
    inst.mkdir(parents=True)
    s8_rows, a1_rows = [], []
    for s in seeds:
        f = inst / f"cc_{tag}_seed{s}.npz"
        _dump(f, s)
        with np.load(f) as d:
            s8_rows.append(S8.analyse_seed(d, procs=("fs_d54",)))
            a1_rows.append(A1.analyse_seed(d, procedures=("primary",)))
    # A1 stores its per_seed in file-name (string) order; the script matches by seed value
    a1_rows = sorted(a1_rows, key=lambda r: str(r["seed"]))
    (rd / f"cc_s8_fs_levels_{tag}.json").write_text(json.dumps({"per_seed": s8_rows}, default=float), encoding="utf-8")
    (rd / f"cc_a1_fixed_sequence_{tag}.json").write_text(json.dumps({"per_seed": a1_rows}, default=float), encoding="utf-8")
    return rd


@pytest.fixture(scope="module")
def stored(tmp_path_factory):
    return _make_inputs(tmp_path_factory.mktemp("s21"), "sb_ts", SEEDS)


@pytest.fixture(autouse=True)
def small_plan(monkeypatch):
    monkeypatch.setitem(S21.TAG_SEEDS, "sb_ts", SEEDS)
    monkeypatch.setitem(S21.TAG_SEEDS, "q12_ts", SEEDS)


def _run(rd, od, *extra, tag="sb_ts", workers="1"):
    return S21.main(["--tag", tag, "--results-dir", str(rd), "--out-dir", str(od), "--workers", workers, *extra])


def _copy(src, tmp_path):
    rd = tmp_path / "res"
    shutil.copytree(src, rd)
    return rd


# ----------------------------------------------------------------------------------- the definition
def _hand_fixed_sequence(p_row, order_row, level):
    """Independent loop: walk the order, stop at the first p above the level."""
    rej = np.zeros(len(p_row), dtype=bool)
    for idx in order_row:
        if p_row[idx] <= level:
            rej[idx] = True
        else:
            break
    return rej


def test_levels_use_each_grids_own_chain_count():
    assert S21.LEVELS["delta_over_3"]["joint_divisor"] == 54 == 3 * 18
    assert S21.LEVELS["delta_over_3"]["fixed_only_divisor"] == 45 == 3 * 15
    assert S21.LEVELS["nominal"]["joint_divisor"] == 18 and S21.LEVELS["nominal"]["fixed_only_divisor"] == 15
    assert S21.N_JOINT_CHAINS == 18 and S21.N_FIXED_CHAINS == 15 and 5 * 3 == S21.N_FIXED_CHAINS
    assert A1.CHAIN_LABELS[S21.N_FIXED_CHAINS].startswith("ladder")                    # chains 15..17 are the ladder


def test_fixed_only_certification_equals_a_hand_written_loop_and_leaves_the_ladder_uncertified():
    rng = np.random.default_rng(4)
    p = rng.random((18, 20)) ** 6                                                      # many small p-values
    order = A1.primary_order(A1.LAMBDA_GRID)
    for lv, spec in S21.LEVELS.items():
        cert_j, cert_f, lvl_j, lvl_f = S21.grids_for_level(p, order, spec)
        assert lvl_j == A1.DELTA_FWER / spec["joint_divisor"] and lvl_f == A1.DELTA_FWER / spec["fixed_only_divisor"]
        for c in range(18):
            assert np.array_equal(cert_j[c], _hand_fixed_sequence(p[c], order[c], lvl_j))
            if c < 15:
                assert np.array_equal(cert_f[c], _hand_fixed_sequence(p[c], order[c], lvl_f))
        assert not cert_f[15:].any() and cert_f.shape == (18, 20)
        assert (cert_j[:15] <= cert_f[:15]).all()                                      # delta/45 certifies at least delta/54


def test_structural_checks_stop_on_a_violation():
    rng = np.random.default_rng(5)
    p = rng.random((18, 20)) ** 6
    order = A1.primary_order(A1.LAMBDA_GRID)
    spec = S21.LEVELS["delta_over_3"]
    cert_j, cert_f, lvl_j, _ = S21.grids_for_level(p, order, spec)
    ok_j = {"64": {"policy": "M64", "cal_cov": 0.5}}
    ok_f = {"64": {"policy": "M64", "cal_cov": 0.5}}
    S21.structural_checks(0, "x", p, order, cert_j, cert_f, ok_j, ok_f, lvl_j)         # passes
    bad = cert_f.copy()
    bad[0, :] = False
    if cert_j[0].any():
        with pytest.raises(SystemExit, match="does not contain"):
            S21.structural_checks(0, "x", p, order, cert_j, bad, ok_j, ok_f, lvl_j)
    ladder_cert = cert_f.copy()
    ladder_cert[16, 0] = True
    with pytest.raises(SystemExit, match="ladder chain is certified"):
        S21.structural_checks(0, "x", p, order, cert_j, ladder_cert, ok_j, ok_f, lvl_j)
    with pytest.raises(SystemExit, match="calibration coverage|has nothing|fixed-only grid has"):
        S21.structural_checks(0, "x", p, order, cert_j, cert_f, ok_j, {"64": {"policy": "M64", "cal_cov": 0.4}}, lvl_j)
    with pytest.raises(SystemExit, match="has nothing|fixed-only grid has"):
        S21.structural_checks(0, "x", p, order, cert_j, cert_f, ok_j, {}, lvl_j)
    with pytest.raises(SystemExit, match="deployed the ladder"):
        S21.structural_checks(0, "x", p, order, cert_j, cert_f, {}, {"64": {"policy": "ladder", "cal_cov": 0.9}}, lvl_j)
    # when the joint grid deploys the ladder the fixed-only grid may be worse or empty
    S21.structural_checks(0, "x", p, order, cert_j, cert_f, {"64": {"policy": "ladder", "cal_cov": 0.9}}, {}, lvl_j)


# ----------------------------------------------------------------------------------- statistics
def _row(seed, joint, fixed_only, level="delta_over_3"):
    def blk(by):
        return {"level": 0.1, "n_certified": 1, "chain_prefix_len": {}, "by_budget": by}
    return {"seed": seed, "alpha": 0.05, "n_cal": 10, "levels": {
        lv: {"joint": blk(joint), "fixed_only": blk(fixed_only)} for lv in S21.LEVELS}}


def _dep(policy, cal_cov, test_cov, test_cost):
    return {"policy": policy, "lambda": 0.3, "dshot": 0.05, "cal_cov": cal_cov, "cal_cost": test_cost, "test_cov": test_cov,
            "test_risk": 0.05, "test_cost": test_cost, "held": True}


def test_budget_cell_hand_example_with_undeployed_grids():
    B = 256
    rows = [_row(0, {"256": _dep("ladder", .8, .80, 240.0)}, {"256": _dep("M256", .7, .70, 256.0)}),
            _row(1, {"256": _dep("M256", .7, .72, 256.0)}, {"256": _dep("M128", .7, .70, 128.0)}),
            _row(2, {"256": _dep("ladder", .8, .78, 250.0)}, {}),                       # fixed-only has nothing: coverage 0
            _row(3, {}, {"256": _dep("M64", .5, .40, 64.0)}),                           # joint has nothing: coverage 0
            _row(4, {}, {})]                                                            # nothing on either side: a = 0
    for r in rows:                                                                      # other budgets: nothing
        pass
    c = S21.budget_cell(rows, "delta_over_3", B)
    a = [0.80 - 0.70, 0.72 - 0.70, 0.78 - 0.0, 0.0 - 0.40, 0.0]
    assert c["a_B"]["mean"] == pytest.approx(np.mean(a)) and c["a_B"]["n_positive"] == 3 and c["a_B"]["n_negative"] == 1
    assert c["a_B"]["n_zero"] == 1
    lo, hi = stats.t.interval(0.95, 4, loc=np.mean(a), scale=stats.sem(a))
    assert c["a_B"]["ci95_t"][0] == pytest.approx(lo) and c["a_B"]["ci95_t"][1] == pytest.approx(hi)
    assert c["n_seeds_joint_undeployed"] == 2 and c["seeds_joint_undeployed"] == [3, 4]
    assert c["n_seeds_fixed_only_undeployed"] == 2 and c["seeds_fixed_only_undeployed"] == [2, 4]
    assert c["n_joint_deploys_ladder"] == 2 and c["joint_policy_counts"] == {"ladder": 2, "M256": 1, "none": 2}
    assert c["test_shots_difference_joint_minus_fixed_only"]["n_both_deployed"] == 2
    assert c["test_shots_difference_joint_minus_fixed_only"]["mean"] == pytest.approx(np.mean([240 - 256, 256 - 128]))
    assert c["a_B_by_joint_deployed_policy"]["ladder"] == {"n": 2, "mean_a_B": pytest.approx(np.mean([0.10, 0.78]))}
    assert c["a_B_by_joint_deployed_policy"]["none"]["n"] == 2
    assert c["mean_test_cov_joint"] == pytest.approx(np.mean([.80, .72, .78, 0, 0]))
    assert c["mean_test_cov_fixed_only"] == pytest.approx(np.mean([.70, .70, 0, .40, 0]))
    assert c["a_B"]["interval_class"] == S21.CLASS_NAME[c["a_B"]["interval_side"]]


def test_reading_rule_branches_and_no_loss_margin():
    def cell(vals):
        rows = [_row(i, {"256": _dep("ladder", .8, 0.7 + v, 250.0)}, {"256": _dep("M256", .7, 0.7, 256.0)})
                for i, v in enumerate(vals)]
        return S21.budget_cell(rows, "delta_over_3", 256)["a_B"]
    up = cell([0.05, 0.06, 0.07, 0.05])
    assert up["interval_side"] == "above" and S21.READING["above"].startswith("including the ladder family raises")
    zero = cell([0.01, -0.01, 0.02, -0.02])
    assert zero["interval_side"] == "contains_0" and zero["lower_end_above_minus_0.005"] is False
    near = cell([0.0001, -0.0001, 0.0002, -0.0002])                                    # contains 0 and the lower end > -0.005
    assert near["interval_side"] == "contains_0" and near["lower_end_above_minus_0.005"] is True
    down = cell([-0.05, -0.06, -0.04, -0.05])
    assert down["interval_side"] == "below" and down["lower_end_above_minus_0.005"] is False


def test_summarise_primary_is_delta_over_3_budget_256_and_range_over_budgets():
    rows = []
    for s in range(5):
        by_j = {str(B): _dep("ladder", .8, 0.6 + 0.01 * s + B / 10000, 200.0) for B in S21.BUDGETS}
        by_f = {str(B): _dep("M64", .7, 0.6 + B / 10000, 64.0) for B in S21.BUDGETS}
        rows.append(_row(s, by_j, by_f))
    out = S21.summarise(rows)
    pr = out["primary"]
    assert pr["level"] == "delta_over_3" and pr["budget"] == 256
    c = out["levels"]["delta_over_3"]["by_budget"]["256"]["a_B"]
    assert pr["mean"] == c["mean"] and pr["ci95_t"] == c["ci95_t"] and pr["interval_side"] == c["interval_side"]
    means = [out["levels"]["delta_over_3"]["by_budget"][str(B)]["a_B"]["mean"] for B in S21.BUDGETS]
    assert out["levels"]["delta_over_3"]["a_B_mean_range_over_budgets"] == {"min": min(means), "max": max(means)}
    assert out["levels"]["delta_over_3"]["joint_level"] == A1.DELTA_FWER / 54
    assert out["levels"]["nominal"]["fixed_only_level"] == A1.DELTA_FWER / 15


def test_compare_by_budget_tolerance_and_presence():
    st = {"64": _dep("M64", .5, .6, 64.0), "128": None}
    ours = json.loads(json.dumps(st))
    assert S21.compare_by_budget(ours, st) == ([], 0.0)
    ours["64"]["test_cov"] += 5e-13
    bad, mx = S21.compare_by_budget(ours, st)
    assert bad == [] and 0 < mx <= 1e-12
    ours["64"]["test_cov"] += 1e-9
    assert S21.compare_by_budget(ours, st)[0]
    ours2 = json.loads(json.dumps(st))
    ours2["128"] = _dep("M128", .5, .6, 128.0)
    assert "deployed True vs stored False" in S21.compare_by_budget(ours2, st)[0][0]
    ours3 = json.loads(json.dumps(st))
    ours3["64"]["policy"] = "M128"
    assert S21.compare_by_budget(ours3, st)[0]


# ----------------------------------------------------------------------------------- frozen files
def test_import_changes_no_frozen_file():
    before = {n: _sha(SCRIPTS / n) for n in S17.FROZEN_EXPECTED}
    assert before == S17.FROZEN_EXPECTED
    code = "import sys; sys.path.insert(0, %r); import cc_s21_fixed_only_grid" % str(SCRIPTS)
    subprocess.run([sys.executable, "-c", code], check=True, cwd=str(ROOT))
    assert {n: _sha(SCRIPTS / n) for n in S17.FROZEN_EXPECTED} == before


# ----------------------------------------------------------------------------------- end to end
def test_end_to_end_values_equal_a_direct_recomputation(stored, tmp_path):
    od = tmp_path / "out"
    assert _run(stored, od, "--checks-only") is None
    assert not od.exists() or not list(od.iterdir())
    out = _run(stored, od)
    outp = od / "cc_s21_fixed_only_grid_sb_ts.json"
    blob = json.loads(outp.read_text(encoding="utf-8"))
    assert set(blob) == {"config", "provenance", "regression", "summary", "per_seed"}
    reg = blob["regression"]
    for lv in S21.LEVELS:
        assert reg[f"joint_grid_equals_stored_{lv}"]["pass"] is True
        assert reg[f"joint_grid_equals_stored_{lv}"]["n_seed_budget_cells"] == len(SEEDS) * 5
    assert reg["structural_checks"]["fixed_only_certified_set_contains_the_joint_fixed_chains_set"]["pass"] is True
    assert reg["frozen_files_sha256"]["all_equal_D21_before_and_after"] is True
    assert len(blob["provenance"]["dumps_sha256"]) == len(SEEDS)
    assert set(blob["provenance"]["stored_file_sha256"]) == {"cc_s8_fs_levels_sb_ts.json", "cc_a1_fixed_sequence_sb_ts.json"}
    # direct recomputation of the fixed-only grid with the project's functions and an independent fixed-sequence loop
    order = A1.primary_order(A1.LAMBDA_GRID)
    for row in blob["per_seed"]:
        s = row["seed"]
        d = np.load(stored / "instances" / f"cc_sb_ts_seed{s}.npz")
        yc = d["y_cal"].astype(int)
        alpha = A1.alpha_from_dev(d)
        acc, err, cost = A1.config_decisions(d["p_exact_cal"], yc, A1.SEED_CAL, s)
        m, k = acc.sum(-1), err.sum(-1)
        p = A1.binom_pvalues(k, m, alpha)
        for lv, spec in S21.LEVELS.items():
            lvl_f = A1.DELTA_FWER / spec["fixed_only_divisor"]
            cert = np.zeros((18, 20), dtype=bool)
            for c in range(15):
                cert[c] = _hand_fixed_sequence(p[c], order[c], lvl_f)
            _, by = A1.select_and_deploy(cert, m, len(yc), cost, d["p_exact_test"], d["y_test"], s, alpha)
            got = row["levels"][lv]["fixed_only"]["by_budget"]
            assert S21.compare_by_budget(got, json.loads(json.dumps(by, default=float)))[0] == []
            assert all(v is None or v["policy"] != "ladder" for v in got.values())
    c = out["summary"]["levels"]["delta_over_3"]["by_budget"]["256"]
    a = []
    for row in blob["per_seed"]:
        j = row["levels"]["delta_over_3"]["joint"]["by_budget"]["256"]
        f = row["levels"]["delta_over_3"]["fixed_only"]["by_budget"]["256"]
        a.append((j["test_cov"] if j else 0.0) - (f["test_cov"] if f else 0.0))
    assert c["a_B"]["mean"] == pytest.approx(np.mean(a), abs=1e-15)
    assert out["summary"]["primary"]["mean"] == c["a_B"]["mean"] and out["summary"]["n_seeds"] == len(SEEDS)
    b1 = outp.read_bytes()
    with pytest.raises(SystemExit, match="REFUSED: output .* already exists"):
        _run(stored, od)
    assert outp.read_bytes() == b1


@pytest.mark.parametrize("which", ["s8", "a1_budget", "a1_ncert", "a1_prefix"])
def test_tampered_stored_joint_grid_aborts_without_output(stored, tmp_path, which):
    rd = _copy(stored, tmp_path)
    if which == "s8":
        pth = rd / "cc_s8_fs_levels_sb_ts.json"
        st = json.loads(pth.read_text(encoding="utf-8"))
        tgt = next(b for b in st["per_seed"][1]["procedures"]["fs_d54"]["by_budget"].values() if b)
        tgt["test_cov"] += 1e-9
    else:
        pth = rd / "cc_a1_fixed_sequence_sb_ts.json"
        st = json.loads(pth.read_text(encoding="utf-8"))
        pr = st["per_seed"][0]["procedures"]["primary"]
        if which == "a1_budget":
            tgt = next(b for b in pr["by_budget"].values() if b)
            tgt["cal_cov"] += 1e-9
        elif which == "a1_ncert":
            pr["n_certified"] += 1
        else:
            k = next(iter(pr["chain_prefix_len"]))
            pr["chain_prefix_len"][k] += 1
    pth.write_text(json.dumps(st), encoding="utf-8")
    od = tmp_path / "out"
    with pytest.raises(SystemExit, match="REGRESSION FAILED"):
        _run(rd, od)
    assert not od.exists() or not list(od.iterdir())


def test_missing_inputs_and_seed_mismatches_refuse(stored, tmp_path):
    rd = _copy(stored, tmp_path)
    (rd / "instances" / "cc_sb_ts_seed1.npz").unlink()
    with pytest.raises(SystemExit, match="REFUSED: dump seeds"):
        _run(rd, tmp_path / "o1")
    rd2 = tmp_path / "res2"
    shutil.copytree(stored, rd2)
    (rd2 / "cc_s8_fs_levels_sb_ts.json").unlink()
    with pytest.raises(SystemExit, match="is missing"):
        _run(rd2, tmp_path / "o2")
    rd3 = tmp_path / "res3"
    shutil.copytree(stored, rd3)
    pth = rd3 / "cc_a1_fixed_sequence_sb_ts.json"
    st = json.loads(pth.read_text(encoding="utf-8"))
    st["per_seed"][0]["seed"] = 77
    pth.write_text(json.dumps(st), encoding="utf-8")
    with pytest.raises(SystemExit, match="stored seeds .* differ"):
        _run(rd3, tmp_path / "o3")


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


def test_third_dataset_tag_registered_by_a_runner(stored, tmp_path, monkeypatch):
    rd = tmp_path / "res"
    shutil.copytree(stored, rd)
    for f in list(rd.glob("*sb_ts*.json")) + list((rd / "instances").glob("*sb_ts*.npz")):
        f.rename(f.with_name(f.name.replace("sb_ts", "mg_ts")))
    monkeypatch.setitem(S21.TAG_SEEDS, "mg_ts", SEEDS)
    out = _run(rd, tmp_path / "out", tag="mg_ts")
    assert out["config"]["tag"] == "mg_ts" and out["summary"]["n_seeds"] == len(SEEDS)
    assert (tmp_path / "out" / "cc_s21_fixed_only_grid_mg_ts.json").exists()
