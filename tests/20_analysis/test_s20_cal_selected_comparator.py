# -*- coding: utf-8 -*-
"""Tests for scripts/20_analysis/cc_s20_cal_selected_comparator.py (S20, plan v14 section 2.1, required change R1).

Synthetic stored records only (no real result file is read):
  * hand examples: the comparator is the pool member with the largest `cal_accepted` (ties -> smaller M), g^cal against a
    hand computation, empty pool (g^cal = g), uncertified ladder (negative sign, same value for the three definitions, 0 if no
    budget is certified), M* equal to one of the nine counted once
  * g^cal >= g on random records, against an independent brute-force implementation
  * the run-time assertion stops (no output) when g^cal would be below g
  * regression: the recomputed test-selected g, comparator and pool equal the stored ones; a tampered stored value aborts
  * end to end on a real-task style file and on a mixture style file, output once, refusal to overwrite, --checks-only
    writes nothing, an unregistered tag is accepted after it is added to TAG_SEEDS (third dataset), importing changes no
    frozen file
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
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts" / "20_analysis"
sys.path.insert(0, str(SCRIPTS))

import cc_s11_fine_fixed as S11  # noqa: E402
import cc_s17_frontier_gap as S17  # noqa: E402
import cc_s20_cal_selected_comparator as S20  # noqa: E402

UNC = {"certified": False}


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def rec(cal, test):
    return {"certified": True, "lambda": 0.5, "dshot": 0.05, "cal_accepted": int(cal), "test_cov": float(test),
            "test_risk": 0.05, "test_risk_held": True}


def make_row(seed, fixed, lad_cov=0.80, t_s=250.0, c_s=200.5, star=None, ladder_certified=True):
    fixed9 = {str(M): fixed.get(M, UNC) for M in S11.FINE_MS}
    if ladder_certified:
        lad = {"certified": True, "lambda": 0.4, "dshot": 0.05, "cal_accepted": 5000, "test_cov": lad_cov,
               "test_shots": t_s, "test_risk": 0.05, "test_risk_held": True}
        m_star = int(math.floor(c_s))
        star = star if star is not None else UNC
        if m_star in S11.FINE_MS:
            star = fixed9[str(m_star)]               # S11 asserts the M* family equals the same budget of the nine
        g = S11.gains(lad, c_s, {int(k): v for k, v in fixed9.items()}, star, m_star)
    else:
        lad, c_s, t_s, m_star, star = {"certified": False}, None, None, None, None
        g = S11.gains(lad, None, {int(k): v for k, v in fixed9.items()}, None, None)
    return {"seed": seed, "alpha": 0.05, "fixed5": {}, "ladder": lad, "g5": g["g_fine"]["g"], "fixed9": fixed9,
            "c_s_ladder_cal_shots": c_s, "t_s_ladder_test_shots": t_s, "M_star": m_star, "M_star_record": star,
            "gains": g}


# ----------------------------------------------------------------------------------- hand examples
def hand_fixed():
    # t_s = 250 -> g_fine pool {64, 96, 128, 192}; c_s = 200.5 -> g_cal pool the same, M* = 200 added for g_match
    return {64: rec(3000, 0.60), 96: rec(3100, 0.62), 128: rec(3100, 0.58), 192: rec(2900, 0.70), 256: rec(9999, 0.99)}


def test_hand_example_calibration_pick_differs_from_test_pick():
    row = make_row(0, hand_fixed(), star=rec(3300, 0.66))
    out = S20.cal_selected_row(row)
    # test-selected: the largest test coverage in the pool is M = 192 (0.70) for g_fine and g_cal; g_match too (0.70 > 0.66)
    for name in S20.DEFS:
        assert out[name]["comparator_test_selected"] == 192
        assert math.isclose(out[name]["g_test_selected"], 0.80 - 0.70)
    # g_fine and g_cal: largest cal_accepted 3100 is tied between 96 and 128 -> the smaller M = 96 (test coverage 0.62)
    for name in ("g_fine", "g_cal"):
        assert out[name]["comparator_cal_selected"] == 96 and out[name]["cal_accepted_ties"] == [96, 128]
        assert math.isclose(out[name]["g_cal_selected"], 0.80 - 0.62)
        assert out[name]["same_comparator"] is False
        assert out[name]["pool"] == [64, 96, 128, 192]
    # g_match: the M* = 200 family has the largest cal_accepted (3300), its test coverage is 0.66
    m = out["g_match"]
    assert m["pool"] == [64, 96, 128, 192, 200] and m["comparator_cal_selected"] == 200
    assert m["cal_accepted_ties"] == [] and math.isclose(m["g_cal_selected"], 0.80 - 0.66)
    assert m["comparator_cal_selected_cal_accepted"] == 3300 and m["comparator_cal_selected_test_cov"] == 0.66
    assert all(out[n]["g_cal_selected"] >= out[n]["g_test_selected"] for n in S20.DEFS)


def test_same_comparator_when_the_largest_calibration_acceptance_is_also_the_best_test_coverage():
    fixed = {64: rec(3000, 0.60), 128: rec(3200, 0.75), 192: rec(3100, 0.70)}
    out = S20.cal_selected_row(make_row(1, fixed, star=UNC))
    assert out["g_cal"]["comparator_cal_selected"] == 128 == out["g_cal"]["comparator_test_selected"]
    assert out["g_cal"]["same_comparator"] is True
    assert out["g_cal"]["g_cal_selected"] == out["g_cal"]["g_test_selected"]


def test_empty_pool_with_certified_ladder_gives_g_cal_equal_g():
    row = make_row(2, {512: rec(3000, 0.7)}, lad_cov=0.81, t_s=100.0, c_s=100.2)     # nothing certified at M <= 100
    out = S20.cal_selected_row(row)
    for name in ("g_fine", "g_cal"):
        assert out[name]["pool"] == [] and out[name]["comparator_cal_selected"] is None
        assert out[name]["g_cal_selected"] == out[name]["g_test_selected"] == 0.81
        assert out[name]["same_comparator"] is True                       # both sides have no comparator
    assert S20.summarise_cell([row], [out])["g_cal"]["n_empty_pool"] == 1


def test_uncertified_ladder_negative_sign_same_value_for_three_definitions():
    fixed = {64: rec(3000, 0.60), 96: rec(3100, 0.62), 128: rec(3100, 0.58), 192: rec(2900, 0.70)}
    row = make_row(3, fixed, ladder_certified=False)
    out = S20.cal_selected_row(row)
    for name in S20.DEFS:
        assert out[name]["pool"] == [64, 96, 128, 192]
        assert out[name]["comparator_cal_selected"] == 96 and out[name]["g_cal_selected"] == -0.62
        assert out[name]["g_test_selected"] == -0.70 and out[name]["comparator_test_selected"] == 192
    none = S20.cal_selected_row(make_row(4, {}, ladder_certified=False))
    for name in S20.DEFS:
        assert none[name]["g_cal_selected"] == 0.0 == none[name]["g_test_selected"]
        assert none[name]["comparator_cal_selected"] is None and none[name]["same_comparator"] is True
    zero = S20.cal_selected_row(make_row(5, {64: rec(3000, 0.0)}, ladder_certified=False))
    assert zero["g_cal"]["g_cal_selected"] == 0.0 and not math.copysign(1.0, zero["g_cal"]["g_cal_selected"]) < 0


def test_m_star_equal_to_one_of_the_nine_is_counted_once():
    fixed = {64: rec(3000, 0.60), 192: rec(3500, 0.65)}
    row = make_row(6, fixed, c_s=192.9, t_s=300.0)                         # M* = 192 is one of the nine
    assert row["M_star"] == 192 and row["M_star_record"] == row["fixed9"]["192"]
    out = S20.cal_selected_row(row)
    assert out["g_match"]["pool"] == [64, 192]                             # one member, not two
    assert out["g_match"]["comparator_cal_selected"] == 192
    assert S20.recompute_test_selected(row)["g_match"]["pool"] == [64, 192]
    # a record that disagrees with the nine for the same M is refused
    bad = json.loads(json.dumps(row))
    bad["M_star_record"] = rec(1, 0.1)
    with pytest.raises(SystemExit, match="differs from the same budget"):
        S20.cal_selected_row(bad)


def test_pool_member_without_a_record_is_refused():
    row = make_row(7, hand_fixed(), star=rec(3300, 0.66))
    row["gains"]["g_cal"]["pool"] = row["gains"]["g_cal"]["pool"] + [999]
    with pytest.raises(SystemExit, match="no stored record"):
        S20.cal_selected_row(row)


# ----------------------------------------------------------------------------------- property on random records
def _brute(row, name):
    """Independent implementation: scan the pool by hand."""
    pool = row["gains"][name]["pool"]
    allrec = {int(M): v for M, v in row["fixed9"].items()}
    if row["M_star"] is not None and row["M_star_record"] and row["M_star_record"].get("certified"):
        allrec.setdefault(int(row["M_star"]), row["M_star_record"])
    best_cal, best_m = -1, None
    for M in sorted(pool):
        if allrec[M]["cal_accepted"] > best_cal:
            best_cal, best_m = allrec[M]["cal_accepted"], M
    cov = allrec[best_m]["test_cov"] if best_m is not None else 0.0
    if row["ladder"]["certified"]:
        return row["ladder"]["test_cov"] - cov, best_m
    return (0.0 if cov == 0 else -cov), best_m


def _random_row(rng, seed):
    fixed = {}
    for M in S11.FINE_MS:
        if rng.random() < 0.7:
            fixed[M] = rec(int(rng.integers(2900, 2910)), round(float(rng.random()), 4))    # many ties on cal_accepted
    certified = rng.random() < 0.85
    c_s = float(rng.uniform(60, 1100))
    star = rec(int(rng.integers(2900, 2910)), round(float(rng.random()), 4)) if rng.random() < 0.7 else UNC
    return make_row(seed, fixed, lad_cov=round(float(rng.random()), 4), t_s=float(rng.uniform(60, 1100)), c_s=c_s,
                    star=star, ladder_certified=bool(certified))


def test_g_cal_at_least_g_and_matches_brute_force_on_random_rows():
    rng = np.random.default_rng(5)
    n_gt = 0
    for s in range(300):
        row = _random_row(rng, s)
        out = S20.cal_selected_row(row)
        for name in S20.DEFS:
            g_b, m_b = _brute(row, name)
            assert out[name]["g_cal_selected"] == g_b and out[name]["comparator_cal_selected"] == m_b
            assert out[name]["g_cal_selected"] >= out[name]["g_test_selected"]
            n_gt += out[name]["g_cal_selected"] > out[name]["g_test_selected"]
        assert S20.check_row(row, "x") == 0.0
    assert n_gt > 20                                                         # the choice does matter on these records


def test_runtime_assertion_stops_when_g_cal_would_be_below_g():
    row = make_row(0, hand_fixed(), star=rec(3300, 0.66))
    row["gains"]["g_cal"]["g"] = 0.5                                         # a stored g above the achievable g^cal
    with pytest.raises(SystemExit, match="STOP .*g\\^cal .* < g"):
        S20.cal_selected_row(row)


# ----------------------------------------------------------------------------------- regression
def test_check_row_reports_and_stops_on_a_tampered_stored_value():
    row = make_row(0, hand_fixed(), star=rec(3300, 0.66))
    assert S20.check_row(row, "t") == 0.0
    for key, val in (("g", 0.1000001), ("comparator", 128), ("comparator_cov", 0.5), ("pool", [64, 96])):
        bad = json.loads(json.dumps(row))
        bad["gains"]["g_fine"][key] = val
        with pytest.raises(SystemExit, match="REGRESSION FAILED"):
            S20.check_row(bad, "t")


def test_check_summary_matches_s11_and_stops_on_a_difference():
    rng = np.random.default_rng(3)
    rows = [_random_row(rng, s) for s in range(12)]
    stored = json.loads(json.dumps(S11.summarise(rows)))
    assert S20.check_summary(rows, stored, "t") == 0.0
    stored["gain"]["g_match"]["mean"] += 1e-9
    with pytest.raises(SystemExit, match="REGRESSION FAILED"):
        S20.check_summary(rows, stored, "t")


# ----------------------------------------------------------------------------------- summary
def test_summary_statistics_against_scipy_and_class_labels():
    rng = np.random.default_rng(11)
    rows = [_random_row(rng, s) for s in range(15)]
    blocks = [S20.cal_selected_row(r) for r in rows]
    s = S20.summarise_cell(rows, blocks)
    for name in S20.DEFS:
        x = np.array([b[name]["g_cal_selected"] for b in blocks])
        c = s[name]["cal_selected"]
        lo, hi = stats.t.interval(0.95, len(x) - 1, loc=x.mean(), scale=stats.sem(x))
        assert math.isclose(c["mean"], x.mean()) and math.isclose(c["ci95_t"][0], lo) and math.isclose(c["ci95_t"][1], hi)
        assert c["n_positive"] == int((x > 0).sum())
        side = "above" if lo > 0 else ("below" if hi < 0 else "contains_0")
        assert c["interval_side"] == side and s[name]["class_cal_selected"] == S20.CLASS_NAME[side]
        assert s[name]["n_same_comparator"] + s[name]["n_different_comparator"] == len(rows)
        t = s[name]["test_selected"]
        xt = np.array([b[name]["g_test_selected"] for b in blocks])
        assert math.isclose(t["mean"], xt.mean())
        assert s[name]["class_differs_from_test_selected"] == (c["interval_side"] != t["interval_side"])
        assert s[name]["reading_rule_branch_cal_selected"] == S20.READING_RULE[side]


# ----------------------------------------------------------------------------------- frozen files
def test_import_changes_no_frozen_file():
    before = {n: _sha(SCRIPTS / n) for n in S17.FROZEN_EXPECTED}
    assert before == S17.FROZEN_EXPECTED
    code = "import sys; sys.path.insert(0, %r); import cc_s20_cal_selected_comparator" % str(SCRIPTS)
    subprocess.run([sys.executable, "-c", code], check=True, cwd=str(ROOT))
    assert {n: _sha(SCRIPTS / n) for n in S17.FROZEN_EXPECTED} == before


# ----------------------------------------------------------------------------------- end to end
SEEDS = [0, 1, 2, 3, 4, 5]


def _real_file(rd: Path, tag: str, seeds):
    rng = np.random.default_rng(21)
    rows = [_random_row(rng, s) for s in seeds]
    blob = {"config": {"seeds": list(seeds)}, "summary": S11.summarise(rows), "per_seed": rows}
    rd.mkdir(parents=True, exist_ok=True)
    (rd / f"cc_s11_fine_fixed_{tag}.json").write_text(json.dumps(blob), encoding="utf-8")
    return rows


def _mixture_file(rd: Path, tag: str, seeds):
    rng = np.random.default_rng(22)
    hs, variants = [0.0, 0.5], ["orig", "relabel"]
    per_seed, per_h = {}, {}
    for v in variants:
        per_seed[v], per_h[v] = {}, {}
        for h in hs:
            rows = [_random_row(rng, s) for s in seeds]
            per_seed[v][str(h)] = rows
            per_h[v][str(h)] = {"summary": S11.summarise(rows)}
    blob = {"config": {"seeds": list(seeds), "variants": variants, "h": hs}, "per_h": per_h, "per_seed": per_seed}
    rd.mkdir(parents=True, exist_ok=True)
    (rd / f"cc_s19_mixture_matched_{tag}.json").write_text(json.dumps(blob), encoding="utf-8")
    return per_seed


@pytest.fixture(autouse=True)
def small_plan(monkeypatch):
    monkeypatch.setitem(S20.TAG_SEEDS, "q12_ts", SEEDS)
    monkeypatch.setitem(S20.TAG_SEEDS, "sb_ts", SEEDS)


def test_end_to_end_real_task_file(tmp_path):
    rd, od = tmp_path / "res", tmp_path / "out"
    rows = _real_file(rd, "q12_ts", SEEDS)
    assert S20.main(["--tag", "q12_ts", "--results-dir", str(rd), "--out-dir", str(od), "--checks-only"]) is None
    assert not od.exists() or not list(od.iterdir())
    out = S20.main(["--tag", "q12_ts", "--results-dir", str(rd), "--out-dir", str(od)])
    p = od / "cc_s20_cal_selected_q12_ts.json"
    blob = json.loads(p.read_text(encoding="utf-8"))
    assert set(blob) == {"config", "provenance", "regression", "summary", "per_seed"}
    assert blob["regression"]["frozen_files_sha256"]["all_equal_D21_before_and_after"] is True
    assert blob["regression"]["test_selected_g_comparator_pool_recomputed_equal_stored"]["max_abs_diff"] == 0.0
    assert blob["regression"]["runtime_assertion_g_cal_ge_g"]["n_checked"] == len(SEEDS) * 3
    assert blob["provenance"]["input_file_sha256"]["cc_s11_fine_fixed_q12_ts.json"] == _sha(rd / "cc_s11_fine_fixed_q12_ts.json")
    for name in S20.DEFS:
        x = [_brute(r, name)[0] for r in rows]
        assert blob["summary"][name]["cal_selected"]["mean"] == pytest.approx(np.mean(x), abs=1e-15)
        assert blob["summary"][name]["cal_selected"]["n_positive"] == sum(v > 0 for v in x)
        assert blob["summary"][name]["test_selected"]["mean"] == pytest.approx(
            np.mean([r["gains"][name]["g"] for r in rows]), abs=1e-15)
    assert [r["seed"] for r in blob["per_seed"]] == SEEDS
    b1 = p.read_bytes()
    with pytest.raises(SystemExit, match="REFUSED: output .* already exists"):
        S20.main(["--tag", "q12_ts", "--results-dir", str(rd), "--out-dir", str(od)])
    assert p.read_bytes() == b1 and out["summary"]["n_seeds"] == len(SEEDS)


def test_end_to_end_mixture_file(tmp_path):
    rd, od = tmp_path / "res", tmp_path / "out"
    per_seed = _mixture_file(rd, "sb_ts", SEEDS)
    out = S20.main(["--tag", "sb_ts", "--mixture", "--results-dir", str(rd), "--out-dir", str(od)])
    p = od / "cc_s20_cal_selected_mixture_sb_ts.json"
    blob = json.loads(p.read_text(encoding="utf-8"))
    assert set(blob) == {"config", "provenance", "regression", "per_cell", "per_seed", "class_differs_cells"}
    assert blob["regression"]["test_selected_g_comparator_pool_recomputed_equal_stored"]["n_cells"] == 4
    assert blob["regression"]["test_selected_g_comparator_pool_recomputed_equal_stored"]["n_seed_rows"] == 4 * len(SEEDS)
    for v in ("orig", "relabel"):
        for h in ("0.0", "0.5"):
            x = [_brute(r, "g_match")[0] for r in per_seed[v][h]]
            assert blob["per_cell"][v][h]["g_match"]["cal_selected"]["mean"] == pytest.approx(np.mean(x), abs=1e-15)
            assert [r["seed"] for r in blob["per_seed"][v][h]] == SEEDS
    flagged = {n: [c for c in cells] for n, cells in out["class_differs_cells"].items()}
    for name in S20.DEFS:
        for cell in flagged[name]:
            v, h = cell.split("/h=")
            assert blob["per_cell"][v][h][name]["class_differs_from_test_selected"] is True


def test_third_dataset_tag_registered_by_a_runner(tmp_path, monkeypatch):
    monkeypatch.setitem(S20.TAG_SEEDS, "mg_ts", list(range(20)))
    rd = tmp_path / "res"
    _real_file(rd, "mg_ts", list(range(20)))
    out = S20.main(["--tag", "mg_ts", "--results-dir", str(rd), "--out-dir", str(tmp_path / "out")])
    assert out["config"]["tag"] == "mg_ts" and out["summary"]["n_seeds"] == 20
    with pytest.raises(SystemExit, match="no mixture file is registered"):
        S20.main(["--tag", "mg_ts", "--mixture", "--results-dir", str(rd), "--out-dir", str(tmp_path / "o2")])


def test_unregistered_tag_is_rejected_by_the_parser(tmp_path):
    with pytest.raises(SystemExit):
        S20.main(["--tag", "nope_ts", "--results-dir", str(tmp_path), "--out-dir", str(tmp_path / "o")])


def test_tampered_stored_gain_aborts_without_output(tmp_path):
    rd, od = tmp_path / "res", tmp_path / "out"
    _real_file(rd, "q12_ts", SEEDS)
    pth = rd / "cc_s11_fine_fixed_q12_ts.json"
    st = json.loads(pth.read_text(encoding="utf-8"))
    st["per_seed"][2]["gains"]["g_match"]["g"] += 1e-9
    pth.write_text(json.dumps(st), encoding="utf-8")
    with pytest.raises(SystemExit, match="REGRESSION FAILED"):
        S20.main(["--tag", "q12_ts", "--results-dir", str(rd), "--out-dir", str(od)])
    assert not od.exists() or not list(od.iterdir())


def test_seed_mismatch_and_missing_input_refuse(tmp_path):
    rd = tmp_path / "res"
    with pytest.raises(SystemExit, match="is missing"):
        S20.main(["--tag", "q12_ts", "--results-dir", str(rd), "--out-dir", str(tmp_path / "o")])
    _real_file(rd, "q12_ts", [0, 1, 2, 3, 4, 6])
    with pytest.raises(SystemExit, match="seeds of .* differ"):
        S20.main(["--tag", "q12_ts", "--results-dir", str(rd), "--out-dir", str(tmp_path / "o")])


def test_frozen_hash_mismatch_refuses(tmp_path, monkeypatch):
    rd = tmp_path / "res"
    _real_file(rd, "q12_ts", SEEDS)
    bad = dict(S17.FROZEN_EXPECTED)
    bad["cc_risk_control.py"] = "0" * 64
    monkeypatch.setattr(S17, "FROZEN_EXPECTED", bad)
    with pytest.raises(SystemExit, match="REFUSED: a frozen file differs"):
        S20.main(["--tag", "q12_ts", "--results-dir", str(rd), "--out-dir", str(tmp_path / "out")])
    assert not (tmp_path / "out").exists()
