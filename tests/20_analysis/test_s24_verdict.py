# -*- coding: utf-8 -*-
"""Tests for scripts/20_analysis/cc_s24_verdict.py (plan v14 section 3.4 after R9, section 3.5 step 2).

Validation on stored existing results (read only): P1, P2, P3 recomputed from the per-seed records of sb_ts and q12_ts equal
the stored S8 and S18 summaries; P4 computed from the per-seed q1.r, q1.c of sb_ts_cf equals the stored
summary.q1.criteria. Synthetic records check the branches that the stored results do not reach (undeployed seeds for P1,
an uncertified ladder for P3, the P4 boundaries). Nothing is written to results/.
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "20_analysis"))

import cc_s24_verdict as V                                # noqa: E402

RES = ROOT / "results"


def _load(name):
    return json.loads((RES / name).read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def validated():
    return V.validate()


@pytest.mark.parametrize("tag", ["sb_ts", "q12_ts"])
def test_p1_p2_p3_reproduce_stored_summaries(validated, tag):
    v = validated[tag]
    s8 = _load(f"cc_s8_fs_levels_{tag}.json")["summary"]
    st = s8["paired_vs_bonf_d360"]["fs_d54"]["256"]
    assert v["P1"]["n"] == st["n"] and v["P1"]["mean"] == st["mean"]
    assert v["P1"]["ci95_t"] == [st["ci_low"], st["ci_high"]] and v["P1"]["seeds"] == st["seeds"]
    assert v["P1"]["holds"] == bool(st["status"] == "computed" and st["mean"] > 0 and st["ci_low"] > 0)
    proc = s8["procedures"]["fs_d54"]
    assert v["P2"]["certified_seeds"] == proc["certified_seeds"]
    for B in V.BUDGETS:
        assert v["P2"]["by_budget"][B]["deployed_seeds"] == proc["by_budget"][B]["deployed_seeds"]
        assert v["P2"]["by_budget"][B]["test_risk_above_alpha"] == proc["by_budget"][B]["test_risk_above_alpha"]
    r = _load(f"cc_s18_equal_coverage_shots_{tag}.json")["summary"]["r"]
    assert v["P3"]["judged"] and v["P3"]["mean_r"] == r["mean"] and v["P3"]["ci95_t"] == r["ci95_t"]
    assert v["P3"]["holds"] == bool(r["mean"] < 0.5 and r["ci95_t"][1] < 0.5)
    print(f"MEASURED {tag}: P1 {v['P1']['mean']:+.6f} {v['P1']['ci95_t']} holds {v['P1']['holds']}; "
          f"P2 holds {v['P2']['holds']}; P3 mean r {v['P3']['mean_r']:.6f} {v['P3']['ci95_t']} holds {v['P3']['holds']}")


def test_p4_reproduces_stored_confirmation_criteria(validated):
    p4 = validated["sb_ts_cf"]["P4"]
    stored = _load("cc_s6_early_deferral_sb_ts_cf.json")["summary"]["q1"]["criteria"]
    assert p4["conditions"] == stored and p4["n_seeds"] == 20 and p4["seeds"] == list(range(20, 40))
    assert p4["holds"] == stored["all_four"]
    # the main tags carry no stored criteria; the verdict computes them anyway (information only)
    for tag in ("sb_ts", "q12_ts"):
        assert isinstance(validated[tag]["P4_information_only"]["conditions"]["all_four"], bool)


def test_p1_reports_twenty_seed_values_when_a_seed_is_undeployed():
    s8 = copy.deepcopy(_load("cc_s8_fs_levels_sb_ts.json"))
    r0 = s8["per_seed"][0]
    cov_fs = r0["procedures"]["fs_d54"]["by_budget"]["256"]["test_cov"]
    r0["procedures"]["bonf_d360"]["by_budget"]["256"] = None
    with pytest.raises(SystemExit):                               # the stored summary no longer matches
        V.criterion_p1(s8)
    # make the stored summary consistent with the edited records, as S8 would have written it
    import cc_s3_confirm_summary as S3
    deltas = [r["procedures"]["fs_d54"]["by_budget"]["256"]["test_cov"] - r["procedures"]["bonf_d360"]["by_budget"]["256"]["test_cov"]
              for r in s8["per_seed"][1:]]
    c = S3.c2_for_budget(deltas)
    c["seeds"] = [r["seed"] for r in s8["per_seed"][1:]]
    s8["summary"]["paired_vs_bonf_d360"]["fs_d54"]["256"] = c
    p1 = V.criterion_p1(s8)
    assert p1["n"] == 19 and "reported_all_seeds_zero_if_undeployed" in p1
    rep = p1["reported_all_seeds_zero_if_undeployed"]
    assert rep["n"] == 20
    d0 = cov_fs - 0.0
    assert abs(rep["mean"] - (sum(deltas) + d0) / 20) < 1e-12


def test_p1_does_not_hold_with_negative_mean():
    s8 = copy.deepcopy(_load("cc_s8_fs_levels_sb_ts.json"))
    import cc_s3_confirm_summary as S3
    for r in s8["per_seed"]:
        a = r["procedures"]["fs_d54"]["by_budget"]["256"]
        b = r["procedures"]["bonf_d360"]["by_budget"]["256"]
        a["test_cov"], b["test_cov"] = b["test_cov"], a["test_cov"]
    deltas = [r["procedures"]["fs_d54"]["by_budget"]["256"]["test_cov"] - r["procedures"]["bonf_d360"]["by_budget"]["256"]["test_cov"]
              for r in s8["per_seed"]]
    c = S3.c2_for_budget(deltas)
    c["seeds"] = list(range(20))
    s8["summary"]["paired_vs_bonf_d360"]["fs_d54"]["256"] = c
    p1 = V.criterion_p1(s8)
    assert p1["mean"] < 0 and p1["holds"] is False


def test_p2_does_not_hold_when_a_budget_is_undeployed():
    s8 = copy.deepcopy(_load("cc_s8_fs_levels_sb_ts.json"))
    s8["per_seed"][3]["procedures"]["fs_d54"]["by_budget"]["64"] = None
    s8["summary"]["procedures"]["fs_d54"]["by_budget"]["64"]["deployed_seeds"] = 19
    st = s8["summary"]["procedures"]["fs_d54"]["by_budget"]["64"]
    over = [r["seed"] for r in s8["per_seed"] if r["procedures"]["fs_d54"]["by_budget"]["64"] is not None
            and r["procedures"]["fs_d54"]["by_budget"]["64"]["test_risk"] is not None
            and r["procedures"]["fs_d54"]["by_budget"]["64"]["test_risk"] > r["alpha"]]
    st["test_risk_above_alpha"] = len(over)
    p2 = V.criterion_p2(s8)
    assert p2["holds"] is False and p2["by_budget"]["64"]["deployed_seeds"] == 19


def test_p3_not_judged_with_an_uncertified_ladder():
    s11 = copy.deepcopy(_load("cc_s11_fine_fixed_sb_ts.json"))
    s11["per_seed"][5]["ladder"] = {"certified": False}
    sub = {"config": {"seeds_used": [s for s in range(20) if s != 5]},
           "summary": {"r": {"mean": 0.3}, "M_eq": {"mean": 600.0}, "B": {"mean": 200.0}}}
    p3 = V.criterion_p3(s11, None, sub)
    assert p3["holds"] is False and p3["judged"] is False and p3["ladder_uncertified_seeds"] == [5]
    assert p3["reported_certified_seeds"]["r"] == {"mean": 0.3}
    p3b = V.criterion_p3(s11, None, None)
    assert p3b["holds"] is False and p3b["reported_certified_seeds"] is None


def _s6_with(r, c):
    s6 = copy.deepcopy(_load("cc_s6_early_deferral_sb_ts_cf.json"))
    import cc_s6_early_deferral as S6
    for row, rv, cv in zip(s6["per_seed"], r, c):
        row["q1"]["r"], row["q1"]["c"] = rv, cv
    q1 = s6["summary"]["q1"]
    q1["r"]["mean"] = S6.t_interval(r)["mean"]
    q1["c"]["mean"] = S6.t_interval(c)["mean"]
    q1["n_r_ge_0.05"] = int(sum(v >= 0.05 for v in r))
    q1["n_c_lt_-0.005"] = int(sum(v < -0.005 for v in c))
    return s6


@pytest.mark.parametrize("r,c,want", [
    ([0.2] * 16 + [0.0] * 4, [0.0] * 20, {"a": True, "b": True, "c": True, "d": True}),
    ([0.2] * 15 + [0.04] * 5, [0.0] * 20, {"a": True, "b": False, "c": True, "d": True}),
    ([0.2] * 20, [0.0] * 17 + [-0.006] * 3, {"a": True, "b": True, "c": True, "d": False}),
    ([0.2] * 20, [0.0] * 18 + [-0.006] * 2, {"a": True, "b": True, "c": True, "d": True}),
    ([0.06] * 20, [-0.0025] * 20, {"a": False, "b": True, "c": False, "d": True}),
])
def test_p4_conditions_and_boundaries(r, c, want):
    p4 = V.criterion_p4(_s6_with(r, c))
    got = p4["conditions"]
    assert (got["a_mean_r_ge_0.10"], got["b_count_r_ge_0.05"], got["c_mean_c_ge_-0.002"],
            got["d_count_c_lt_-0.005"]) == (want["a"], want["b"], want["c"], want["d"])
    assert p4["holds"] == all(want.values())


def test_cli_guards(tmp_path):
    with pytest.raises(SystemExit):
        V.main(["--tag", "mg_ts", "--out-dir", str(tmp_path)])
    with pytest.raises(SystemExit):
        V.main(["--dry-tag", "sb_ts", "--results-dir", str(RES), "--out-dir", str(RES)])
    with pytest.raises(SystemExit):
        V.main(["--tag", "sb_ts"])
    with pytest.raises(SystemExit):
        V.main(["--dry-tag", "sb_ts"])                            # dry mode needs both folders
    # never call V.main(["--tag", "mg_ts"]) here: once the real chain exists it would write the one verdict file
