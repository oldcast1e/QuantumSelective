# -*- coding: utf-8 -*-
"""Tests for scripts/20_analysis/cc_s40_doc.py (S40 evidence document, plan v18c section 2 reading rules).

Synthetic summaries with the structure run_s40_chain.py writes; nothing under results/ or docs/ is read or written.
  * the document is written once (exclusive), lists the input SHA-256, the noise model's name and composition, all four
    tags and both targets, the fixed N1 to N3 wording, and contains no em or en dash and no claim that it reproduces the device
  * refusals: a missing summary, an existing output, a missing combination, different thresholds
  * N2 branches (upper end below 1, lower end above 1, contains 1, fewer than 10 pairs) and N3 branches; an N3 interval above
    0 with fewer than 15 positive seeds stops without a document
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "20_analysis"))

import cc_s40_doc as DOC  # noqa: E402

BUDGETS = DOC.BUDGETS


def _summ(mean, lo=None, hi=None, n=20):
    return {"n": n, "mean": mean, "sd": 0.1, "ci95_t": None if lo is None else [lo, hi], "df": n - 1}


def _pair(base, new):
    return {"n_pairs": 20, "base": _summ(base), "new": _summ(new),
            "difference_new_minus_base": _summ(new - base, new - base - 0.01, new - base + 0.01)}


def _n1(dep, over, und=()):
    by = {}
    for B in BUDGETS:
        rows = []
        for s, reason in und:
            if reason == "no_certified_configuration" or B == "64":
                rows.append({"seed": s, "reason": reason, "n_certified": 0 if reason == "no_certified_configuration" else 3,
                             "n_chains": 18, "chains_stopped_at_first_node": 18 if reason == "no_certified_configuration"
                             else 12, "stopped_accept_count_zero": 5, "stopped_p_above_level": 13
                             if reason == "no_certified_configuration" else 7})
        by[B] = {"n_seeds": 20, "deployed": dep - len(rows), "test_risk_above_alpha": over, "undeployed": rows}
    return {"fs_d54": {"by_budget": by}, "bonf_d360": {"by_budget": copy.deepcopy(by)}}


def _s32():
    kb = {B: {"deployed_seeds": 20, "n_ladder": 5, "n_test_risk_at_or_below_alpha": 19, "n_test_mean_shots_at_or_below_B": 20}
          for B in BUDGETS}
    return {"summary": {"by_delta_B": {"0.01": {"by_budget": kb}, "0.1": {"by_budget": kb}}}}


def make_summary(tag, base, k, n2_side="upper_below_1", n2_n=18, n3=(0.05, 0.01, 0.09, 17), thr=0.2):
    r_ci = {"upper_below_1": [0.6, 0.9], "lower_above_1": [1.1, 1.4], "contains_1": [0.8, 1.2],
            "n_below_10_value_only": [0.5, 0.7]}[n2_side]
    n2 = {"n_seeds": 20, "n_pairs": n2_n, "pair_seeds": list(range(n2_n)),
          "excluded": {"ladder_not_certified": [18], "not_reached_at_m_cap": [19] if n2_n == 18 else []},
          "excluded_counts": {"ladder_not_certified": 1, "not_reached_at_m_cap": 1 if n2_n == 18 else 0},
          "r": _summ(sum(r_ci) / 2, *r_ci, n=n2_n), "interval_side_vs_1": n2_side,
          "ratio_of_means_descriptive": {"mean_B_over_mean_M_eq": 0.7},
          "s18_summary_as_written": {"r": _summ(0.75, 0.6, 0.9)}}
    m, lo, hi, npos = n3
    side = "above_0" if lo > 0 else ("below_0" if hi < 0 else "contains_0")
    n3b = {"n_seeds": 20, "denominator": 20, "undefined_seeds": [], "undefined_reason": None,
           "ladder_not_certified_seeds_value_by_definition": [18],
           "test_selected": {**_summ(m, lo, hi), "n_positive": npos},
           "cal_selected": {**_summ(m + 0.01, lo + 0.01, hi + 0.01), "n_positive": npos},
           "interval_side_vs_0": side, "n_positive_test_selected": npos}
    n4 = {"fs_d54_by_budget": {B: {"test_cov": _pair(0.8, 0.7), "test_cost": _pair(200.0, 210.0)} for B in BUDGETS},
          "fs_d54_by_budget_aux": {B: {"test_cov": _pair(0.8, 0.75), "test_cost": _pair(200.0, 205.0)} for B in BUDGETS},
          "ladder_a2": {"test_cov": _pair(0.8, 0.7), "test_shots": _pair(150.0, 170.0)},
          "ladder_exact_s7": {"c_lad": _pair(0.8, 0.7), "B_expected_shots": _pair(150.0, 170.0)},
          "full_coverage_error": {sp: _pair(0.1, 0.12) for sp in ("dev", "cal", "test")},
          "low_margin_fraction": {sp: _pair(0.2, 0.3) for sp in ("dev", "cal", "test")}}
    return {"schema": "s40-device-noise-summary-v1",
            "config": {"tag": tag, "base_tag": base, "noise_scale_k": k, "plan_sha256": DOC.PLAN_SHA256,
                       "low_margin_threshold": thr,
                       "noise_model": {"name": "보정 값 기반 게이트 수준 잡음 모형",
                                       "components": ["탈분극 게이트 오류", "대기 구간의 열완화", "판독 뒤집힘"],
                                       "not_included": ["누화", "누설", "결맞은 오류", "비마르코프 잡음", "초기화 오류",
                                                        "드리프트"], "schedule_assumption": "ASAP"}},
            "N1": {"main": _n1(20, 1, [(4, "no_certified_configuration"), (6, "no_certified_configuration_within_budget")]),
                   "aux": _n1(20, 0), "base": _n1(20, 0)},
            "N2": {"main": n2, "base": copy.deepcopy(n2), "s18_source_file": f"cc_s18_equal_coverage_shots_{tag}.json"},
            "N3": {"main": n3b, "base": copy.deepcopy(n3b)}, "N4": n4,
            "S32": {"main": _s32(), "aux": _s32(), "base": _s32()}}


def make_sens():
    v = {"dev_error_rate": 0.1, "error_rate": {"dev": 0.1, "cal": 0.11, "test": 0.12},
         "margin_slope": {"dev": 0.9, "cal": 0.91, "test": 0.92, "pooled": 0.91}}
    d = {"dev_error_rate": 0.001, "error_rate": {"dev": 0.001, "cal": 0.0, "test": -0.001},
         "margin_slope": {"dev": -0.01, "cal": -0.01, "test": -0.01, "pooled": -0.01}}
    return {"schema": "s40-schedule-sensitivity-v1", "asap": v, "alap": v, "difference_alap_minus_asap": d,
            "noise_free": {"error_rate": {"dev": 0.08}},
            "noise_program": {"asap": {"n_idle_intervals": 30}, "alap": {"n_idle_intervals": 31}},
            "checks": {"asap_equals_dump": {"dump": "cc_sb_ts_dn1_seed0.npz", "max_abs_diff_by_split":
                                            {"dev": 0.0, "cal": 0.0, "test": 0.0}, "tolerance": 1e-12}}}


def write_inputs(folder: Path, **kw):
    folder.mkdir(parents=True, exist_ok=True)
    for t, b, k in DOC.TAGS:
        opts = kw.get(t, {})
        (folder / f"cc_s40_device_noise_{t}.json").write_text(json.dumps(make_summary(t, b, k, **opts), ensure_ascii=False),
                                                              encoding="utf-8")
    (folder / DOC.SENS_NAME).write_text(json.dumps(make_sens()), encoding="utf-8")
    return folder


def _run(folder, out):
    return DOC.main(["--results-dir", str(folder), "--out", str(out)])


def test_document_written_once_with_fixed_wording(tmp_path):
    rd = write_inputs(tmp_path / "res", sb_ts_dn3={"n2_side": "lower_above_1", "n3": (-0.05, -0.09, -0.01, 3)},
                      mg_ts_dn1={"n2_side": "contains_1", "n3": (0.01, -0.02, 0.04, 12)},
                      mg_ts_dn3={"n2_side": "n_below_10_value_only", "n2_n": 8})
    out = tmp_path / "doc" / "53.md"
    assert _run(rd, out) == 0
    text = out.read_text(encoding="utf-8")
    for t, _b, _k in DOC.TAGS:
        assert f"`{t}`" in text
        assert DOC.sha256_file(rd / f"cc_s40_device_noise_{t}.json") in text
    assert DOC.sha256_file(rd / DOC.SENS_NAME) in text
    assert "보정 값 기반 게이트 수준 잡음 모형" in text and "탈분극 게이트 오류, 대기 구간의 열완화, 판독 뒤집힘" in text
    assert "누화, 누설, 결맞은 오류, 비마르코프 잡음, 초기화 오류, 드리프트는 들어 있지 않다" in text
    assert "20개 시드 가운데 18개에서 배포, 목표 초과 1개" in text
    assert "(잡음 없는 값: 20개 시드 가운데 20개에서 배포, 목표 초과 0개)" in text
    assert "시드 4: 인증된 구성 없음. 18개 사슬 가운데 첫 마디에서 멈춘 사슬 18개" in text
    assert "시드 6, B = 64: 그 예산 안에 인증된 구성 없음." in text
    assert "잡음 모형 아래에서도 사다리의 평균 샷이 더 적다." in text
    assert "잡음 모형 아래에서는 고정 예산의 샷이 더 적다." in text
    assert "구간이 1을 포함한다." in text
    assert "짝 수가 10 미만이라 구간 없이 값만 싣는다" in text
    assert "이득이 있다." in text and "고정 예산 쪽이 낫다." in text and "구간이 0을 포함한다." in text
    assert "### 주 목표" in text and "### 보조 목표" in text
    assert "—" not in text and "–" not in text and "재현" not in text
    assert text.count("| `sb_ts_dn1` 보조 목표 |") >= 3                     # bonf_d360 and two S32 tables
    with pytest.raises(SystemExit, match="already exists"):
        _run(rd, out)


def test_refuses_missing_summary_and_missing_combination(tmp_path):
    rd = write_inputs(tmp_path / "res")
    (rd / "cc_s40_device_noise_mg_ts_dn3.json").unlink()
    with pytest.raises(SystemExit, match="input missing"):
        _run(rd, tmp_path / "a.md")
    assert not (tmp_path / "a.md").exists()
    rd2 = write_inputs(tmp_path / "res2")
    (rd2 / DOC.SENS_NAME).unlink()
    with pytest.raises(SystemExit, match="input missing"):
        _run(rd2, tmp_path / "b.md")
    rd3 = write_inputs(tmp_path / "res3")
    blob = make_summary("mg_ts_dn3", "mg_ts", 1)
    (rd3 / "cc_s40_device_noise_mg_ts_dn3.json").write_text(json.dumps(blob, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(SystemExit, match="expected"):
        _run(rd3, tmp_path / "c.md")


def test_refuses_different_thresholds_and_wrong_tag(tmp_path):
    rd = write_inputs(tmp_path / "res", mg_ts_dn1={"thr": 0.1})
    with pytest.raises(SystemExit, match="thresholds"):
        _run(rd, tmp_path / "a.md")
    rd2 = write_inputs(tmp_path / "res2")
    blob = make_summary("zz", "sb_ts", 1)
    (rd2 / "cc_s40_device_noise_sb_ts_dn1.json").write_text(json.dumps(blob, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(SystemExit, match="carries tag"):
        _run(rd2, tmp_path / "b.md")


def test_n3_above_zero_with_few_positive_seeds_stops(tmp_path):
    rd = write_inputs(tmp_path / "res", sb_ts_dn1={"n3": (0.02, 0.001, 0.04, 14)})
    out = tmp_path / "x.md"
    with pytest.raises(SystemExit, match="fewer than 15 positive"):
        _run(rd, out)
    assert not out.exists()


def test_summary_files_option(tmp_path):
    rd = write_inputs(tmp_path / "res")
    files = [str(rd / f"cc_s40_device_noise_{t}.json") for t, _b, _k in DOC.TAGS]
    out = tmp_path / "y.md"
    assert DOC.main(["--summary-files", *files, "--sensitivity", str(rd / DOC.SENS_NAME), "--out", str(out)]) == 0
    with pytest.raises(SystemExit, match="exactly four"):
        DOC.main(["--summary-files", *files[:3], "--sensitivity", str(rd / DOC.SENS_NAME), "--out", str(tmp_path / "z.md")])
