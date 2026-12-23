# -*- coding: utf-8 -*-
"""Tests of the S36 to S38 document generator (plan v18 section 1): synthetic result files with the keys the generator reads, the
reading-rule labels, the candidate-sentence values and conditions, and the refusals. No stored result is read."""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts" / "20_analysis"))
import cc_s33_procedures as S33  # noqa: E402
import cc_s36_fallback as S36  # noqa: E402
import cc_s36_s38_doc as DOC  # noqa: E402
import cc_s37_regime_map as S37  # noqa: E402
import cc_s38_calibration_budget as S38  # noqa: E402

B5 = [str(b) for b in S36.BUDGETS]


# ------------------------------------------------------------------------------------- fixture builders
def ps(mean, lo=None, hi=None, npos=20, n=20):
    if lo is None:
        st = "all seeds: difference 0" if mean == 0 else f"all seeds: the same difference {mean!r}"
        return {"n": n, "mean": mean, "sd": 0.0, "ci95_t": None, "status": st, "n_positive": npos if mean > 0 else 0,
                "n_negative": n if mean < 0 else 0, "n_zero": n if mean == 0 else 0, "interval_side": None}
    return {"n": n, "mean": mean, "sd": 0.01, "ci95_t": [lo, hi], "status": "computed", "n_positive": npos,
            "n_negative": n - npos, "n_zero": 0, "interval_side": "x"}


def sm(mean):
    return {"n": 20, "mean": mean, "sd": 0.01, "ci95_t": [mean - 0.01, mean + 0.01]}


def head():
    return {"config": {"partial": False}, "provenance": {"plan_sha256": S36.PLAN_SHA256}, "regression": {"x": {"pass": True}}}


def s36_blob(tag, dep0=20, fs_dep=17, fb_diff=None, vs_bonf=None, holm=None, sgt=None):
    fb_diff = fb_diff or ps(0.001, -0.002, 0.004, npos=12)
    vs_bonf = vs_bonf or ps(0.02, 0.01, 0.03)
    holm = holm or ps(-0.01, -0.02, -0.005, npos=0)
    sgt = sgt or ps(0.0012, -0.001, 0.003, npos=9)

    def bb(cw):
        x = {"test_cov_all_seeds_undeployed_as_0": sm(0.8), "deployed_seeds": 20}
        if cw:
            x["n_both_class_risks_at_or_below_target"] = 19
        return x

    def setting(cw):
        refs = {nm: {"by_budget": {b: bb(cw) for b in B5}} for nm in S36.REFERENCES}
        for nm in ("fs_d18", "fs_d54"):
            refs[nm]["difference_vs_bonf"] = {b: {"all_seeds": vs_bonf, "both_deployed": vs_bonf} for b in B5}
        procs = {nm: {"by_budget": {b: bb(cw) for b in B5},
                      "difference_vs_fs": {b: {"all_seeds": fb_diff, "both_deployed": fb_diff} for b in B5}}
                 for nm in S36.PROCEDURES}
        blocking = {}
        for lv in S36.LEVELS:
            blocking[lv] = {k: sm(1.0) for k in ("n_chains_head_not_rejected", "n_chains_blocked", "n_configs_bonf_not_fs",
                                                 "n_configs_fs_not_w0")}
            blocking[lv]["n_seeds_with_blocked_chain"] = 2
        return {"references": refs, "procedures": procs, "blocking": blocking}

    summ = {"n_seeds": 20, "overall": setting(False), "classwise": setting(True)}
    summ["classwise"]["procedures"]["fb_w0_d3"]["by_budget"]["256"]["deployed_seeds"] = dep0
    summ["classwise"]["references"]["fs_d54"]["by_budget"]["256"]["deployed_seeds"] = fs_dep
    summ["classwise"]["references"]["bonf_d1080"]["by_budget"]["256"]["deployed_seeds"] = min(fs_dep, dep0)
    s33 = {nm: {"by_budget": {b: {"mean_test_cov_all_seeds": 0.8, "deployed_seeds": 20} for b in B5},
                "difference_vs_fs": {b: {"all_seeds": ps(0.0)} for b in B5}} for nm in S33.PROCEDURES}
    s33["holm_d3"]["difference_vs_fs"]["256"]["all_seeds"] = holm
    s33["sgt_d3"]["difference_vs_fs"]["256"]["all_seeds"] = sgt
    s33["pt_split0.5_d3"]["difference_vs_fs"]["256"]["all_seeds"] = ps(-0.004, -0.01, 0.002, npos=6)
    s33["pt_dev_d3"]["difference_vs_fs"]["256"]["all_seeds"] = ps(0.006, 0.002, 0.01, npos=15)
    summ["stored_s33"] = s33
    summ["rule_inputs"] = S36.rule_inputs(summ, tag)
    return {**head(), "summary": summ}


def syn_blob(n_cells=20):
    cells = {}
    for sc in (1, 2, 3, 4):
        for wi, wv in enumerate(S36.WEIGHTS):
            cells[f"{sc}_{wi}"] = {"scenario": sc, "w": wv, "retry": None, "pass": True,
                                   "first": {"exact": 0.03, "frequency": 0.031, "z": 0.5, "cp_lower": 0.029}}
    # the regression record has the form the synthetic check writes (no 'pass' key; the judgement is in summary)
    return {"config": {}, "provenance": {"plan_sha256": S36.PLAN_SHA256}, "regression": {"exact_closed_equals_recursion": True},
            "summary": {"n_cells": n_cells, "pass": True, "n_cells_recomputed": 0}, "cells": cells}


def pop_blob():
    procs = {"fb_w0_d3": {"mean_fwer_frequency": 0.01, "max_fwer_frequency": 0.02, "max_cp_lower_r36_5": 0.015},
             "pc": {"mean_fwer_frequency": 0.2, "max_fwer_frequency": 0.3, "max_cp_lower_r36_5": 0.25, "n_seeds_flagged": 3}}
    return {**head(), "summary": {"partial": False, "procedures": procs,
                                  "R36_5_inputs": {"all_cells_at_most_delta_over_3": True, "power_confirmed": True}}}


def s37_cell(rho, chi, B, g1=None, g1B=None, n_aa=5, lad=(4, 1)):
    g1 = g1 or ps(0.0, -0.01, 0.01, npos=10)
    g1B = g1B or g1
    c = {"rho": rho, "chi": chi, "B": B}
    for g, p in (("g1", g1), ("g1B", g1B), ("g2", g1), ("g3", g1)):
        c[g] = {"all_seeds": p, "both_deployed": p}
        if g in ("g1", "g1B"):
            c[g]["r37_1"] = S37.r37_1_class(p)
    c["coverage"] = {"all": {"n_deployed": 20, "n_test_risk_at_or_below_target": 18, "n_test_cost_at_or_below_B": 19}}
    c["ladder_deployments_all"] = {"n": lad[0], "by_kind": {"L5": lad[0] - lad[1], "L3": lad[1], "L2": 0, "L2lo": 0},
                                   "n_short": lad[1]}
    c["gate_grid_edge_flag"] = False
    c["n_AA"] = {"d": n_aa, "d3": 3, "bonf_d33": 1}
    c["all_answer_test"] = {"M": 256 if B == 256 else 512, "error": sm(0.1), "n_at_or_below_target": 6}
    return c


ADV = ps(0.03, 0.02, 0.04, npos=18)
QUOTE = {nm: S37.ckey(*v) for nm, v in S37.CELL_QUOTE.items()}


def s37_blob(over=None):
    cells = {}
    for rho in S37.RHOS:
        for chi in S37.CHIS:
            for B in S37.CELL_BUDGETS:
                k = S37.ckey(rho, chi, B)
                cells[k] = s37_cell(rho, chi, B, **(over or {}).get(k, {}))
    return {**head(), "summary": {"n_seeds": 20, "cells": cells}}


def s38_blob(t5_all=20):
    n_cal = 10000
    cells = {}
    plan = S38.n_cells(n_cal)
    for n_key in plan:
        for R in S38.R_LIST:
            for B in S38.cell_budgets(R):
                cells[f"n={n_key}|R={R}|B={B}"] = {
                    "n": n_key, "R": R, "B": B, "empty": False, "same_as_full": False, "is_full_split": n_key == "full",
                    "is_b_star": B == S38.b_star(R), "total_calibration_shots": (n_cal if n_key == "full" else int(n_key)) * R,
                    "test_cov": sm(0.7), "deployed_fraction": 1.0, "n_seeds_all_redraws_deployed": 20,
                    "difference_vs_full_b256": ps(-0.01, -0.02, 0.0, npos=3),
                    "references": {"bonf": {"test_cov": sm(0.6)}, "fb0": {"test_cov": sm(0.65)}}}
    key = "n=390|R=256|B=256"
    cells[key]["n_seeds_all_redraws_deployed"] = t5_all
    cells[key]["deployed_fraction"] = 1.0 if t5_all == 20 else 0.9
    summ = {"n_seeds": 20, "n_cal": n_cal, "cells": cells, "reference_b": {"budget": 256, "summary": sm(0.72)},
            "shared_vs_stored_fs_d54": {"256": {"all_seeds": ps(0.0), "n_seeds_configuration_changed": 0},
                                        "check_b256": {"abs_mean_at_most_0.005": True, "interval_contains_0": None}},
            "r38_1_cells": S38.r38_1_keys(plan, n_cal), "partial": False}
    summ["r38_2"] = {f"{thr:g}": S38.r38_2_select(summ, thr) for thr in S38.THRESHOLDS}
    return {**head(), "summary": summ}


def s8_blob():
    return {"summary": {"procedures": {"fs_d54": {"by_budget": {"256": {"mean_test_cov": 0.71, "deployed_seeds": 20}}}}}}


def write_results(rd: Path, s36=None, s37=None, s38=None, syn=None):
    rd.mkdir(parents=True, exist_ok=True)
    blobs = {}
    for t in DOC.ALL_TAGS:
        blobs[f"cc_s36_fallback_{t}.json"] = (s36 or {}).get(t) or s36_blob(t)
        blobs[f"cc_s37_regime_map_{t}.json"] = (s37 or {}).get(t) or s37_blob()
        blobs[f"cc_s38_calibration_budget_{t}.json"] = (s38 or {}).get(t) or s38_blob()
    blobs["cc_s36_fwer_synthetic.json"] = syn or syn_blob()
    for t in DOC.MAIN_TAGS:
        blobs[f"cc_s36_fwer_population_{t}.json"] = pop_blob()
        blobs[f"cc_s8_fs_levels_{t}.json"] = s8_blob()
    for name, b in blobs.items():
        (rd / name).write_text(json.dumps(b), encoding="utf-8")
    return rd


def run_doc(tmp_path, name="doc.md", **kw):
    rd = write_results(tmp_path / "results", **kw)
    out = tmp_path / name
    text = DOC.main(["--results-dir", str(rd), "--out", str(out)])
    assert out.read_text(encoding="utf-8") == text
    return text, rd


# ------------------------------------------------------------------------------------- tests
def test_ceil2_and_interval_helpers():
    assert DOC.ceil2(0.0123) == 0.02 and DOC.ceil2(0.02) == 0.02 and DOC.ceil2(0.07) == 0.07
    assert DOC.ceil2(0.0200001) == 0.03 and DOC.ceil2(0.0) == 0.0
    assert DOC.side_of(ps(0.01, 0.001, 0.02)) == "above" and DOC.side_of(ps(0.0, -0.01, 0.01)) == "contains_0"
    assert DOC.side_of(ps(-0.02, -0.03, -0.01)) == "below" and DOC.side_of(ps(0.0)) == "contains_0"
    assert DOC.side_of(ps(0.004)) == "above" and DOC.side_of({"n": 0}) is None
    assert DOC.mci(ps(0.0)) == "모든 시드에서 차 0" and DOC.mci(ps(0.004)) == "모든 시드에서 차 0.0040"
    assert DOC.mci(ps(0.01, 0.001, 0.02)) == "0.0100 [0.0010, 0.0200] (0 위)"
    n = DOC.neg(ps(-0.01, -0.02, -0.005, npos=2))
    assert n["mean"] == 0.01 and n["ci95_t"] == [0.005, 0.02] and n["n_positive"] == 18
    assert DOC.r37_4(ps(0.01, 0.001, 0.02, npos=15)) and not DOC.r37_4(ps(0.01, 0.001, 0.02, npos=14))
    assert not DOC.r37_4(ps(0.01, -0.001, 0.02, npos=20))
    assert DOC.key_label("rho=1.0|chi=64|B=256") == "ρ = 1.0, χ = 64, B = 256"
    assert DOC.key_label("n=390|R=256|B=256") == "n = 390, R = 256, B = 256" and DOC.key_label(None) == "없음"
    assert DOC.table(["a"], [["x|y"]])[2] == "| x\\|y |"


def test_t1_wording():
    up = ("above", "above")
    assert DOC.t1_wording({t: up for t in DOC.MAIN_TAGS}) == (DOC.T1_ABOVE, [])
    s = {t: up for t in DOC.MAIN_TAGS}
    s["sb_ts"] = ("above", "contains_0")
    assert DOC.t1_wording(s) == (DOC.T1_AT_OR_ABOVE, [])
    s["mg_ts"] = ("below", "above")
    assert DOC.t1_wording(s) == (DOC.T1_AT_OR_ABOVE, ["mg_ts"])


def test_end_to_end_values(tmp_path):
    over = {QUOTE["T4_main"]: {"g1": ADV, "lad": (4, 3)}, QUOTE["T4_charge"]: {"g1": ps(0.02, 0.01, 0.03, npos=17), "lad": (4, 3)},
            QUOTE["T4_main_target"]: {"g1": ps(-0.0123, -0.02, -0.005, npos=1)}}
    text, rd = run_doc(tmp_path, s37={t: s37_blob(over) for t in DOC.ALL_TAGS})
    assert not any(c in text for c in DOC.FORBIDDEN)
    assert not any("一" <= ch <= "鿿" for ch in text)
    assert "R36-2(클래스별 인증의 배포): 세 과제 모두 성립." in text
    assert "세 과제 모두 18 이상이므로 T3을 본문 후보로 올린다" in text
    assert "배포 시드 Credit Card 20/20, Spambase 20/20, MAGIC 20/20. R36-3이 성립하여 본문 후보다." in text
    assert "Bonferroni 대비 a ~ b = 0.0200 ~ 0.0200, Holm 대비 c ~ d = 0.0100 ~ 0.0100" in text
    assert "최댓값 0.0012 (둘째 자리로 올리면 0.01)" in text and f"\"{DOC.T1_ABOVE}\"" in text
    assert "f ~ g = −0.0040 ~ −0.0040" in text and "-0.0040" not in text and "h ~ i = 0.0060 ~ 0.0060" in text and "j ~ k = 0.0010 ~ 0.0010" in text
    assert "- T4: 대상 과제 세 과제. a ~ b = 0.0300 ~ 0.0300" in text and "c ~ d = 0.0200 ~ 0.0200" in text
    assert "χ = 64 절을 쓴다" in text and "e = 0.02" in text and "\"two- and three-stage ladders\"로 쓴다" in text
    assert "세 과제 기준 값" not in text
    assert "새 시드에서 재현" in text and "새 시드 태그 없음" in text
    assert "세 과제 모두 모든 시드가 모든 재추첨에서 배포되었다." in text
    assert "표 II 저장값 0.7100 (배포 시드 20의 평균)" in text and "공유 기록 전체 값 0.7200" in text
    assert "(T5 인용 칸)" in text and "(T5에서 함께 가리키는 칸)" in text
    for k in ("### 표 A.", "### 표 B.", "### 표 C.", "### 표 D.", "### 표 E.", "### 표 F."):
        assert k in text
    with pytest.raises(SystemExit, match="already exists"):
        DOC.main(["--results-dir", str(rd), "--out", str(tmp_path / "doc.md")])


def test_t4_conditions(tmp_path):
    base = {QUOTE["T4_main"]: {"g1": ADV, "lad": (4, 1)}, QUOTE["T4_charge"]: {"g1": ADV, "lad": (4, 1)},
            QUOTE["T4_main_target"]: {"g1": ps(0.005, -0.01, 0.02, npos=11)}}
    s37 = {t: s37_blob(base) for t in DOC.ALL_TAGS}
    aa = copy.deepcopy(base)
    aa[QUOTE["T4_main"]]["n_aa"] = 11
    s37["q12_ts"] = s37_blob(aa)
    fail_charge = copy.deepcopy(base)
    fail_charge[QUOTE["T4_charge"]]["g1B"] = ps(0.01, -0.001, 0.02, npos=16)
    s37["sb_ts"] = s37_blob(fail_charge)
    text, _ = run_doc(tmp_path, s37=s37)
    assert "T4를 쓰는 과제(n_AA 10 이하): Spambase, MAGIC." in text
    assert "- T4: 대상 과제 Spambase, MAGIC." in text
    assert "χ = 64 칸이 조건을 채우지 못해 그 절을 빼고 값은 표에만 둔다" in text
    assert "\"staged ladders\"로 쓴다" in text and "세 과제 기준 값" in text


def test_t4_not_written_and_r36_partial(tmp_path):
    s36 = {"sb_ts": s36_blob("sb_ts", dep0=15, fs_dep=17)}
    text, _ = run_doc(tmp_path, s36=s36, s38={"mg_ts": s38_blob(t5_all=18)})
    assert "R36-2(클래스별 인증의 배포): 일부 성립." in text and "T3은 보충자료에만 싣는다" in text
    assert "R36-3이 성립하지 않아 보충자료의 문장으로 둔다." in text
    assert "- T4: R37-5의 조건을 채우는 과제가 없어 T4를 쓰지 않고 표 D만 싣는다." in text
    assert "문장을 보충자료에만 둔다(사용자 결정)" in text


def test_refusals(tmp_path):
    rd = write_results(tmp_path / "r1")
    (rd / "cc_s37_regime_map_mg_ts.json").unlink()
    with pytest.raises(SystemExit, match="missing inputs"):
        DOC.main(["--results-dir", str(rd), "--out", str(tmp_path / "a.md")])
    bad = s36_blob("sb_ts")
    bad["provenance"]["plan_sha256"] = "0" * 64
    rd = write_results(tmp_path / "r2", s36={"sb_ts": bad})
    with pytest.raises(SystemExit, match="plan SHA-256"):
        DOC.main(["--results-dir", str(rd), "--out", str(tmp_path / "b.md")])
    part = s37_blob()
    part["config"]["partial"] = True
    rd = write_results(tmp_path / "r3", s37={"q12_ts_cf": part})
    with pytest.raises(SystemExit, match="partial run"):
        DOC.main(["--results-dir", str(rd), "--out", str(tmp_path / "c.md")])
    nopass = s38_blob()
    nopass["regression"] = {"b": {"applies": False, "reason": "partial K"}}
    rd = write_results(tmp_path / "r4", s38={"q12_ts": nopass})
    with pytest.raises(SystemExit, match="regression record without pass"):
        DOC.main(["--results-dir", str(rd), "--out", str(tmp_path / "d.md")])
    rd = write_results(tmp_path / "r5", syn=syn_blob(n_cells=19))
    with pytest.raises(SystemExit, match="synthetic judgement"):
        DOC.main(["--results-dir", str(rd), "--out", str(tmp_path / "e.md")])
    syn = syn_blob()
    syn["regression"] = {}
    rd = write_results(tmp_path / "r6", syn=syn)
    with pytest.raises(SystemExit, match="exact_closed_equals_recursion"):
        DOC.main(["--results-dir", str(rd), "--out", str(tmp_path / "f.md")])
    for nm in ("a.md", "b.md", "c.md", "d.md", "e.md", "f.md"):
        assert not (tmp_path / nm).exists()
