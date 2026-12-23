# -*- coding: utf-8 -*-
"""Generator of the evidence document of S36 to S38 (plan v18): tables A to F, the values of the candidate sentences T1 to T5 and
the readings of the rules R36-1 to R36-5, R37-1 to R37-5, R38-1 to R38-3, in Korean, from the result files only.

Plan:  docs/03_protocols/06_audit_response_plan_v18.md sections 1 (the document is made by this generator and not edited by
       hand; wording D42), 2.6, 3.5, 4.5 (reading rules) and 5 (tables and candidate sentences)
Inputs (read only, under --results-dir): cc_s36_fallback_<tag>.json (five tags), cc_s36_fwer_synthetic.json,
cc_s36_fwer_population_<tag>.json (three main tags), cc_s37_regime_map_<tag>.json and cc_s38_calibration_budget_<tag>.json (five
tags), cc_s8_fs_levels_<tag>.json (three main tags; the stored table II values x', y', z' of T5).
Output: --out (default docs/02_evidence/51_s36_s38_results_v01.md), created exclusively (never overwritten). The run is refused
when an input is missing, comes from a partial run, carries a plan SHA-256 other than the embedded one, or records a failed
regression (R36-1: without it no result is given).
Wording: only the labels of the reading rules; values are copied from the result files and rounded once here (means and
interval ends to four decimals). The figure of table F is not drawn here (the table carries its values).

Usage:  python scripts/20_analysis/cc_s36_s38_doc.py [--results-dir results] [--out docs/02_evidence/51_s36_s38_results_v01.md]
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESULTS = ROOT / "results"
DEFAULT_OUT = ROOT / "docs" / "02_evidence" / "51_s36_s38_results_v01.md"
sys.path.insert(0, str(HERE))
import cc_s17_frontier_gap as S17  # noqa: E402  (sha256_file)
import cc_s36_fallback as S36  # noqa: E402  (plan hash, levels, procedure names)
import cc_s37_regime_map as S37  # noqa: E402  (cell keys, quote cells, ladder names)
import cc_s38_calibration_budget as S38  # noqa: E402  (B*)

ALL_TAGS = ("q12_ts", "sb_ts", "mg_ts", "q12_ts_cf", "sb_ts_cf")
MAIN_TAGS = ("q12_ts", "sb_ts", "mg_ts")
NEW_SEED = {"q12_ts": "q12_ts_cf", "sb_ts": "sb_ts_cf", "mg_ts": None}
TASK = {"q12_ts": "Credit Card", "sb_ts": "Spambase", "mg_ts": "MAGIC", "q12_ts_cf": "Credit Card 새 시드",
        "sb_ts_cf": "Spambase 새 시드"}
SIDE = {"above": "0 위", "contains_0": "0 포함", "below": "0 아래", None: "구간 없음"}
R37_LABEL = {"advantage": "우위 칸", "contains_0": "구별되지 않음", "below": "고정 예산 쪽이 높음",
             "above_seed_rule_not_met": "구간은 0 위, 시드 기준 미충족", "all_seeds_zero": "모든 시드에서 차 0",
             "no_interval": "구간 없음", "no_seeds": "시드 없음"}
RULE_B = str(S36.RULE_BUDGET)
NA_MAX_T4 = 10
T1_ABOVE = "above ... on all three tasks"
T1_AT_OR_ABOVE = "at or above"
FORBIDDEN = ("—", "–", "‒", "―")


# ------------------------------------------------------------------------------------- formatting
def _signed(s: str) -> str:
    """Negative values are written with the minus sign U+2212, as in the plan."""
    return "−" + s[1:] if s.startswith("-") else s


def f4(x) -> str:
    return "없음" if x is None else _signed(f"{float(x):.4f}")


def f3(x) -> str:
    return "없음" if x is None else _signed(f"{float(x):.3f}")


def ceil2(x: float) -> float:
    """The value raised at the third decimal place (two decimals kept), plan section 5 T4 'e'."""
    return math.ceil(round(float(x) * 100, 9)) / 100


def interval(ps: dict):
    """(lower, upper) of a paired summary; equal differences give the point itself; None without an interval."""
    if ps is None or not ps.get("n"):
        return None
    if ps.get("ci95_t") is not None:
        return float(ps["ci95_t"][0]), float(ps["ci95_t"][1])
    if str(ps.get("status", "")).startswith("all seeds"):
        return float(ps["mean"]), float(ps["mean"])
    return None


def side_of(ps: dict):
    iv = interval(ps)
    if iv is None:
        return None
    if iv[0] > 0:
        return "above"
    if iv[1] < 0:
        return "below"
    return "contains_0"


def mci(ps: dict) -> str:
    """'mean [lower, upper] (side)' of a paired summary; equal differences as plan section 1 item 8."""
    if ps is None or not ps.get("n"):
        return "없음"
    if ps.get("ci95_t") is None and str(ps.get("status", "")).startswith("all seeds"):
        return "모든 시드에서 차 0" if ps["mean"] == 0 else f"모든 시드에서 차 {f4(ps['mean'])}"
    iv = interval(ps)
    if iv is None:
        return f"{f4(ps.get('mean'))} (구간 없음)"
    return f"{f4(ps['mean'])} [{f4(iv[0])}, {f4(iv[1])}] ({SIDE[side_of(ps)]})"


def neg(ps: dict) -> dict:
    """The paired summary of the negated differences (B - A from A - B)."""
    if ps is None or not ps.get("n"):
        return ps
    out = dict(ps)
    out["mean"] = -ps["mean"] if ps.get("mean") is not None else None
    if ps.get("ci95_t") is not None:
        out["ci95_t"] = [-ps["ci95_t"][1], -ps["ci95_t"][0]]
    out["n_positive"], out["n_negative"] = ps.get("n_negative"), ps.get("n_positive")
    return out


def summ_mci(s: dict) -> str:
    if s is None or not s.get("n"):
        return "없음"
    if s.get("ci95_t") is None:
        return f4(s["mean"])
    return f"{f4(s['mean'])} [{f4(s['ci95_t'][0])}, {f4(s['ci95_t'][1])}]"


def table(header: list, rows: list) -> list:
    def cell(c) -> str:
        return str(c).replace("|", "\\|")
    out = ["| " + " | ".join(cell(h) for h in header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    out += ["| " + " | ".join(cell(c) for c in r) + " |" for r in rows]
    return out


def key_label(k) -> str:
    """'rho=1.0|chi=0|B=256' -> 'ρ = 1.0, χ = 0, B = 256'; 'n=390|R=256|B=256' -> 'n = 390, R = 256, B = 256'."""
    if k is None:
        return "없음"
    names = {"rho": "ρ", "chi": "χ"}
    return ", ".join(f"{names.get(a, a)} = {b}" for a, b in (p.split("=", 1) for p in str(k).split("|")))


def task_list(tags) -> str:
    return ", ".join(TASK[t] for t in tags) if tags else "없음"


def mean_range(d: dict, tags) -> tuple:
    vals = [d[t]["mean"] for t in tags]
    return min(vals), max(vals)


def rng_text(r: tuple) -> str:
    return f"{f4(r[0])} ~ {f4(r[1])}"


# ------------------------------------------------------------------------------------- inputs
def input_paths(rd: Path) -> dict:
    p = {}
    for t in ALL_TAGS:
        p[("s36", t)] = rd / f"cc_s36_fallback_{t}.json"
        p[("s37", t)] = rd / f"cc_s37_regime_map_{t}.json"
        p[("s38", t)] = rd / f"cc_s38_calibration_budget_{t}.json"
    p[("syn", None)] = rd / "cc_s36_fwer_synthetic.json"
    for t in MAIN_TAGS:
        p[("pop", t)] = rd / f"cc_s36_fwer_population_{t}.json"
        p[("s8", t)] = rd / f"cc_s8_fs_levels_{t}.json"
    return p


def regression_passes(reg) -> bool:
    """Every block of a regression record that carries 'pass' has pass True, none is marked as not applying, and at least one
    block carries 'pass'."""
    found = []

    def walk(o):
        if isinstance(o, dict):
            if "pass" in o:
                found.append(o["pass"] is True)
            if o.get("applies") is False:
                found.append(False)
            for v in o.values():
                walk(v)
    walk(reg)
    return bool(found) and all(found)


def check_inputs(data: dict, names: dict) -> None:
    bad = []
    for k, blob in data.items():
        if k[0] == "s8":
            continue
        if blob.get("provenance", {}).get("plan_sha256") != S36.PLAN_SHA256:
            bad.append(f"{names[k]}: plan SHA-256 {blob.get('provenance', {}).get('plan_sha256')}")
        if blob.get("config", {}).get("partial") or blob.get("summary", {}).get("partial"):
            bad.append(f"{names[k]}: partial run")
        if k[0] == "syn":
            # the synthetic check records its regression as {"exact_closed_equals_recursion": True}; its judgement is in summary
            if (blob.get("regression") or {}).get("exact_closed_equals_recursion") is not True:
                bad.append(f"{names[k]}: regression record without exact_closed_equals_recursion")
        elif not regression_passes(blob.get("regression")):
            bad.append(f"{names[k]}: regression record without pass")
    syn = data[("syn", None)]["summary"]
    if not (syn.get("pass") is True and syn.get("n_cells") == 20):
        bad.append(f"{names[('syn', None)]}: synthetic judgement not passed in 20 cells")
    if bad:
        raise SystemExit("REFUSED (R36-1: no result is given): " + "; ".join(bad))


def load_inputs(rd: Path) -> tuple:
    paths = input_paths(rd)
    missing = [str(v) for v in paths.values() if not v.exists()]
    if missing:
        raise SystemExit("REFUSED: missing inputs: " + ", ".join(missing))
    data = {k: json.loads(v.read_text(encoding="utf-8")) for k, v in paths.items()}
    check_inputs(data, {k: v.name for k, v in paths.items()})
    return data, paths


# ------------------------------------------------------------------------------------- S36 readings
def r36(data: dict) -> dict:
    ri = {t: data[("s36", t)]["summary"]["rule_inputs"] for t in MAIN_TAGS}
    r2 = [t for t in MAIN_TAGS if ri[t]["R36_2"]["holds"]]
    r2_label = "세 과제 모두 성립" if len(r2) == 3 else ("일부 성립" if r2 else "불성립")
    pop = {t: data[("pop", t)]["summary"] for t in MAIN_TAGS}
    return {"inputs": ri, "R36_2_tasks": r2, "R36_2": r2_label,
            "R36_3": all(ri[t]["R36_3"]["holds"] for t in MAIN_TAGS),
            "R36_4": {t: ri[t]["R36_4"] for t in MAIN_TAGS},
            "R36_5_cells": {t: pop[t]["R36_5_inputs"]["all_cells_at_most_delta_over_3"] for t in MAIN_TAGS},
            "R36_5_power": {t: pop[t]["R36_5_inputs"]["power_confirmed"] for t in MAIN_TAGS}}


def t1_wording(sides: dict) -> tuple:
    """Plan section 5 T1: 'above ... on all three tasks' only when every interval of both comparisons is above 0; otherwise
    'at or above', and the tasks with an interval below 0 are written apart."""
    below = [t for t in MAIN_TAGS if "below" in sides[t]]
    if all(s == ("above", "above") for s in sides.values()):
        return T1_ABOVE, below
    return T1_AT_OR_ABOVE, below


def t1_t2_t3(data: dict, rr36: dict) -> dict:
    vs_b, vs_h, vs_g, pt_half, pt_dev, fb = {}, {}, {}, {}, {}, {}
    for t in MAIN_TAGS:
        sm = data[("s36", t)]["summary"]
        s33 = sm["stored_s33"]
        vs_b[t] = sm["overall"]["references"]["fs_d54"]["difference_vs_bonf"][RULE_B]["all_seeds"]
        vs_h[t] = neg(s33["holm_d3"]["difference_vs_fs"][RULE_B]["all_seeds"])
        vs_g[t] = s33["sgt_d3"]["difference_vs_fs"][RULE_B]["all_seeds"]
        pt_half[t] = s33["pt_split0.5_d3"]["difference_vs_fs"][RULE_B]["all_seeds"]
        pt_dev[t] = s33["pt_dev_d3"]["difference_vs_fs"][RULE_B]["all_seeds"]
        fb[t] = sm["overall"]["procedures"][S36.proc_name(S36.W_DESIGNATED, "d3")]["difference_vs_fs"][RULE_B]["all_seeds"]
    sides = {t: (side_of(vs_b[t]), side_of(vs_h[t])) for t in MAIN_TAGS}
    word, below = t1_wording(sides)
    e_raw = max(abs(vs_g[t]["mean"]) for t in MAIN_TAGS)
    T1 = {"vs_bonf": vs_b, "vs_holm": vs_h, "vs_sgt": vs_g, "sides": sides, "tasks_below": below, "wording": word,
          "a_b": mean_range(vs_b, MAIN_TAGS), "c_d": mean_range(vs_h, MAIN_TAGS), "e_raw": e_raw, "e": ceil2(e_raw)}
    T2 = {"pareto_half": pt_half, "pareto_dev": pt_dev, "fallback_w05": fb, "f_g": mean_range(pt_half, MAIN_TAGS),
          "h_i": mean_range(pt_dev, MAIN_TAGS), "j_k": mean_range(fb, MAIN_TAGS)}
    T3 = {"deployed": {t: rr36["inputs"][t]["R36_3"]["fb_w0_d3_deployed_seeds"] for t in MAIN_TAGS},
          "n_seeds": {t: data[("s36", t)]["summary"]["n_seeds"] for t in MAIN_TAGS}, "main_body_candidate": rr36["R36_3"]}
    return {"T1": T1, "T2": T2, "T3": T3}


# ------------------------------------------------------------------------------------- S37 readings
def r37_meets_r37_5(cell: dict) -> bool:
    """Plan R37-5 for one cell: R37-1 advantage cell and the g1B interval above 0."""
    return bool(cell["g1"]["r37_1"]["class"] == "advantage" and side_of(cell["g1B"]["all_seeds"]) == "above")


def r37_4(ps: dict) -> bool:
    """Plan R37-4: the new-seed g1 interval above 0 and positive seeds at least 0.75 of the seeds."""
    iv = interval(ps)
    n = (ps or {}).get("n") or 0
    return bool(iv is not None and iv[0] > 0 and n and 4 * int(ps.get("n_positive") or 0) >= 3 * n)


def ladder_counts(cells: dict, tags, keys) -> dict:
    out = {"n": 0, "short": 0}
    for t in tags:
        for k in keys:
            la = cells[t][k]["ladder_deployments_all"]
            out["n"] += la["n"]
            out["short"] += la["n_short"]
    out["majority_short"] = bool(out["n"] > 0 and 2 * out["short"] > out["n"])
    return out


def r37(data: dict) -> dict:
    cells = {t: data[("s37", t)]["summary"]["cells"] for t in ALL_TAGS}
    adv, rep = {}, {}
    for t in MAIN_TAGS:
        adv[t] = [k for k, c in cells[t].items() if c["g1"]["r37_1"]["class"] == "advantage"]
        rep[t] = {}
        for k in adv[t]:
            nt = NEW_SEED[t]
            if nt is None:
                rep[t][k] = {"text": "새 시드 태그 없음"}
            else:
                ps = cells[nt][k]["g1"]["all_seeds"]
                rep[t][k] = {"text": "새 시드에서 재현" if r37_4(ps) else f"새 시드 g1 {mci(ps)}"}
    q, qc, q8 = (S37.ckey(*S37.CELL_QUOTE[n]) for n in ("T4_main", "T4_charge", "T4_main_target"))
    ok_main = [t for t in MAIN_TAGS if r37_meets_r37_5(cells[t][q])]
    n_aa = {t: cells[t][q]["n_AA"]["d"] for t in MAIN_TAGS}
    use = [t for t in ok_main if n_aa[t] <= NA_MAX_T4]
    T4 = {"quote_cell": q, "charge_cell": qc, "main_target_cell": q8, "tasks_meeting_R37_5": ok_main, "n_AA_d": n_aa,
          "tasks_used": use, "write": bool(use), "scope": ("세 과제" if len(use) == 3 else task_list(use))}
    if use:
        g = {t: cells[t][q]["g1"]["all_seeds"] for t in use}
        gc = {t: cells[t][qc]["g1"]["all_seeds"] for t in use}
        T4["a_b"] = mean_range(g, use)
        T4["c_d"] = mean_range(gc, use)
        T4["charge_clause"] = all(r37_meets_r37_5(cells[t][qc]) for t in use)
        e_use = max(abs(cells[t][q8]["g1"]["all_seeds"]["mean"]) for t in use)
        e_all = max(abs(cells[t][q8]["g1"]["all_seeds"]["mean"]) for t in MAIN_TAGS)
        T4.update({"e_raw": e_use, "e": ceil2(e_use), "e_raw_three_tasks": e_all, "e_three_tasks": ceil2(e_all)})
        T4["ladders"] = ladder_counts(cells, use, (q, qc))
        T4["ladders_three_tasks"] = ladder_counts(cells, MAIN_TAGS, (q, qc))
    return {"cells": cells, "advantage": adv, "reproduction": rep, "T4": T4}


# ------------------------------------------------------------------------------------- S38 readings
def r38(data: dict) -> dict:
    sm = {t: data[("s38", t)]["summary"] for t in ALL_TAGS}
    k = S38.QUOTE_CELL["T5"]
    key = f"n={k[0]}|R={k[1]}|B={k[2]}"
    vals = {}
    for t in MAIN_TAGS:
        c = sm[t]["cells"][key]
        s8 = data[("s8", t)]["summary"]["procedures"]["fs_d54"]["by_budget"][RULE_B]
        vals[t] = {"x": c["test_cov"]["mean"], "deployed_fraction": c["deployed_fraction"],
                   "all_redraws_deployed_seeds": c["n_seeds_all_redraws_deployed"], "n_seeds": sm[t]["n_seeds"],
                   "x_stored": s8["mean_test_cov"], "x_stored_deployed_seeds": s8["deployed_seeds"],
                   "x_shared_full": sm[t]["reference_b"]["summary"]["mean"]}
    every = all(v["all_redraws_deployed_seeds"] == v["n_seeds"] for v in vals.values())
    return {"summary": sm, "T5": {"cell": key, "values": vals, "every_task_all_seeds_deployed": every}}


# ------------------------------------------------------------------------------------- document
def build(data: dict, paths: dict, gen_sha: str) -> str:
    rr36 = r36(data)
    tv = t1_t2_t3(data, rr36)
    rr37 = r37(data)
    rr38 = r38(data)
    L = []
    w = L.append
    w("# S36~S38 결과 (계획 v18) v01")
    w("")
    w("이 문서는 `scripts/20_analysis/cc_s36_s38_doc.py`가 결과 파일에서 만든 것이며 손으로 고치지 않는다. 수치는 결과 파일의 값을 "
      "여기에서 한 번 반올림한 것이다(평균과 구간 끝은 소수 넷째 자리). 차이는 같은 시드끼리의 시험 커버리지 차이이며, 배포가 "
      "없는 시드는 0으로 넣은 모든 시드의 값이다.")
    w("")
    w(f"- 생성 시각: {_dt.datetime.now().isoformat(timespec='seconds')}")
    w(f"- 계획: `{S36.PLAN_REL}` (SHA-256 `{S36.PLAN_SHA256}`)")
    w(f"- 생성기 SHA-256: `{gen_sha}`")
    w("- 입력 파일과 SHA-256:")
    for p in sorted(paths.values(), key=lambda x: x.name):
        w(f"  - `{p.name}` `{S17.sha256_file(p)}`")
    w("")
    rules_s36(rr36, w, L)
    rules_s37(rr37, w, L)
    rules_s38(rr38, w, L)
    sentences(tv, rr37, rr38, w, L)
    w("## 3. 표")
    w("")
    tables_a_to_c(data, w, L)
    tables_d_to_f(rr37, rr38, w, L)
    text = "\n".join(L) + "\n"
    bad = [c for c in FORBIDDEN if c in text]
    if bad:
        raise SystemExit(f"internal: the document contains a dash character {bad}")
    if any("一" <= ch <= "鿿" for ch in text):
        raise SystemExit("internal: the document contains a Chinese character")
    return text


def rules_s36(rr36: dict, w, L: list) -> None:
    i36 = rr36["inputs"]
    w("## 1. 판독 규칙")
    w("")
    w("### 1.1 S36 (가족 수준 δ/3, B = 256, 주 태그 셋)")
    w("")
    w("- R36-1(구조): 성립. 2.4절의 다섯 항목, 합성 자료 판정 20칸, 단위 모집단 회귀가 모두 통과한 결과 파일만 이 문서의 입력이다.")
    w(f"- R36-2(클래스별 인증의 배포): {rr36['R36_2']}.")
    w("")
    rows = [[TASK[t], i36[t]["R36_2"]["fb_w0_d3_deployed_seeds"], i36[t]["R36_2"]["fs_d54_deployed_seeds"],
             i36[t]["R36_2"]["bonf_d1080_deployed_seeds"], "성립" if i36[t]["R36_2"]["holds"] else "불성립"] for t in MAIN_TAGS]
    L.extend(table(["과제", "fb_w0_d3 배포 시드", "fs_d54 배포 시드", "bonf_d1080 배포 시드", "판정"], rows))
    w("")
    dep = ", ".join(TASK[t] + " " + str(i36[t]["R36_3"]["fb_w0_d3_deployed_seeds"]) for t in MAIN_TAGS)
    w("- R36-3(본문 기준 18): " + ("세 과제 모두 18 이상이므로 T3을 본문 후보로 올린다" if rr36["R36_3"] else
                                "T3은 보충자료에만 싣는다") + f" (클래스별 배포 시드 {dep}).")
    w("- R36-4(전체 목표 인증의 커버리지, fb_w0.5_d3와 fs_d54의 차이):")
    w("")
    rows = []
    for t in MAIN_TAGS:
        x = rr36["R36_4"][t]
        rows.append([TASK[t], mci(x["all_seeds"]), mci(x["both_deployed"]),
                     "낮추지 않는다" if x["does_not_lower"] else "아래 끝 " + f4(x["lower_end"])])
    L.extend(table(["과제", "차이 (모든 시드)", "차이 (둘 다 배포한 시드)", "판정"], rows))
    w("")
    r5 = all(rr36["R36_5_cells"].values())
    power = ", ".join(TASK[t] + (" 표시된 시드 있음" if rr36["R36_5_power"][t] else " 검출력 미확인") for t in MAIN_TAGS)
    w("- R36-5(모집단 족별 오류): " + ("모든 태그, 시드, 절차에서 단측 CP 하한이 δ/3 이하다" if r5 else
                                   "단측 CP 하한이 δ/3을 넘는 칸이 있다(표 C)") + f" (신뢰수준 1 − 0.05/360). 양성 대조: {power}.")
    w("- 새 시드 태그 둘의 값은 규칙에 넣지 않고 표에 싣는다.")
    w("")


def rules_s37(rr37: dict, w, L: list) -> None:
    w("### 1.2 S37 (주 태그 셋, 태그마다 칸 12개)")
    w("")
    w("g1은 전체 격자(δ/135)와 고정 예산만의 격자(δ/99)의 차이, g1B는 전체 격자와 예산에 맞춘 고정 격자의 차이다. 모든 칸의 이득은 "
      "수락한 입력마다 샷 충실성을 요구하는 정책군 안에서의 이득이다. 보장은 목표마다 따로 성립하며 세 목표의 동시 보장은 주장하지 "
      "않는다. 이 계획의 ρ = 0.8 값은 격자가 넓어진 추가 분석의 값이고 본문의 기존 수치(사슬 18개, δ/54)를 대체하지 않는다(R37-3).")
    w("")
    for t in MAIN_TAGS:
        rows = []
        for k, c in rr37["cells"][t].items():
            note = []
            if c["g1"]["r37_1"]["class"] == "advantage":
                na = c["n_AA"]["d"]
                note.append(f"n_AA {na}" + (" (전부 답하는 정책이 같은 교정 자료로 인증되지 않는 칸)" if na == 0 else ""))
                note.append(rr37["reproduction"][t][k]["text"])
            if c["gate_grid_edge_flag"]:
                note.append("게이트의 격자 끝이 커버리지를 정하는 칸")
            ps = c["g1"]["all_seeds"]
            rows.append([key_label(k), mci(ps), R37_LABEL[c["g1"]["r37_1"]["class"]], R37_LABEL[c["g1B"]["r37_1"]["class"]],
                         f"{ps.get('n_positive', 0)}/{ps.get('n', 0)}", "; ".join(note)])
        w(f"**{TASK[t]}** (R37-1, R37-2, R37-4)")
        w("")
        L.extend(table(["칸", "g1 (모든 시드)", "R37-1", "g1B 분류", "양수 시드", "n_AA, 재현, 격자 끝"], rows))
        w("")
    T4 = rr37["T4"]
    n_aa = ", ".join(TASK[t] + " " + str(T4["n_AA_d"][t]) for t in MAIN_TAGS)
    w(f"- R37-5(문장 T4의 조건): 인용 칸 ({key_label(T4['quote_cell'])})에서 R37-1의 우위 칸이고 g1B가 0 위인 과제: "
      f"{task_list(T4['tasks_meeting_R37_5'])}. 같은 칸의 n_AA(수준 δ): {n_aa}. T4를 쓰는 과제(n_AA 10 이하): "
      f"{task_list(T4['tasks_used'])}.")
    w("")


def rules_s38(rr38: dict, w, L: list) -> None:
    w("### 1.3 S38 (주 태그 셋)")
    w("")
    w("- R38-1(총 보정 샷 10^5 이하의 일곱 칸, 칸의 B*에서):")
    w("")
    rows = []
    for t in MAIN_TAGS:
        sm = rr38["summary"][t]
        for k in sm["r38_1_cells"]:
            c = sm["cells"][k]
            rows.append([TASK[t], key_label(k) + (" (교정 분할 전체)" if c.get("is_full_split") else ""),
                         c["total_calibration_shots"],
                         summ_mci(c["test_cov"]), f3(c["deployed_fraction"]),
                         f"{c['n_seeds_all_redraws_deployed']}/{sm['n_seeds']}", mci(c["difference_vs_full_b256"])])
    L.extend(table(["과제", "칸", "총 보정 샷", "시험 커버리지", "배포 비율", "모든 재추첨 배포 시드", "기준값 (나)와의 차"], rows))
    w("")
    w("- R38-2(최소 총 보정 샷, 규칙의 값은 문턱 0.95):")
    w("")
    rows = []
    for t in MAIN_TAGS:
        for thr, x in rr38["summary"][t]["r38_2"].items():
            rows.append([TASK[t], thr + (" (규칙)" if float(thr) == 0.95 else ""), "없음" if x["none"] else key_label(x["cell"]),
                         "" if x["none"] else x["total_calibration_shots"],
                         key_label(x["smallest_cell_meeting_ii_only"]) if x["smallest_cell_meeting_ii_only"] else ""])
    L.extend(table(["과제", "문턱", "칸", "총 보정 샷", "조건 (ii)만 만족하는 가장 작은 칸"], rows))
    w("")
    w("- R38-3(공유 기록, n 전체, R = 1024와 저장된 fs_d54의 같은 시드 시험 커버리지 차이):")
    w("")
    rows = []
    for t in MAIN_TAGS:
        cm = rr38["summary"][t]["shared_vs_stored_fs_d54"]
        ch = cm["check_b256"]
        rows.append([TASK[t], mci(cm[RULE_B]["all_seeds"]), cm[RULE_B]["n_seeds_configuration_changed"],
                     "예" if ch["abs_mean_at_most_0.005"] else "아니오",
                     {True: "예", False: "아니오", None: "구간 없음"}[ch["interval_contains_0"]]])
    L.extend(table(["과제", "B = 256 차이", "구성이 바뀐 시드", "평균 절댓값 0.005 이하", "구간이 0 포함"], rows))
    w("")
    w("- 새 시드 태그 둘의 값은 규칙에 넣지 않고 표 F에 싣는다.")
    w("")


def sentences(tv: dict, rr37: dict, rr38: dict, w, L: list) -> None:
    w("## 2. 본문 후보 문장의 값")
    w("")
    T1 = tv["T1"]
    apart = ("; 0 아래인 과제 " + task_list(T1["tasks_below"]) + "는 따로 적는다") if T1["tasks_below"] else ""
    w(f"- T1: Bonferroni 대비 a ~ b = {rng_text(T1['a_b'])}, Holm 대비 c ~ d = {rng_text(T1['c_d'])}, 그래프 절차와의 차 "
      f"절댓값의 최댓값 {f4(T1['e_raw'])} (둘째 자리로 올리면 {T1['e']:.2f}). 문구: \"{T1['wording']}\"{apart}.")
    w("")
    rows = [[TASK[t], mci(T1["vs_bonf"][t]), mci(T1["vs_holm"][t]), mci(T1["vs_sgt"][t])] for t in MAIN_TAGS]
    L.extend(table(["과제", "fs_d54 − bonf_d1080", "fs_d54 − holm_d3", "sgt_d3 − fs_d54"], rows))
    w("")
    T2 = tv["T2"]
    w(f"- T2: 교정 분할 절반에서 맞춘 Pareto 순서 f ~ g = {rng_text(T2['f_g'])}, 개발 분할에서 맞춘 Pareto 순서 h ~ i = "
      f"{rng_text(T2['h_i'])}, 가중 폴백 w = 0.5 j ~ k = {rng_text(T2['j_k'])} (모두 같은 수준의 fs_d54 대비, B = 256).")
    w("")
    rows = [[TASK[t], mci(T2["pareto_half"][t]), mci(T2["pareto_dev"][t]), mci(T2["fallback_w05"][t])] for t in MAIN_TAGS]
    L.extend(table(["과제", "pt_split0.5_d3 − fs_d54", "pt_dev_d3 − fs_d54", "fb_w0.5_d3 − fs_d54"], rows))
    w("")
    T3 = tv["T3"]
    dep = ", ".join(TASK[t] + " " + str(T3["deployed"][t]) + "/" + str(T3["n_seeds"][t]) for t in MAIN_TAGS)
    w(f"- T3: 클래스별 균등 폴백의 B = 256 배포 시드 {dep}. " +
      ("R36-3이 성립하여 본문 후보다." if T3["main_body_candidate"] else "R36-3이 성립하지 않아 보충자료의 문장으로 둔다."))
    T4 = rr37["T4"]
    if T4["write"]:
        charge = ("χ = 64 절을 쓴다" if T4["charge_clause"] else
                  "χ = 64 칸이 조건을 채우지 못해 그 절을 빼고 값은 표에만 둔다")
        lad = T4["ladders"]
        lad_word = "\"two- and three-stage ladders\"로 쓴다" if lad["majority_short"] else "\"staged ladders\"로 쓴다"
        w(f"- T4: 대상 과제 {T4['scope']}. a ~ b = {rng_text(T4['a_b'])} ({key_label(T4['quote_cell'])}), c ~ d = "
          f"{rng_text(T4['c_d'])} ({key_label(T4['charge_cell'])}, {charge}), e = {T4['e']:.2f} "
          f"({key_label(T4['main_target_cell'])}의 g1 평균 절댓값의 최댓값 "
          f"{f4(T4['e_raw'])}을 둘째 자리로 올린 값). 두 인용 칸에서 전체 격자가 사다리를 배포한 {lad['n']}건 가운데 L3, L2, L2lo가 "
          f"{lad['short']}건이므로 {lad_word}. T4에는 정책군 한정 구절을 넣고, 표 D의 설명에 세 목표의 동시 보장을 주장하지 않는다는 "
          f"문장을 넣는다.")
        if len(T4["tasks_used"]) < 3:
            l3 = T4["ladders_three_tasks"]
            w(f"  - 세 과제 기준 값(대상 과제가 셋이 아닐 때 함께 적는다): e의 원값 {f4(T4['e_raw_three_tasks'])} (올림 "
              f"{T4['e_three_tasks']:.2f}), 사다리 배포 {l3['n']}건 가운데 L3, L2, L2lo {l3['short']}건.")
    else:
        w("- T4: R37-5의 조건을 채우는 과제가 없어 T4를 쓰지 않고 표 D만 싣는다.")
    T5 = rr38["T5"]
    parts = []
    for t, v in T5["values"].items():
        parts.append(f"{TASK[t]} x = {f4(v['x'])} (배포 비율 {f3(v['deployed_fraction'])}, 모든 재추첨 배포 시드 "
                     f"{v['all_redraws_deployed_seeds']}/{v['n_seeds']}), 표 II 저장값 {f4(v['x_stored'])} (배포 시드 "
                     f"{v['x_stored_deployed_seeds']}의 평균), 공유 기록 전체 값 {f4(v['x_shared_full'])}")
    tail = ("세 과제 모두 모든 시드가 모든 재추첨에서 배포되었다." if T5["every_task_all_seeds_deployed"] else
            "모든 재추첨에서 배포된 시드가 20개가 아닌 과제가 있어, 문장에 배포 비율을 함께 적거나 문장을 보충자료에만 둔다(사용자 결정).")
    w(f"- T5: 인용 칸 ({key_label(T5['cell'])}). " + "; ".join(parts) + ". " + tail)
    w("")


def tables_a_to_c(data: dict, w, L: list) -> None:
    B5 = [str(b) for b in S36.BUDGETS]
    w("### 표 A. 다중 검정 절차 비교(전체 목표 인증)")
    w("")
    w("칸의 값: 시험 커버리지의 시드 평균(배포가 없는 시드는 0) / 배포 시드 수. 계산한 절차를 모두 싣는다(Holm, 그래프 절차, Pareto "
      "순서는 저장된 S33의 값).")
    w("")
    for t in ALL_TAGS:
        sm = data[("s36", t)]["summary"]
        ov, s33 = sm["overall"], sm["stored_s33"]
        for lv, lvl_name in (("d3", "δ/3"), ("d", "δ")):
            rows = []
            for nm in (S36.LEVELS[lv]["fs"], S36.LEVELS[lv]["bonf"]):
                bb = ov["references"][nm]["by_budget"]
                rows.append([nm] + [f4(bb[b]["test_cov_all_seeds_undeployed_as_0"]["mean"]) + " / " + str(bb[b]["deployed_seeds"])
                                    for b in B5])
            for nm in [n for n in s33 if n.endswith("_" + lv)]:
                bb = s33[nm]["by_budget"]
                rows.append([nm] + [f4(bb[b]["mean_test_cov_all_seeds"]) + " / " + str(bb[b]["deployed_seeds"]) for b in B5])
            for wgt in S36.WEIGHTS:
                nm = S36.proc_name(wgt, lv)
                bb = ov["procedures"][nm]["by_budget"]
                rows.append([nm] + [f4(bb[b]["test_cov_all_seeds_undeployed_as_0"]["mean"]) + " / " + str(bb[b]["deployed_seeds"])
                                    for b in B5])
            w(f"**{TASK[t]}, 가족 수준 {lvl_name}**")
            w("")
            L.extend(table(["절차"] + ["B = " + b for b in B5], rows))
            w("")
    w("### 표 B. 클래스별 인증의 절차 비교와 봉쇄 진단")
    w("")
    w("칸의 값: 시험 커버리지의 시드 평균(배포가 없는 시드는 0) / 배포 시드 수 / 두 클래스 위험이 모두 목표 이하인 배포 수.")
    w("")
    for t in ALL_TAGS:
        cw = data[("s36", t)]["summary"]["classwise"]
        rows = []
        for lv in ("d3", "d"):
            for nm in [S36.LEVELS[lv]["fs"], S36.LEVELS[lv]["bonf"]] + [S36.proc_name(x, lv) for x in S36.WEIGHTS]:
                bb = (cw["references"][nm] if nm in cw["references"] else cw["procedures"][nm])["by_budget"]
                rows.append([nm] + [f4(bb[b]["test_cov_all_seeds_undeployed_as_0"]["mean"]) + " / " + str(bb[b]["deployed_seeds"])
                                    + " / " + str(bb[b]["n_both_class_risks_at_or_below_target"]) for b in ("256", "1024")])
        w(f"**{TASK[t]}**")
        w("")
        L.extend(table(["절차", "B = 256", "B = 1024"], rows))
        w("")
        rows = []
        for st, st_name in (("overall", "전체 목표"), ("classwise", "클래스별")):
            for lv in ("d3", "d"):
                bk = data[("s36", t)]["summary"][st]["blocking"][lv]
                rows.append([st_name, lv] + [f4(bk[k]["mean"]) for k in ("n_chains_head_not_rejected", "n_chains_blocked",
                                                                         "n_configs_bonf_not_fs", "n_configs_fs_not_w0")]
                            + [bk["n_seeds_with_blocked_chain"]])
        L.extend(table(["설정", "수준", "머리 기각 실패 사슬(평균)", "봉쇄 사슬(평균)", "bonf만 기각한 구성(평균)",
                        "fs만 기각한 구성(평균)", "봉쇄 사슬이 있는 시드"], rows))
        w("")
    w("### 표 C. 폴백형 절차의 족별 오류율 확인")
    w("")
    w("합성 자료(반복 20,000, 가족 수준 δ/3):")
    w("")
    rows = []
    for c in data[("syn", None)]["cells"].values():
        f = c["first"]
        rows.append([c["scenario"], f"{c['w']:g}", f"{f['exact']:.5f}", f"{f['frequency']:.5f}",
                     "없음" if f["z"] is None else _signed(f"{f['z']:.2f}"), f"{f['cp_lower']:.5f}", "통과" if c["pass"] else "불통과",
                     "둘째 키로 다시 계산" if c["retry"] is not None else ""])
    L.extend(table(["시나리오", "w", "정확한 값", "경험 빈도", "z", "CP 하한", "판정", "비고"], rows))
    w("")
    w("단위 모집단(반복 10,000, 시드 20개):")
    w("")
    rows = []
    for t in MAIN_TAGS:
        for nm, blk in data[("pop", t)]["summary"]["procedures"].items():
            rows.append([TASK[t], nm, f"{blk['mean_fwer_frequency']:.5f}", f"{blk['max_fwer_frequency']:.5f}",
                         f"{blk['max_cp_lower_r36_5']:.5f}",
                         ("표시된 시드 " + str(blk["n_seeds_flagged"])) if "n_seeds_flagged" in blk else ""])
    L.extend(table(["과제", "절차", "족별 오류 빈도 평균", "최댓값", "CP 하한 최댓값", "양성 대조"], rows))
    w("")


def tables_d_to_f(rr37: dict, rr38: dict, w, L: list) -> None:
    w("### 표 D. 목표 수준 구간 지도")
    w("")
    w("g1 = 전체 격자(δ/135) − 고정 예산만(δ/99), g1B = 전체 격자 − 예산에 맞춘 고정 예산, g2 = 전체 격자 − 같은 인증 집합의 고정 "
      "예산, g3 = 전체 격자 − 같은 인증 집합의 고정 예산과 L5. 시험 커버리지 차이의 시드 평균(배포가 없는 시드는 0)과 95% t 구간. "
      "보장은 목표마다 따로 성립하며 세 목표의 동시 보장은 주장하지 않는다. 이득은 수락한 입력마다 샷 충실성을 요구하는 정책군 안의 "
      "값이다. 전체 배포 열은 배포 수 / 시험 위험이 목표 이하인 배포 수 / 시험 비용이 B 이하인 배포 수다.")
    w("")
    for t in ALL_TAGS:
        rows = []
        for k, c in rr37["cells"][t].items():
            la = c["ladder_deployments_all"]
            kinds = ", ".join(nm + " " + str(la["by_kind"][nm]) for nm in S37.LADDER_NAMES)
            ca = c["coverage"]["all"]
            rows.append([key_label(k), mci(c["g1"]["all_seeds"]), mci(c["g1B"]["all_seeds"]), mci(c["g2"]["all_seeds"]),
                         f4(c["g3"]["all_seeds"]["mean"]), f"{la['n']} ({kinds})",
                         f"{ca['n_deployed']} / {ca['n_test_risk_at_or_below_target']} / {ca['n_test_cost_at_or_below_B']}",
                         c["n_AA"]["d"], "표시" if c["gate_grid_edge_flag"] else ""])
        w(f"**{TASK[t]}**")
        w("")
        L.extend(table(["칸", "g1", "g1B", "g2", "g3 평균", "사다리 배포", "전체 배포", "n_AA(δ)", "격자 끝"], rows))
        w("")
    w("### 표 E. 전부 답하는 정책의 참조 값")
    w("")
    w("n_AA: M ≤ B인 예산 가운데 혼자 검정(수준 δ, δ/3) 또는 11개 예산의 Bonferroni(δ/33)로 인증되는 것이 있는 시드 수. 시험 "
      "오류율은 M ≤ B 가운데 가장 큰 M의 값이다(χ와 무관하므로 χ = 0의 칸만 싣는다).")
    w("")
    for t in ALL_TAGS:
        rows = []
        for c in rr37["cells"][t].values():
            if c["chi"] != 0:
                continue
            aa = c["all_answer_test"]
            rows.append([f"ρ = {c['rho']:.1f}, B = {c['B']}", c["n_AA"]["d"], c["n_AA"]["d3"], c["n_AA"]["bonf_d33"], aa["M"],
                         summ_mci(aa["error"]), aa["n_at_or_below_target"]])
        w(f"**{TASK[t]}**")
        w("")
        L.extend(table(["칸", "n_AA(δ)", "n_AA(δ/3)", "n_AA(δ/33)", "시험 M", "시험 오류율", "목표 이하 시드"], rows))
        w("")
    w("### 표 F. 보정 샷 예산 곡선")
    w("")
    w("공유 기록(입력마다 기록 하나를 모든 정책이 읽는다), 칸의 대표 예산 B* = min(R, 256). 시험 커버리지는 시드마다 재추첨 10회의 "
      "평균(배포가 없는 재추첨은 0)을 낸 뒤의 시드 평균과 95% t 구간이다. 목표 α는 개발 분할에서 정한 설계 입력이며 총 보정 샷에 "
      "넣지 않는다. 빈칸은 n이 교정 분할보다 큰 칸이다.")
    w("")
    quote = {tuple(S38.QUOTE_CELL["T5"][:2]): "T5 인용 칸", tuple(S38.QUOTE_CELL["T5_pointer"][:2]): "T5에서 함께 가리키는 칸"}
    for t in ALL_TAGS:
        sm = rr38["summary"][t]
        rows = []
        for c in sm["cells"].values():
            if c.get("empty"):
                if c["B"] == S38.b_star(c["R"]):
                    rows.append([f"n = {c['n']}, R = {c['R']}", "", "빈칸", "", "", "", "", ""])
                continue
            if not c["is_b_star"]:
                continue
            marks = []
            if c.get("same_as_full"):
                marks.append("교정 분할 전체")
            if c["n"] != "full" and (int(c["n"]), c["R"]) in quote:
                marks.append(quote[(int(c["n"]), c["R"])])
            nm = f"n = {c['n']}, R = {c['R']}" + (" (" + ", ".join(marks) + ")" if marks else "")
            rows.append([nm, c["total_calibration_shots"], summ_mci(c["test_cov"]), f3(c["deployed_fraction"]),
                         f"{c['n_seeds_all_redraws_deployed']}/{sm['n_seeds']}", mci(c["difference_vs_full_b256"]),
                         f4(c["references"]["bonf"]["test_cov"]["mean"]), f4(c["references"]["fb0"]["test_cov"]["mean"])])
        w(f"**{TASK[t]}** (기준값 (나) = n 전체, R = 1024, B = 256의 값 {f4(sm['reference_b']['summary']['mean'])})")
        w("")
        L.extend(table(["칸 (B*)", "총 보정 샷", "시험 커버리지", "배포 비율", "모든 재추첨 배포 시드", "(나)와의 차",
                        "Bonferroni 참조", "균등 폴백 참조"], rows))
        w("")


# ------------------------------------------------------------------------------------- driver
def build_parser():
    ap = argparse.ArgumentParser(description="S36 to S38 evidence document generator")
    ap.add_argument("--results-dir", default=str(RESULTS))
    ap.add_argument("--out", default=str(DEFAULT_OUT), help="the document (created exclusively, never overwritten)")
    return ap


def main(argv=None):
    a = build_parser().parse_args(argv)
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"REFUSED: {out} already exists")
    S36.check_plan()
    data, paths = load_inputs(Path(a.results_dir))
    text = build(data, paths, S17.sha256_file(Path(__file__)))
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        with open(out, "x", encoding="utf-8") as f:
            f.write(text)
    except FileExistsError:
        raise SystemExit(f"REFUSED: {out} already exists")
    print(f"wrote {out} ({len(text)} characters)")
    return text


if __name__ == "__main__":
    main()
