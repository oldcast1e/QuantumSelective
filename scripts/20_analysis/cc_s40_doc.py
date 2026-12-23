# -*- coding: utf-8 -*-
"""S40 evidence document from the four summaries (plan docs/03_protocols/06_audit_response_plan_v18c.md section 2).

Reads results/cc_s40_device_noise_<T>.json for T in sb_ts_dn1, sb_ts_dn3, mg_ts_dn1, mg_ts_dn3 (written by
run_s40_chain.py) and the schedule sensitivity results/cc_s40_schedule_sensitivity_sb_ts_seed0_k1.json (written by
cc_s40_schedule_sensitivity.py), and writes docs/02_evidence/53_s40_device_noise_results_v01.md (exclusive create). Refuses
when any input is missing. Every number comes from these files; the reading sentences follow the fixed wording of the
plan's reading rules N1 to N3 literally; N4, S32 and the schedule sensitivity are tables of descriptive values. All
combinations of two scales, two tasks and two targets are shown; none is selected.

One case the plan's wording does not cover is refused instead of being worded: an N3 interval above 0 with fewer than
15 positive seeds (the rule's "그 밖에는 '구간이 0을 포함한다'" would then state something false about the interval).

Usage (any Python 3.9+):
  python -B scripts/20_analysis/cc_s40_doc.py
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESULTS = Path(os.environ.get("QS_RESULTS_DIR") or (ROOT / "results"))
DOC_DEFAULT = ROOT / "docs" / "02_evidence" / "53_s40_device_noise_results_v01.md"
PLAN_REL = "docs/03_protocols/06_audit_response_plan_v18c.md"
PLAN_SHA256 = "8244c70a33f938eae0642c513a27ba9766dc91f7dc75998de3590236a1e8fefb"
TAGS = (("sb_ts_dn1", "sb_ts", 1), ("sb_ts_dn3", "sb_ts", 3), ("mg_ts_dn1", "mg_ts", 1), ("mg_ts_dn3", "mg_ts", 3))
SENS_NAME = "cc_s40_schedule_sensitivity_sb_ts_seed0_k1.json"
BUDGETS = ("64", "128", "256", "512", "1024")
TASK_KO = {"sb_ts": "Spambase", "mg_ts": "MAGIC Gamma Telescope"}
N3_MIN_POSITIVE = 15
N2_MIN_PAIRS = 10


def sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def f4(x, signed=False) -> str:
    if x is None:
        return "없음"
    return f"{x:+.4f}" if signed else f"{x:.4f}"


def f1(x) -> str:
    return "없음" if x is None else f"{x:.1f}"


def ci(c, signed=False) -> str:
    if not c:
        return "없음"
    return f"[{f4(c[0], signed)}, {f4(c[1], signed)}]"


def seeds_txt(xs) -> str:
    return ", ".join(str(x) for x in xs) if xs else "없음"


# ------------------------------------------------------------------------------------- reading sentences
def n1_sentence(n: int, a: int, b: int) -> str:
    return f"{n}개 시드 가운데 {a}개에서 배포, 목표 초과 {b}개"


def n1_undeployed_lines(blk: dict) -> list:
    """Undeployed seeds of one procedure block (fs_d54): seeds without any certified configuration once, and the
    budgets where certified configurations exist but none fits the budget."""
    lines, seen = [], set()
    for B in BUDGETS:
        for u in blk["by_budget"][B]["undeployed"]:
            stop = ""
            if "chains_stopped_at_first_node" in u:
                stop = (f" {u['n_chains']}개 사슬 가운데 첫 마디에서 멈춘 사슬 {u['chains_stopped_at_first_node']}개"
                        f"(수락 수가 0인 사슬 {u['stopped_accept_count_zero']}개, p값이 수준보다 큰 사슬 "
                        f"{u['stopped_p_above_level']}개).")
            if u["reason"] == "no_certified_configuration":
                if u["seed"] in seen:
                    continue
                seen.add(u["seed"])
                lines.append(f"- 시드 {u['seed']}: 인증된 구성 없음.{stop}")
            else:
                lines.append(f"- 시드 {u['seed']}, B = {B}: 그 예산 안에 인증된 구성 없음.{stop}")
    return lines


def n2_sentence(tag: str, blk: dict) -> str:
    n, ex = blk["n_pairs"], blk["excluded_counts"]
    r = blk["r"]
    head = (f"`{tag}`: 짝 {n}개(빠진 시드: 사다리가 인증되지 않은 시드 {ex['ladder_not_certified']}개, "
            f"M = 4096까지 같은 커버리지에 닿지 못한 시드 {ex['not_reached_at_m_cap']}개)")
    side = blk["interval_side_vs_1"]
    if n == 0:
        return head + ". 짝이 없어 값이 없다."
    if side == "n_below_10_value_only":
        return head + f". 짝 수가 {N2_MIN_PAIRS} 미만이라 구간 없이 값만 싣는다: 평균 {f4(r['mean'])}."
    phrase = {"upper_below_1": "잡음 모형 아래에서도 사다리의 평균 샷이 더 적다",
              "lower_above_1": "잡음 모형 아래에서는 고정 예산의 샷이 더 적다",
              "contains_1": "구간이 1을 포함한다"}.get(side)
    if phrase is None:
        raise SystemExit(f"STOP: N2 of {tag}: interval side {side!r} has no wording in the plan")
    return head + f", 평균 {f4(r['mean'])}, 95% t 구간 {ci(r['ci95_t'])}. {phrase}."


def n3_sentence(tag: str, blk: dict) -> str:
    ts = blk["test_selected"]
    side = blk["interval_side_vs_0"]
    npos, n = blk["n_positive_test_selected"], blk["denominator"]
    if side == "above_0" and npos >= N3_MIN_POSITIVE:
        phrase = "이득이 있다"
    elif side == "below_0":
        phrase = "고정 예산 쪽이 낫다"
    elif side == "contains_0":
        phrase = "구간이 0을 포함한다"
    else:
        raise SystemExit(f"STOP (no document written): N3 of {tag}: interval {ts.get('ci95_t')} side {side!r} with "
                         f"{npos} positive seeds; the plan's wording has no branch for an interval above 0 with fewer than "
                         f"{N3_MIN_POSITIVE} positive seeds (nor for a missing interval). The chair decides the sentence.")
    und = blk["undefined_seeds"]
    und_txt = (f"g_match가 정의되지 않는 시드 {len(und)}개(사유: {blk['undefined_reason']}, 시드 {seeds_txt(und)})"
               if und else "g_match가 정의되지 않는 시드 0개")
    return (f"`{tag}`: g_match(test_selected) 평균 {f4(ts['mean'], True)}, 95% t 구간 {ci(ts['ci95_t'], True)}, "
            f"양수 시드 {npos}/{n}, {und_txt}. {phrase}.")


# ------------------------------------------------------------------------------------- document
def load_inputs(a) -> tuple:
    if a.summary_files:
        paths = [Path(p) for p in a.summary_files]
        if len(paths) != 4:
            raise SystemExit("REFUSED: --summary-files takes exactly four files")
    else:
        paths = [Path(a.results_dir) / f"cc_s40_device_noise_{t}.json" for t, _b, _k in TAGS]
    sens_path = Path(a.sensitivity) if a.sensitivity else Path(a.results_dir) / SENS_NAME
    missing = [str(p) for p in paths + [sens_path] if not p.exists()]
    if missing:
        raise SystemExit("REFUSED: input missing:\n  " + "\n  ".join(missing))
    blobs = [json.loads(p.read_text(encoding="utf-8")) for p in paths]
    combos = {}
    for p, b in zip(paths, blobs):
        if b.get("schema") != "s40-device-noise-summary-v1":
            raise SystemExit(f"REFUSED: {p.name} is not an S40 summary")
        if b["config"].get("plan_sha256") != PLAN_SHA256:
            raise SystemExit(f"REFUSED: {p.name} was made under another plan file")
        combos[(b["config"]["base_tag"], b["config"]["noise_scale_k"])] = (p, b)
    want = {(bt, k) for _t, bt, k in TAGS}
    if set(combos) != want:
        raise SystemExit(f"REFUSED: the summaries cover {sorted(combos, key=str)}, expected {sorted(want)}")
    if not a.summary_files:
        for t, bt, k in TAGS:
            if combos[(bt, k)][1]["config"]["tag"] != t:
                raise SystemExit(f"REFUSED: cc_s40_device_noise_{t}.json carries tag {combos[(bt, k)][1]['config']['tag']}")
    thr = {b["config"]["low_margin_threshold"] for _p, b in combos.values()}
    if len(thr) != 1:
        raise SystemExit(f"REFUSED: the summaries use different low-margin thresholds {sorted(thr)}")
    ordered = [combos[(bt, k)] for _t, bt, k in TAGS]
    sens = json.loads(sens_path.read_text(encoding="utf-8"))
    if sens.get("schema") != "s40-schedule-sensitivity-v1":
        raise SystemExit(f"REFUSED: {sens_path.name} is not the S40 schedule sensitivity")
    return ordered, (sens_path, sens), thr.pop()


def render(ordered: list, sens_in: tuple, thr: float, created: str, script_sha: str) -> str:
    sens_path, sens = sens_in
    L = []
    w = L.append
    nm = ordered[0][1]["config"]["noise_model"]
    w("# S40 장치 잡음 모형 시뮬레이션 결과 v01")
    w("")
    w(f"생성 {created}. 생성 스크립트 `scripts/20_analysis/cc_s40_doc.py`(SHA-256 `{script_sha}`). 계획 "
      f"`{PLAN_REL}` 2절(SHA-256 `{PLAN_SHA256}`). 이 문서의 모든 수는 아래 입력 파일에서 옮겼다.")
    w("")
    w("## 입력 파일")
    w("")
    w("| 파일 | SHA-256 |")
    w("| --- | --- |")
    for p, _b in ordered:
        w(f"| `{p.name}` | `{sha256_file(p)}` |")
    w(f"| `{sens_path.name}` | `{sha256_file(sens_path)}` |")
    w("")
    w("## 잡음 모형과 목표")
    w("")
    w(f"잡음 모형의 이름은 \"{nm['name']}\"이고 구성은 {', '.join(nm['components'])}이다. "
      f"{', '.join(nm['not_included'])}는 들어 있지 않다. 대기 구간의 일정은 가정에 따라 {nm['schedule_assumption']}이다. "
      "배율 k = 1은 스냅숏의 보고값이고, k = 3은 같은 구조에서 오류를 세 배로 키운 조건이며 다른 장치의 모형으로 읽지 않는다. "
      "아래 값은 모두 이 모형 아래의 모의 값이다.")
    w("")
    w("주 목표의 α는 잡음 모형 아래 개발 분할 오류율의 0.8배다(`A1.alpha_from_dev`를 새 덤프에 적용). 보조 목표의 α는 원고의 "
      "α(주 태그 `sb_ts`, `mg_ts`의 같은 시드 저장값)이며, 실행기가 `A1.alpha_from_dev`를 실행 중에만 바꿔 끼워 A1, S8, S32만 "
      "계산했다. 보조 목표 폴더의 A1, S8, S32 산출에는 `alpha_scale` 0.8과 \"0.8 x dev error\"라는 설명이 그대로 남아 있으며, "
      "실제로 쓴 α는 같은 폴더의 `cc_s40_injected_alpha_<태그>.json`에 있다. N2와 N3은 주 목표의 값이다.")
    w("")
    w("S32의 산출에는 주 태그가 아닌 태그에 붙는 `config.role` 문구가 적혀 있다. S40에서 S32의 값은 이 잡음 모형 아래의 배포 예산 "
      "인증 기술 값이다.")
    w("")
    w("| 태그 | 과제 | 배율 k | 짝 계산의 잡음 없는 태그 |")
    w("| --- | --- | --- | --- |")
    for p, b in ordered:
        c = b["config"]
        w(f"| `{c['tag']}` | {TASK_KO[c['base_tag']]} | {c['noise_scale_k']} | `{c['base_tag']}` |")
    w("")

    # ---- N1
    w("## N1 유효성(`fs_d54`)")
    w("")
    for target, label in (("main", "주 목표"), ("aux", "보조 목표")):
        w(f"### {label}")
        w("")
        w("칸의 값은 \"배포 시드 수 / 시드 수, 목표 초과 시드 수\"다. 잡음 없는 값은 원고의 α에서 계산한 저장 결과다.")
        w("")
        w("| 행 | " + " | ".join(f"B = {B}" for B in BUDGETS) + " |")
        w("| --- | " + " | ".join("---" for _ in BUDGETS) + " |")
        done_base = set()
        for p, b in ordered:
            c = b["config"]
            blk = b["N1"][target]["fs_d54"]["by_budget"]
            w(f"| `{c['tag']}` | " + " | ".join(f"{blk[B]['deployed']}/{blk[B]['n_seeds']}, {blk[B]['test_risk_above_alpha']}"
                                              for B in BUDGETS) + " |")
        for p, b in ordered:
            c = b["config"]
            if c["base_tag"] in done_base:
                continue
            done_base.add(c["base_tag"])
            blk = b["N1"]["base"]["fs_d54"]["by_budget"]
            w(f"| 잡음 없음 `{c['base_tag']}` | " + " | ".join(
                f"{blk[B]['deployed']}/{blk[B]['n_seeds']}, {blk[B]['test_risk_above_alpha']}" for B in BUDGETS) + " |")
        w("")
        if target == "main":
            for p, b in ordered:
                c = b["config"]
                w(f"`{c['tag']}`의 판독 문장(잡음 없는 `{c['base_tag']}`의 값을 괄호에 나란히 적는다):")
                w("")
                nb, bb = b["N1"]["main"]["fs_d54"]["by_budget"], b["N1"]["base"]["fs_d54"]["by_budget"]
                for B in BUDGETS:
                    w(f"- B = {B}: {n1_sentence(nb[B]['n_seeds'], nb[B]['deployed'], nb[B]['test_risk_above_alpha'])} "
                      f"(잡음 없는 값: {n1_sentence(bb[B]['n_seeds'], bb[B]['deployed'], bb[B]['test_risk_above_alpha'])}).")
                w("")
        for p, b in ordered:
            c = b["config"]
            lines = n1_undeployed_lines(b["N1"][target]["fs_d54"])
            w(f"`{c['tag']}` {label}의 배포가 없는 시드: " + ("없음." if not lines else ""))
            if lines:
                w("")
                L.extend(lines)
            w("")
        bases = {}
        for p, b in ordered:
            bases.setdefault(b["config"]["base_tag"], b)
        for bt, b in bases.items():
            lines = n1_undeployed_lines(b["N1"]["base"]["fs_d54"])
            w(f"잡음 없는 `{bt}`의 배포가 없는 시드: " + ("없음." if not lines else ""))
            if lines:
                w("")
                L.extend(lines)
            w("")
    w("### `bonf_d360`(기술 값)")
    w("")
    w("| 행 | " + " | ".join(f"B = {B}" for B in BUDGETS) + " |")
    w("| --- | " + " | ".join("---" for _ in BUDGETS) + " |")
    for target, label in (("main", "주 목표"), ("aux", "보조 목표")):
        for p, b in ordered:
            blk = b["N1"][target]["bonf_d360"]["by_budget"]
            w(f"| `{b['config']['tag']}` {label} | " + " | ".join(
                f"{blk[B]['deployed']}/{blk[B]['n_seeds']}, {blk[B]['test_risk_above_alpha']}" for B in BUDGETS) + " |")
    done = set()
    for p, b in ordered:
        bt = b["config"]["base_tag"]
        if bt in done:
            continue
        done.add(bt)
        blk = b["N1"]["base"]["bonf_d360"]["by_budget"]
        w(f"| 잡음 없음 `{bt}` | " + " | ".join(
            f"{blk[B]['deployed']}/{blk[B]['n_seeds']}, {blk[B]['test_risk_above_alpha']}" for B in BUDGETS) + " |")
    w("")

    # ---- N2
    w("## N2 같은 커버리지의 샷 비(주 목표)")
    w("")
    w("시드별 비 r는 사다리의 기대 샷 B를 사다리의 정확한 커버리지에 처음 닿는 고정 샷 M_eq로 나눈 값이다(S18). 짝은 사다리가 "
      "인증되고(A2와 S11) S18의 훑기에서 M = 4096 안에 닿은 시드이며, 평균과 95% t 구간은 이 짝만으로 다시 계산했다. S18 태그 "
      "요약(닿지 못한 시드를 M_eq = 4096으로 넣은 값)과 평균의 비(평균 B / 평균 M_eq)는 기술 값으로 표에만 싣는다.")
    w("")
    for p, b in ordered:
        w(f"- {n2_sentence(b['config']['tag'], b['N2']['main'])}")
    w("")
    w("| 행 | 짝 n | 평균 r | 95% t 구간 | 평균의 비 | S18 태그 요약 평균 r | S18 태그 요약 구간 | S18 산출 |")
    w("| --- | --- | --- | --- | --- | --- | --- | --- |")

    def n2_row(name, blk, src):
        s18 = blk.get("s18_summary_as_written") or {}
        rr = (s18.get("r") or {})
        rom = blk.get("ratio_of_means_descriptive") or {}
        return (f"| {name} | {blk['n_pairs']} | {f4(blk['r']['mean'])} | "
                f"{ci(blk['r']['ci95_t']) if blk['n_pairs'] >= N2_MIN_PAIRS else '구간 없음'} | "
                f"{f4(rom.get('mean_B_over_mean_M_eq'))} | {f4(rr.get('mean'))} | {ci(rr.get('ci95_t'))} | {src} |")
    for p, b in ordered:
        w(n2_row(f"`{b['config']['tag']}`", b["N2"]["main"], f"`{b['N2']['s18_source_file']}`"))
    done = set()
    for p, b in ordered:
        bt = b["config"]["base_tag"]
        if bt not in done:
            done.add(bt)
            w(n2_row(f"잡음 없음 `{bt}`", b["N2"]["base"], f"`cc_s18_equal_coverage_shots_{bt}.json`"))
    w("")
    for p, b in ordered:
        ex = b["N2"]["main"]["excluded"]
        w(f"`{b['config']['tag']}`의 빠진 시드: 사다리 미인증 {seeds_txt(ex['ladder_not_certified'])}; "
          f"M = 4096까지 닿지 못함 {seeds_txt(ex['not_reached_at_m_cap'])}.")
        w("")

    # ---- N3
    w("## N3 맞춘 비용 이득(주 목표)")
    w("")
    w("판독 값은 S20 산출의 `g_match`에서 `test_selected`(시험 분할에서 고른 비교 대상, S11의 저장값과 같고 원고의 g_match)이며 "
      "분모는 20개 시드 전부다. `cal_selected`(교정 분할에서 고른 비교 대상)는 표에 나란히 싣고 판독에는 쓰지 않는다.")
    w("")
    for p, b in ordered:
        w(f"- {n3_sentence(b['config']['tag'], b['N3']['main'])}")
    w("")
    w("| 행 | test_selected 평균 | 구간 | 양수 | cal_selected 평균 | 구간 | 양수 | 사다리 미인증 시드(정의상 값) |")
    w("| --- | --- | --- | --- | --- | --- | --- | --- |")

    def n3_row(name, blk):
        t, c_ = blk["test_selected"], blk["cal_selected"]
        return (f"| {name} | {f4(t['mean'], True)} | {ci(t['ci95_t'], True)} | {t['n_positive']}/{blk['denominator']} | "
                f"{f4(c_['mean'], True)} | {ci(c_['ci95_t'], True)} | {c_['n_positive']}/{blk['denominator']} | "
                f"{seeds_txt(blk['ladder_not_certified_seeds_value_by_definition'])} |")
    for p, b in ordered:
        w(n3_row(f"`{b['config']['tag']}`", b["N3"]["main"]))
    done = set()
    for p, b in ordered:
        bt = b["config"]["base_tag"]
        if bt not in done:
            done.add(bt)
            w(n3_row(f"잡음 없음 `{bt}`", b["N3"]["base"]))
    w("")

    # ---- N4
    w("## N4 잡음 없는 값과의 같은 시드 짝 차이(기술 값)")
    w("")
    w("차이는 잡음 모형의 값에서 잡음 없는 값을 뺀 것이다. 짝은 두 값이 모두 정의된 같은 시드이고 구간은 차이의 95% t 구간이다. "
      "커버리지와 평균 샷은 세 출처를 모두 싣는다: S8 `fs_d54` 배포(예산별 시험 커버리지와 시험 평균 샷), A2와 S11의 사다리 "
      "인증 구성(시험 커버리지와 시험 평균 샷), S18이 쓰는 S7의 정확한 사다리 값(c_lad와 기대 샷 B). 전체 커버리지 오류율은 "
      f"모든 입력을 받아들일 때의 오류율이고, 저마진 입력 비율은 |2 p1 - 1| < {thr}인 입력의 비율이다.")
    w("")
    for p, b in ordered:
        n4 = b["N4"]
        w(f"### `{b['config']['tag']}`")
        w("")
        w("| 값 | 짝 n | 잡음 없음 평균 | 잡음 모형 평균 | 차이 평균 | 차이 구간 |")
        w("| --- | --- | --- | --- | --- | --- |")

        def row(name, blk):
            d = blk["difference_new_minus_base"]
            w(f"| {name} | {blk['n_pairs']} | {f4(blk['base'].get('mean'))} | {f4(blk['new'].get('mean'))} | "
              f"{f4(d.get('mean'), True)} | {ci(d.get('ci95_t'), True)} |")
        for target, key, label in (("main", "fs_d54_by_budget", "주 목표"), ("aux", "fs_d54_by_budget_aux", "보조 목표")):
            for B in BUDGETS:
                row(f"`fs_d54` {label} B = {B} 시험 커버리지", n4[key][B]["test_cov"])
                row(f"`fs_d54` {label} B = {B} 시험 평균 샷", n4[key][B]["test_cost"])
        row("사다리(A2, S11) 시험 커버리지", n4["ladder_a2"]["test_cov"])
        row("사다리(A2, S11) 시험 평균 샷", n4["ladder_a2"]["test_shots"])
        row("사다리 정확 커버리지 c_lad(S7)", n4["ladder_exact_s7"]["c_lad"])
        row("사다리 기대 샷 B(S7)", n4["ladder_exact_s7"]["B_expected_shots"])
        for sp, sk in (("dev", "개발"), ("cal", "교정"), ("test", "시험")):
            row(f"전체 커버리지 오류율({sk})", n4["full_coverage_error"][sp])
        for sp, sk in (("dev", "개발"), ("cal", "교정"), ("test", "시험")):
            row(f"저마진 입력 비율({sk})", n4["low_margin_fraction"][sp])
        w("")

    # ---- S32
    w("## S32 배포 예산 인증(기술 값)")
    w("")
    w("칸의 값은 \"배포 시드 수, 사다리 선택 수, 시험 위험이 α 이하인 시드 수, 시험 평균 샷이 B 이하인 시드 수\"다.")
    w("")
    for dB in ("0.01", "0.1"):
        w(f"### δ_B = {dB}")
        w("")
        w("| 행 | " + " | ".join(f"B = {B}" for B in BUDGETS) + " |")
        w("| --- | " + " | ".join("---" for _ in BUDGETS) + " |")

        def s32_row(name, blk):
            kb = blk["summary"]["by_delta_B"][dB]["by_budget"]
            w(f"| {name} | " + " | ".join(
                f"{kb[B]['deployed_seeds']}, {kb[B]['n_ladder']}, {kb[B]['n_test_risk_at_or_below_alpha']}, "
                f"{kb[B]['n_test_mean_shots_at_or_below_B']}" for B in BUDGETS) + " |")
        for target, label in (("main", "주 목표"), ("aux", "보조 목표")):
            for p, b in ordered:
                s32_row(f"`{b['config']['tag']}` {label}", b["S32"][target])
        done = set()
        for p, b in ordered:
            bt = b["config"]["base_tag"]
            if bt not in done:
                done.add(bt)
                s32_row(f"잡음 없음 `{bt}`", b["S32"]["base"])
        w("")

    # ---- schedule sensitivity
    w("## 일정 가정의 민감도(`sb_ts` 시드 0, k = 1, 기술 값)")
    w("")
    chk = sens["checks"]["asap_equals_dump"]
    w(f"같은 변환 회로와 잡음 구성에서 대기 구간의 일정만 ALAP으로 바꿔 계산했다. 다시 계산한 ASAP 확률은 덤프 `{chk['dump']}`와 "
      f"분할별 최대 차이 {max(chk['max_abs_diff_by_split'].values()):.1e} 안에서 같다(허용 {chk['tolerance']:.0e}). 마진은 "
      "2 p1 - 1이고 기울기는 잡음 모형의 마진을 잡음 없는 마진에 원점을 지나는 최소제곱으로 회귀한 값이다.")
    w("")
    w("| 값 | ASAP | ALAP | ALAP - ASAP |")
    w("| --- | --- | --- | --- |")
    d = sens["difference_alap_minus_asap"]
    w(f"| 개발 오류율 | {f4(sens['asap']['dev_error_rate'])} | {f4(sens['alap']['dev_error_rate'])} | "
      f"{f4(d['dev_error_rate'], True)} |")
    for sp, sk in (("cal", "교정"), ("test", "시험")):
        w(f"| {sk} 오류율 | {f4(sens['asap']['error_rate'][sp])} | {f4(sens['alap']['error_rate'][sp])} | "
          f"{f4(d['error_rate'][sp], True)} |")
    for sp, sk in (("dev", "개발"), ("cal", "교정"), ("test", "시험"), ("pooled", "세 분할 합침")):
        w(f"| 마진 회귀 기울기({sk}) | {f4(sens['asap']['margin_slope'][sp])} | {f4(sens['alap']['margin_slope'][sp])} | "
          f"{f4(d['margin_slope'][sp], True)} |")
    w("")
    w(f"잡음 없는 개발 오류율은 {f4(sens['noise_free']['error_rate']['dev'])}이다. 대기 구간 수는 ASAP "
      f"{sens['noise_program']['asap']['n_idle_intervals']}개, ALAP {sens['noise_program']['alap']['n_idle_intervals']}개다.")
    w("")
    return "\n".join(L) + "\n"


def build_parser():
    ap = argparse.ArgumentParser(description="S40 evidence document (plan v18c section 2)")
    ap.add_argument("--results-dir", default=str(RESULTS), help="where the four summaries and the sensitivity file are")
    ap.add_argument("--summary-files", nargs="+", default=None,
                    help="tests: four summary files covering sb_ts/mg_ts x k 1/3 instead of the default names")
    ap.add_argument("--sensitivity", default=None, help=f"schedule sensitivity JSON (default <results-dir>/{SENS_NAME})")
    ap.add_argument("--out", default=str(DOC_DEFAULT), help="document path (never overwritten)")
    return ap


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"REFUSED: {out} already exists")
    ordered, sens, thr = load_inputs(a)
    created = _dt.datetime.now().astimezone().isoformat(timespec="seconds")
    text = render(ordered, sens, thr, created, sha256_file(__file__))
    for bad in ("—", "–", "재현"):
        if bad in text:
            raise SystemExit(f"STOP: the document text contains {bad!r}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "x", encoding="utf-8", newline="\n") as f:
        f.write(text)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
