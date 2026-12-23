# -*- coding: utf-8 -*-
"""Writes docs/02_evidence/52_s39_class_weighted_results_v01.md from the stored S39 results (no analysis value is recomputed).

Plan: docs/03_protocols/06_audit_response_plan_v18b.md sections 2 and 3 (reading rules R1 to R4, missing cases). Every number
in the document is read from results/cc_s39_class_weight_<tag>.json (q12_tsw, sb_tsw, mg_tsw; the tags that exist) and rounded
once; the only arithmetic is minimum and maximum of recorded values, and the balanced accuracy of the accepted inputs
(decision D64, option (na)): per seed and budget 1 - (e_0 + e_1) / 2 with e_y = errors / accepted of class y in the (a) fs_d54
deployment (per_seed[].a and per_seed[].a_main, the stored class counts), paired new - main over the seeds where both models
deployed and both classes have an accepted input in both, summarised with cc_s39_class_weight.paired (the R3 rule). R1 is read
only when all three tags are present, otherwise it is written as "미정". The script stops without writing when a result file
lacks a top-level key, records a plan hash other than the frozen one, or has a regression entry that did not pass. The
document is never overwritten (exclusive create).

Usage:  python scripts/20_analysis/cc_s39_doc.py [--out PATH] [--results-dir DIR]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESULTS = ROOT / "results"
sys.path.insert(0, str(HERE))

import cc_s39_class_weight as S39  # noqa: E402  (paired: S34.paired_summary plus the R3 wording code; not modified)

PLAN_REL = "docs/03_protocols/06_audit_response_plan_v18b.md"
AUDIT_REL = "docs/05_review/39_fable_audit_plan_v18b.md"
PLAN_SHA256 = "750a9c521a7ed5607641fd211909ecb6c727ac73335da21862523aed38d5c0b0"
DEFAULT_OUT = ROOT / "docs" / "02_evidence" / "52_s39_class_weighted_results_v01.md"

TAGS = ["q12_tsw", "sb_tsw", "mg_tsw"]
MAIN = {"q12_tsw": "q12_ts", "sb_tsw": "sb_ts", "mg_tsw": "mg_ts"}
TASK = {"q12_tsw": "Credit Card", "sb_tsw": "Spambase", "mg_tsw": "MAGIC"}
BUDGETS = ["64", "128", "256", "512", "1024"]
LEVELS = ["fs_d54", "fs_d18", "bonf_d1080", "bonf_d360"]
LV = {"fs_d54": "고정 순서 검정, 사슬당 δ/54 (주 절차)", "fs_d18": "고정 순서 검정, 사슬당 δ/18",
      "bonf_d1080": "Bonferroni δ/1080 (표만)", "bonf_d360": "Bonferroni δ/360 (표만)"}
BLOCK = {"a": "(a) 전체 목표 인증 (새 모델 자신의 α)",
         "a_common": "(a) 공통 목표 줄 (주 모델의 α를 새 모델에 적용, 표만)",
         "b": "(b) 클래스별 목표 인증, 임계값 1/2 (새 모델의 α_y)",
         "c": "(c) 같은 목표의 비교 (S34가 주 모델에 쓴 α_y, 임계값 1/2)"}
COUNTER = {"a": "주 모델의 (a)", "a_common": "주 모델의 (a)", "b": "주 모델에 (b)의 경로를 적용한 값", "c": "저장된 S34 (주 모델, 임계값 사전확률)"}
QTY = [("err1", "클래스 1 오류율 (수락된 입력)"), ("err0", "클래스 0 오류율 (수락된 입력)"),
       ("cov1", "클래스 1 커버리지"), ("cov0", "클래스 0 커버리지")]
WORD = {"below": "낮아졌다", "above": "높아졌다", "contains_0": "구간이 0을 포함한다",
        "n_below_10": "방향을 적지 않음 (n < 10)", "no_interval": "구간 없음 (차의 표준편차 0 또는 n < 2)"}
NA = "해당 없음"
NODEP = "배포 없음"

R: dict = {}


# ---------------------------------------------------------------------------------------------- helpers
def sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def need(cond, msg):
    if not cond:
        raise SystemExit("REFUSED: " + msg)


def fx(x, nd=4, none=NA):
    return none if x is None else f"{x:.{nd}f}"


def f4(x, none=NA):
    return fx(x, 4, none)


def ci(c, fmt="{:+.4f}"):
    return "구간 없음" if c is None else "[" + fmt.format(c[0]) + ", " + fmt.format(c[1]) + "]"


def paired_text(p, fmt="{:+.4f}"):
    if p is None or p.get("n", 0) == 0:
        return "짝 없음"
    if p["ci95_t"] is None:
        if p["status"] == "all seeds: difference 0":
            return f"모든 시드에서 차 0 (n = {p['n']})"
        return f"{fmt.format(p['mean'])} (구간 없음, n = {p['n']})"
    return f"{fmt.format(p['mean'])} {ci(p['ci95_t'], fmt)} (n = {p['n']})"


def row(*cells):
    return "| " + " | ".join(str(c) for c in cells) + " |"


def table(header, rows):
    return [row(*header), row(*["---"] * len(header))] + [row(*r) for r in rows]


def hms(ts):
    return ts.replace("T", " ") if ts else NA


def regression_bad(o, path=""):
    bad = []
    if isinstance(o, dict):
        for k, v in o.items():
            p = path + "/" + str(k)
            if isinstance(v, bool):
                if k not in ("applies",) and not v:
                    bad.append(p)
            elif isinstance(v, dict):
                bad += regression_bad(v, p)
    return bad


def present():
    return [t for t in TAGS if t in R]


def cell(t, blk, lv, B):
    return R[t]["summary"]["blocks"][blk][lv][B]


def pooled_rate(pool, y, key="pooled_error_rate_accepted"):
    """Plan 3 (da): no deployment -> "배포 없음"; deployments whose class has no accepted input -> "해당 없음"."""
    if pool["n_deployments"] == 0:
        return NODEP
    return f4(pool["class"][y][key])


def dep_val(x, n_dep):
    """A value defined over the deployed seeds: "배포 없음" when there is none (plan 3 (da))."""
    return NODEP if n_dep == 0 else f4(x)


def listing(v):
    if isinstance(v, (list, tuple)):
        return ", ".join(str(x) for x in v)
    return NA if v is None else str(v)


# ---------------------------------------------------------------------------------------------- inputs
def check_inputs():
    need(sha(ROOT / PLAN_REL) == PLAN_SHA256, "the plan file hash differs from the frozen value")
    for t in present():
        d = R[t]
        for key in ("config", "provenance", "regression", "summary", "per_seed"):
            need(key in d, f"{t}: missing top-level key {key}")
        need(d["provenance"]["plan_sha256"] == PLAN_SHA256, f"{t}: provenance.plan_sha256 differs from the frozen plan hash")
        need(d["config"]["tag"] == t and d["config"]["main_tag"] == MAIN[t], f"{t}: tag fields differ")
        bad = regression_bad(d["regression"])
        need(not bad, f"{t}: regression checks not satisfied: {bad}")
        need(len(d["per_seed"]) == 20, f"{t}: {len(d['per_seed'])} seeds")


# ---------------------------------------------------------------------------------------------- sections
def head():
    plan_sha, audit_sha = sha(ROOT / PLAN_REL), sha(ROOT / AUDIT_REL)
    tags = present()
    date = max(R[t]["provenance"]["created"] for t in tags)[:10]
    done = ", ".join(f"{TASK[t]} (`{t}`)" for t in tags)
    missing = [t for t in TAGS if t not in R]
    status = "세 태그 계산 완료" if not missing else "일부 태그 계산"
    L = ["---", "title: S39 결과 (클래스 가중치 재학습)", "project: QuantumSelective", f"date: {date}", f"status: {status}",
         "tags: [evidence, QuantumSelective, S39, plan-v18b]", "---", "",
         "# S39 결과 (계획 v18b, 클래스 가중치 재학습)", "",
         "계획 [[projects/QuantumSelective/docs/03_protocols/06_audit_response_plan_v18b|v18b]]의 2절 분석을 태그마다 한 번 실행한 기록이다. "
         f"계획 파일은 `{PLAN_REL}`이고 SHA-256은 `{plan_sha}`다(결과 JSON의 `provenance.plan_sha256`과 같다). 감사 문서는 `{AUDIT_REL}`이고 "
         f"SHA-256은 `{audit_sha}`다.", "",
         f"계산한 태그: {done}. 계산하지 않은 태그: {', '.join(f'{TASK[t]} (`{t}`)' for t in missing) if missing else '없음'}. "
         "각 태그는 20개 시드의 학습과 `--verify`, `--merge`가 끝난 뒤에만 분석했다(병합 파일 `results/cc_<tag>.json`이 없으면 실행기가 거부한다).", "",
         "이 문서는 스크립트 `scripts/20_analysis/cc_s39_doc.py`가 결과 JSON(`results/cc_s39_class_weight_<tag>.json`)에서 뽑아 만든 것이며 손으로 "
         "고치지 않는다. 값은 한 번만 반올림했다. 짝 차이는 모두 새 모델에서 대응 값을 뺀 값이고, \"손실과 체크포인트 기준을 함께 바꾼 학습 절차\"의 차이다"
         "(손실만의 효과가 아니다, 계획 1절). 주 모델과 본문의 기존 수치는 이 결과로 바꾸지 않는다(계획 3절).", ""]
    return L


def run_section():
    L = ["## 1. 실행", ""]
    rows = []
    for t in TAGS:
        if t not in R:
            rows.append((TASK[t], f"`{t}`", f"`{MAIN[t]}`", "계산 안 됨", NA, NA, NA, NA))
            continue
        pv = R[t]["provenance"]
        rr = R[t]["regression"]["plan_regressions_main_tags"]
        rows.append((TASK[t], f"`{t}`", f"`{MAIN[t]}`", hms(pv["started"]), hms(pv["created"]), pv["elapsed_sec"], pv["workers"],
                     f"`{rr['record_sha256'][:16]}`"))
    L += table(["과제", "새 태그", "주 태그", "시작", "결과 JSON 생성", "경과(초)", "작업자", "회귀 기록 SHA-256 (앞 16자)"], rows)
    L += ["", "새 태그의 병합 학습 기록(`results/cc_<tag>.json`)에서 옮긴 값이다. 클래스 가중치는 학습 분할의 클래스 1 비율 π로 만든 [1/(1 - π), 1/π]를 합이 2가 되게 "
          "정규화한 두 값이고, 표의 범위는 20개 시드에 걸친 최솟값과 최댓값이다. \"두 기준이 같은 단계\"는 가중 개발 NLL과 가중하지 않은 개발 NLL이 같은 "
          "평가 단계를 고른 시드 수다(계획 1절의 보고 항목).", ""]
    rows = []
    for t in present():
        tr = R[t]["summary"]["training"]
        cw = tr.get("class_weight_by_seed") or {}
        w0 = [v[0] for v in cw.values() if v]
        w1 = [v[1] for v in cw.values() if v]
        rng = (f"클래스 0: {min(w0):.5f}~{max(w0):.5f}, 클래스 1: {min(w1):.5f}~{max(w1):.5f}" if w0 and w1 else NA)
        same = tr.get("n_seeds_same_step_both_criteria")
        rows.append((TASK[t], rng, NA if same is None else f"{same}/20", listing(tr.get("steps")), listing(tr.get("n_qubits")),
                     listing(tr.get("torch_threads"))))
    L += table(["과제", "클래스 가중치 범위", "두 기준이 같은 단계를 고른 시드", "단계", "큐비트", "torch 스레드"], rows)
    L += [""]
    return L


def definitions():
    return ["## 2. 정의 (계획 v18b 2절, 3절, 실행 전 고정)", "",
            "격자(구성 360개, 사슬 18개), 샷 기록 규약(보정 `default_rng(1000 + seed)`, 시험 `default_rng(2000 + seed)`), δ = 0.1, 절차 `fs_d54`(주), "
            "`fs_d18`, `bonf_d1080`, `bonf_d360`, 예산 B ∈ {64, 128, 256, 512, 1024}는 원고와 같다.", "",
            "- (a) 전체 목표 인증: 목표 α = 0.8 × (새 모델의 개발 분할 전체 오류율). A1과 S8을 새 태그에 실행했고, 배포마다 클래스별 수락 수와 오류 수는 "
            "저장된 S8 배포를 `default_rng(2000 + seed)`로 다시 뽑아 셌다(시험 커버리지, 위험, 평균 샷이 저장값과 정확히 같은지 확인).",
            "- (a) 공통 목표 줄: 주 모델의 전체 목표 α를 새 모델에 그대로 적용한 값이다(S13의 공통 목표 방식). 표에만 싣는다.",
            "- (b) 클래스별 목표 인증: α_y = 0.8 × (새 모델의 개발 분할에서 클래스 y 입력 가운데 1{p_1 ≥ 1/2} ≠ y인 비율), 교집합-합집합 p값, "
            "S34 모듈의 함수를 τ = 1/2로 불렀다(`cc_s34_prior_threshold.main`은 쓰지 않았다).",
            "- (c) 같은 목표의 비교: S34가 주 모델에 쓴 시드별 α_y(저장 JSON의 값 그대로)를 새 모델에 임계값 1/2로 적용했다. 대응 값은 저장된 S34다.",
            "- (d) 전체 커버리지의 기술 값: 정확한 확률의 argmax 예측으로 계산한 정확도, 균형 정확도, 클래스별 오류율과 NLL = -mean log max(p_y, 1e-12).", "",
            "\"모든 시드\" 평균은 배포가 없는 시드의 커버리지를 0으로 넣은 값이고 \"배포 시드\" 평균은 배포한 시드만의 값이다. \"합산\"은 배포들의 수락 수와 "
            "오류 수를 시드에 걸쳐 더한 뒤 나눈 값이다. 클래스 커버리지는 수락된 그 클래스 입력 수를 시험 분할의 그 클래스 입력 수로 나눈 값이다. "
            "\"목표 초과\"는 (a)와 공통 목표 줄에서는 전체 시험 위험이 정의되고 목표를 넘은 배포 수, (b)와 (c)에서는 어느 클래스의 시험 위험이 정의되고 그 "
            "클래스의 α_y를 넘은 배포 수다. 짝 차이의 구간은 양쪽 95% t 구간이고, 차의 표준편차가 0이거나 n < 2이면 구간을 계산하지 않는다. 클래스별 양의 "
            "짝은 두 모델이 모두 배포했고 그 클래스의 수락 입력이 둘 다 하나 이상인 시드이며, 빠진 시드는 사유(배포 없음, 수락 없음)별로 센다. 클래스 1은 세 "
            "과제에서 소수 클래스다.", ""]


def r1_section():
    L = ["## 3. 판독 규칙", "", "### 3.1 R1 (본문 기준, 문턱 18)", "",
         "(b)의 `fs_d54`, B = 256에서 배포가 있는 시드 수다(분모 20). α_y = 0이거나 그 클래스의 개발 입력이 없는 시드는 배포 없음으로 센다.", ""]
    rows = []
    for t in TAGS:
        if t not in R:
            rows.append((TASK[t], "계산 안 됨", "20", NA))
            continue
        r1 = R[t]["summary"]["R1"]
        rows.append((TASK[t], r1["value_b_fs_d54_B256_n_deployed"], r1["n_seeds"], "예" if r1["at_or_above_threshold"] else "아니오"))
    L += table(["과제", "배포 시드 수", "시드 수", "18 이상"], rows)
    if all(t in R for t in TAGS):
        ok = all(R[t]["summary"]["R1"]["at_or_above_threshold"] for t in TAGS)
        vals = ", ".join(str(R[t]["summary"]["R1"]["value_b_fs_d54_B256_n_deployed"]) for t in TAGS)
        L += ["", f"R1 판독: 세 과제의 값은 {vals}(Credit Card, Spambase, MAGIC 순)이다. "
              + ("세 과제 모두 18 이상이므로 계획 v16 5절의 \"S34, 본문\" 문장 자리에 S39의 값을 넣는 안을 제안한다." if ok else
                 "18에 못 미치는 과제가 있으므로 본문은 그대로 두고 보충자료에만 싣는다."), ""]
    else:
        L += ["", "R1 판독: 미정(세 태그가 모두 계산된 뒤에만 읽는다, 계획 3절 (마)).", ""]
    return L


def r2_section():
    L = ["### 3.2 R2 (같은 목표, (c)와 S34, B = 256, `fs_d54`)", "",
         "S34의 값은 저장된 `cc_s34_prior_threshold_<주 태그>.json`에서 읽었다. 커버리지는 규약이 같은 것끼리만 견준다. 짝 차이는 S39에서 S34를 뺀 값이다. "
         "문턱은 두지 않는다.", ""]
    rows = []
    for t in present():
        r2 = R[t]["summary"]["R2"]
        s39, s34 = r2["s39"], r2["s34_stored"]
        dep39 = s39["n_deployed"]
        rows.append((TASK[t], f"{dep39} / {s34['n_deployed']}",
                     f"{f4(s39['test_cov_all_seeds_undeployed_as_0']['mean'])} / {f4(s34['test_cov_all_seeds_undeployed_as_0']['mean'])}",
                     f"{dep_val(s39['test_cov_deployed_seeds']['mean'], dep39)} / "
                     f"{dep_val(s34['test_cov_deployed_seeds']['mean'], s34['n_deployed'])}",
                     paired_text(r2["paired_s39_minus_s34"]["all_seeds_undeployed_as_0"]),
                     paired_text(r2["paired_s39_minus_s34"]["deployed_by_both"])))
    L += table(["과제", "배포 시드 (S39 / S34)", "시험 커버리지 평균, 모든 시드 (S39 / S34)", "시험 커버리지 평균, 배포 시드 (S39 / S34)",
                "짝 차이, 모든 시드 (95% t 구간)", "짝 차이, 둘 다 배포한 시드 (95% t 구간)"], rows)
    L += ["", "S34의 목표에 0이나 결측이 있는 시드 수(저장값 `n_seeds_alpha_zero_class`): "
          + ", ".join(f"{TASK[t]} {R[t]['summary']['R2']['s34_stored']['n_seeds_alpha_zero_class']}" for t in present()) + ".", ""]
    return L


def r3_section():
    L = ["### 3.3 R3 (수락된 입력의 클래스별 오류율과 커버리지, (a), `fs_d54`, B = 256)", "",
         "주 모델의 합산 값은 둘이다. \"20개 시드 전부\"는 주 모델의 배포 전부를 합산한 값이고, \"새 모델 배포 시드\"는 새 모델이 배포한 시드만 다시 합산한 값이다"
         "(저장된 S34 파일의 `half_threshold_fs_d54` 수와 같다는 것을 시드마다 확인했다). 합산 값은 나란히 적되 문구를 정하는 데 쓰지 않는다. 문구는 짝 차이의 "
         "95% t 구간으로만 정한다(구간 전체가 0 아래면 \"낮아졌다\", 0 위면 \"높아졌다\", 0을 포함하면 \"구간이 0을 포함한다\", n < 10이면 방향을 적지 않는다).", ""]
    for t in present():
        r3 = R[t]["summary"]["R3"]
        ndep = r3["new_n_deployed"]
        L += [f"**{TASK[t]}** (새 모델 배포 시드 {ndep}/20, 주 모델 배포 시드 {r3['main_all_seeds_pooled']['n_deployments']}/20)", ""]
        rows = []
        for q, label in QTY:
            y = q[-1]
            key = "pooled_error_rate_accepted" if q.startswith("err") else "pooled_coverage"
            p = r3["paired"][q]
            word = WORD[p["wording"]]
            ptxt = paired_text(p)
            if p["wording"] == "n_below_10":          # plan 3 R3: n < 10 -> the value and n only, no direction
                word = f"방향을 적지 않음 (n = {p['n']})"
                ptxt = "짝 없음" if p["n"] == 0 else f"{p['mean']:+.4f} (n = {p['n']})"
            rows.append((label, pooled_rate(r3["new_pooled"], y, key), pooled_rate(r3["main_all_seeds_pooled"], y, key),
                         pooled_rate(r3["main_same_seeds_as_new_deployments_pooled"], y, key),
                         ptxt, f"{p['n_dropped']['no_deployment']}, {p['n_dropped']['no_accepted_input']}", word))
        L += table(["양", "새 모델 합산", "주 모델 합산 (20개 시드 전부)", "주 모델 합산 (새 모델 배포 시드)", "짝 차이 평균 (95% t 구간)",
                    "빠진 시드 (배포 없음, 수락 없음)", "문구"], rows)
        L += [""]
    return L


def r4_section():
    L = ["### 3.4 R4 (전체 목표 인증의 값, (a))", "",
         "두 모델의 목표는 서로 다르다(각자 자기 개발 분할 오류율의 0.8배). \"공통 목표 줄\"은 주 모델의 전체 목표 α를 새 모델에 그대로 적용한 값이며 표에만 싣는다. "
         "칸의 값은 새 모델 / 주 모델 순이고, 공통 목표 줄의 목표 초과는 주 모델의 α를 넘은 수다.", ""]
    for t in present():
        s = R[t]["summary"]
        L += [f"**{TASK[t]}**: α 평균 새 모델 {f4(s['alpha']['new']['mean'])}, 주 모델 {f4(s['alpha']['main']['mean'])}", ""]
        for lv in LEVELS:
            rows = []
            for B in BUDGETS:
                c, cc = cell(t, "a", lv, B), cell(t, "a_common", lv, B)
                m = c["counterpart"]
                nd, mnd, cnd = c["n_deployed"], m["n_deployed"], cc["n_deployed"]
                mrisk = m["pooled_all_seeds"]["mean_test_risk_defined"]
                rows.append((B, f"{nd} / {mnd}",
                             f"{f4(c['test_cov_all_seeds_undeployed_as_0']['mean'])} / {f4(m['test_cov_all_seeds_undeployed_as_0']['mean'])}",
                             f"{dep_val(c['test_cov_deployed_seeds']['mean'], nd)} / {dep_val(m['test_cov_deployed_seeds']['mean'], mnd)}",
                             f"{dep_val(c['mean_test_risk_deployed_defined'], nd)} / {dep_val(mrisk, mnd)}",
                             f"{c['n_test_risk_above_target']} / {m['pooled_all_seeds']['n_test_risk_above_alpha']}",
                             f"{cnd}", f4(cc["test_cov_all_seeds_undeployed_as_0"]["mean"]),
                             dep_val(cc["test_cov_deployed_seeds"]["mean"], cnd),
                             dep_val(cc["mean_test_risk_deployed_defined"], cnd), cc["n_test_risk_above_target"]))
            L += [f"{LV[lv]}", ""]
            L += table(["B", "배포 시드", "커버리지, 모든 시드", "커버리지, 배포 시드", "시험 위험 평균", "목표 초과",
                        "공통 목표 줄: 배포", "커버리지, 모든 시드", "커버리지, 배포 시드", "시험 위험 평균", "목표 초과"], rows)
            L += [""]
    return L


def summary_section():
    L = ["## 4. 요약 항목 (태그, 분석, 절차, 예산 전부)", "",
         "칸의 \"새 / 대응\"은 새 모델의 값과 대응 값이다. 대응 값은 (a)와 공통 목표 줄에서 주 모델의 (a), (b)에서 주 모델에 (b)의 경로를 적용한 값, (c)에서 저장된 "
         "S34다. 짝 차이 열은 새 모델에서 대응 값을 뺀 값이다. 클래스 1 오류율의 짝 차이에는 n과 빠진 시드 수(배포 없음, 수락 없음)를 함께 적었다.", ""]
    for t in present():
        L += [f"### {TASK[t]} (`{t}`, 대응 주 태그 `{MAIN[t]}`)", ""]
        for blk in ("a", "a_common", "b", "c"):
            for lv in LEVELS:
                L += [f"**{BLOCK[blk]}, {LV[lv]}** (대응: {COUNTER[blk]})", ""]
                rows = []
                for B in BUDGETS:
                    c = cell(t, blk, lv, B)
                    m = c["counterpart"]
                    nd, mnd = c["n_deployed"], m["n_deployed"]
                    pc, pm = c["pooled"], m["pooled_all_seeds"]
                    pe = c["paired_new_minus_counterpart"]
                    e1 = pe["err1"]
                    rows.append((B, f"{c['n_seeds_with_certified_configuration']} / {m['n_seeds_with_certified_configuration']}",
                                 f"{nd} / {mnd}",
                                 f"{f4(c['test_cov_all_seeds_undeployed_as_0']['mean'])} / {f4(m['test_cov_all_seeds_undeployed_as_0']['mean'])}",
                                 f"{dep_val(c['test_cov_deployed_seeds']['mean'], nd)} / {dep_val(m['test_cov_deployed_seeds']['mean'], mnd)}",
                                 c["n_test_risk_above_target"],
                                 f"{pooled_rate(pc, '1')} / {pooled_rate(pm, '1')}",
                                 f"{pooled_rate(pc, '0')} / {pooled_rate(pm, '0')}",
                                 f"{pooled_rate(pc, '1', 'pooled_coverage')} / {pooled_rate(pc, '0', 'pooled_coverage')}",
                                 dep_val(pc["pooled_overall"]["pooled_selective_risk"], nd),
                                 paired_text(pe["test_cov"]["all_seeds_undeployed_as_0"]),
                                 paired_text(pe["test_cov"]["deployed_by_both"]),
                                 f"{paired_text(e1)}; 빠짐 {e1['n_dropped']['no_deployment']}, {e1['n_dropped']['no_accepted_input']}"))
                L += table(["B", "인증 시드 (새 / 대응)", "배포 시드 (새 / 대응)", "커버리지 모든 시드 (새 / 대응)", "커버리지 배포 시드 (새 / 대응)",
                            "목표 초과 (새)", "클래스 1 합산 오류율 (새 / 대응)", "클래스 0 합산 오류율 (새 / 대응)",
                            "합산 커버리지 (새, 클래스 1 / 클래스 0)", "합산 전체 선택 위험 (새)", "짝 차이: 커버리지, 모든 시드",
                            "짝 차이: 커버리지, 둘 다 배포", "짝 차이: 클래스 1 오류율"], rows)
                L += [""]
    return L


def accepted_bacc(rec):
    """Balanced accuracy of the accepted inputs of one deployment: 1 - (e_0 + e_1) / 2, e_y = errors / accepted of class y;
    None when a class has no accepted input."""
    e = []
    for y in ("0", "1"):
        c = rec["class"][y]
        if c["n_accepted"] == 0:
            return None
        e.append(c["n_errors_accepted"] / c["n_accepted"])
    return 1.0 - (e[0] + e[1]) / 2.0


def accepted_bacc_pairs(rows, level="fs_d54", new="a", main="a_main") -> dict:
    """Decision D64 (na): per budget, the paired difference (new - main) of the accepted-input balanced accuracy over the seeds
    where both models deployed at that budget and both classes have an accepted input in both; dropped seeds by reason."""
    out = {}
    for B in BUDGETS:
        vals, used, drop = [], [], {"no_deployment": [], "no_accepted_input": []}
        for r in sorted(rows, key=lambda r: r["seed"]):
            x, m = r[new]["levels"][level]["by_budget"][B], r[main]["levels"][level]["by_budget"][B]
            if x is None or m is None:
                drop["no_deployment"].append(r["seed"])
                continue
            bx, bm = accepted_bacc(x), accepted_bacc(m)
            if bx is None or bm is None:
                drop["no_accepted_input"].append(r["seed"])
                continue
            vals.append(bx - bm)
            used.append(r["seed"])
        ps = S39.paired(vals)
        ps.update({"seeds": used, "n_dropped": {k: len(v) for k, v in drop.items()}, "dropped_seeds": drop})
        out[B] = ps
    return out


def r3_style_cell(p):
    """The R3 rule in text: n < 10 (also n < 2) -> the value and n only, no direction; sd 0 -> no interval, no direction."""
    if p["wording"] == "n_below_10":
        return ("짝 없음" if p["n"] == 0 else f"{p['mean']:+.4f} (n = {p['n']})"), f"방향을 적지 않음 (n = {p['n']})"
    return paired_text(p), WORD[p["wording"]]


def d_section():
    L = ["## 5. 균형 정확도와 전체 커버리지의 기술 값 ((d))", "",
         "계획 2절 요약 항목의 균형 정확도 짝 차이는 결정 기록 D64에 따라 두 가지를 싣는다. (가)는 모든 입력을 수락했을 때의 값이다(정확한 확률, argmax 예측). "
         "칸은 시드 평균이고, 짝 차이는 새 모델에서 주 모델을 뺀 값이다. (나)는 (가) 표 바로 뒤에 둔 수락된 입력의 균형 정확도다.", ""]
    names = [("acc", "정확도"), ("bacc", "균형 정확도"), ("err1", "클래스 1 오류율"), ("err0", "클래스 0 오류율"), ("nll", "NLL")]
    for t in present():
        d = R[t]["summary"]["d"]
        rows = []
        for sp, spn in (("dev", "개발"), ("test", "시험")):
            for k, kn in names:
                x = d[sp][k]
                rows.append((spn, kn, f4(x["new"]["mean"]), f4(x["main"]["mean"]), paired_text(x["paired_new_minus_main"])))
        L += [f"**{TASK[t]}**", ""]
        L += table(["분할", "값", "새 모델", "주 모델", "짝 차이 (95% t 구간)"], rows)
        L += [""]
        # (na), decision D64: right after the (ga) table of the same task
        pairs = accepted_bacc_pairs(R[t]["per_seed"])
        L += [f"**{TASK[t]}: (나) 수락된 입력의 균형 정확도 짝 차이 ((a), `fs_d54`, 다섯 예산)**", "",
              "시드별 값은 1 - (클래스 0 오류율 + 클래스 1 오류율)/2이고, 오류율은 (a)의 `fs_d54` 배포에서 클래스별 오류 수를 수락 수로 나눈 값이며, 짝(새 모델에서 "
              "주 모델을 뺀 값)은 두 모델이 모두 그 예산에서 배포했고 두 클래스 모두 수락 입력이 하나 이상인 시드에서만 구한다. 문구는 R3과 같은 규칙으로 정했다.", ""]
        rows = []
        for B in BUDGETS:
            p = pairs[B]
            ptxt, word = r3_style_cell(p)
            rows.append((B, p["n"], ptxt, f"{p['n_dropped']['no_deployment']}, {p['n_dropped']['no_accepted_input']}", word))
        L += table(["B", "짝 수 n", "짝 차이 평균 (95% t 구간)", "빠진 시드 (배포 없음, 수락 없음)", "문구"], rows)
        L += [""]
    return L


def missing_section():
    L = ["## 6. 빠진 경우 (계획 3절)", "",
         "(가)는 (b)에서 α_y = 0이거나 그 클래스의 개발 입력이 없는 시드(배포 없음으로 셈)와 (c)의 같은 경우, (라)는 개발 분할에서 p_1이 정확히 1/2인 입력이 있는 "
         "시드다. (b)의 목표는 그런 시드에서도 1{p_1 ≥ 1/2}로 두었다. 마지막 열은 (b)의 목표가 argmax로 만든 목표(S27의 정의)와 다른 시드다.", ""]
    rows = []
    for t in present():
        mc = R[t]["summary"]["missing_cases"]
        tot = sum(mc["ra_dev_p1_exactly_half_by_seed"].values())

        def lst(v):
            return ", ".join(str(x) for x in v) if v else "없음"
        rows.append((TASK[t], f"{len(mc['ga_b_seeds_alpha_zero_or_no_dev_input'])} ({lst(mc['ga_b_seeds_alpha_zero_or_no_dev_input'])})",
                     f"{len(mc['ga_c_seeds_alpha_zero_or_missing'])} ({lst(mc['ga_c_seeds_alpha_zero_or_missing'])})",
                     f"{len(mc['ra_flagged_seeds'])} ({lst(mc['ra_flagged_seeds'])}), 입력 수 합 {tot}",
                     lst(mc["b_targets_differ_from_argmax_seeds"])))
    L += table(["과제", "(가) (b) 시드 수 (시드)", "(가) (c) 시드 수 (시드)", "(라) 시드 수 (시드)", "(b) 목표가 argmax 목표와 다른 시드"], rows)
    L += [""]
    return L


def regression_section(doc_path):
    L = ["## 7. 회귀 점검과 해시", "", "### 7.1 계획의 회귀 (주 태그, `run_s39_chain.py --regress`)", "",
         "결과 JSON에 붙은 회귀 기록의 요약이다. 이 문서를 만드는 스크립트는 모든 점검이 통과하지 않으면 문서를 쓰지 않는다.", ""]
    rows = []
    users: dict = {}
    for t in present():
        users.setdefault(R[t]["regression"]["plan_regressions_main_tags"]["record_sha256"], []).append(t)
    for rsha, tags in users.items():
        rr = R[tags[0]]["regression"]["plan_regressions_main_tags"]
        rec = f"`{rsha[:16]}` ({', '.join(f'`{t}`' for t in tags)})"
        res = rr["results"]
        r1 = res["1"]
        cmp1 = r1.get("comparison_with_stored", {})
        rows.append((rec, "(1) sb_ts: 실행기를 통한 A1, S8이 저장 파일과 같다", "통과" if r1["pass"] else "불일치",
                     ", ".join(f"{k} 불일치 {sum(v['n_mismatch'] for v in c.values())}" for k, c in cmp1.items())
                     + f"; (a) 클래스 수 대조 {r1.get('a_class_counts_vs_stored_s34', {}).get('n_cells', NA)}칸",
                     r1.get("elapsed_sec")))
        r2 = res["2"]
        rows.append((rec, "(2) sb_ts, mg_ts: (b)의 경로가 저장된 S27과 같다", "통과" if r2["pass"] else "불일치",
                     ", ".join(f"{k} {v['n_pass']}/{v['n_seeds']}" for k, v in r2["by_tag"].items()), r2.get("elapsed_sec")))
        r3 = res["3"]
        rows.append((rec, "(3) 세 주 태그: 저장된 τ와 α_y를 같은 경로에 넣은 값이 저장된 S34와 같다",
                     "통과" if r3["pass"] else "불일치",
                     ", ".join(f"{k} {v['n_pass']}/{v['n_seeds']}" for k, v in r3["by_tag"].items()), r3.get("elapsed_sec")))
        s1 = res["s34_1"]
        rows.append((rec, "S34 회귀 (1): τ = 1/2의 결정이 A1.config_decisions와 같다", "통과" if s1["pass"] else "불일치",
                     ", ".join(f"{k} {v['n_equal']}/{v['n_seeds']}" for k, v in s1["by_tag"].items()), s1.get("elapsed_sec")))
    L += table(["회귀 기록 SHA-256 (앞 16자, 쓴 태그)", "회귀", "결과", "세부", "경과(초)"], rows)
    L += ["", "(2), (3), S34 회귀 (1)은 한 번의 병렬 실행에서 함께 계산했으므로 경과 시간이 같다."]
    L += ["", "### 7.2 태그별 점검", ""]
    labels = []
    per = {}
    for t in present():
        per[t] = {}
        for k, v in R[t]["regression"].items():
            if k == "plan_regressions_main_tags":
                continue
            if isinstance(v, dict) and v.get("applies") is False:
                per[t][k] = NA
            else:
                per[t][k] = "통과" if not regression_bad(v) else "불일치"
            if k not in labels:
                labels.append(k)
    L += table(["점검", *[f"`{t}`" for t in present()]], [(f"`{k}`", *[per[t].get(k, NA) for t in present()]) for k in labels])
    L += ["", "### 7.3 해시", "", "문서 작성 때 계산한 SHA-256이다.", ""]
    rows = [(f"`{PLAN_REL}`", f"`{sha(ROOT / PLAN_REL)}`"), (f"`{AUDIT_REL}`", f"`{sha(ROOT / AUDIT_REL)}`")]
    for f in ("cc_s39_class_weight.py", "run_s39_chain.py", "cc_s39_doc.py"):
        rows.append((f"`scripts/20_analysis/{f}`", f"`{sha(HERE / f)}`"))
    for t in present():
        rows.append((f"`results/cc_s39_class_weight_{t}.json`", f"`{sha(RESULTS / f'cc_s39_class_weight_{t}.json')}`"))
    L += table(["파일", "SHA-256"], rows)
    script_ok = all(R[t]["provenance"]["script_sha256"] == sha(HERE / "cc_s39_class_weight.py") for t in present())
    L += ["", f"결과 JSON의 `provenance.script_sha256`이 지금의 분석 스크립트와 같은가: {'예' if script_ok else '아니오'}.", ""]
    return L


# ---------------------------------------------------------------------------------------------- main
def build(doc_path=None):
    return (head() + run_section() + definitions() + r1_section() + r2_section() + r3_section() + r4_section()
            + summary_section() + d_section() + missing_section() + regression_section(doc_path))


def main(argv=None):
    global RESULTS
    ap = argparse.ArgumentParser(description="writes the S39 results document from the stored S39 results")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--results-dir", default=str(RESULTS))
    a = ap.parse_args(argv)
    RESULTS = Path(a.results_dir)
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"REFUSED: {out} already exists")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    R.clear()
    for t in TAGS:
        p = RESULTS / f"cc_s39_class_weight_{t}.json"
        if p.exists():
            R[t] = json.loads(p.read_text(encoding="utf-8"))
    need(R, "no S39 result file exists")
    check_inputs()
    text = "\n".join(build(out)) + "\n"
    for bad in ("—", "–"):
        if bad in text:
            raise SystemExit("REFUSED: the document contains an em dash or en dash")
    if any("一" <= ch <= "鿿" for ch in text):
        raise SystemExit("REFUSED: the document contains a Chinese character")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "x", encoding="utf-8", newline="\n") as f:
        f.write(text)
    print(f"wrote {out} ({len(text)} characters, {text.count(chr(10))} lines); tags {present()}")
    return text


if __name__ == "__main__":
    main()
