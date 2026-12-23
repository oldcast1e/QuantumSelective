# -*- coding: utf-8 -*-
"""Writes docs/02_evidence/47_s32_s34_results_v01.md from the stored S32, S33, S34 results (no analysis value is recomputed here).

Plan: docs/03_protocols/06_audit_response_plan_v16.md sections 1 to 5. Every number in the document is read from
results/cc_s32_budget_certificate_<tag>.json, results/cc_s33_procedures_<tag>.json and results/cc_s34_prior_threshold_<tag>.json for
the five tags and rounded once; the only arithmetic is sums and counts. The script stops without writing when a stored regression
check is not satisfied or when the plan hash stored in a result file differs from the frozen value. File hashes are computed when the
document is written. The document is never overwritten (exclusive create).

Usage:  python scripts/20_analysis/cc_s32_s34_doc.py [--out PATH]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESULTS = ROOT / "results"

PLAN_REL = "docs/03_protocols/06_audit_response_plan_v16.md"
AUDIT_REL = "docs/05_review/33_fable_audit_plan_v16.md"
PLAN_SHA256 = "c6e6656e95525ad95985266d388503c49fad023b8c30d2413d089e533ca21616"
DEFAULT_OUT = ROOT / "docs" / "02_evidence" / "47_s32_s34_results_v01.md"

TAGS = ["q12_ts", "sb_ts", "q12_ts_cf", "sb_ts_cf", "mg_ts"]
BUDGETS = ["64", "128", "256", "512", "1024"]
DELTAS = ["0.01", "0.1"]
NAME = {"q12_ts": "Credit Card (q12_ts)", "sb_ts": "Spambase (sb_ts)", "q12_ts_cf": "Credit Card 확인 시드 (q12_ts_cf)",
        "sb_ts_cf": "Spambase 확인 시드 (sb_ts_cf)", "mg_ts": "MAGIC (mg_ts)"}
TASK = {"q12_ts": "Credit Card", "sb_ts": "Spambase", "mg_ts": "MAGIC"}
STEMS = {"s32": "cc_s32_budget_certificate", "s33": "cc_s33_procedures", "s34": "cc_s34_prior_threshold"}
SCRIPT = {"s32": "cc_s32_budget_certificate.py", "s33": "cc_s33_procedures.py", "s34": "cc_s34_prior_threshold.py"}
RUNNER = {"s32": "run_s32_s33.py", "s33": "run_s32_s33.py", "s34": "run_s34.py"}
NA = "해당 없음"

R: dict = {}


# ---------------------------------------------------------------------------------------------- helpers
def sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def j(name):
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def need(cond, msg):
    if not cond:
        raise SystemExit("REFUSED: " + msg)


def same(a, b):
    if isinstance(a, float) or isinstance(b, float):
        return a is not None and b is not None and math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-15)
    return a == b


def fx(x, nd=4):
    return NA if x is None else f"{x:.{nd}f}"


def f4(x):
    return fx(x, 4)


def f3(x):
    return fx(x, 3)


def f2(x):
    return fx(x, 2)


def ci(c, fmt="{:+.4f}"):
    return "구간 없음" if c is None else "[" + fmt.format(c[0]) + ", " + fmt.format(c[1]) + "]"


def paired_text(p, fmt="{:+.4f}"):
    if p is None or p.get("n", 0) == 0:
        return "시드 없음"
    if p["ci95_t"] is None:
        st = p["status"]
        if st == "all seeds: difference 0":
            return "모든 시드에서 차 0"
        return f"{fmt.format(p['mean'])} (구간 없음: {st})"
    return f"{fmt.format(p['mean'])} {ci(p['ci95_t'], fmt)}"


def paired_with_both(a, b, fmt="{:+.4f}"):
    """Main value over all seeds; the value over the seeds deployed by both is added only when it differs."""
    t = paired_text(a, fmt)
    if b is not None and (b["n"] != a["n"] or b["mean"] != a["mean"]):
        t += f" (둘 다 배포 {b['n']}개 시드: {paired_text(b, fmt)})"
    return t


def row(*cells):
    return "| " + " | ".join(str(c) for c in cells) + " |"


def table(header, rows):
    return [row(*header), row(*["---"] * len(header))] + [row(*r) for r in rows]


def hms(ts):
    return ts.replace("T", " ")


def seeds_range(cfg):
    s = cfg["seeds"]
    return f"{min(s)}~{max(s)}"


def role(a, t):
    rng = seeds_range(R[a][t]["config"])
    if t in ("q12_ts", "sb_ts"):
        return f"메인 시드 {rng}"
    if t in ("q12_ts_cf", "sb_ts_cf"):
        return f"확인 시드 {rng}, 기술 값"
    if a == "s34":
        return f"세 번째 데이터셋, 시드 {rng}, 기술 값, 계획 5절의 값에 포함"
    return f"세 번째 데이터셋, 시드 {rng}, 기술 값(판정 항목 아님)"


# ---------------------------------------------------------------------------------------------- input checks
def regression_bad(o, path=""):
    """Paths of boolean entries that are false (every boolean of a regression block is a positive check except `applies`)."""
    bad = []
    if isinstance(o, dict):
        for k, v in o.items():
            p = path + "/" + str(k)
            if isinstance(v, bool):
                if k != "applies" and not v:
                    bad.append(p)
            elif isinstance(v, dict):
                bad += regression_bad(v, p)
    return bad


def check_inputs():
    need(sha(ROOT / PLAN_REL) == PLAN_SHA256, "the plan file hash differs from the frozen value")
    for a in STEMS:
        for t in TAGS:
            d = R[a][t]
            for key in ("config", "provenance", "regression", "summary", "per_seed"):
                need(key in d, f"{a}/{t}: missing top-level key {key}")
            pv = d["provenance"]
            need(pv["plan_sha256"] == PLAN_SHA256, f"{a}/{t}: provenance.plan_sha256 differs from the frozen plan hash")
            if "plan_sha256_embedded" in pv:
                need(pv["plan_sha256_embedded"] == PLAN_SHA256, f"{a}/{t}: provenance.plan_sha256_embedded differs")
            bad = regression_bad(d["regression"])
            need(not bad, f"{a}/{t}: regression checks not satisfied: {bad}")


# ---------------------------------------------------------------------------------------------- header, commands, definitions
def head():
    plan_sha = sha(ROOT / PLAN_REL)
    audit_sha = sha(ROOT / AUDIT_REL)
    date = max(R[a][t]["provenance"]["created"] for a in STEMS for t in TAGS)[:10]
    L = ["---", "title: S32, S33, S34 결과 (배포 샷 예산의 인증, 다중 검정 절차의 비교, 클래스 사전확률에 둔 결정 임계값)",
         "project: QuantumSelective", f"date: {date}", "status: 완료",
         "tags: [evidence, QuantumSelective, S32, S33, S34, plan-v16, reviewer7]", "---", "",
         "# S32, S33, S34 결과 (계획 v16)", "",
         "계획 [[projects/QuantumSelective/docs/03_protocols/06_audit_response_plan_v16|v16]]의 1절(S32), 2절(S33), 3절(S34)을 다섯 태그에서 "
         f"한 번씩 실행한 기록이다. 계획 파일은 `{PLAN_REL}`이고 SHA-256은 `{plan_sha}`다(15개 결과 JSON의 `provenance.plan_sha256`과 "
         f"같다). 독립 감사 문서는 `{AUDIT_REL}`이고 SHA-256은 `{audit_sha}`다"
         f"({'15개 결과 JSON의 `provenance.audit_sha256`과 같다' if all(R[a][t]['provenance']['audit_sha256'] == audit_sha for a in STEMS for t in TAGS) else '결과 JSON의 `provenance.audit_sha256`과 다른 결과가 있다'})."
         " 새 학습은 없고 저장된 인스턴스 파일(`results/instances/`)과 저장된 결과(각 결과 JSON의 `provenance.stored_file_sha256`에 해시가 있다)만 썼다.", "",
         "이 문서는 스크립트 `scripts/20_analysis/cc_s32_s34_doc.py`가 결과 JSON "
         "(`results/cc_s32_budget_certificate_<tag>.json`, `results/cc_s33_procedures_<tag>.json`, "
         "`results/cc_s34_prior_threshold_<tag>.json`)에서 뽑아 만든 것이며 손으로 고치지 않는다. 값은 한 번만 반올림했고 합과 개수 세기 말고 "
         "다시 계산한 값은 없다. 세 분석은 이미 열린 시험 분할의 기술 값이다. 확인 시드 태그(q12_ts_cf, sb_ts_cf)와 세 번째 데이터셋(mg_ts)의 "
         "값은 기술 값이다. S33의 값을 원고에 어떻게 반영할지는 이 문서를 본 뒤 사용자가 정한다(계획 2절, 5절).", "",
         "결과 파일에 기록된 생성 시각(`provenance.created`, 로컬 시계)이다.", ""]
    rows = []
    for t in TAGS:
        rows.append((NAME[t], hms(R["s32"][t]["provenance"]["created"]), hms(R["s33"][t]["provenance"]["created"]),
                     hms(R["s34"][t]["provenance"]["created"])))
    L += table(["태그", "S32", "S33", "S34"], rows)
    L += [""]
    return L


def commands_section():
    L = ["## 1. 실행과 정의", "", "### 1.1 실행", ""]
    rows = []
    for a in ("s32", "s33", "s34"):
        for t in TAGS:
            pv = R[a][t]["provenance"]
            cmd = f"`{SCRIPT[a]} {' '.join(pv['command_line'][1:])}`"
            if "process_argv" in pv:
                cmd += f" (실행기 호출: `{' '.join(pv['process_argv'][1:])}`)"
            rows.append((a.upper(), NAME[t], cmd, hms(pv["started"]), hms(pv["created"]), pv["elapsed_sec"],
                         pv["free_memory_gb_at_start"], pv["workers"]))
    L += table(["분석", "태그", "명령 (결과 JSON에 기록된 명령줄)", "시작", "결과 JSON 생성", "경과(초)", "시작 때 여유 메모리(GB)", "작업자"], rows)
    th = R["s32"]["q12_ts"]["provenance"]["thread_env"]
    pv = R["s32"]["q12_ts"]["provenance"]
    L += ["", f"CPU만 썼고 프로세스마다 BLAS 스레드는 1이다({', '.join(f'{k}={v}' for k, v in th.items())}). python {pv['python']}, numpy {pv['numpy']}, "
              f"scipy {pv['scipy']}, 플랫폼 {pv['platform']}다. 각 결과 JSON의 `provenance`에 명령줄, 불러온 프로젝트 모듈의 해시(`modules`), 읽은 저장 파일의 해시"
              "(`stored_file_sha256`), 덤프의 해시(`dumps_sha256`)가 있다.", ""]
    return L


def definitions_section():
    c33 = R["s33"]["q12_ts"]["config"]
    L = ["### 1.2 정의 (계획 v16, 실행 전 고정)", ""]
    L += ["**공통.** 목표는 시드별 α = 0.8 × (개발 분할 전체 오류율), δ = 0.1이다(S34만 클래스별 목표를 쓴다). 샷 기록의 규약은 보정 "
          "`default_rng(1000 + seed)`, 시험 `default_rng(2000 + seed)`, 개발 `default_rng(3000 + seed)`이고 정책마다 새 생성기를 쓴다. 같은 시드 차에는 양쪽 "
          "95% t 구간을 붙이고 차의 표준편차가 0이면 구간을 계산하지 않는다(표의 \"모든 시드에서 차 0\"은 결과 파일의 `status` 값 `all seeds: difference 0`이다). 커버리지 평균은 배포가 없는 시드를 0으로 넣은 값(모든 시드)을 "
          "주 값으로 하고, 둘 다 배포한 시드만의 값은 모든 시드의 값과 다를 때 괄호로 덧붙였다. \"시험 위험 ≤ 목표\"는 시험 위험이 정의되고 그 시드의 목표 이하인 "
          "배포 수다. 표의 시드 수 분모는 태그의 시드 수다.", ""]
    L += ["**S32(배포 샷 예산의 인증).** N_c는 구성 c가 입력 하나에 쓰는 샷 수로 고정 예산 M에서는 N_c = M, 사다리에서는 N_c ∈ {64, 128, 256, 512, 1024}다. "
          "비용 가설은 H_{c,B}: E[N_c] > B이고, 고정 예산은 M ≤ B이면 상수여서 검정 없이 비용이 인증된 것으로 센다. 사다리 구성 60개의 p값은 LTT 원문 "
          "Proposition 1의 Hoeffding-Bentkus p값이다. Z = (N_c - 64)/960, b = (B - 64)/960, ẑ는 보정 분할의 Z 평균, n은 보정 분할의 크기일 때 "
          "p_c(B) = min(exp(-n h1(min(ẑ, b), b)), e P(Bin(n, b) ≤ ⌈nẑ⌉))이고 h1(a, b) = a ln(a/b) + (1 - a) ln((1 - a)/(1 - b))이다. "
          "B = 64에서 p = 1, B = 1024에서 p = 0으로 두고, ⌈nẑ⌉은 정수 산술로 구한다. 수준은 사다리 구성 60개에 대한 Bonferroni로 구성마다 "
          "p_c(B) ≤ δ_B/60(포함)이며 δ_B = 0.01이 주 값이고 0.1을 함께 싣는다(실행 전에 고정). p_c(B)는 B에 대해 증가하지 않아 구성 하나의 오류 확률 "
          "δ_B/60이 다섯 예산을 한꺼번에 덮고, 이 단조성은 모든 구성에서 확인했다(회귀 점검 `p_cost_non_increasing_in_B`). 위험 인증은 본선(`fs_d54`) 그대로이며 "
          "비용 검정과 무관하다. 선택은 `A1.select_and_deploy`를 고치지 않고 예산마다 비용 배열을 넘겨서 하며, 후보는 위험이 인증된 구성 가운데 "
          "(고정 예산이고 M ≤ B) 또는 (사다리이고 p_c(B) ≤ δ_B/60)인 것이고 그 가운데 보정 커버리지가 가장 큰 구성을 배포한다. 가정은 본문의 (A1), (A3), "
          "(A4), (A5)다. 가중치가 고정되고 Born 분포가 보정과 배포에서 같으며 입력이 i.i.d.이고 측정의 무작위성이 입력 사이에 독립이면 구성 c의 입력별 샷 N_c는 "
          "보정 입력에 대해 i.i.d.이고 배포 입력과 분포가 같다. 60개 구성이 보정 샷 기록 하나를 함께 쓰는 데서 오는 의존은 Bonferroni가, 위험 검정과의 의존은 "
          "합집합 한계가 덮는다. 보장은 보정 자료에 대한 확률 1 - δ - δ_B 이상으로, 다섯 예산 모두에서 배포 구성의 선택 위험이 α 이하이고 기대 샷이 B 이하라는 것이다"
          "(본선의 위험 보장만 따로 보면 1 - δ). 인증의 대상은 기대 샷이고 표의 시험 평균 샷은 표본값이다.", "",
          "표에서 \"저장\"은 저장된 S8의 `fs_d54` 배포(비용 검정 없음)이고 \"신규\"는 비용 검정을 더한 배포다. \"시험 평균 샷 ≤ B\"는 `test_cost <= B`(허용 오차 "
          "없음)로 센다. \"시험 평균 샷/B 최댓값\"은 배포 시드에 걸친 시험 평균 샷을 B로 나눈 값의 최댓값이다. \"같은 시드 차\"는 신규 배포의 시험 커버리지에서 "
          "저장된 `fs_d54` 배포의 시험 커버리지를 뺀 값이다.", ""]
    L += ["**S33(다중 검정 절차의 비교).** p값은 본선과 같은 보정 샷 기록에서 만든다(`A1.config_decisions(p_cal, y_cal, 1000, seed)`, `A1.binom_pvalues`). "
          "절차마다 두 수준으로 계산한다. 수준 δ(명목)와 수준 δ/3(세 후보 절차의 선택을 덮는 수준)이며, 수준이 같은 기준은 저장된 S8의 `fs_d18`, `bonf_d360`(수준 δ)와 "
          "`fs_d54`, `bonf_d1080`(수준 δ/3)이다. 같은 시드 차는 절차에서 수준이 같은 기준을 뺀 시험 커버리지의 차다. 배포는 `A1.select_and_deploy`를 그대로 쓴다"
          "(보정 분할 전체의 커버리지가 가장 큰 구성, 보정 분할 전체의 평균 샷 ≤ B). 절차는 다음과 같다.", "",
          "- Holm(`holm_d`, `holm_d3`): 360개 p값을 오름차순(`np.argsort(kind=\"stable\")`)으로 놓고 i번째를 수준/(360 - i + 1)과 견주어(포함) 처음 넘는 곳에서 "
          "멈춘다. δ/3의 문턱은 δ/(3(360 - i + 1))이다.",
          "- 그래프 절차(`sgt_d`, `sgt_d3`): LTT 원문 Algorithm 2의 sequential graphical testing. 마디는 360개 구성이고 처음 수준은 사슬 18개의 첫 마디에 수준/18씩, "
          "간선은 사슬 안의 다음 λ로 가중치 1, 사슬의 마지막 마디에서 다른 17개 사슬의 첫 마디로 1/17씩이다.",
          "- Pareto Testing 분할형(`pt_split0.25_*`, `pt_split0.5_*`, `pt_split0.75_*`): `default_rng(10000 + seed).permutation(n_cal)`의 앞 ⌊ρ n_cal⌋개를 D_opt, "
          "나머지를 D_testing으로 한다. D_opt에서 수락이 있는 구성 가운데 선택 위험의 추정값(오류 수/수락 수), 1 - 커버리지, 평균 샷 세 값에서 지배되지 않는 구성을 Pareto 집합으로 하고, D_opt의 p값 오름차순"
          "(동률은 D_opt 커버리지 내림차순, 열거 순번 오름차순)으로 놓아 D_testing의 p값이 수준(δ 또는 δ/3, 18로 나누지 않음) 이하인 동안 기각한다. ρ = 0.5가 대표 값이다.",
          "- Pareto Testing 개발 분할형(`pt_dev_d`, `pt_dev_d3`): D_opt를 개발 분할로, D_testing을 보정 분할 전체로 하고 나머지는 분할형과 같다.", "",
          "Pareto Testing 쪽은 원문과 다른 점이 있다(결과 파일 `config.deviations_from_pareto_testing_paper`의 문구, 영어):", ""]
    for k, v in c33["deviations_from_pareto_testing_paper"].items():
        L += [f"- ({k}) {v}"]
    L += ["", "원고에서는 \"Pareto Testing의 Pareto 걸러내기와 순서 정하기를 이 논문의 p값과 선택 규칙에 적용한 것\"으로 부른다(결과 파일 `config.naming_in_manuscript`). "
          "기각된 집합 전체가 동시에 유효하므로 그 안에서 예산별로 고르는 선택은 보장을 바꾸지 않는다.", ""]
    L += ["**S34(클래스 사전확률에 둔 결정 임계값).** 결정 임계값 τ는 그 시드의 개발 분할에서 클래스 1의 비율이고(보정과 시험 자료를 보기 전에 정해지며 (0, 1) 밖이면 "
          "멈춘다) 결정은 ŷ_τ(x) = 1{p_1(x) ≥ τ}다. τ 마진은 Δ_τ(p) = (p - τ)/(1 - τ) (p ≥ τ), (τ - p)/τ (p < τ)이고 τ = 1/2에서 |2p - 1|과 같다. "
          "CP 구간 [ℓ, u]의 상은 ℓ ≤ τ ≤ u이면 아래 끝 0, 아니면 min(Δ_τ(ℓ), Δ_τ(u))이고 위 끝은 max다. 고정 예산은 아래 끝 > λ이면 수락하고 예측은 "
          "1{k/M ≥ τ}이며, 사다리는 단계마다 아래 끝 > λ이면 수락, 위 끝 < λ이면 보류, 아니면 다음 단계로 간다. 클래스별 선택 위험은 "
          "R_y(c) = Pr(Ŷ ≠ Y | A = 1, Y = y)이고 클래스별 목표는 α_y = 0.8 × (개발 분할의 클래스 y 입력 가운데 ŷ_τ ≠ y인 비율)이다(α_y = 0이면 배포 없음). "
          "클래스 1은 세 과제에서 소수 클래스다(계획 5절). p값은 P_c = max_y `A1.binom_pvalues`(k_y, m_y, α_y)(교집합-합집합 검정, LTT 원문 Proposition 6)이고 "
          "어느 클래스의 수락이 0이면 그 구성은 인증하지 않는다. 인증은 사슬당 δ/54의 λ 내림차순 고정 순서 검정(`fs_d54`, 주 수준)이다. 표에는 같은 교집합-합집합 p값에 "
          "사슬당 δ/18의 고정 순서 검정(`fs_d18`, 명목 수준)과 Bonferroni δ/1080(`bonf_d1080`), δ/360(`bonf_d360`)을 적용한 값도 싣는다. 배포는 인증된 구성 가운데 보정 평균 샷이 B 이하인 것 중 보정 "
          "커버리지(모든 입력)가 가장 큰 구성이다. 인증의 대상은 클래스별 목표 α_y이며 본선의 전체 목표 α에 대한 인증이 아니고, 전체 선택 위험은 max_y α_y 이하로만 "
          "묶인다. \"두 클래스 모두 목표 이하\"는 클래스별 시험 위험이 정의되고 그 클래스의 α_y 이하인 배포 수다. \"합산 오류율\"은 배포들의 수락 수와 오류 수를 시드에 "
          "걸쳐 더한 뒤 나눈 값이다. 임계값 1/2의 비교 값은 저장된 S8의 `fs_d54` 배포(수준 δ/54, 전체 목표의 인증, 예측 1{p_1 ≥ 1/2})를 `default_rng(2000 + seed)`로 "
          "다시 뽑아 센 클래스별 수락 수와 오류 수를 같은 방식으로 합산한 것이며, \"같은 시드\"는 그 수준에서 S34가 배포한 시드이고 \"모든 시드\"는 그 태그의 모든 시드다. "
          "\"배포 시드\"의 커버리지 평균은 배포한 시드만의 값이고 \"모든 시드\"의 평균은 배포가 없는 시드를 0으로 넣은 값이다.", ""]
    return L


# ---------------------------------------------------------------------------------------------- S32
def s32_sentence_values():
    main = ["q12_ts", "sb_ts"]
    m = D = 0
    per = {}
    for t in main:
        s = R["s32"][t]["summary"]["by_delta_B"]["0.01"]
        fb = s["five_budgets"]
        need(sum(s["by_budget"][B]["n_test_mean_shots_at_or_below_B"] for B in BUDGETS) == fb["n_test_mean_shots_at_or_below_B_five_budgets"],
             f"s32/{t}: five-budget count differs from the sum over budgets")
        need(sum(s["by_budget"][B]["deployed_seeds"] for B in BUDGETS) == fb["deployed_seeds_five_budgets"],
             f"s32/{t}: five-budget deployments differ from the sum over budgets")
        per[t] = (fb["n_test_mean_shots_at_or_below_B_five_budgets"], fb["deployed_seeds_five_budgets"])
        m += per[t][0]
        D += per[t][1]
    diffs = {t: R["s32"][t]["summary"]["by_delta_B"]["0.01"]["by_budget"]["256"]["test_cov_difference_vs_stored_fs_d54_all_seeds"] for t in main}
    xs = {t: f"{diffs[t]['mean']:+.3f}" for t in main}
    unchanged = all(diffs[t]["n"] > 0 and diffs[t]["ci95_t"] is None and diffs[t]["status"] == "all seeds: difference 0" for t in main)
    return {"m": m, "D": D, "per_tag": per, "diffs": diffs, "x": xs["q12_ts"], "y": xs["sb_ts"], "unchanged": unchanged}


S32_TEMPLATE = (r"With the budget certified at $\delta_B=0.01$, the mean test shots are at or below $B$ in @m@ of the @D@ deployments, "
                r"and certified coverage at $B{=}256$ @chg@ on the two tasks (supplementary material).")


def s32_section():
    L = ["## 2. S32 결과: 배포 샷 예산의 인증", "",
         "각 태그에서 δ_B마다 두 표를 싣는다. 첫 표는 배포, 커버리지, 같은 시드 차, 비용이 인증된 사다리 구성 수이고 둘째 표는 시험 위험과 시험 평균 샷이다. "
         "\"비용 인증 사다리 구성\"은 p_c(B) ≤ δ_B/60인 사다리 구성(60개 가운데)이고, \"비용과 위험이 인증된\" 구성은 그 가운데 위험도 인증된 것이다(시드 평균).", ""]
    undefined_total = 0
    for t in TAGS:
        s = R["s32"][t]["summary"]
        n = s["n_seeds"]
        L += [f"### {NAME[t]} ({role('s32', t)})", ""]
        for dl in DELTAS:
            blk = s["by_delta_B"][dl]
            L += [f"**δ_B = {dl}**, 구성마다 p_c(B) ≤ δ_B/60 = {blk['level_per_ladder_configuration']:.6f}", ""]
            ra, rb = [], []
            for B in BUDGETS:
                x = blk["by_budget"][B]
                st = x["stored_fs_d54"]
                top = s["stored_fs_d54"]["by_budget"][B]
                for k, v in st.items():
                    need(same(top[k], v), f"s32/{t}/{dl}/{B}: stored value {k} differs between the two places of the result file")
                undefined_total += x["n_test_risk_undefined"]
                ra.append((B, f"{st['deployed_seeds']} / {x['deployed_seeds']}", f"{st['n_ladder']} / {x['n_ladder']}",
                           f"{f4(st['mean_test_cov_all_seeds'])} / {f4(x['mean_test_cov_all_seeds'])}",
                           paired_with_both(x["test_cov_difference_vs_stored_fs_d54_all_seeds"], x["test_cov_difference_vs_stored_fs_d54_both_deployed"]),
                           x["n_seeds_configuration_differs_from_stored"], f2(x["mean_n_cost_certified_ladder"]),
                           f2(x["mean_n_cost_and_risk_certified_ladder"])))
                rb.append((B, f"{st['n_test_risk_at_or_below_alpha']} / {x['n_test_risk_at_or_below_alpha']}",
                           f"{st['n_test_mean_shots_at_or_below_B']} / {x['n_test_mean_shots_at_or_below_B']}",
                           f"{st['n_ladder_test_mean_shots_at_or_below_B']} / {x['n_ladder_test_mean_shots_at_or_below_B']}",
                           f"{fx(st['max_test_mean_shots_over_B'], 6)} / {fx(x['max_test_mean_shots_over_B'], 6)}",
                           f2(x["mean_test_mean_shots"])))
            L += table(["B", f"배포 시드 (저장 / 신규, 시드 {n}개)", "사다리 배포 (저장 / 신규)", "시험 커버리지 평균 (저장 / 신규)",
                        "같은 시드 차 (신규 - 저장, 95% t 구간)", "구성이 바뀐 시드", "비용 인증 사다리 구성 (평균)", "비용과 위험이 인증된 사다리 구성 (평균)"], ra)
            L += [""]
            L += table(["B", "시험 위험 ≤ 목표 (저장 / 신규)", "시험 평균 샷 ≤ B (저장 / 신규)", "그 가운데 사다리 배포 (저장 / 신규)",
                        "시험 평균 샷/B 최댓값 (저장 / 신규)", "시험 평균 샷의 시드 평균 (신규)"], rb)
            L += [""]
    L += [f"시험 위험이 정의되지 않은 신규 배포 수의 합(5개 태그, 2개 δ_B, 5개 예산): {undefined_total}.", ""]
    L += ["### 다섯 예산 합계", "",
          "다섯 예산의 합이다(태그 하나에서 시드 수 × 5). \"구성이 바뀐 (시드, B)\"는 저장된 `fs_d54` 배포와 다른 구성을 배포한 (시드, 예산)의 수다.", ""]
    rows = []
    for t in TAGS:
        s = R["s32"][t]["summary"]
        stf = s["stored_fs_d54"]["five_budgets"]
        for dl in DELTAS:
            blk = s["by_delta_B"][dl]
            nf = blk["five_budgets"]
            need(sum(blk["by_budget"][B]["n_seeds_configuration_differs_from_stored"] for B in BUDGETS)
                 == blk["n_seed_budget_configuration_differs_from_stored"], f"s32/{t}/{dl}: changed-configuration total differs from the sum")
            rows.append((NAME[t], dl, f"{stf['deployed_seeds_five_budgets']} / {nf['deployed_seeds_five_budgets']}",
                         f"{stf['n_ladder_five_budgets']} / {nf['n_ladder_five_budgets']}",
                         f"{stf['n_test_risk_at_or_below_alpha_five_budgets']} / {nf['n_test_risk_at_or_below_alpha_five_budgets']}",
                         f"{stf['n_test_mean_shots_at_or_below_B_five_budgets']} / {nf['n_test_mean_shots_at_or_below_B_five_budgets']}",
                         f"{stf['n_ladder_test_mean_shots_at_or_below_B_five_budgets']} / {nf['n_ladder_test_mean_shots_at_or_below_B_five_budgets']}",
                         blk["n_seed_budget_configuration_differs_from_stored"]))
    L += table(["태그", "δ_B", "배포 (저장 / 신규)", "사다리 배포 (저장 / 신규)", "시험 위험 ≤ 목표 (저장 / 신규)", "시험 평균 샷 ≤ B (저장 / 신규)",
                "그 가운데 사다리 배포 (저장 / 신규)", "구성이 바뀐 (시드, B)"], rows)
    L += [""]
    v = s32_sentence_values()
    L += ["### 계획 5절 결과 문장의 값", "",
          "m과 D는 두 메인 태그(Credit Card, Spambase), 다섯 예산, δ_B = 0.01의 신규 배포 가운데 시험 평균 샷이 B 이하인 수와 배포 수의 합이다. x와 y는 B = 256에서 "
          "신규 배포와 저장된 `fs_d54` 배포의 같은 시드 시험 커버리지 차(모든 시드)의 평균이며 Credit Card, Spambase 순으로 소수 셋째 자리까지 부호와 함께 적었다. "
          "기계적으로 채운 값이며 판정은 붙이지 않는다.", ""]
    rows = []
    for t in ("q12_ts", "sb_ts"):
        d = v["diffs"][t]
        rows.append((NAME[t], v["per_tag"][t][0], v["per_tag"][t][1], paired_text(d), f"{d['mean']:+.3f}"))
    rows.append(("두 태그의 합 (m, D)", v["m"], v["D"], "", ""))
    L += table(["태그", "시험 평균 샷 ≤ B인 배포", "배포", "B = 256의 같은 시드 시험 커버리지 차 (95% t 구간)", "소수 셋째 자리"], rows)
    chg = "is unchanged" if v["unchanged"] else f"changes by {v['x']} and {v['y']}"
    sent = S32_TEMPLATE.replace("@m@", str(v["m"])).replace("@D@", str(v["D"])).replace("@chg@", chg)
    L += ["", f"m = {v['m']}, D = {v['D']}, x = {v['x']}, y = {v['y']}.", "", "> " + sent, ""]
    return L, v


# ---------------------------------------------------------------------------------------------- S33
BASE = {"holm": "Holm", "sgt": "그래프 절차", "pt_dev": "Pareto Testing 개발 분할형", "pt_split0.25": "Pareto Testing 분할형 ρ = 0.25",
        "pt_split0.5": "Pareto Testing 분할형 ρ = 0.5", "pt_split0.75": "Pareto Testing 분할형 ρ = 0.75",
        "fs": "고정 순서 검정", "bonf": "Bonferroni"}
LVL = {"d18": "δ/18", "d360": "δ/360", "d54": "δ/54", "d1080": "δ/1080"}
LEVEL_KO = {"d": "수준 δ (명목)", "d3": "수준 δ/3 (세 후보 절차의 선택을 덮는 수준)"}


def ref_label(name, matched):
    base, lv = name.rsplit("_", 1)
    return f"{BASE[base]} {LVL[lv]} (`{name}`, {'기준' if matched else '참고, 다른 수준의 기준'})"


def proc_label(name):
    base = name.rsplit("_", 1)[0]
    return f"{BASE[base]} (`{name}`)"


def s33_held(bb):
    t = f"{bb['n_test_risk_at_or_below_alpha']}/{bb['deployed_seeds']}"
    if bb["n_test_risk_undefined"]:
        t += f" (위험 정의 안 됨 {bb['n_test_risk_undefined']})"
    return t


def s33_rows(t, lvk, B):
    d = R["s33"][t]
    s = d["summary"]
    n = s["n_seeds"]
    lv = d["config"]["levels"]
    other = "d3" if lvk == "d" else "d"
    rows = []
    for name, matched in ((lv[lvk]["reference_fs"], True), (lv[lvk]["reference_bonf"], True),
                          (lv[other]["reference_fs"], False), (lv[other]["reference_bonf"], False)):
        r = s["references"][name]
        bb = r["by_budget"][B]
        dd = "기준 행" if matched else NA
        rows.append((ref_label(name, matched), f"{bb['deployed_seeds']}/{n}", f4(bb["mean_test_cov_all_seeds"]), dd, dd, s33_held(bb),
                     f2(r["mean_n_rejected"])))
    for name, p in s["procedures"].items():
        if p["level_key"] != lvk:
            continue
        bb = p["by_budget"][B]
        dfs, dbo = p["difference_vs_fs"][B], p["difference_vs_bonf"][B]
        rows.append((proc_label(name), f"{bb['deployed_seeds']}/{n}", f4(bb["mean_test_cov_all_seeds"]),
                     paired_with_both(dfs["all_seeds"], dfs["both_deployed"]), paired_with_both(dbo["all_seeds"], dbo["both_deployed"]),
                     s33_held(bb), f2(p["mean_n_rejected"])))
    return rows


def s33_section():
    L = ["## 3. S33 결과: 다중 검정 절차의 비교", "",
         "계산한 절차 전부(Holm, 그래프 절차, 분할형 세 ρ, 개발 분할형), 두 수준, 다섯 태그, 다섯 예산을 싣는다. 표마다 수준이 같은 기준 둘(고정 순서 검정, Bonferroni)이 "
         "첫 두 행이고 다른 수준의 기준 둘은 참고 행이다. \"같은 시드 차\"는 절차에서 수준이 같은 기준을 뺀 시험 커버리지의 차(모든 시드, 양쪽 95% t 구간)이며 둘 다 "
         "배포한 시드만의 값은 모든 시드의 값과 다를 때 괄호로 적었다. \"평균 기각 수\"는 시드 평균 기각 구성 수(360개 가운데)이고 예산과 무관하다. 절차를 견주는 "
         "값은 수준이 같은 것끼리다(계획 5절).", ""]
    n_diff_cells = 0
    n_cells = 0
    for t in TAGS:
        s = R["s33"][t]["summary"]
        for p in s["procedures"].values():
            for B in BUDGETS:
                for key in ("difference_vs_fs", "difference_vs_bonf"):
                    a, b = p[key][B]["all_seeds"], p[key][B]["both_deployed"]
                    n_cells += 1
                    if a["n"] != b["n"] or a["mean"] != b["mean"]:
                        n_diff_cells += 1
    L += [f"차의 칸 {n_cells}개(절차 12 × 예산 5 × 기준 2 × 태그 5) 가운데 둘 다 배포한 시드만의 값이 모든 시드의 값과 다른 칸은 {n_diff_cells}개이고, 그 칸에는 괄호로 적었다.", ""]
    for t in TAGS:
        n = R["s33"][t]["summary"]["n_seeds"]
        L += [f"### {NAME[t]} ({role('s33', t)})", ""]
        for lvk in ("d", "d3"):
            lv = R["s33"][t]["config"]["levels"][lvk]
            hdr = ["절차", f"배포 시드 (전체 {n})", "시험 커버리지 평균 (모든 시드)", f"같은 시드 차: 절차 - `{lv['reference_fs']}`",
                   f"같은 시드 차: 절차 - `{lv['reference_bonf']}`", "시험 위험 ≤ 목표", "평균 기각 수"]
            for B in BUDGETS:
                L += [f"**{LEVEL_KO[lvk]}, B = {B}**", ""]
                L += table(hdr, s33_rows(t, lvk, B))
                L += [""]
    L += ["### 그래프 절차와 Pareto 집합", "",
          "그래프 절차(`sgt_*`)의 \"고정 순서 검정과 기각 집합이 다른 시드\"는 같은 수준의 사슬별 고정 순서 검정(`fs_d18` 또는 `fs_d54`)과 기각 집합이 다른 시드다. "
          "\"끝까지 기각된 사슬이 있는 시드\"는 18개 사슬 가운데 20개 마디가 모두 기각된 사슬이 하나 이상인 시드다. \"더 기각한 구성 수\"는 같은 수준의 고정 순서 검정보다 더 "
          "기각한 구성 수의 시드 평균이다.", ""]
    rows = []
    for t in TAGS:
        s = R["s33"][t]["summary"]
        for name in ("sgt_d", "sgt_d3"):
            p = s["procedures"][name]
            sd = p["seeds_differs_from_fs_same_level"]
            need(len(sd) == p["n_seeds_differs_from_fs_same_level"], f"s33/{t}/{name}: seed list length differs from its count")
            rows.append((NAME[t], LEVEL_KO[p["level_key"]], p["n_seeds_differs_from_fs_same_level"],
                         ", ".join(str(x) for x in sd) if sd else "없음", p["n_seeds_with_full_chain"], f2(p["mean_n_extra_vs_fs_same_level"]),
                         f2(p["mean_n_rejected"]), f2(s["references"][p["reference_fs"]]["mean_n_rejected"]),
                         p["n_zero_level_nodes_p0_not_tested_total"]))
    L += table(["태그", "수준", "고정 순서 검정과 기각 집합이 다른 시드 수", "그 시드", "끝까지 기각된 사슬이 있는 시드", "더 기각한 구성 수 (시드 평균)",
                "그래프 절차의 평균 기각 수", "같은 수준 고정 순서 검정의 평균 기각 수", "수준 0 마디의 p = 0 미검정 수 (합)"], rows)
    L += ["", "Pareto Testing(`pt_*`)의 Pareto 집합 크기는 시드 평균이다. \"원문 식 (5)의 집합\"은 모든 목적에서 엄격히 작을 때만 지배로 보는 정의로 구한 집합의 크기이고, "
          "\"기각한 접두부 길이\"는 정렬된 Pareto 집합에서 처음 넘는 곳 앞까지의 길이(시드 평균)다.", ""]
    rows = []
    for t in TAGS:
        s = R["s33"][t]["summary"]
        for name, p in s["procedures"].items():
            if not name.startswith("pt_"):
                continue
            rows.append((NAME[t], proc_label(name), LEVEL_KO[p["level_key"]], f2(p["mean_n_pareto"]), f2(p["mean_n_pareto_strict_eq5"]),
                         f2(p["mean_prefix_len"])))
    L += table(["태그", "절차", "수준", "Pareto 집합 크기 (표준 정의)", "원문 식 (5)의 집합 크기", "기각한 접두부 길이"], rows)
    L += [""]
    return L


# ---------------------------------------------------------------------------------------------- S34
LEVELS34 = ["fs_d54", "fs_d18", "bonf_d1080", "bonf_d360"]
LV34 = {"fs_d54": "고정 순서 검정, 사슬당 δ/54 (주 수준)", "fs_d18": "고정 순서 검정, 사슬당 δ/18 (명목 수준)",
        "bonf_d1080": "Bonferroni δ/1080 (표만)", "bonf_d360": "Bonferroni δ/360 (표만)"}

S34_TEMPLATE = (r"With the decision threshold at the class prior and class-wise targets set at that threshold, the class-wise targets are "
                r"certified at $B{=}256$ in @a@, @b@, and @c@ of $@n@$ seeds on credit card, Spambase, and MAGIC. Over these deployments the "
                r"error rate among the accepted inputs is @p1@, @q1@, and @r1@ for the minority class and @p0@, @q0@, and @r0@ for the majority "
                r"class at a mean test coverage of @x@, @y@, and @z@; the deployments of the main certificate at the threshold $1/2$ give "
                r"@u1@, @v1@, and @w1@ and @u0@, @v0@, and @w0@ on the same seeds at a mean test coverage of @x'@, @y'@, and @z'@.")


def s34_pr(x, y):
    return f4(x["pooled"]["class"][y]["pooled_error_rate_accepted"])


def s34_overall(x):
    return f4(x["pooled"]["pooled_overall"]["pooled_selective_risk"])


def s34_rows_a(L, n):
    rows = []
    for B in BUDGETS:
        b = L["by_budget"][B]
        rows.append((B, f"{b['n_seeds_with_certified_configuration']}/{n}", f"{b['n_deployed']}/{n}",
                     f"{b['n_both_class_risks_at_or_below_target']}/{b['n_deployed']}", f4(b["test_cov_deployed_seeds"]["mean"]),
                     f4(b["test_cov_all_seeds_undeployed_as_0"]["mean"]), s34_pr(b, "1"), s34_pr(b, "0"), s34_overall(b),
                     f"{b['pooled']['n_test_risk_above_alpha']}/{b['n_deployed']}"))
    return rows


def s34_rows_b(L):
    rows = []
    for B in BUDGETS:
        ht = L["by_budget"][B]["half_threshold_fs_d54"]
        ss, al = ht["same_seeds_as_s34_deployments"], ht["all_seeds"]
        rows.append((B, ss["n_seeds"], s34_pr(ss, "1"), s34_pr(ss, "0"), s34_overall(ss), f4(ss["test_cov_deployed_seeds"]["mean"]),
                     al["n_seeds"], s34_pr(al, "1"), s34_pr(al, "0"), s34_overall(al), f4(al["test_cov_all_seeds_undeployed_as_0"]["mean"])))
    return rows


def s34_sentence_values():
    tags = [t for t in TAGS if R["s34"][t]["summary"]["section5_values"]["applies_to_plan_sentence"]]
    need(tags == ["q12_ts", "sb_ts", "mg_ts"], f"s34: tags of the plan sentence are {tags}")
    v = {t: R["s34"][t]["summary"]["section5_values"] for t in tags}
    mins = {v[t]["body_rule_min_deployed_B256"] for t in tags}
    need(len(mins) == 1, "s34: body rule threshold differs between tags")
    nseeds = {v[t]["256"]["n_seeds"] for t in tags}
    need(len(nseeds) == 1, "s34: seed counts of the plan-sentence tags differ")
    for t in tags:
        b = R["s34"][t]["summary"]["levels"]["fs_d54"]["by_budget"]["256"]
        w = v[t]["256"]
        ss = b["half_threshold_fs_d54"]["same_seeds_as_s34_deployments"]
        need(w["a_n_deployed"] == b["n_deployed"], f"s34/{t}: a differs from n_deployed")
        for key, val in (("p1_error_rate_class1_pooled", b["pooled"]["class"]["1"]["pooled_error_rate_accepted"]),
                         ("p0_error_rate_class0_pooled", b["pooled"]["class"]["0"]["pooled_error_rate_accepted"]),
                         ("x_mean_test_cov_deployed", b["test_cov_deployed_seeds"]["mean"]),
                         ("u1_fs_d54_same_seeds_error_rate_class1_pooled", ss["pooled"]["class"]["1"]["pooled_error_rate_accepted"]),
                         ("u0_fs_d54_same_seeds_error_rate_class0_pooled", ss["pooled"]["class"]["0"]["pooled_error_rate_accepted"]),
                         ("x_prime_fs_d54_same_seeds_mean_test_cov", ss["test_cov_deployed_seeds"]["mean"]),
                         ("mean_test_cov_all_seeds_undeployed_as_0", b["test_cov_all_seeds_undeployed_as_0"]["mean"])):
            need(same(w[key], val), f"s34/{t}: section5_values {key} differs from the level table")
    thr = mins.pop()
    abc = [v[t]["256"]["a_n_deployed"] for t in tags]
    return {"tags": tags, "v": v, "n": nseeds.pop(), "threshold": thr, "abc": abc, "body_rule": all(a >= thr for a in abc)}


def s34_section():
    L = ["## 4. S34 결과: 클래스 사전확률에 둔 결정 임계값", ""]
    L += ["### 4.1 상수", "",
          "태그마다 시드 평균이다. τ는 개발 분할의 클래스 1 비율이고 α는 본선의 전체 목표, α_1과 α_0은 클래스별 목표다. 아래 표의 오류율은 전체 커버리지(모든 입력을 수락)에서 "
          "정확한 확률로 계산한 클래스별 오류율의 시드 평균이다.", ""]
    rows = []
    for t in TAGS:
        s = R["s34"][t]["summary"]
        rows.append((NAME[t], s["n_seeds"], f4(s["tau"]["mean"]), f4(s["alpha"]["mean"]), f4(s["alpha_class"]["1"]["mean"]),
                     f4(s["alpha_class"]["0"]["mean"]), s["n_seeds_alpha_zero_class"]))
    L += table(["태그", "시드", "τ 평균", "α 평균", "α_1 평균 (클래스 1)", "α_0 평균 (클래스 0)", "α_y = 0인 시드"], rows)
    L += [""]
    rows = []
    for t in TAGS:
        fc = R["s34"][t]["summary"]["full_coverage_class_error"]
        for sp, spn in (("dev", "개발"), ("test", "시험")):
            rows.append((NAME[t], spn, f4(fc[sp]["tau"]["1"]["mean"]), f4(fc[sp]["half"]["1"]["mean"]), f4(fc[sp]["tau"]["0"]["mean"]),
                         f4(fc[sp]["half"]["0"]["mean"])))
    L += table(["태그", "분할", "클래스 1, 임계값 τ", "클래스 1, 임계값 1/2", "클래스 0, 임계값 τ", "클래스 0, 임계값 1/2"], rows)
    L += [""]
    undefined_total = 0
    L += ["### 4.2 수준별 결과", "",
          "태그와 수준마다 두 표를 싣는다. 첫 표는 S34 배포(클래스별 목표, 임계값 τ)이고 둘째 표는 저장된 `fs_d54` 배포(수준 δ/54, 임계값 1/2, 전체 목표)의 값이며 \"같은 시드\"는 그 수준에서 S34가 배포한 시드로 한정한 것이다. "
          "\"목표 이하\"는 두 클래스의 시험 위험이 각 클래스의 목표 α_y 이하인 배포 수이고, \"전체 위험 > α\"는 배포의 전체 시험 위험이 본선의 시드별 α를 넘은 수다.", ""]
    for t in TAGS:
        s = R["s34"][t]["summary"]
        n = s["n_seeds"]
        L += [f"### {NAME[t]} ({role('s34', t)})", ""]
        for lvk in LEVELS34:
            Lv = s["levels"][lvk]
            line = f"**{lvk}: {LV34[lvk]}**, 수준 {Lv['level']:.6g}"
            if "first_node" in Lv:
                fn = Lv["first_node"]
                reasons = ", ".join(f"{k.replace('max_p:', '최댓값을 준 클래스 ')} {c}" for k, c in fn["by_reason_and_class_total"].items())
                line += (f". 사슬의 첫 마디(λ = 0.60)에서 멈춘 사슬 수의 합 {fn['total_chains_stopped']}"
                         f"({reasons}), 18개 사슬이 모두 멈춘 시드 {fn['n_seeds_all_18_chains_stopped']}개")
            L += [line, ""]
            for B in BUDGETS:
                undefined_total += Lv["by_budget"][B]["n_deployments_with_undefined_class_risk"]
            L += table(["B", f"인증된 구성이 있는 시드 (전체 {n})", "배포 시드", "두 클래스 모두 목표 이하", "시험 커버리지 평균: 배포 시드", "시험 커버리지 평균: 모든 시드(미배포 0)",
                        "클래스 1 합산 오류율", "클래스 0 합산 오류율", "합산 전체 선택 위험", "전체 위험 > α인 배포"], s34_rows_a(Lv, n))
            L += [""]
            L += table(["B", "같은 시드: 시드 수", "클래스 1 합산 오류율", "클래스 0 합산 오류율", "합산 전체 선택 위험", "시험 커버리지 평균",
                        "모든 시드: 시드 수", "클래스 1 합산 오류율", "클래스 0 합산 오류율", "합산 전체 선택 위험", "시험 커버리지 평균"],
                       s34_rows_b(Lv))
            L += [""]
    L += [f"클래스별 시험 위험이 정의되지 않은 S34 배포 수의 합(5개 태그, 4개 수준, 5개 예산): {undefined_total}.", ""]
    sv = s34_sentence_values()
    v = sv["v"]
    L += ["### 4.3 계획 5절 보충 문장의 값", "",
          "세 과제는 Credit Card(`q12_ts`), Spambase(`sb_ts`), MAGIC(`mg_ts`) 순이다. a, b, c는 B = 256에서 배포가 있는 메인 시드 수(수준 `fs_d54`), p1, q1, r1과 "
          "p0, q0, r0은 그 배포들을 합산한 클래스 1(소수 클래스)과 클래스 0의 오류율, x, y, z는 그 배포들의 시험 커버리지 평균, u, v, w와 x', y', z'은 같은 시드의 "
          "저장된 `fs_d54` 배포(임계값 1/2)에서 구한 같은 값이다. 값은 결과 JSON의 `summary.section5_values`이고 소수 넷째 자리로 반올림했다.", ""]

    def trio(key, nd=4):
        return [fx(v[t]["256"][key], nd) for t in sv["tags"]]

    rows = [("a, b, c (배포가 있는 시드 수)", *[str(a) for a in sv["abc"]]),
            ("메인 시드 수", *[str(v[t]["256"]["n_seeds"]) for t in sv["tags"]]),
            ("p1, q1, r1 (클래스 1 합산 오류율)", *trio("p1_error_rate_class1_pooled")),
            ("p0, q0, r0 (클래스 0 합산 오류율)", *trio("p0_error_rate_class0_pooled")),
            ("x, y, z (시험 커버리지 평균, 배포 시드)", *trio("x_mean_test_cov_deployed")),
            ("u1, v1, w1 (`fs_d54`, 임계값 1/2, 클래스 1)", *trio("u1_fs_d54_same_seeds_error_rate_class1_pooled")),
            ("u0, v0, w0 (`fs_d54`, 임계값 1/2, 클래스 0)", *trio("u0_fs_d54_same_seeds_error_rate_class0_pooled")),
            ("x', y', z' (`fs_d54`, 같은 시드의 시험 커버리지 평균)", *trio("x_prime_fs_d54_same_seeds_mean_test_cov")),
            ("참고: S34 시험 커버리지 평균, 모든 시드(미배포 0)", *trio("mean_test_cov_all_seeds_undeployed_as_0"))]
    L += table(["기호", *[f"{TASK[t]} (`{t}`)" for t in sv["tags"]]], rows)
    sent = S34_TEMPLATE
    tokens = {"a": str(sv["abc"][0]), "b": str(sv["abc"][1]), "c": str(sv["abc"][2]), "n": str(sv["n"])}
    for sym, key in (("p", "p1_error_rate_class1_pooled"), ("p0", "p0_error_rate_class0_pooled"), ("x", "x_mean_test_cov_deployed"),
                     ("u1", "u1_fs_d54_same_seeds_error_rate_class1_pooled"), ("u0", "u0_fs_d54_same_seeds_error_rate_class0_pooled"),
                     ("x'", "x_prime_fs_d54_same_seeds_mean_test_cov")):
        vals = trio(key)
        if sym == "p":
            tokens.update({"p1": vals[0], "q1": vals[1], "r1": vals[2]})
        elif sym == "p0":
            tokens.update({"p0": vals[0], "q0": vals[1], "r0": vals[2]})
        elif sym == "x":
            tokens.update({"x": vals[0], "y": vals[1], "z": vals[2]})
        elif sym == "u1":
            tokens.update({"u1": vals[0], "v1": vals[1], "w1": vals[2]})
        elif sym == "u0":
            tokens.update({"u0": vals[0], "v0": vals[1], "w0": vals[2]})
        else:
            tokens.update({"x'": vals[0], "y'": vals[1], "z'": vals[2]})
    for k, val in tokens.items():
        sent = sent.replace(f"@{k}@", val)
    need("@" not in sent, "s34: an unfilled token remains in the sentence")
    L += ["", "배포가 없는 과제가 있으면 둘째 문장에서 빼고 첫 문장의 수만 적는다(계획 5절). 이 실행에서 배포가 없는 과제: "
          + (", ".join(TASK[t] for t, a in zip(sv["tags"], sv["abc"]) if a == 0) or "없음") + ".", "", "> " + sent, ""]
    rule = ", ".join(f"{TASK[t]} {a} ≥ {sv['threshold']}: {'예' if a >= sv['threshold'] else '아니오'}" for t, a in zip(sv["tags"], sv["abc"]))
    L += [f"본문 기준(세 과제 모두 a, b, c가 {sv['threshold']} 이상, 계획 5절)의 기계적 평가: {'예' if sv['body_rule'] else '아니오'} ({rule}).", ""]
    return L, sv, tokens


# ---------------------------------------------------------------------------------------------- regression, hashes
COUNTS = [("n_seeds", "개 시드"), ("n_cells", "칸"), ("n_configurations", "개 구성"), ("n_seed_configurations", "개 (시드, 구성)")]


def reg_cells(reg):
    out = {}
    for k, v in reg.items():
        if k == "frozen_files_sha256":
            out["frozen_files_sha256 (동결 파일 넷의 실행 전, 후 해시 = D21)"] = "통과" if not regression_bad(v) else "불일치"
        elif k in ("structural", "internal"):
            for sk, sv in v.items():
                if isinstance(sv, bool) and sk != "pass":
                    out[f"{k}.{sk}"] = "통과" if sv else "불일치"
        elif isinstance(v, dict) and v.get("applies") is False:
            out[k] = NA
        elif isinstance(v, dict):
            det = ", ".join(f"{v[c]}{u}" for c, u in COUNTS if c in v)
            out[k] = ("통과" if not regression_bad(v) else "불일치") + (f" ({det})" if det else "")
        else:
            raise SystemExit(f"REFUSED: unexpected regression entry {k}")
    return out


def regression_section():
    L = ["## 5. 회귀 점검과 해시", "", "### 5.1 회귀 점검", "",
         "각 결과 파일의 `regression` 블록을 점검별로 요약했다. 계획 1절, 2절, 3절의 회귀 점검 항목과 같고, 이 문서를 만드는 스크립트는 모든 점검이 통과하지 않으면 "
         "문서를 쓰지 않는다. \"해당 없음\"은 결과 파일이 `applies: false`로 적은 점검(저장 비교 파일이 없는 태그)이다.", ""]
    for a in ("s32", "s33", "s34"):
        L += [f"**{a.upper()}**", ""]
        per = {t: reg_cells(R[a][t]["regression"]) for t in TAGS}
        labels = []
        for t in TAGS:
            for k in per[t]:
                if k not in labels:
                    labels.append(k)
        rows = [(f"`{k}`" if "(" not in k else k, *[per[t].get(k, NA) for t in TAGS]) for k in labels]
        L += table(["점검", *[f"`{t}`" for t in TAGS]], rows)
        L += [""]
    L += ["### 5.2 해시", "", "스크립트, 실행기, 계획, 감사 문서의 SHA-256이다(문서 작성 때 계산). 결과 JSON에 기록된 값과의 일치를 함께 적었다.", ""]
    plan_sha, audit_sha = sha(ROOT / PLAN_REL), sha(ROOT / AUDIT_REL)
    rows = [(f"`{PLAN_REL}`", f"`{plan_sha}`", "예 (15개 결과의 `plan_sha256`)"),
            (f"`{AUDIT_REL}`", f"`{audit_sha}`",
             "예 (15개 결과의 `audit_sha256`)" if all(R[a][t]["provenance"]["audit_sha256"] == audit_sha for a in STEMS for t in TAGS) else "아니오")]
    for a in ("s32", "s33", "s34"):
        f = f"scripts/20_analysis/{SCRIPT[a]}"
        h = sha(ROOT / f)
        rows.append((f"`{f}`", f"`{h}`", "예 (5개 결과의 `script_sha256`)" if all(R[a][t]["provenance"]["script_sha256"] == h for t in TAGS) else "아니오"))
    for rn in ("run_s32_s33.py", "run_s34.py"):
        f = f"scripts/20_analysis/{rn}"
        h = sha(ROOT / f)
        users = [a for a in STEMS if RUNNER[a] == rn]
        ok = all(R[a][t]["provenance"]["modules"]["sha256"].get(rn) == h for a in users for t in TAGS)
        rows.append((f"`{f}`", f"`{h}`", f"예 ({5 * len(users)}개 결과의 `modules.sha256`)" if ok else "아니오"))
    f = "scripts/20_analysis/cc_s32_s34_doc.py"
    rows.append((f"`{f}`", f"`{sha(ROOT / f)}`", "해당 없음 (이 문서를 만든 스크립트)"))
    L += table(["파일", "SHA-256", "결과 JSON에서 일치"], rows)
    L += ["", "결과 파일의 SHA-256이다.", ""]
    rows = []
    for a in ("s32", "s33", "s34"):
        for t in TAGS:
            name = f"{STEMS[a]}_{t}.json"
            rows.append((f"`results/{name}`", f"`{sha(RESULTS / name)}`"))
    L += table(["파일", "SHA-256"], rows)
    fz = R["s32"]["q12_ts"]["regression"]["frozen_files_sha256"]["before"]
    rows = []
    for name, rec in fz.items():
        runs_ok = all(R[a][t]["regression"]["frozen_files_sha256"][w][name]["match"] for a in STEMS for t in TAGS for w in ("before", "after"))
        got = sha(HERE / name)
        rows.append((f"`{name}`", f"`{rec['expected_D21']}`", "같음 15/15" if runs_ok else "다름", "같음" if got == rec["expected_D21"] else "다름"))
    L += ["", "동결 파일 넷(결정 기록 D21의 값)이다.", ""]
    L += table(["동결 파일", "SHA-256 (D21)", "실행 전, 실행 후 (15개 결과)", "문서 작성 때 직접 계산"], rows)
    L += [""]
    return L


# ---------------------------------------------------------------------------------------------- main
def build():
    s32L, v32 = s32_section()
    s34L, sv34, tok34 = s34_section()
    body = head() + commands_section() + definitions_section() + s32L + s33_section() + s34L + regression_section()
    return body, v32, sv34, tok34


def main(argv=None):
    ap = argparse.ArgumentParser(description="writes the S32, S33, S34 results document from the stored results")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    a = ap.parse_args(argv)
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"REFUSED: {out} already exists")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    R.update({k: {t: j(f"{STEMS[k]}_{t}.json") for t in TAGS} for k in STEMS})
    check_inputs()
    body, v32, sv34, tok34 = build()
    text = "\n".join(body) + "\n"
    for bad in ("—", "–"):
        if bad in text:
            raise SystemExit("REFUSED: the document contains an em dash or en dash")
    if any("一" <= ch <= "鿿" for ch in text):
        raise SystemExit("REFUSED: the document contains a Chinese character")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "x", encoding="utf-8", newline="\n") as f:
        f.write(text)
    print(f"wrote {out} ({len(text)} characters, {text.count(chr(10))} lines)")
    print("S32 values:", {k: v32[k] for k in ("m", "D", "x", "y", "unchanged")})
    print("S34 abc:", sv34["abc"], "body rule:", sv34["body_rule"])
    print("S34 tokens:", tok34)


if __name__ == "__main__":
    main()
