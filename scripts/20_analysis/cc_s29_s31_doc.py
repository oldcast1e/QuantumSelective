# -*- coding: utf-8 -*-
"""Writes docs/02_evidence/44_s29_s31_results_v01.md from the stored S29, S30, S31 results (no analysis value is computed here).

Plan: docs/03_protocols/06_audit_response_plan_v15.md sections 4 and 5. Every number in the document is read from
results/cc_s29_round_charge_<tag>.json, results/cc_s30_stage_risk_<tag>.json and results/cc_s31_conformal_tuned_<tag>.json for the
five tags and rounded once. The three fixed sentences of plan section 5 are filled by the functions of the analysis scripts
(S29.sentence_values, S30.condition, S31.sentence_values), which read the same result files. File hashes are computed when the
document is written. The document is never overwritten (exclusive create).

Usage:  python scripts/20_analysis/cc_s29_s31_doc.py [--out PATH]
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
import cc_s17_frontier_gap as S17  # noqa: E402
import cc_s29_round_charge as S29  # noqa: E402
import cc_s30_stage_risk as S30  # noqa: E402
import cc_s31_conformal_tuned as S31  # noqa: E402

DEFAULT_OUT = ROOT / "docs" / "02_evidence" / "44_s29_s31_results_v01.md"
TAGS = ["q12_ts", "sb_ts", "q12_ts_cf", "sb_ts_cf", "mg_ts"]
NAME = {"q12_ts": "Credit Card (q12_ts)", "sb_ts": "Spambase (sb_ts)", "q12_ts_cf": "Credit Card 확인 시드 (q12_ts_cf)",
        "sb_ts_cf": "Spambase 확인 시드 (sb_ts_cf)", "mg_ts": "MAGIC (mg_ts)"}
ROLE = {"q12_ts": "메인 시드 0~19", "sb_ts": "메인 시드 0~19", "q12_ts_cf": "확인 시드 20~29, 기술 값",
        "sb_ts_cf": "확인 시드 20~39, 기술 값", "mg_ts": "세 번째 데이터셋, 시드 0~19, 기술 값(판정 항목 아님)"}
STEMS = {"s29": "cc_s29_round_charge", "s30": "cc_s30_stage_risk", "s31": "cc_s31_conformal_tuned"}
SCRIPT = {"s29": "cc_s29_round_charge.py", "s30": "cc_s30_stage_risk.py", "s31": "cc_s31_conformal_tuned.py"}
FILES_HASHED = ["scripts/20_analysis/cc_s29_round_charge.py", "scripts/20_analysis/cc_s30_stage_risk.py",
                "scripts/20_analysis/cc_s31_conformal_tuned.py", "scripts/20_analysis/run_s29_s31.py",
                "scripts/20_analysis/cc_s29_s31_doc.py", "tests/20_analysis/test_cc_s29_round_charge.py",
                "tests/20_analysis/test_cc_s30_stage_risk.py", "tests/20_analysis/test_cc_s31_conformal_tuned.py",
                "docs/03_protocols/06_audit_response_plan_v15.md", "docs/05_review/31_fable_audit_plan_v15.md"]


def sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def j(name):
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


R = {a: {t: j(f"{STEMS[a]}_{t}.json") for t in TAGS} for a in STEMS}


def f4(x):
    return "해당 없음" if x is None else f"{x:.4f}"


def f3(x):
    return "해당 없음" if x is None else f"{x:.3f}"


def f1(x):
    return "해당 없음" if x is None else f"{x:.1f}"


def s4(x):
    return f"{x:+.4f}"


def ci(c, fmt="{:+.4f}"):
    return "없음" if c is None else "[" + fmt.format(c[0]) + ", " + fmt.format(c[1]) + "]"


def paired_text(p, fmt="{:+.4f}"):
    if p["n"] == 0:
        return "시드 없음"
    if p["ci95_t"] is None:
        st = p["status"]
        if st == "all seeds: difference 0":
            return "모든 시드에서 차 0"
        return f"{fmt.format(p['mean'])} (구간 없음: {st})"
    return f"{fmt.format(p['mean'])} {ci(p['ci95_t'], fmt)}"


def row(*cells):
    return "| " + " | ".join(str(c) for c in cells) + " |"


def table(header, rows):
    return [row(*header), row(*["---"] * len(header))] + [row(*r) for r in rows]


def hms(ts):
    return ts.replace("T", " ")


# ---------------------------------------------------------------------------------------------- sections
def head():
    plan_sha = sha(ROOT / S29.PLAN_REL)
    return ["---", "title: S29, S30, S31 결과 (회차당 요금, 종료 단계별 선택 위험, 목표에 맞춘 conformal reject)",
            "project: QuantumSelective", "date: 2026-11-21", "status: 완료",
            "tags: [evidence, QuantumSelective, S29, S30, S31, plan-v15, reviewer6]", "---", "",
            "# S29, S30, S31 결과 (계획 v15)", "",
            "계획 [[projects/QuantumSelective/docs/03_protocols/06_audit_response_plan_v15|v15]]의 1절(S29), 2절(S30), 3절(S31)을 다섯 태그에서 "
            f"한 번씩 실행한 기록이다. 정의는 계획(SHA-256 `{plan_sha}`)이 고정했고, 감사 "
            "[[projects/QuantumSelective/docs/05_review/31_fable_audit_plan_v15|31]]의 필수 수정 R1~R14가 반영된 확정본이다. 새 학습은 없고 "
            "저장된 확률(`results/instances/`)과 저장된 S6, S8, S11, S23, S26, A4 결과만 썼다. 이 문서의 값은 모두 결과 JSON "
            "(`results/cc_s29_round_charge_<tag>.json`, `results/cc_s30_stage_risk_<tag>.json`, `results/cc_s31_conformal_tuned_<tag>.json`)에서 "
            "스크립트 `scripts/20_analysis/cc_s29_s31_doc.py`가 뽑아 한 번만 반올림했다. 손으로 고친 값은 없다.", "",
            "세 분석은 이미 열린 시험 분할의 기술 값이다. 끝난 판정(주 모델 채택, S3, S6의 네 조건, S24의 네 항목)은 다시 판정하지 않는다. "
            "확인 시드 태그(q12_ts_cf, sb_ts_cf)와 세 번째 데이터셋(mg_ts)의 값은 기술 값이며 판정 항목이 아니다(D44의 판정은 그대로다). "
            "결과는 보충자료에 넣는다는 사용자 결정(D48)에 따라 본문에 넣을지는 이 문서를 본 뒤 사용자가 정한다.", ""]


def commands_section():
    L = ["## 1. 실행", ""]
    rows = []
    for a in ("s30", "s29", "s31"):
        for t in TAGS:
            pv = R[a][t]["provenance"]
            argv = " ".join(pv["command_line"][1:])
            rows.append((a.upper(), NAME[t], f"`run_s29_s31.py --analyses {a} --workers {pv['workers']}` 이 부른 "
                                              f"`{SCRIPT[a]} {argv}`", hms(pv["started"]), hms(pv["created"]),
                         pv["elapsed_sec"], pv["free_memory_gb_at_start"], pv["workers"]))
    L += table(["분석", "태그", "명령", "시작", "결과 JSON 생성", "경과(초)", "시작 때 여유 메모리(GB)", "작업자"], rows)
    th = R["s29"]["q12_ts"]["provenance"]["thread_env"]
    tab = R["s29"]["q12_ts"]["provenance"]["tables"]
    L += ["", f"분석마다 실행기 `scripts/20_analysis/run_s29_s31.py`로 다섯 태그를 차례로 한 번씩 실행했다. 실행기는 mg_ts(시드 0~19)를 세 스크립트의 "
              f"`TAG_SEEDS`에 등록하고 각 스크립트의 `main`을 부른다. S29의 S23 표는 한 프로세스에서 한 번 만들어 다섯 태그에 함께 썼고(digest "
              f"`{tab['digest_sha256']}`, 각 결과의 `provenance.tables.injected_by_caller`가 참), 태그마다 저장된 S23의 digest와 같은지 대조했다. "
              f"본 실행 전에 같은 실행기로 다섯 태그 모두 `--checks-only`를 돌려 회귀 점검이 모두 통과함을 확인했다(출력 없음). CPU만 썼고 "
              f"프로세스마다 BLAS 스레드는 1이다({', '.join(f'{k}={v}' for k, v in th.items())}). 다른 프로세스는 건드리지 않았다. 시각은 로컬 시계다. "
              f"다시 돌린 본 실행은 없다.", ""]
    return L


def definitions_section():
    c29 = R["s29"]["q12_ts"]["config"]
    L = ["## 2. 정의 (계획 v15, 실행 전 고정)", ""]
    L += ["**S29 본체(결합 격자).** 입력의 측정 회차 수는 고정 예산이면 1, 사다리면 멈춘 단계의 순번(64샷 1, 128샷 2, 256샷 3, 512샷 4, 1024샷 5, "
          "마지막 단계에서 보류되거나 끝까지 미해결이면 5)이다. 비용은 cost_κ = (보정 평균 샷) + κ × (보정 평균 회차)이고 κ ∈ {0, 16, 64, 256}은 회차당 "
          "요금을 샷 단위로 적은 값이다. 16은 이 논문이 다루는 가장 작은 측정 묶음(S23의 16샷 증분), 64는 사다리의 첫 단계이자 가장 작은 고정 예산, 256은 "
          "본문의 주 예산이며 대표 값은 κ = 64다. 예산과의 비교는 옮긴 비용 s_κ = (보정 평균 샷) + κ × (보정 평균 회차 - 1) ≤ B + 1e-9로 한다. 이는 "
          "cost_κ ≤ B + κ와 같고 첫 회차 뒤의 회차마다 κ샷어치의 요금을 매기는 것과 같다. 고정 예산의 평균 회차는 정확히 1로 둔다. 인증 집합은 본선 절차 "
          "그대로(결합 격자 360개 구성, 18개 사슬, λ 내림차순 고정 순서 검정, 사슬당 δ/54)이고 κ와 무관하다. 선택은 `A1.select_and_deploy`를 고치지 "
          "않고 `cal_cost` 인자에 s_κ를 넘겨서 한다(인증된 구성 가운데 s_κ ≤ B + 1e-9인 것 중 보정 커버리지가 가장 큰 것, 동률은 A1의 순서). "
          "시험 값은 배포 구성을 `default_rng(2000 + seed)`로 다시 뽑아 구했다.", "",
          "**S29 부속 (b)(비교 격자 계열의 회차).** S23의 계열(Q0p, Q1, Q2, Q3, Q4a, Q4b)과 S6의 정책 E(사다리), C(조기 보류 사다리 ED)를 저장된 구성 "
          "(λ, δ_shot)에서 다시 결정했다(새 인증 없음). S23 계열은 분할마다 16샷 증분 기록 하나를 함께 쓰고, E와 C는 원래 증분의 기록 하나를 함께 쓴다. "
          "입력의 회차 수는 그 계열의 점검 시각 가운데 정지 시각 이하인 것의 수다. 끝까지 미해결인 입력과 마지막 시각에 멈춘 입력은 점검 시각 전부"
          f"({', '.join(f'{F} {n}' for F, n in c29['families_part_b']['n_check_times'].items())})이고, 교집합이 비어 보류된 입력은 그 시각까지의 수다. "
          "점검 시각 하나를 한 회차로 센다(두 점검 시각 사이의 샷을 한 묶음으로 낸다). tcost_κ = (시험 평균 샷) + κ × (시험 평균 회차), κ ∈ {16, 64, 256}이고 "
          "보정 기록의 같은 값도 저장했다. 같은 시드의 차는 S23의 계열은 Q0p에 대해, C는 E에 대해(같은 기록을 쓰는 짝) 두 쪽이 모두 인증된 시드로 구했다.", "",
          "**S30(종료 단계별 선택 위험).** 인증의 대상은 전체 선택 위험이고, 이 표는 사다리가 수락한 입력을 멈춘 단계별로 나눈 진단이다. 대상 (가)는 비교 격자"
          "(28 λ × 3 δ_shot, Bonferroni δ/84)에서 사다리 계열만으로 인증해 배포한 구성(저장된 S11의 `ladder`와 같음)이고, 대상 (나)는 결합 격자의 배포"
          "(저장된 S8 `fs_d54`) 가운데 정책이 사다리인 (시드, B)를 B ∈ {256, 512, 1024}마다 모은 것이다. 단계 s마다 수락 수 n_acc(s), 그 가운데 틀린 수 "
          "n_err(s), 보류 수 n_def(s)를 세고(끝까지 미해결인 입력은 n_def(5)), 시드에 걸쳐 합산한다. 합산 오류율 n_err(s)/n_acc(s)에 붙인 Clopper-Pearson "
          "95% 구간은 서술용이다(시드마다 분류기와 문턱이 다르고 시험 분할이 시드 사이에 겹친다). 비교 기준은 ᾱ(그 표에 들어간 시드의 α의 단순 평균)와 "
          "ᾱ_w(s)(단계 s의 수락 수로 가중한 α의 평균)이며 둘 가운데 작은 쪽을 기준으로 쓴다. 표 (가)에는 그 단계 수락이 30건 이상인 시드만으로 낸 단계별 "
          "오류율의 시드 평균과 같은 시드들의 α 평균을 함께 적었다. 표 (나)에는 합산 계수만 싣는다.", "",
          "**S31(목표에 맞춘 conformal reject).** 예측 집합은 A4의 B3(QCP 점수, 보정 분할 점수의 conformal 분위수, M샷의 계수, 무작위화하지 않은 판)이고 "
          "샷 기록은 A4의 것(공유 시험 기록, 보정 기록의 앞 M샷)이다. 수준 격자는 ε = k/1000, k = 1, ..., 400이다. 추정값은 원문의 식 (17)인 "
          "ê(ε) = (nε - e)/s(n은 추정에 쓰는 입력 수, e와 s는 그 입력들의 빈 집합 수와 단일 원소 집합 수)이고 s = 0인 ε은 후보가 아니다. 선택 규칙은 "
          "ê(ε) ≤ α인 후보 가운데 추정에 쓴 입력의 단일 원소 비율이 가장 큰 ε, 동률이면 작은 ε이며 후보가 없으면 답하지 않는다(커버리지 0). 이 규칙은 원문의 "
          "추정식을 쓴 이 논문의 선택 규칙이다. V1(대표 값)은 보정 분할의 입력과 보정 기록으로 추정한다. 같은 입력의 라벨로 분위수를 정하므로 원문의 쓰임과 "
          "다르다. V2는 시험 분할의 입력(라벨 없이)과 시험 기록으로 추정한다(원문의 쓰임). V2는 수준 선택에 시험 입력을 쓴다. 비교 대상 π_M은 비교 격자에서 "
          "인증된 고정 예산(저장된 S11 `fixed9`)이다. π_M의 샷은 새 생성기에서 M샷을 한 번에 뽑은 것이고 V1, V2의 샷은 A4 공유 기록의 앞 M샷이어서 "
          "M = 64에서만 두 기록이 같고 나머지 M에서는 같은 분포의 서로 다른 추출이다. 시드 평균 커버리지는 선택된 ε이 없는 시드를 0으로 넣고, 평균 위험과 "
          "목표 초과 수는 답이 하나 이상인 시드로 센다. ê는 추정값이며 상계나 보장으로 쓰지 않는다.", "",
          "**공통.** 목표는 시드별 α = 0.8 × (개발 분할 전체 오류율), δ = 0.1이다. 같은 시드의 차에는 양쪽 95% t 구간을 붙이고 표준편차가 0이면 구간을 "
          "계산하지 않는다.", ""]
    return L


def regression_section():
    L = ["## 3. 회귀 점검", "",
         "아래 점검은 모두 새 통계량의 계산과 기록보다 앞서 끝났고, 하나라도 어긋나면 스크립트는 출력 없이 멈춘다. 다섯 태그의 `--checks-only`와 본 실행 모두에서 "
         "통과했다. 허용 오차는 1e-12이고 정확한 비교가 가능한 항목은 정확히 비교했다.", ""]
    L += ["**S29**", ""]
    rows = []
    for t in TAGS:
        r = R["s29"][t]["regression"]
        st = r["structural"]["main_tags_kappa0_ladder_B_ge_256"]
        fb = r["families_part_b"]
        rows.append((NAME[t], f"{r['kappa0_equals_stored_S8_fs_d54']['n_seeds']}개 시드 × 5개 예산, 정확히 같음",
                     f"{r['ladder_cal_mean_shots_equal_config_decisions_cost']['n_configurations']}개, 정확히 같음",
                     "정확히 같음", "통과",
                     " + ".join(f"{k} {v['value']}" for k, v in st["parts"].items()) + f" = {st['total']}",
                     "같음" if fb["table_digest"]["equal"] else "다름", f"{fb['n_seeds']}개 시드, 최대 차 {fb['max_abs_diff']}"))
    L += table(["태그", "κ = 0의 `by_budget`(모든 키), n_certified, chain_prefix_len, α, n_cal = 저장된 S8 `fs_d54`",
                "사다리 60개 구성의 보정 평균 샷 = `config_decisions` 비용", "배포 구성을 다시 뽑은 시험 커버리지, 위험, 평균 샷 = `by_budget`",
                "구조 점검(고정 배포의 κ 불변, 보정 커버리지가 κ에 대해 늘지 않음, 모든 (시드, B, κ)에 배포)",
                "두 메인 태그의 κ = 0 사다리 배포 수(B ≥ 256) = 48", "S23 표 digest = 저장된 S23",
                "부속 (b): S23 계열 6개, E, C의 값 = 저장된 S23, S6, S11, S26"], rows)
    L += ["", "부속 (b)에서 대조한 값: S23 계열마다 시험 커버리지, 시험 평균 샷, 시험 위험, `c_s`(1e-12), 보정 수락 수, `n_test_early_deferral`, "
              "교집합이 비어 보류된 수(보정, 시험, 정수). E와 C의 시험 커버리지, 시험 평균 샷(1e-12), `stop_stage_accepted`, `stop_stage_not_accepted`, "
              "보정 수락 수(정수). C의 보정 평균 샷은 저장된 S26의 `ED.c_s`, E의 보정 평균 샷은 저장된 S11의 `c_s_ladder_cal_shots`와 대조했다. "
              "48의 출처는 메인 태그 실행에서는 그 태그의 계산 값과 다른 메인 태그의 저장된 S8이고, 그 밖의 태그에서는 두 메인 태그의 저장된 S8이다.", ""]
    L += ["**S30**", ""]
    rows = []
    for t in TAGS:
        r = R["s30"][t]["regression"]
        rows.append((NAME[t], f"{r['ga_ladder_record_equals_stored_S11']['n_seeds']}개 시드(인증 "
                              f"{r['ga_ladder_record_equals_stored_S11']['n_certified']}), 통과",
                     f"{r['ga_stage_counts_equal_stored_S6_E']['n_seeds']}개 시드, 정수로 같음",
                     ", ".join(f"B = {B}: {n}건" for B, n in r["na_redraw_equals_stored_S8_fs_d54"]["n_deployments"].items())
                     + ", 정확히 같음", "통과"))
    L += table(["태그", "(가) `S11.ladder_record`(구성, 보정 수락 수 등) = 저장된 S11 `ladder`; Σn_acc/n_test, Σn_err/Σn_acc, 시험 평균 샷 = "
                "`test_cov`, `test_risk`, `test_shots`",
                "(가) 단계별 n_acc(s), n_def(s) = 저장된 S6 `policies.E`의 단계별 수, 단계 합 = 시험 분할 크기",
                "(나) 사다리 배포의 다시 뽑은 시험 커버리지, 위험, 평균 샷 = 저장된 S8 `fs_d54`", "α = 저장된 S8, S11, S6"], rows)
    L += ["", "**S31**", ""]
    rows = []
    for t in TAGS:
        r = R["s31"][t]["regression"]
        a4 = r["a4_six_levels_five_M_equal_stored_A4"]
        a4t = (f"{a4['n_cells']}칸(시드 × 6개 수준 × 5개 M), 최대 차 {a4['max_abs_diff']}" if "n_cells" in a4
               else "A4 회귀 기준 없음(기록은 M = 64 대조로 확인)")
        m = r["m64_record_equals_stored_S11_fixed9_64"]
        rows.append((NAME[t], a4t, f"{m['n_seeds']}개 시드(인증 {m['n_certified_checked']}), 통과"))
    L += table(["태그", "A4의 여섯 수준 × 다섯 M: 시험 답 비율, 오류율, Q, frac_empty, frac_singleton, 시험 묶음의 ê = 저장된 `cc_a4_baselines_<tag>.json` "
                "(ê는 `sigma_hat_marginal`)",
                "저장된 S11 `fixed9[\"64\"]`의 (λ, δ_shot)을 A4 기록의 M = 64 계수에 `E2.fixed_decide`로 적용한 보정 수락 수, 시험 커버리지, 시험 위험, "
                "목표 충족 표시 = 저장값"], rows)
    L += [""]
    return L


def hashes_section():
    L = ["## 4. 해시와 동결 파일", "", "스크립트, 시험, 계획, 감사 문서의 SHA-256이다(문서 작성 때 계산). 결과 JSON에 기록된 값과의 일치를 함께 적었다.", ""]
    rows = []
    for f in FILES_HASHED:
        h = sha(ROOT / f)
        name = Path(f).name
        ok = "해당 없음"
        for a in STEMS:
            if name == SCRIPT[a]:
                ok = "예 (5개 결과)" if all(R[a][t]["provenance"]["script_sha256"] == h for t in TAGS) else "아니오"
        if name == "06_audit_response_plan_v15.md":
            ok = "예 (15개 결과의 `plan_sha256`)" if all(R[a][t]["provenance"]["plan_sha256"] == h for a in STEMS for t in TAGS) else "아니오"
        if name == "31_fable_audit_plan_v15.md":
            ok = "예 (15개 결과의 `audit_sha256`)" if all(R[a][t]["provenance"]["audit_sha256"] == h for a in STEMS for t in TAGS) else "아니오"
        rows.append((f"`{f}`", f"`{h}`", ok))
    L += table(["파일", "SHA-256", "결과 JSON에서 일치"], rows)
    L += ["", "결과 파일의 SHA-256이다.", ""]
    rows = []
    for a in ("s30", "s29", "s31"):
        for t in TAGS:
            name = f"{STEMS[a]}_{t}.json"
            rows.append((f"`results/{name}`", f"`{sha(RESULTS / name)}`"))
    L += table(["파일", "SHA-256"], rows)
    L += ["", "입력으로 읽은 저장 결과(S6, S8, S11, S23, S26, A4)의 SHA-256은 각 결과 JSON의 `provenance.stored_file_sha256`에, 시드별 덤프의 해시는 "
              "`provenance.dumps_sha256`에, 불러온 프로젝트 모듈의 해시는 `provenance.modules`에 있다.", ""]
    rows = []
    for name, exp in S17.FROZEN_EXPECTED.items():
        got = sha(HERE / name)
        runs_ok = all(R[a][t]["regression"]["frozen_files_sha256"]["before"][name]["match"]
                      and R[a][t]["regression"]["frozen_files_sha256"]["after"][name]["match"] for a in STEMS for t in TAGS)
        rows.append((f"`{name}`", f"`{exp}`", "같음 15/15" if runs_ok else "다름", "같음" if got == exp else "다름"))
    L += ["동결 파일 넷(결정 기록 D21, D40의 값)이다.", ""]
    L += table(["동결 파일", "SHA-256 (D21)", "실행 전, 실행 후 (15개 결과)", "문서 작성 때 직접 계산"], rows)
    L += [""]
    return L


# ---------------------------------------------------------------------------------------------- S29
def s29_section():
    L = ["## 5. S29 결과: 측정 회차당 요금을 넣은 비용", ""]
    L += ["표의 시험 커버리지는 배포한 시드의 평균이다(모든 (시드, B, κ)에 배포가 있다). \"위험 ≤ α\"는 시험 위험이 정의되고 그 시드의 α 이하인 배포 수다. "
          "\"κ = 0 대비 차\"는 같은 시드에서 κ의 배포와 κ = 0 배포의 시험 커버리지 차의 평균과 양쪽 95% t 구간이다.", ""]
    for t in TAGS:
        s = R["s29"][t]["summary"]
        n = R["s29"][t]["per_seed"]
        L += [f"### {NAME[t]} ({ROLE[t]})", ""]
        rows = []
        for k in S29.KAPPAS:
            sk = s[str(k)]
            rows.append([k, f"{sk['n_ladder_B_ge_256']}/{3 * len(n)}"]
                        + [f4(sk["by_budget"][str(B)]["mean_test_cov"]) for B in S29.BUDGETS]
                        + [f"{sk['n_test_risk_at_or_below_alpha_five_budgets']}/{sk['n_deployments_five_budgets']}",
                           paired_text(sk["by_budget"]["256"]["test_cov_difference_vs_kappa0_same_seed"])])
        L += table(["κ", "사다리 배포 (B ≥ 256)"] + [f"시험 커버리지 B = {B}" for B in S29.BUDGETS]
                   + ["위험 ≤ α / 배포 (다섯 예산)", "B = 256의 κ = 0 대비 차"], rows)
        L += ["", "B = 256의 배포 정책, 평균 회차, 비용", ""]
        rows = []
        for k in S29.KAPPAS:
            b = s[str(k)]["by_budget"]["256"]
            rows.append((k, ", ".join(f"{p} {c}" for p, c in sorted(b["selection_counts"].items())),
                         f3(b["mean_cal_mean_rounds"]), f3(b["mean_test_mean_rounds"]), f1(b["mean_test_mean_shots"]),
                         f1(b["mean_test_cost_kappa"]), b["n_seeds_configuration_differs_from_kappa0"]))
        L += table(["κ", "배포 정책 분포", "보정 평균 회차", "시험 평균 회차", "시험 평균 샷", "시험 cost_κ 평균", "κ = 0과 다른 구성을 배포한 시드"], rows)
        L += [""]
    L += ["### 부속 (b): 비교 격자 계열의 회차", "",
          "점검 시각 하나를 한 회차로 센다(두 점검 시각 사이의 샷을 한 묶음으로 낸다). 값은 계열이 인증된 시드의 평균이다. tcost_κ = (시험 평균 샷) + κ × "
          "(시험 평균 회차)다.", ""]
    for t in TAGS:
        fs = R["s29"][t]["families"]["summary"]
        L += [f"**{NAME[t]}**", ""]
        rows = []
        for F in S29.FAMILIES_B:
            f = fs["families"][F]
            rows.append((F, f["n_check_times"], f"{f['n_certified']}/{f['n_seeds']}", f3(f["mean_test_mean_rounds"]),
                         f1(f["mean_test_mean_shots"]), f1(f["mean_test_cost_kappa16"]), f1(f["mean_test_cost_kappa64"]),
                         f1(f["mean_test_cost_kappa256"]), f3(f["mean_cal_mean_rounds"]), f1(f["mean_cal_mean_shots"])))
        L += table(["계열", "점검 시각 수", "인증 시드", "시험 평균 회차", "시험 평균 샷", "tcost_16", "tcost_64", "tcost_256",
                    "보정 평균 회차", "보정 평균 샷"], rows)
        L += ["", "같은 시드의 차(계열 빼기 기준, 두 쪽이 모두 인증된 시드)", ""]
        rows = []
        for F, base in S29.FAMILY_BASE.items():
            p = fs["paired_same_seed"][F]
            rows.append((f"{F} - {base}", p["n_seeds_both_certified"], paired_text(p["test_mean_rounds_difference"], "{:+.3f}"),
                         paired_text(p["test_mean_shots_difference"], "{:+.1f}"),
                         paired_text(p["test_cost_kappa16_difference"], "{:+.1f}"),
                         paired_text(p["test_cost_kappa64_difference"], "{:+.1f}"),
                         paired_text(p["test_cost_kappa256_difference"], "{:+.1f}")))
        L += table(["짝", "시드 수", "시험 평균 회차의 차", "시험 평균 샷의 차", "tcost_16의 차", "tcost_64의 차", "tcost_256의 차"], rows)
        L += [""]
    return L


# ---------------------------------------------------------------------------------------------- S30
def _stage_rows(blk, seed_means):
    rows = []
    for st in blk["stages"]:
        r = [st["stage"], st["n_acc"], f4(st["share_of_accepted"]), st["n_err"], f4(st["pooled_error_rate"]),
             ci(st["cp95_descriptive"], "{:.4f}"), f4(st["alpha_mean_weighted_by_n_acc"]), f4(st["criterion_min_alpha_mean"]),
             {True: "예", False: "아니오", None: "정의 안 됨"}[st["pooled_rate_le_criterion_exact"]], st["n_def"]]
        if seed_means:
            sm = st["seed_mean_ge30"]
            r += [sm["n_seeds"], f4(sm["mean_error_rate"]) if sm["n_seeds"] else "값 없음",
                  f4(sm["mean_alpha_same_seeds"]) if sm["n_seeds"] else "값 없음"]
        rows.append(r)
    return rows


S30_HEAD = ["단계", "n_acc", "수락 몫", "n_err", "합산 오류율", "CP 95% (서술용)", "ᾱ_w(s)", "기준 min(ᾱ, ᾱ_w)", "합산 오류율 ≤ 기준", "n_def"]


def s30_section():
    L = ["## 6. S30 결과: 사다리의 종료 단계별 선택 위험", "",
         "단계 1~5는 64, 128, 256, 512, 1024샷이다. n_def(5)에는 마지막 단계에서 규칙으로 보류된 입력과 끝까지 미해결인 입력이 함께 들어간다. "
         "Clopper-Pearson 구간은 시드마다 분류기와 문턱이 다르고 시험 분할이 시드 사이에 겹치므로 서술용이다. \"합산 오류율 ≤ 기준\"은 정수 계수와 저장된 α에서 "
         "정확한 유리수 계산으로 판정했다.", ""]
    for t in TAGS:
        s = R["s30"][t]["summary"]
        ga = s["ga"]
        L += [f"### {NAME[t]} ({ROLE[t]})", "",
              f"**표 (가) 비교 격자에서 인증한 사다리.** 표에 든 시드 {ga['n_seeds']}개(인증되지 않아 뺀 시드 {ga['n_seeds_uncertified_left_out']}개), "
              f"ᾱ = {f4(ga['alpha_mean'])}, 전체 선택 위험(합산) {f4(ga['overall_pooled_selective_risk'])} "
              f"(CP 95% {ci(ga['overall_cp95_descriptive'], '{:.4f}')}), 시드 평균 시험 위험 {f4(ga['overall_seed_mean_test_risk'])}, "
              f"수락 {ga['n_acc_total']}건, 오류 {ga['n_err_total']}건.", ""]
        L += table(S30_HEAD + ["30건 이상 시드 수", "그 시드들의 단계 오류율 평균", "같은 시드의 α 평균"], _stage_rows(ga, True))
        for B in S30.JOINT_BUDGETS:
            nb = s["na"][str(B)]
            if nb["status"] != "computed":
                L += ["", f"**표 (나) 결합 격자의 사다리 배포, B = {B}.** 해당 없음(사다리 배포 0건).", ""]
                continue
            L += ["", f"**표 (나) 결합 격자의 사다리 배포, B = {B}.** 시드 {nb['n_seeds']}개({', '.join(map(str, nb['seeds']))}), "
                      f"ᾱ = {f4(nb['alpha_mean'])}, 전체 선택 위험(합산) {f4(nb['overall_pooled_selective_risk'])}, 수락 {nb['n_acc_total']}건, "
                      f"오류 {nb['n_err_total']}건.", ""]
            L += table(S30_HEAD, _stage_rows(nb, False))
        L += [""]
    return L


def s30_condition_text():
    c = S30.condition({t: R["s30"][t] for t in S30.MAIN_TAGS})
    L = ["### S30 조건의 판정 (계획 5절)", "",
         "조건: 두 메인 태그 각각에서 표 (가)의 다섯 단계 모두 n_acc(s) > 0이고 합산 오류율이 min(ᾱ, ᾱ_w(s)) 이하이며, 표 (나)의 B = 256에서 수락이 있는 "
         "모든 단계의 합산 오류율도 같은 기준 이하다. 정수 계수에서 다시 계산한 값으로 판정했다.", ""]
    rows = []
    for t in S30.MAIN_TAGS:
        pt = c["per_tag"][t]
        for tbl, key in (("(가)", "ga_stages"), ("(나) B = 256", "na_B256_stages")):
            for st in pt[key]:
                rows.append((NAME[t], tbl, st["stage"], st["n_err"], st["n_acc"],
                             f4(st["n_err"] / st["n_acc"]) if st["n_acc"] else "정의 안 됨", f4(st["criterion_min_alpha_mean"]),
                             {True: "예", False: "아니오", None: "정의 안 됨"}[st["pooled_rate_le_criterion_exact"]]))
    L += table(["태그", "표", "단계", "n_err", "n_acc", "합산 오류율", "기준", "기준 이하"], rows)
    per = ", ".join(f"{t}: (가) {'성립' if c['per_tag'][t]['ga_all_five_stages_accepted_and_at_or_below'] else '불성립'}, (나) B = 256 "
                    f"{'성립' if c['per_tag'][t]['na_B256_every_accepting_stage_at_or_below'] else '불성립'}" for t in S30.MAIN_TAGS)
    L += ["", f"판정: 조건은 {'참' if c['holds'] else '거짓'}이다({per}). "
              + ("계획의 고정 문장을 보충자료 문단에 넣는다." if c["holds"] else
                 "계획에 따라 고정 문장은 넣지 않고 표 (가), (나)와 정의 문장만 둔다. \"stage by stage\"처럼 단계별 보장으로 읽히는 표현은 쓰지 않는다."), ""]
    return L, c


# ---------------------------------------------------------------------------------------------- S31
def s31_section():
    L = ["## 7. S31 결과: 목표에 맞춘 conformal reject", "",
         "커버리지 평균은 시드 전체의 평균(선택된 ε이 없는 시드는 0)이고, 평균 위험과 \"목표 초과\"는 답이 하나 이상인 시드로 셌다. \"V - π_M\"은 같은 시드의 "
         "시험 커버리지 차(π_M이 인증되지 않은 시드는 0)의 평균과 양쪽 95% t 구간이다. π_M의 \"목표 초과\"는 저장된 S11 `fixed9`에서 `test_risk_held`가 "
         "거짓인 시드 수다. V1은 같은 입력의 라벨로 분위수를 정한 보정 입력에서 추정하므로 원문의 쓰임과 다르고, V2는 수준 선택에 시험 입력(라벨 없이)을 쓴다. "
         "π_M과 V1, V2는 M = 64에서만 같은 샷 기록을 쓰고 나머지 M에서는 같은 분포의 서로 다른 추출이다.", ""]
    for t in TAGS:
        s = R["s31"][t]["summary"]
        L += [f"### {NAME[t]} ({ROLE[t]})", ""]
        rows = []
        for M in S31.MS:
            b = s[str(M)]
            for V in S31.VARIANTS:
                v = b[V]
                e = v["selected_eps"]
                rows.append((M, V, f4(v["mean_test_cov_all_seeds_unselected_as_0"]),
                             f"{f4(v['mean_test_risk_answered'])} (n = {v['n_answered']})",
                             f"{v['n_risk_above_alpha_answered']}/{v['n_answered']}", v["n_no_selected_level"],
                             "없음" if e is None else f"{e['min']:.3f} / {e['median']:.4f} / {e['max']:.3f}",
                             paired_text(v["test_cov_minus_pi_M_same_seed"])))
            p = b["pi_M"]
            rows.append((M, "π_M", f4(p["mean_test_cov_all_seeds_uncertified_as_0"]),
                         f"{f4(p['mean_test_risk_certified'])} (인증 {p['n_certified']})",
                         f"{p['n_test_risk_held_false']}/{p['n_certified']}", "해당 없음", "해당 없음", "해당 없음"))
        L += table(["M", "규칙", "시험 커버리지 평균", "시험 위험 평균", "목표 초과 / 답한 시드", "선택된 ε이 없는 시드", "선택된 ε (최소 / 중앙 / 최대)",
                    "V - π_M (같은 시드)"], rows)
        L += [""]
    return L


# ---------------------------------------------------------------------------------------------- fixed sentences
def sentences_section(c30):
    v29 = S29.sentence_values({t: R["s29"][t] for t in S29.MAIN_TAGS})
    v31 = S31.sentence_values({t: R["s31"][t] for t in S31.MAIN_TAGS})
    L = ["## 8. 계획 5절의 고정 문안 (결과 파일에서 기계적으로 채움)", "",
         "수치는 결과에서 그대로 옮겼고 평가하는 형용사는 쓰지 않았다. 세 번째 데이터셋과 확인 시드의 값은 표에만 둔다.", ""]
    rows = []
    for k in S29.KAPPAS:
        x = v29["by_kappa"][str(k)]
        rows.append((k, f"{x['n_ladder_B_ge_256']}/{x['n_cases_B_ge_256']}", x["m_test_risk_at_or_below_alpha"], x["D_deployments"]))
    L += ["**S29.** n은 두 메인 태그, B ∈ {256, 512, 1024}의 (시드, B) 120건 가운데 κ = 64에서 배포 정책이 사다리인 수, D는 두 메인 태그, 다섯 예산의 "
          "배포 수, m은 그 가운데 시험 위험이 정의되고 그 시드의 α 이하인 수다. 다른 κ의 값은 아래 표에 둔다.", ""]
    L += table(["κ", "n (사다리 / 경우)", "m", "D"], rows)
    L += ["", f"고정 문안의 \"120\"과 \"48\"이 결과와 맞는지: {'맞음' if v29['fixed_text_consistent'] else '맞지 않음'}.", "",
          "> " + v29["sentence"], ""]
    L += ["**S30.** " + ("조건이 참이므로 다음 문장을 넣는다." if c30["holds"] else
                        "조건이 거짓이므로(6절의 판정) 고정 문장은 넣지 않는다. 보충자료에는 표 (가), (나)와 정의 문장만 둔다. 정의 문장에는 mean target의 두 "
                        "정의(시드의 단순 평균, 그 단계의 수락 수로 가중한 평균)와 둘 가운데 작은 쪽을 기준으로 썼다는 점을 적는다."), ""]
    if c30["holds"]:
        L += ["> " + c30["sentence"], ""]
    q, sb = v31["per_tag"]["q12_ts"], v31["per_tag"]["sb_ts"]
    L += [f"**S31.** 값은 V1, 메인 시드, M = 256, Credit Card, Spambase 순이다. x = {q['x']:.6f}, y = {sb['x']:.6f}(20개 시드의 시험 커버리지 평균, "
          f"선택된 ε이 없는 시드는 0), a = {q['a']}, b = {sb['a']}(답이 하나 이상인 시드 {q['n_answered']}개, {sb['n_answered']}개 가운데 시험 위험이 그 "
          f"시드의 α를 넘은 수), c = {q['c']}, d = {sb['c']}(저장된 S11 `fixed9[\"256\"]`에서 `test_risk_held`가 거짓인 시드 수). 선택된 ε이 없는 시드: "
          f"Credit Card {q['n_no_selected_level']}개, Spambase {sb['n_no_selected_level']}개. 문안의 x, y는 소수 셋째 자리로 적었다. V1의 횟수를 보장의 "
          "위반으로 부르는 낱말(\"violates\", \"fails\")은 쓰지 않는다.", "", "> " + v31["sentence"], ""]
    L += ["원고에 식 번호를 적을 때는 학술지 판본과 대조한다(아래 9절).", ""]
    return L


def notes_section():
    src = R["s31"]["q12_ts"]["config"]["source"]
    L = ["## 9. 원문 확인과 표 설명에 적을 점", "",
         f"S31의 원문은 로컬 `{src['text']}`이고 판본은 arXiv:2506.21802v1(2025-06-26)이다. 구현자가 원문에서 직접 확인한 쪽(원문 하단의 "
         "\"Page k of 18\")과 식은 다음과 같다(결과 JSON의 `config.source.confirmed`에 같은 내용이 영어로 있다).", "",
         "- 단일 원소 답의 오류 확률 σ = (ε - P(E)) / P(S): 식 (16), 6쪽(명제 2).",
         "- 라벨 없는 추정 (nε - e)/s: 식 (17), 6쪽. 결론 절, 11쪽: 라벨을 모르는 채 많은 객체를 한꺼번에 예측할 때 계산한다.",
         "- 시험 묶음에서 계산한다는 서술: 17쪽(부록 B.2, \"Say we have a test set of size n\").",
         "- 식 (54), (55): 17쪽, 식 (48)의 훈련 조건부 수준 ε̃을 쓴 변형. 이 분석에서 쓰지 않았다.",
         "- 단일 원소 수가 같은 두 수준 가운데 작은 수준을 고르라는 권고: 7쪽(6.1절)과 11쪽.", "",
         "서지 키 `szabadvary2025reject`는 학술지 판본을 가리키므로 식 번호를 원고에 적기 전에 학술지 판본과 대조한다.", "",
          "보충자료 표 설명에 적을 점(계획이 정한 것):", "",
          "- S29: κ는 첫 회차 뒤의 회차마다 매기는 샷 단위 요금이고 대표 값 κ = 64는 결과를 본 뒤 바꾸지 않았다. 네 κ의 값을 모두 싣는다. 실제 요금표로 κ를 "
          "정당화하는 문장은 날짜가 있는 1차 출처를 확인한 경우에만 쓴다.",
          "- S29 부속 (b): 점검 시각 하나를 한 회차로 센다(두 점검 시각 사이의 샷을 한 묶음으로 낸다).",
          "- S30: Clopper-Pearson 구간은 서술용이다(시드마다 분류기와 문턱이 다르고 시험 분할이 시드 사이에 겹친다). 표 (나)에는 합산 계수만 싣는다.",
          "- S31: V1은 같은 입력의 라벨로 분위수를 정하므로 원문의 쓰임과 다르다. V2는 수준 선택에 시험 입력(라벨 없이)을 쓴다. π_M과 V1, V2는 M = 64에서만 "
          "같은 샷 기록을 쓴다. 예측기는 A4의 무작위화하지 않은 판이다. ê는 추정값이며 상계나 보장으로 부르지 않는다.",
          "- 확인 시드와 mg_ts의 표에는 기술 값이라는 점을 적는다.", ""]
    return L


def main(argv=None):
    ap = argparse.ArgumentParser(description="writes the S29, S30, S31 results document from the stored results")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    a = ap.parse_args(argv)
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"REFUSED: {out} already exists")
    l30, c30 = s30_condition_text()
    body = (head() + commands_section() + definitions_section() + regression_section() + hashes_section() + s29_section()
            + s30_section() + l30 + s31_section() + sentences_section(c30) + notes_section())
    text = "\n".join(body) + "\n"
    for bad in ("—", "–"):
        if bad in text:
            raise SystemExit("REFUSED: the document contains an em dash or en dash")
    if any("一" <= ch <= "鿿" for ch in text):
        raise SystemExit("REFUSED: the document contains a Chinese character")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "x", encoding="utf-8", newline="\n") as f:
        f.write(text)
    print(f"wrote {out} ({len(text)} characters)")


if __name__ == "__main__":
    main()
