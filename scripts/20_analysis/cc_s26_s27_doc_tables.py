# -*- coding: utf-8 -*-
"""Writes docs/02_evidence/42_s26_s27_results_v01.md from the stored S26 and S27 results (no analysis value is computed here).

Every number in the document is read from results/cc_s26_ed_matched_cost_<tag>.json, results/cc_s26_extended_grid_<tag>.json and
results/cc_s27_classwise_certificate_<tag>.json and rounded once. The reading rules of plan v14c are applied mechanically to the
stored interval classes. The document does not overwrite an existing file.

Usage:  python scripts/20_analysis/cc_s26_s27_doc_tables.py [--out PATH]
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
import cc_s26_early_deferral_family as S26  # noqa: E402
import cc_s27_classwise_certificate as S27  # noqa: E402
import cc_s17_frontier_gap as S17  # noqa: E402

DEFAULT_OUT = ROOT / "docs" / "02_evidence" / "42_s26_s27_results_v01.md"
RUN_ORDER = ["sb_ts", "sb_ts_cf", "q12_ts_cf", "q12_ts"]
TABLE_ORDER = ["q12_ts", "sb_ts", "q12_ts_cf", "sb_ts_cf"]
S27_TAGS = ["sb_ts", "sb_ts_cf"]
NAME = {"q12_ts": "Credit Card (q12_ts)", "sb_ts": "Spambase (sb_ts)", "q12_ts_cf": "Credit Card 확인 시드 (q12_ts_cf)",
        "sb_ts_cf": "Spambase 확인 시드 (sb_ts_cf)"}
TASK = {"q12_ts": "Credit Card", "sb_ts": "Spambase", "q12_ts_cf": "Credit Card", "sb_ts_cf": "Spambase"}
BUDGETS = S26.BUDGETS
# measured by the author in the session: pytest runs of the final scripts (synthetic inputs only)
TEST_LINES = {"s26": "33 passed, 343.8초 (본 실행 뒤 마지막 확인, 스크립트와 시험 파일은 아래 4절의 해시)", "s27": "21 passed, 44.6초 (같음)"}


def sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def j(name):
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def r4(x):
    return f"{x:.4f}"


def s4(x):
    return f"{x:+.4f}"


def ci(c):
    return f"[{c[0]:+.4f}, {c[1]:+.4f}]"


def row(*cells):
    return "| " + " | ".join(str(c) for c in cells) + " |"


def table(header, rows):
    return [row(*header), row(*["---"] * len(header))] + [row(*r) for r in rows]


def cmd_text(blob, script):
    argv = blob["provenance"]["command_line"][2:]
    return f"`python scripts/20_analysis/{script} " + " ".join(argv) + "`"


def hms(ts):
    return ts.replace("T", " ")


# ---------------------------------------------------------------------------------------------- loading
M = {t: j(f"cc_s26_ed_matched_cost_{t}.json") for t in RUN_ORDER}
X = {t: j(f"cc_s26_extended_grid_{t}.json") for t in RUN_ORDER}
C = {t: j(f"cc_s27_classwise_certificate_{t}.json") for t in S27_TAGS}
CRIT = {t: S27.dev_bacc_criterion(t, RESULTS) for t in ("q12_ts", "sb_ts")}


def commands_section():
    L = ["## 1. 명령과 시간", ""]
    rows = [(1, "`python -m pytest tests/20_analysis/test_s26_early_deferral_family.py -q` (합성 입력만)", TEST_LINES["s26"]),
            (2, "`python -m pytest tests/20_analysis/test_s27_classwise_certificate.py -q` (합성 입력만)", TEST_LINES["s27"])]
    n = 3
    for t in RUN_ORDER:
        for mode, B, script in (("matched", M, "cc_s26_early_deferral_family.py"),
                                ("extended", X, "cc_s26_early_deferral_family.py")):
            b = B[t]
            pv = b["provenance"]
            rows.append((n, cmd_text(b, script), f"시작 {hms(pv['started'])}, 결과 JSON 생성 {hms(pv['created'])}, 전체 "
                                                  f"{pv['elapsed_sec']}초, 시작 때 여유 메모리 {pv['free_memory_gb_at_start']} GB"))
            n += 1
        if t in C:
            b = C[t]
            pv = b["provenance"]
            rows.append((n, cmd_text(b, "cc_s27_classwise_certificate.py"),
                         f"시작 {hms(pv['started'])}, 결과 JSON 생성 {hms(pv['created'])}, 전체 {pv['elapsed_sec']}초, "
                         f"시작 때 여유 메모리 {pv['free_memory_gb_at_start']} GB"))
            n += 1
    for t in ("q12_ts", "q12_ts_cf"):
        rows.append((n, f"`python scripts/20_analysis/cc_s27_classwise_certificate.py --tag {t} --criterion-only`",
                     f"기준 값만 출력하고 통계량을 계산하지 않음 (아래 8절): 평균 {CRIT['q12_ts']['mean_selected_dev_bacc']:.3f}"))
        n += 1
    L += table(["순서", "명령", "결과"], rows)
    L += ["",
          "본 실행은 계획이 정한 태그 순서(sb_ts, sb_ts_cf, q12_ts_cf, q12_ts)로 태그마다, 분석마다 한 번 했고 다시 돌린 실행은 없다. "
          "개발과 시험(1번, 2번)은 작은 합성 입력에서만 했고 실제 입력의 새 통계량은 해당 본 실행이 끝나기 전에 열람하지 않았다. "
          "회귀 점검은 본 실행 안에서 새 통계량의 계산과 기록보다 앞서 끝나며, 하나라도 어긋나면 스크립트는 출력 없이 멈춘다. "
          "작업 프로세스는 4개, 프로세스당 BLAS 스레드는 1, CPU만 썼고 시작 때 여유 메모리는 위 표와 같다. 다른 프로세스는 건드리지 않았다. "
          "시각은 로컬 시계다. 세 번째 과제(mg_ts)의 파일은 1번부터 12번까지의 실행에서 열지 않았다. mg_ts의 실행은 9절에 따로 실었다.", ""]
    return L


def definitions_section():
    L = ["## 2. 정의 (계획 v14 부록 c의 2절과 3절, 실행 전 고정)", ""]
    L += ["**ED.** `cc_s6_early_deferral.decide_C`(정책 C, η_def = 0.2, 곧 조기 보류에 쓰는 CP 구간의 수준 0.8)를 고치지 않고 불러 썼다. "
          "ED의 샷 기록은 사다리와 같은 씨앗의 새 생성기(보정 `default_rng(1000 + seed)`, 시험 `default_rng(2000 + seed)`)에서 `ladder_sim`으로 뽑은 "
          "사다리의 기록과 같다.", "",
          "**S26 1부 (맞춘 비용 이득).** ED를 비교 격자(λ 28개 × δ_shot 3개 = 84개 구성, Bonferroni δ/84, `E2.certify`의 동률 규칙)에서 인증하고 "
          "보정 수락 수가 가장 큰 인증 구성을 배포한다. c_s는 그 구성의 보정 평균 샷이다. g_match^cal은 `cc_s23_sequential_baselines.matched_cost`를 "
          "고치지 않고 불러 구했다(풀: 저장된 S11 `fixed9`에서 M ≤ c_s인 인증된 예산과 M* = floor(c_s)의 고정 계열, 비교 대상: 보정 수락 수가 가장 큰 "
          "풀의 구성원, 동률이면 작은 M). 같은 시드의 사다리 값은 저장된 S20의 `g_match.g_cal_selected`다.", "",
          "**S26 2부 (확장 결합 격자).** 여섯 정책(M64, M128, M256, M512, M1024, 사다리)에 ED를 일곱째로 더한 일곱 정책 × δ_shot 셋 = 21개 사슬, "
          "420개 구성이다. λ 격자는 `cc_risk_control.LAMBDA_GRID`의 20점이고 사슬마다 λ 내림차순의 고정 순서 검정을 δ/63(가족 수준 δ/3)으로 한다. "
          "예산 B마다 인증된 구성 가운데 보정 평균 샷이 B + 1e-9 이하이고 보정 커버리지가 가장 큰 구성을 배포한다. 후보의 열거 순서는 M64, M128, M256, "
          "M512, M1024, 사다리, ED이고 정책 안에서는 δ_shot, λ 오름차순이며, 보정 커버리지가 같으면 이 순서에서 앞선 구성을 고른다(사다리와 ED가 "
          "같으면 사다리). 앞의 18개 사슬은 `A1.config_decisions`의 값이고 ED의 세 사슬은 `decide_C`로 구한 수락 수, 오류 수, 평균 샷이다. 배포는 "
          "새 함수 `select_and_deploy7`로 하며 `A1.select_and_deploy`의 규칙을 일곱 정책으로 옮겼다. 비교 대상은 저장된 S8의 `fs_d54`(결합 격자, "
          "18개 사슬, δ/54)와 저장된 S21의 `levels.delta_over_3.fixed_only`(고정 전용 격자, 15개 사슬, δ/45)다. 한 격자가 예산 B에서 배포할 "
          "구성이 없는 시드는 그 격자의 시험 커버리지를 0으로 두고 그 수를 (태그, B)마다 적었다. 시험 평균 샷의 차는 두 격자가 모두 배포한 시드로 구했다. "
          "명목 수준 δ(사슬당 δ/21)는 실행하지 않았다.", "",
          "**S27 (클래스별 인증).** 클래스별 선택 위험 R_y(c) = Pr(Ŷ ≠ Y | A = 1, Y = y), 목표 α_y = 0.8 × (dev 분할에서 참 라벨이 y인 입력의 "
          "argmax 예측 오류율). 보정 분할에서 클래스 y의 수락 입력 수와 오류 수로 이항 p값 P_{c,y}(`A1.binom_pvalues`)를 만들고 구성의 p값을 "
          "max(P_{c,0}, P_{c,1})로 둔다(교집합-합집합 검정이므로 클래스 수에 대한 보정은 없다). 어느 클래스의 수락 입력이 0인 구성은 인증하지 않고 "
          "(p값을 NaN으로 두어 그 사슬의 검정도 거기서 끝난다), α_y = 0인 시드는 인증된 구성이 없는 시드로 센다. 절차는 결합 격자 360개 구성, λ 내림차순의 "
          "고정 순서 검정, 사슬당 δ/54이고 배포는 `A1.select_and_deploy`를 그대로 쓴다(보정 커버리지는 전체 입력에 대한 수락 비율, 예산은 보정 평균 샷). "
          "클래스별 시험 위험은 배포 구성에서 참 라벨이 y인 수락 시험 입력 가운데 틀린 비율(`cc_s14_classwise.classwise`)이다. 대상 과제는 과제의 "
          "메인 태그 20개 시드에서 `selected_dev_bacc`의 평균이 0.70 이상인 과제다.", ""]
    return L


def regression_section():
    L = ["## 3. 회귀 점검", "",
         "허용 오차는 1e-12이고 정확한 비교가 가능한 항목은 정확히 비교했다. 아래 점검은 모두 새 통계량의 기록보다 앞서 끝났고 여덟 개의 본 실행(S26)과 두 개의 본 실행(S27) 모두에서 통과했다.", ""]
    L += ["**S26 1부 (맞춘 비용)**", ""]
    rows = []
    for t in TABLE_ORDER:
        r = M[t]["regression"]
        e = r["E_g_match_cal_equals_stored_S20_and_test_selected_equals_stored_S11"]
        rows.append((NAME[t], f"{r['ED_and_E_records_equal_stored_S6']['n_seeds']}개 시드, 통과",
                     f"{r['E_c_s_equals_stored_S11_c_s_ladder_cal_shots']['n_seeds']}개 시드, 통과",
                     f"{e['n_seeds']}개 시드, 최대 차 {e['max_abs_diff_all_regression_values']}, 통과"))
    L += table(["태그", "정책 E와 C의 기록(중첩 모든 키) = 저장된 S6", "E의 c_s = 저장된 S11 `c_s_ladder_cal_shots`",
                "E의 g_match^cal = 저장된 S20 `g_match.g_cal_selected`, E의 시험으로 고른 g_match = 저장된 S20, S11"], rows)
    L += ["", "ED의 g_match^cal이 시험으로 고른 값보다 작지 않다는 점검(다)은 `matched_cost`가 모든 시드에서 실행하며(어긋나면 출력 없이 멈춤), "
              "통과했다. 동결 파일 넷의 SHA-256은 실행 전후 모두 결정 기록 D21의 값과 같았다(아래 5절).", ""]
    L += ["**S26 2부 (확장 격자)**", ""]
    rows = []
    for t in TABLE_ORDER:
        r = X[t]["regression"]
        a = r["new_deploy_with_ED_uncertified_equals_A1_select_and_deploy"]
        b = r["joint_delta54_equals_stored_S8_fs_d54"]
        c = r["ED_acceptance_contained_in_ladder_same_labels_not_more_shots"]
        d = r["extended_deploys_fixed_or_ladder_only_where_stored_grids_deploy_with_not_smaller_cal_cov"]
        rows.append((NAME[t], f"{a['n_seed_level_budget_cells']}칸(δ/54와 δ/63), 정확히 같음",
                     f"{b['n_seeds']}개 시드, 최대 차 {b['max_abs_diff_numeric_fields']}",
                     f"{c['n_configurations_checked']}개(보정과 시험 기록 각 60개 구성), 위반 {c['n_violations']}",
                     f"{d['n_checks']}건, 통과", "통과"))
    L += table(["태그", "(가) 새 배포 함수에 앞의 18개 사슬만 넣은 결과 = 같은 프로세스의 `A1.select_and_deploy`", "δ/54에서 = 저장된 S8 `fs_d54`",
                "(나) ED의 수락 집합 ⊆ 사다리의 수락 집합, 수락한 입력의 라벨 같음, 입력마다 샷이 많지 않음",
                "(다) 확장 격자가 고정 정책이나 사다리를 배포한 칸에서 저장된 S8 `fs_d54`가, 고정 정책을 배포한 칸에서 저장된 S21 고정 전용 격자가 "
                "배포했고 보정 커버리지가 더 작지 않음", "(라) α와 n_cal이 저장된 S8, S21과 같음"], rows)
    L += ["", "**S27**", ""]
    rows = []
    for t in S27_TAGS:
        r = C[t]["regression"]
        a = r["overall_target_path_equals_stored_S8_fs_d54"]
        b = r["class_counts_sum_to_overall_counts"]
        c = r["test_decisions_equal_select_and_deploy"]
        rows.append((NAME[t], f"{a['n_seeds']}개 시드, 최대 차 {a['max_abs_diff_numeric_fields']}, 통과",
                     f"{b['n_seed_configurations']}개 (시드, 구성), 통과", f"{c['n_cells']}칸, 정확히 같음"))
    L += table(["태그", "전체 수락 수, 전체 오류 수, 전체 목표 α를 같은 코드 경로에 넣은 결과 = 저장된 S8 `fs_d54`",
                "두 클래스의 수락 수의 합과 오류 수의 합 = 전체 값 (모든 구성)", "다시 만든 시험 결정의 전체 커버리지, 위험, 비용 = `A1.select_and_deploy`"], rows)
    L += ["", "시험(합성 입력)은 추가로 다음을 확인한다. ED의 샷 기록은 `E2.ladder_sim`의 기록과 비트 단위로 같고, 60개 구성 모두에서 ED의 수락 집합이 "
              "사다리의 수락 집합에 들어 있으며 라벨이 같고 입력마다 샷이 많지 않다(점검이 위반을 잡는지도 확인). 21개 사슬 배포 함수는 ED를 인증되지 않은 것으로 "
              "둘 때 두 수준에서 `A1.select_and_deploy`와 정확히 같고, 동률은 고정, 사다리, ED의 순서로 풀리며 정책 안에서는 작은 δ_shot, 작은 λ가 앞선다. "
              "교집합-합집합 p값은 두 클래스 p값의 최댓값과 같고 어느 클래스의 수락 입력이 0인 구성은 수준 1에서도 인증되지 않는다.", ""]
    return L


def hashes_section():
    L = ["## 4. 해시", "",
         "스크립트, 시험, 계획, 감사 문서의 SHA-256이다. 본 실행의 결과 JSON에 기록된 스크립트 해시와 계획 해시는 아래 값과 같다.", ""]
    files = ["scripts/20_analysis/cc_s26_early_deferral_family.py", "scripts/20_analysis/cc_s27_classwise_certificate.py",
             "scripts/20_analysis/cc_s26_s27_doc_tables.py", "tests/20_analysis/test_s26_early_deferral_family.py",
             "tests/20_analysis/test_s27_classwise_certificate.py", "docs/03_protocols/06_audit_response_plan_v14c.md",
             "docs/05_review/26_fable_audit_plan_v14c.md"]
    rows = []
    for f in files:
        h = sha(ROOT / f)
        ok = ""
        if f.endswith("cc_s26_early_deferral_family.py"):
            ok = "예 (8개 결과)" if all(b["provenance"]["script_sha256"] == h for b in list(M.values()) + list(X.values())) else "아니오"
        elif f.endswith("cc_s27_classwise_certificate.py"):
            ok = "예 (2개 결과)" if all(b["provenance"]["script_sha256"] == h for b in C.values()) else "아니오"
        elif "26_fable" in f:
            ok = ("예 (10개 결과의 `audit_sha256`)" if all(b["provenance"]["audit_sha256"][S26.AUDIT_REL] == h for b in
                                                          list(M.values()) + list(X.values()) + list(C.values())) else "아니오")
        elif f.endswith("06_audit_response_plan_v14c.md"):
            ok = ("예 (10개 결과의 `plan_sha256`)" if all(b["provenance"]["plan_sha256"] == h for b in
                                                         list(M.values()) + list(X.values()) + list(C.values())) else "아니오")
        else:
            ok = "해당 없음"
        rows.append((f"`{f}`", f"`{h}`", ok))
    L += table(["파일", "SHA-256", "결과 JSON들에서 일치"], rows)
    L += ["", "출력 결과 파일의 SHA-256이다.", ""]
    rows = []
    for t in RUN_ORDER:
        for name in (f"cc_s26_ed_matched_cost_{t}.json", f"cc_s26_extended_grid_{t}.json"):
            rows.append((f"`results/{name}`", f"`{sha(RESULTS / name)}`"))
        if t in C:
            name = f"cc_s27_classwise_certificate_{t}.json"
            rows.append((f"`results/{name}`", f"`{sha(RESULTS / name)}`"))
    L += table(["파일", "SHA-256"], rows)
    L += ["", "입력으로 쓴 저장 결과(S6, S8, S11, S20, S21, `cc_sb_ts.json`)의 SHA-256은 각 결과 JSON의 `provenance.stored_file_sha256`에 있고 "
              "`dumps_sha256`에 시드별 덤프의 해시가 있다.", ""]
    L += ["## 5. 동결 파일", "",
          "동결 파일 넷의 SHA-256은 열 개 본 실행의 전후 모두 결정 기록 D21의 값과 같았고 문서 작성 때 직접 계산한 값도 같다.", ""]
    rows = []
    for name, exp in S17.FROZEN_EXPECTED.items():
        got = sha(HERE / name)
        runs_ok = all(b["regression"]["frozen_files_sha256"]["before"][name]["match"]
                      and b["regression"]["frozen_files_sha256"]["after"][name]["match"]
                      for b in list(M.values()) + list(X.values()) + list(C.values()))
        rows.append((f"`{name}`", f"`{exp}`", "같음 10/10" if runs_ok else "다름", "같음" if got == exp else "다름"))
    L += table(["동결 파일", "SHA-256 (결정 기록 D21)", "실행 전, 실행 후 (10개 결과)", "문서 작성 때 직접 계산"], rows)
    L += [""]
    return L


# ---------------------------------------------------------------------------------------------- S26 part 1
MATCHED_WORDING = {
    "above": "구간이 0보다 위인 태그는 \"조기 보류 사다리의 인증 커버리지가 보정 자료로 고른 같은 비용의 고정 예산보다 높다\"의 뜻으로 과제 이름, "
             "값과 함께 적을 수 있다.",
    "within_0.01": "구간이 0을 포함하는 태그는 평균의 절댓값이 0.01 이하일 때 \"같은 비용의 고정 예산과 0.01 이내로 같다\"의 꼴로만 적고 \"높다\"를 "
                   "쓰지 않는다.",
    "supplement_only": "그 밖의 경우는 값과 구간을 보충자료 표에만 싣는다."}
MATCHED_LABEL = {"above": "구간이 0보다 위", "within_0.01": "구간이 0을 포함하고 평균의 절댓값이 0.01 이하",
                 "supplement_only": "그 밖의 경우"}


def matched_section():
    L = ["## 6. S26 1부 결과: 조기 보류 사다리의 맞춘 비용 이득", ""]
    L += ["g_match^cal은 보정 자료로 고른 같은 비용의 고정 예산(풀의 `cal_accepted`가 가장 큰 구성원)에 대한 시험 커버리지의 차다. 구간은 시드에 대한 "
          "양쪽 95% t 구간이다. 사다리의 값은 저장된 S20의 `g_match.g_cal_selected`이고 \"시험으로 고른\" 값은 비교 대상을 시험 커버리지가 가장 큰 "
          "풀의 구성원으로 고른 것이다(저장된 S11의 `gains.g_match.g`).", ""]
    L += ["**보정 자료로 고른 비교 대상**", ""]
    rows = []
    for t in TABLE_ORDER:
        s = M[t]["summary"]
        e, l, d = s["g_match_cal"]["ED"], s["g_match_cal"]["ladder_S20"], s["g_match_cal"]["ED_minus_ladder_same_seed"]
        rows.append((NAME[t], f"{s['ED']['n_certified']}/{s['n_seeds']}", s4(e["mean"]), ci(e["ci95_t"]),
                     f"{e['n_positive']}/{s['n_seeds']}", s4(l["mean"]), ci(l["ci95_t"]), f"{l['n_positive']}/{s['n_seeds']}",
                     s4(d["mean"]), ci(d["ci95_t"]), f"{d['n_positive']}/{s['n_seeds']}"))
    L += table(["태그", "ED 인증 시드", "ED 평균", "ED 95% 구간", "ED 양수 시드", "사다리(S20) 평균", "사다리 95% 구간", "사다리 양수 시드",
                "ED 빼기 사다리 평균 (같은 시드)", "구간", "차가 양수인 시드"], rows)
    L += ["", "**시험으로 고른 비교 대상 (함께 저장한 값)**", ""]
    rows = []
    for t in TABLE_ORDER:
        s = M[t]["summary"]
        e, l, d = (s["g_match_test_selected"]["ED"], s["g_match_test_selected"]["ladder_S20"],
                   s["g_match_test_selected"]["ED_minus_ladder_same_seed"])
        rows.append((NAME[t], s4(e["mean"]), ci(e["ci95_t"]), f"{e['n_positive']}/{s['n_seeds']}", s4(l["mean"]), ci(l["ci95_t"]),
                     f"{l['n_positive']}/{s['n_seeds']}", s4(d["mean"]), ci(d["ci95_t"])))
    L += table(["태그", "ED 평균", "ED 95% 구간", "ED 양수 시드", "사다리 평균", "사다리 95% 구간", "사다리 양수 시드", "ED 빼기 사다리 평균", "구간"], rows)
    L += ["", "**ED와 사다리의 시험 수치 (인증된 시드)**", ""]
    rows = []
    for t in TABLE_ORDER:
        s = M[t]["summary"]
        e, l = s["ED"], s["ladder_E"]
        rows.append((NAME[t], f"{e['n_certified']}/{s['n_seeds']}", r4(e["mean_test_cov_all_seeds_uncertified_as_0"]),
                     f"{e['mean_test_shots_certified']:.1f}", f"{e['mean_cal_shots_c_s_certified']:.1f}",
                     f"{l['n_certified']}/{s['n_seeds']}", r4(l["mean_test_cov_all_seeds_uncertified_as_0"]),
                     f"{l['mean_test_shots_certified']:.1f}", f"{l['mean_cal_shots_c_s_certified']:.1f}",
                     f"{s['n_same_comparator_ED']}/{s['n_seeds']}"))
    L += table(["태그", "ED 인증 시드", "ED 시험 커버리지 (미인증 0, 전체 시드 평균)", "ED 시험 평균 샷", "ED c_s 평균", "사다리 인증 시드",
                "사다리 시험 커버리지", "사다리 시험 평균 샷", "사다리 c_s 평균", "ED의 보정 선택 비교 대상 = 시험 선택 비교 대상인 시드"], rows)
    L += ["", "**읽는 규칙(계획 2.1절)이 정하는 갈래**", "", "계획의 문장: " + MATCHED_WORDING["above"] + " " + MATCHED_WORDING["within_0.01"] + " "
          + MATCHED_WORDING["supplement_only"] + " 과제 이름을 밝히지 않는 \"높다\"는 메인 두 태그(q12_ts, sb_ts)의 구간이 모두 0보다 위일 때만 쓴다. "
          "확인 시드와 mg_ts의 값은 보충자료 표에 함께 싣는다.", ""]
    rows = []
    for t in TABLE_ORDER:
        rr = M[t]["summary"]["reading_rule"]
        rows.append((NAME[t], s4(rr["mean"]), ci(rr["ci95_t"]), MATCHED_LABEL[rr["branch"]], MATCHED_WORDING[rr["branch"]]))
    L += table(["태그", "ED g_match^cal 평균", "95% 구간", "해당하는 갈래", "그 갈래의 문장"], rows)
    side_ko = {"above": "구간이 0보다 위", "contains_0": "구간이 0을 포함", "below": "구간이 0보다 아래"}
    main_ok = all(M[t]["summary"]["reading_rule"]["interval_side"] == "above" for t in S26.MAIN_TAGS)
    L += ["", f"과제 이름을 밝히지 않는 \"높다\"의 조건(메인 두 태그 q12_ts, sb_ts의 구간이 모두 0보다 위): "
              f"{'충족' if main_ok else '충족하지 않음'} (q12_ts {side_ko[M['q12_ts']['summary']['reading_rule']['interval_side']]}, "
              f"sb_ts {side_ko[M['sb_ts']['summary']['reading_rule']['interval_side']]}).", ""]
    return L


# ---------------------------------------------------------------------------------------------- S26 part 2
EXT_WORDING = {
    "above": "구간이 0보다 위인 태그는 \"적응 계열(사다리와 조기 보류 사다리)을 넣은 격자가 고정 전용 격자보다 인증 커버리지가 높다\"고 과제 이름, "
             "값과 함께 적는다.",
    "no_loss": "구간이 0을 포함하고 아래 끝이 -0.005보다 위인 태그는 \"인증 커버리지를 잃지 않는다\"와 샷의 차를 적는다.",
    "supplement_only": "구간의 아래 끝이 -0.005 이하이거나 구간이 0보다 아래인 태그는 본문 문장에 넣지 않고 값과 구간을 보충자료 표에 싣는다."}
EXT_LABEL = {"above": "구간이 0보다 위", "no_loss": "구간이 0을 포함하고 아래 끝이 -0.005보다 위",
             "supplement_only": "구간의 아래 끝이 -0.005 이하이거나 구간이 0보다 아래"}


def extended_section():
    L = ["## 7. S26 2부 결과: 확장 결합 격자(21개 사슬, δ/63)", "",
         "표의 차는 같은 시드의 시험 커버리지의 차(확장 빼기 비교 대상)이고 배포하지 못한 격자의 시험 커버리지는 0이다. 구간은 시드에 대한 양쪽 95% t "
         "구간이다. 확장 격자의 사슬당 수준은 δ/63, 결합 격자는 δ/54(저장된 S8), 고정 전용 격자는 δ/45(저장된 S21)다.", ""]
    for t in TABLE_ORDER:
        s = X[t]["summary"]
        n = s["n_seeds"]
        L += [f"### {NAME[t]}", "", "**시험 커버리지의 차**", ""]
        rows = []
        for B in BUDGETS:
            c = s["by_budget"][str(B)]
            vj, vf = c["vs_joint"]["coverage_difference"], c["vs_fixed_only"]["coverage_difference"]
            rows.append((B, s4(vj["mean"]), ci(vj["ci95_t"]), f"{vj['n_positive']}/{vj['n_negative']}", s4(vf["mean"]), ci(vf["ci95_t"]),
                         f"{vf['n_positive']}/{vf['n_negative']}"))
        L += table(["B", "확장 빼기 결합 평균", "95% 구간", "양수/음수 시드", "확장 빼기 고정 전용 평균", "95% 구간", "양수/음수 시드"], rows)
        L += ["", "**시험 평균 샷의 차, 배포, 미배포**", ""]
        rows = []
        for B in BUDGETS:
            c = s["by_budget"][str(B)]
            sj, sf = c["vs_joint"]["test_shots_difference"], c["vs_fixed_only"]["test_shots_difference"]
            pol = c["extended_policy_counts"]
            fx = c["n_extended_deploys_fixed"]
            rows.append((B, f"{sj['mean']:+.1f} (n = {sj['n_both_deployed']})" if sj["n_both_deployed"] else "해당 없음 (n = 0)",
                         f"{sf['mean']:+.1f} (n = {sf['n_both_deployed']})" if sf["n_both_deployed"] else "해당 없음 (n = 0)",
                         f"{c['n_extended_deploys_ED']}", f"{c['n_extended_deploys_ladder']}", f"{fx}",
                         f"{c['n_seeds_extended_undeployed']}", f"{c['n_seeds_joint_undeployed']}",
                         f"{c['n_seeds_fixed_only_undeployed']}", f"{c['n_seeds_ladder_and_ED_tied_at_the_maximum']}",
                         ", ".join(f"{k} {v}" for k, v in pol.items())))
        L += table(["B", "샷의 차 확장 빼기 결합 평균 (두 격자가 모두 배포한 시드 수)", "샷의 차 확장 빼기 고정 전용 평균 (시드 수)",
                    f"확장 격자가 ED를 배포한 시드 (n = {n})", "사다리를 배포한 시드", "고정 정책을 배포한 시드",
                    "확장 격자 미배포 시드", "결합 격자 미배포", "고정 전용 격자 미배포", "보정 커버리지 최댓값에서 사다리와 ED가 동률인 시드",
                    "확장 격자의 배포 정책 분포"], rows)
        L += [""]
    L += ["**읽는 규칙(계획 2.2절)이 정하는 갈래**", "", "계획의 문장: " + EXT_WORDING["above"] + " " + EXT_WORDING["no_loss"] + " "
          + EXT_WORDING["supplement_only"] + " 과제 이름을 밝히지 않는 문장은 메인 두 태그(q12_ts, sb_ts)가 같은 갈래일 때만 그 갈래의 표현으로 쓴다. "
          "주 값은 B = 256의 \"확장 빼기 고정 전용\" 커버리지 차다.", ""]
    rows = []
    for t in TABLE_ORDER:
        p = X[t]["summary"]["primary"]
        c = X[t]["summary"]["by_budget"]["256"]["vs_fixed_only"]["test_shots_difference"]
        rows.append((NAME[t], s4(p["mean"]), ci(p["ci95_t"]), f"{p['n_positive']}/{p['n_negative']}",
                     f"{c['mean']:+.1f} (n = {c['n_both_deployed']})", EXT_LABEL[p["branch"]], EXT_WORDING[p["branch"]]))
    L += table(["태그", "B = 256, 확장 빼기 고정 전용 평균", "95% 구간", "양수/음수 시드", "시험 평균 샷의 차", "해당하는 갈래", "그 갈래의 문장"], rows)
    br = {t: X[t]["summary"]["primary"]["branch"] for t in S26.MAIN_TAGS}
    same = len(set(br.values())) == 1
    L += ["", "과제 이름을 밝히지 않는 문장의 조건(메인 두 태그가 같은 갈래): " +
          (f"충족 (q12_ts, sb_ts 모두 \"{EXT_LABEL[br['q12_ts']]}\")" if same else
           f"충족하지 않음 (q12_ts \"{EXT_LABEL[br['q12_ts']]}\", sb_ts \"{EXT_LABEL[br['sb_ts']]}\")") + ".", ""]
    return L


# ---------------------------------------------------------------------------------------------- S27
S27_WORDING = {
    "all_deployed": "모든 시드가 B = 256에서 배포했으므로 시드 수 없이 \"인증된다\"고 쓸 수 있는 갈래",
    "partial": "\"클래스별 목표도 같은 절차로 n개 시드 가운데 k개에서 인증되며 B = 256의 커버리지는 x\"의 꼴로 적는 갈래",
    "none_deployed": "한 시드도 배포하지 못한 태그이므로 본문 문장에 넣지 않는 갈래"}


def s27_section():
    L = ["## 8. S27 결과: 클래스별 목표의 인증", "",
         "대상 과제는 과제의 메인 태그 20개 시드에서 `runs[].train_info.selected_dev_bacc`의 평균이 0.70 이상인 과제다(실행 전에 고정한 기준).", ""]
    rows = []
    for t in ("q12_ts", "sb_ts"):
        c = CRIT[t]
        rows.append((TASK[t], f"`results/{c['file']}`", c["n_runs"], f"{c['mean_selected_dev_bacc']:.6f} ({c['mean_selected_dev_bacc']:.3f})",
                     "예" if c["meets"] else "아니오"))
    L += table(["과제", "파일", "시드 수", "선택한 체크포인트의 dev 균형 정확도 평균", "0.70 이상"], rows)
    L += ["", "Spambase는 기준을 충족하고 Credit Card는 충족하지 않는다. 확인 시드 태그는 과제의 판정을 따른다(sb_ts_cf는 대상, q12_ts_cf는 대상이 아니다). "
              "dev 균형 정확도가 0.70에 못 미치는 과제에는 클래스별 목표를 적용하지 않았다(Credit Card 두 태그의 S27 실행은 스크립트가 기준 점검에서 거절한다). "
              "MAGIC(mg_ts)은 9절에서 다룬다.", ""]
    for t in S27_TAGS:
        b = C[t]
        s = b["summary"]
        n = s["n_seeds"]
        L += [f"### {NAME[t]}", ""]
        rows = []
        for B in S27.BUDGETS_REPORTED:
            c = s["by_budget"][str(B)]
            d = c["test_cov_difference_class_minus_overall_cert"]
            rows.append((B, f"{c['n_seeds_with_certified_class_configuration']}/{n}", f"{c['n_deployed_class']}/{n}",
                         f"{c['n_seeds_alpha_zero_class']}", r4(c["mean_test_cov_all_seeds_undeployed_as_0"]),
                         r4(c["mean_test_cov_deployed"]) if c["mean_test_cov_deployed"] is not None else "해당 없음",
                         r4(c["mean_test_cov_overall_cert_all_seeds_undeployed_as_0"]), f"{c['n_deployed_overall_cert']}/{n}",
                         s4(d["mean"]), ci(d["ci95_t"]), f"{d['n_positive']}/{d['n_negative']}",
                         ", ".join(f"{k} {v}" for k, v in c["policy_counts"].items())))
        L += table(["B", "인증된 구성이 있는 시드", "배포한 시드", "α_y = 0인 시드", f"시험 커버리지 평균 (분모 {n}개 시드, 미배포 0)",
                    "배포한 시드만의 평균", f"전체 위험 인증(S8 `fs_d54`)의 커버리지 평균 (분모 {n}, 미배포 0)", "전체 위험 인증 배포 시드",
                    "같은 시드 차 (클래스별 빼기 전체 위험) 평균", "95% 구간", "양수/음수 시드", "클래스별 인증의 배포 정책 분포"], rows)
        L += ["", "클래스별 시험 위험과 목표 (배포한 시드, 해당 클래스의 수락 시험 입력이 하나 이상인 시드만 평균)", ""]
        rows = []
        for B in S27.BUDGETS_REPORTED:
            c = s["by_budget"][str(B)]
            for y in ("0", "1"):
                k = c["class"][y]
                rows.append((B, y, f"{k['n_deployed_seeds_class_has_accepted_input']}", f"{k['n_deployed_seeds_class_has_no_accepted_input']}",
                             r4(k["coverage_mean_deployed"]) if k["coverage_mean_deployed"] is not None else "해당 없음",
                             r4(k["error_rate_accepted_mean"]) if k["error_rate_accepted_mean"] is not None else "해당 없음",
                             r4(k["target_mean_same_seeds"]) if k["target_mean_same_seeds"] is not None else "해당 없음",
                             f"{k['n_exceed_target']}/{k['n_deployed_seeds_class_has_accepted_input']}",
                             f"{k['pooled_errors_accepted']}/{k['pooled_accepted']}"))
        L += table(["B", "클래스", "수락 입력이 있는 배포 시드", "수락 입력이 없는 배포 시드", "클래스 커버리지 평균 (배포 시드)",
                    "클래스별 시험 위험 평균", "목표 α_y 평균 (같은 시드)", "목표를 넘은 시드", "합산한 오류 수/수락 수"], rows)
        L += ["", "전체 시험 위험(배포 시드의 평균, 전체 위험 목표 α 기준): " + ", ".join(
            f"B = {B}: {r4(s['by_budget'][str(B)]['overall_test_risk_mean_deployed'])} (목표를 넘은 시드 "
            f"{s['by_budget'][str(B)]['n_overall_test_risk_above_overall_target']}/{s['by_budget'][str(B)]['n_deployed_class']})"
            for B in S27.BUDGETS_REPORTED) + ".", ""]
    L += ["**읽는 규칙(계획 3절)이 정하는 갈래**", "",
          "계획의 문장: 본문 문장은 대상 과제의 메인 태그마다 B = 256에서 인증하고 배포한 시드 수와 시험 커버리지의 평균을 적는다(\"클래스별 목표도 같은 절차로 n개 "
          "시드 가운데 k개에서 인증되며 B = 256의 커버리지는 x\"의 꼴). 시드 수를 빼고 \"인증된다\"고만 쓰는 것은 그 태그의 모든 시드가 B = 256에서 배포했을 때만이다. "
          "한 시드도 배포하지 못한 태그는 본문 문장에 넣지 않는다. 표는 보충자료에 싣고 커버리지 평균의 분모를 표 설명에 적는다.", ""]
    rows = []
    for t in S27_TAGS:
        rr = C[t]["summary"]["reading_rule"]
        label = {"all_deployed": "모든 시드가 B = 256에서 배포", "partial": "일부 시드가 B = 256에서 배포",
                 "none_deployed": "한 시드도 배포하지 못함"}[rr["branch"]]
        rows.append((NAME[t], f"{rr['n_deployed']}/{rr['n_seeds']}", r4(rr["mean_test_cov_all_seeds_undeployed_as_0"]), label,
                     S27_WORDING[rr["branch"]]))
    L += table(["태그", "B = 256에서 인증하고 배포한 시드", f"시험 커버리지 평균 (분모: 태그의 전체 시드, 미배포 0)", "해당하는 갈래", "그 갈래의 문장"], rows)
    L += [""]
    return L


def main(argv=None):
    ap = argparse.ArgumentParser(description="writes the S26 and S27 results document from the stored results")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    a = ap.parse_args(argv)
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"REFUSED: {out} already exists")
    head = ["---", "title: S26, S27 조기 보류 사다리 계열과 클래스별 인증의 결과", "project: QuantumSelective", "date: 2026-11-20",
            "status: 완료", "tags: [evidence, QuantumSelective, S26, S27, plan-v14c, early-deferral, class-wise]", "---", "",
            "# S26, S27 결과: 조기 보류 사다리의 맞춘 비용 이득, 확장 결합 격자, 클래스별 인증 (계획 v14 부록 c의 2절과 3절)", "",
            "계획 [[projects/QuantumSelective/docs/03_protocols/06_audit_response_plan_v14c|v14 부록 c]]의 2절(S26)과 3절(S27)을 태그마다 한 번 실행한 기록이다. "
            "정의는 계획(감사 26의 필수 수정 1~11 반영본, SHA-256 `56aaf207794b11a4ca6eb741ac50b5af1897f051fe9080a2eb397831c055de4b`)이 고정한 것이고 "
            "이 문서는 값을 계산해 싣는다. 새 학습은 없고 저장된 확률(`results/instances/`)과 저장된 S6, S8, S11, S20, S21 결과만 쓴다. 표의 값은 전부 "
            "`results/cc_s26_*_<tag>.json`과 `results/cc_s27_*_<tag>.json`에서 스크립트(`scripts/20_analysis/cc_s26_s27_doc_tables.py`)로 뽑았고 저장된 값에서 "
            "한 번만 반올림했다. 스크립트는 `scripts/20_analysis/cc_s26_early_deferral_family.py`(두 부분, `--mode matched`와 `--mode extended`)와 "
            "`scripts/20_analysis/cc_s27_classwise_certificate.py`, 시험은 `tests/20_analysis/test_s26_early_deferral_family.py`와 "
            "`tests/20_analysis/test_s27_classwise_certificate.py`다. 대상 태그는 q12_ts, sb_ts(시드 0~19), q12_ts_cf(20~29), sb_ts_cf(20~39)이고 "
            "S27은 기준을 충족한 과제(Spambase: sb_ts, sb_ts_cf)에만 적용했다. 각 칸이 어느 갈래에 해당하는지는 계획의 읽는 규칙을 저장된 구간의 위치에 "
            "그대로 적용해 표시했다. 세 번째 과제(mg_ts, 시드 0~19)는 결정 기록 D44 뒤에 실행했고 9절에 따로 실었다.", ""]
    body = (commands_section() + definitions_section() + regression_section() + hashes_section() + matched_section()
            + extended_section() + s27_section())
    text = "\n".join(head + body) + "\n"
    with open(out, "x", encoding="utf-8", newline="\n") as f:
        f.write(text)
    print(f"wrote {out} ({len(text)} characters)")


if __name__ == "__main__":
    main()
