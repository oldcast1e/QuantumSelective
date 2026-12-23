# -*- coding: utf-8 -*-
"""Appends the section "세 번째 과제 (mg_ts)" to docs/02_evidence/42_s26_s27_results_v01.md from the stored mg_ts results.

No analysis value is computed here. The tables use the formatting and the section functions of `cc_s26_s27_doc_tables.py`
(the generator of the document's first eight sections), with the mg_ts results injected. The section is appended once; a second
call refuses.

Usage:  python scripts/20_analysis/cc_s26_s27_doc_tables_mg.py [--doc PATH]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cc_s26_s27_doc_tables as B  # noqa: E402

RESULTS = B.RESULTS
ROOT = B.ROOT
TAG = "mg_ts"
HEADING = "## 9. 세 번째 과제 (mg_ts)"
RUN_TOTAL_SEC = 344.2          # `done (344.2s)` printed by run_s26_s27_third.py in the full run
Mg = B.j(f"cc_s26_ed_matched_cost_{TAG}.json")
Xg = B.j(f"cc_s26_extended_grid_{TAG}.json")
Cg = B.j(f"cc_s27_classwise_certificate_{TAG}.json")
RUNNER = "scripts/20_analysis/run_s26_s27_third.py"


def shift_headings(lines, level_map):
    out = []
    for ln in lines:
        for old, new in level_map:
            if ln.startswith(old):
                ln = new + ln[len(old):]
                break
        out.append(ln)
    return out


def drop_lines(lines, prefixes):
    return [ln for ln in lines if not any(ln.startswith(p) for p in prefixes)]


def intro():
    ds = json.loads((RESULTS / "cc_mg_ts.json").read_text(encoding="utf-8")).get("dataset")
    crit = Cg["config"]["criterion"]
    return [HEADING, "",
            "계획 v14 부록 c의 공통 규칙은 mg_ts(시드 0~19)에 대한 S26과 S27을 S24의 분석 사슬과 판정 스크립트의 실행이 끝나고 그 출력의 해시가 결정 기록에 "
            "적힌 뒤에 실행하도록 정한다. 그 조건은 결정 기록 D44(2026-11-21 01:56:19)가 채운다. mg_ts의 값은 S24의 판정 항목이 아니며 동결 뒤에 더한 보고 항목이다. "
            f"과제의 이름은 결과 파일의 `dataset` 칸 기준 `{ds}`이다. 실행은 얇은 실행기 `{RUNNER}`가 두 스크립트와 그 스크립트가 가져다 쓰는 모듈의 태그와 시드 "
            "등록 값(`TAG_SEEDS`, `DATASET`, `TASK_MAIN_TAG`)만 mg_ts로 넓혀서 했고 두 스크립트는 고치지 않았다. 두 스크립트의 SHA-256은 앞의 네 태그의 결과에 "
            "기록된 값과 같다(9.3절). 새 학습은 없고 저장된 확률(`results/instances/cc_mg_ts_seed<s>.npz`)과 저장된 S6, S8, S11, S20, S21 결과만 쓴다. 정의, 점검, "
            "읽는 규칙은 1절부터 8절까지와 같다. 아래 표의 값은 `results/cc_s26_*_mg_ts.json`과 `results/cc_s27_classwise_certificate_mg_ts.json`에서 "
            "`scripts/20_analysis/cc_s26_s27_doc_tables_mg.py`로 뽑았고 저장된 값에서 한 번만 반올림했다. 결과 JSON의 `config.role` 칸에는 스크립트의 기본 표기가 "
            "그대로 들어 있다(S26은 \"additional tag: reported values\", S27은 \"main tag\").",
            ""]


def commands():
    L = ["### 9.1 명령과 시간", ""]
    mm, xx, cc = Mg["provenance"], Xg["provenance"], Cg["provenance"]
    rows = [(1, f"`python {RUNNER} --verify-only`",
             "두 스크립트와 계획의 SHA-256이 앞의 네 태그 결과에 기록된 값과 같음, 결정 기록 D44에 적힌 17개 파일이 모두 있고 해시가 같음, "
             f"S27 기준 값 {Cg['config']['criterion']['mean_selected_dev_bacc']:.6f}으로 충족 (분석은 실행하지 않음)"),
            (2, f"`python {RUNNER} --workers 4` (본 실행, 세 분석을 한 번씩 이어서)",
             f"시작 {B.hms(mm['started'])}, 전체 {RUN_TOTAL_SEC}초"),
            ("2a", "그 안에서 `cc_s26_early_deferral_family.py --mode matched --tag mg_ts --workers 4`",
             f"시작 {B.hms(mm['started'])}, 결과 JSON 생성 {B.hms(mm['created'])}, 전체 {mm['elapsed_sec']}초, 시작 때 여유 메모리 "
             f"{mm['free_memory_gb_at_start']} GB"),
            ("2b", "`cc_s26_early_deferral_family.py --mode extended --tag mg_ts --workers 4`",
             f"시작 {B.hms(xx['started'])}, 결과 JSON 생성 {B.hms(xx['created'])}, 전체 {xx['elapsed_sec']}초, 시작 때 여유 메모리 "
             f"{xx['free_memory_gb_at_start']} GB"),
            ("2c", "`cc_s27_classwise_certificate_mg_ts`를 만드는 `cc_s27_classwise_certificate.py --tag mg_ts --workers 4`",
             f"시작 {B.hms(cc['started'])}, 결과 JSON 생성 {B.hms(cc['created'])}, 전체 {cc['elapsed_sec']}초, 시작 때 여유 메모리 "
             f"{cc['free_memory_gb_at_start']} GB")]
    rows[4] = ("2c", "`cc_s27_classwise_certificate.py --tag mg_ts --workers 4`", rows[4][2])
    L += B.table(["순서", "명령", "결과"], rows)
    L += ["", "세 분석은 한 번씩만 실행했고 다시 돌린 실행은 없다. 회귀 점검은 각 분석 안에서 새 통계량의 기록보다 앞서 끝났다. 작업 프로세스는 4개, 프로세스당 BLAS 스레드는 1, "
              "CPU만 썼다. 시각은 로컬 시계다.", ""]
    return L


def regression():
    L = ["### 9.2 회귀 점검", "", "허용 오차는 1e-12이고 정확한 비교가 가능한 항목은 정확히 비교했다. 아래 점검은 모두 새 통계량의 기록보다 앞서 끝났고 통과했다.", ""]
    r = Mg["regression"]
    e = r["E_g_match_cal_equals_stored_S20_and_test_selected_equals_stored_S11"]
    L += ["**S26 1부 (맞춘 비용)**", ""]
    L += B.table(["태그", "정책 E와 C의 기록(중첩 모든 키) = 저장된 S6", "E의 c_s = 저장된 S11 `c_s_ladder_cal_shots`",
                  "E의 g_match^cal = 저장된 S20 `g_match.g_cal_selected`, E의 시험으로 고른 g_match = 저장된 S20, S11"],
                 [("MAGIC (mg_ts)", f"{r['ED_and_E_records_equal_stored_S6']['n_seeds']}개 시드, 통과",
                   f"{r['E_c_s_equals_stored_S11_c_s_ladder_cal_shots']['n_seeds']}개 시드, 통과",
                   f"{e['n_seeds']}개 시드, 최대 차 {e['max_abs_diff_all_regression_values']}, 통과")])
    L += ["", "**S26 2부 (확장 격자)**", ""]
    r = Xg["regression"]
    a = r["new_deploy_with_ED_uncertified_equals_A1_select_and_deploy"]
    b = r["joint_delta54_equals_stored_S8_fs_d54"]
    c = r["ED_acceptance_contained_in_ladder_same_labels_not_more_shots"]
    d = r["extended_deploys_fixed_or_ladder_only_where_stored_grids_deploy_with_not_smaller_cal_cov"]
    L += B.table(["태그", "(가) 새 배포 함수에 앞의 18개 사슬만 넣은 결과 = 같은 프로세스의 `A1.select_and_deploy`", "δ/54에서 = 저장된 S8 `fs_d54`",
                  "(나) ED의 수락 집합 ⊆ 사다리의 수락 집합, 수락한 입력의 라벨 같음, 입력마다 샷이 많지 않음",
                  "(다) 확장 격자가 고정 정책이나 사다리를 배포한 칸에서 저장된 S8 `fs_d54`가, 고정 정책을 배포한 칸에서 저장된 S21 고정 전용 격자가 배포했고 "
                  "보정 커버리지가 더 작지 않음", "(라) α와 n_cal이 저장된 S8, S21과 같음"],
                 [("MAGIC (mg_ts)", f"{a['n_seed_level_budget_cells']}칸(δ/54와 δ/63), 정확히 같음",
                   f"{b['n_seeds']}개 시드, 최대 차 {b['max_abs_diff_numeric_fields']}",
                   f"{c['n_configurations_checked']}개(보정과 시험 기록 각 60개 구성), 위반 {c['n_violations']}", f"{d['n_checks']}건, 통과", "통과")])
    L += ["", "**S27**", ""]
    r = Cg["regression"]
    a = r["overall_target_path_equals_stored_S8_fs_d54"]
    b = r["class_counts_sum_to_overall_counts"]
    c = r["test_decisions_equal_select_and_deploy"]
    L += B.table(["태그", "전체 수락 수, 전체 오류 수, 전체 목표 α를 같은 코드 경로에 넣은 결과 = 저장된 S8 `fs_d54`",
                  "두 클래스의 수락 수의 합과 오류 수의 합 = 전체 값 (모든 구성)", "다시 만든 시험 결정의 전체 커버리지, 위험, 비용 = `A1.select_and_deploy`"],
                 [("MAGIC (mg_ts)", f"{a['n_seeds']}개 시드, 최대 차 {a['max_abs_diff_numeric_fields']}, 통과",
                   f"{b['n_seed_configurations']}개 (시드, 구성), 통과", f"{c['n_cells']}칸, 정확히 같음")])
    L += [""]
    return L


def hashes():
    L = ["### 9.3 해시", ""]
    blobs = [Mg, Xg, Cg]
    rows = []
    for f in ("scripts/20_analysis/cc_s26_early_deferral_family.py", "scripts/20_analysis/cc_s27_classwise_certificate.py"):
        h = B.sha(ROOT / f)
        earlier = B.M if f.endswith("family.py") else B.C
        tags_earlier = [t for t in earlier]
        same_earlier = all(earlier[t]["provenance"]["script_sha256"] == h for t in tags_earlier)
        mine = (Mg["provenance"]["script_sha256"] == h and Xg["provenance"]["script_sha256"] == h) if f.endswith("family.py") \
            else (Cg["provenance"]["script_sha256"] == h)
        rows.append((f"`{f}`", f"`{h}`", f"예 (mg_ts 결과 {'2' if f.endswith('family.py') else '1'}개)" if mine else "아니오",
                     f"예 (앞 네 태그의 {'8' if f.endswith('family.py') else '2'}개 결과)" if same_earlier else "아니오"))
    h = B.sha(ROOT / RUNNER)
    rows.append((f"`{RUNNER}`", f"`{h}`", "예 (결과 JSON의 `provenance.modules`)"
                 if all(b["provenance"]["modules"]["sha256"].get("run_s26_s27_third.py") == h for b in blobs) else "아니오", "해당 없음"))
    for f in ("scripts/20_analysis/cc_s26_s27_doc_tables_mg.py",):
        rows.append((f"`{f}`", f"`{B.sha(ROOT / f)}`", "해당 없음", "해당 없음"))
    ph = B.sha(ROOT / "docs/03_protocols/06_audit_response_plan_v14c.md")
    rows.append(("`docs/03_protocols/06_audit_response_plan_v14c.md`", f"`{ph}`",
                 "예 (mg_ts 결과 3개의 `plan_sha256`)" if all(b["provenance"]["plan_sha256"] == ph for b in blobs) else "아니오", "해당 없음"))
    L += B.table(["파일", "SHA-256", "mg_ts 결과 JSON에서 일치", "앞의 네 태그 결과에 기록된 값과 같음"], rows)
    L += ["", "출력 결과 파일의 SHA-256이다.", ""]
    L += B.table(["파일", "SHA-256"], [(f"`results/{n}`", f"`{B.sha(RESULTS / n)}`") for n in (
        f"cc_s26_ed_matched_cost_{TAG}.json", f"cc_s26_extended_grid_{TAG}.json", f"cc_s27_classwise_certificate_{TAG}.json")])
    stored = {}
    for b in blobs:
        stored.update(b["provenance"]["stored_file_sha256"])
    L += ["", "입력으로 쓴 저장 결과의 SHA-256은 결과 JSON의 `provenance.stored_file_sha256`에 있다(S26: "
          + ", ".join(f"`{n}`" for n in sorted(stored) if n.startswith(("cc_s6", "cc_s8", "cc_s11", "cc_s20", "cc_s21")))
          + "; S27: `cc_s8_fs_levels_mg_ts.json`, `cc_mg_ts.json`). 실행기는 결정 기록 D44가 해시와 함께 적은 파일 17개가 모두 같은 해시임을 실행 전에 "
            "확인했다. 동결 파일 넷의 SHA-256은 세 실행의 전후 모두 결정 기록 D21의 값과 같았다("
          + ("3/3" if all(b["regression"]["frozen_files_sha256"]["all_equal_D21_before_and_after"] for b in blobs) else "다름") + ").", ""]
    return L


def matched():
    B.M[TAG] = Mg
    B.NAME[TAG] = "MAGIC (mg_ts)"
    B.TASK[TAG] = "MAGIC"
    old = B.TABLE_ORDER
    B.TABLE_ORDER = [TAG]
    try:
        L = B.matched_section()
    finally:
        B.TABLE_ORDER = old
    L = drop_lines(L, ("계획의 문장", "과제 이름을 밝히지 않는"))
    return shift_headings(L, [("## 6. ", "### 9.4 ")])


def extended():
    B.X[TAG] = Xg
    B.NAME[TAG] = "MAGIC (mg_ts)"
    old = B.TABLE_ORDER
    B.TABLE_ORDER = [TAG]
    try:
        L = B.extended_section()
    finally:
        B.TABLE_ORDER = old
    L = drop_lines(L, ("계획의 문장", "과제 이름을 밝히지 않는"))
    return shift_headings(L, [("## 7. ", "### 9.5 "), ("### ", "#### ")])


def s27():
    crit = Cg["config"]["criterion"]
    s = Cg["summary"]
    n = s["n_seeds"]
    L = ["### 9.6 S27 결과: 클래스별 목표의 인증", ""]
    L += B.table(["과제", "파일", "시드 수", "선택한 체크포인트의 dev 균형 정확도 평균", "0.70 이상"],
                 [("MAGIC", f"`results/{crit['file']}`", crit["n_runs"],
                   f"{crit['mean_selected_dev_bacc']:.6f} ({crit['mean_selected_dev_bacc']:.3f})", "예" if crit["meets"] else "아니오")])
    L += ["", "기준(과제의 메인 태그 20개 시드에서 `selected_dev_bacc`의 평균이 0.70 이상)을 먼저 평가했고 충족하여 S27을 실행했다.", "", "#### MAGIC (mg_ts)", ""]
    rows = []
    for Bd in B.S27.BUDGETS_REPORTED:
        c = s["by_budget"][str(Bd)]
        d = c["test_cov_difference_class_minus_overall_cert"]
        rows.append((Bd, f"{c['n_seeds_with_certified_class_configuration']}/{n}", f"{c['n_deployed_class']}/{n}",
                     f"{c['n_seeds_alpha_zero_class']}", B.r4(c["mean_test_cov_all_seeds_undeployed_as_0"]),
                     B.r4(c["mean_test_cov_deployed"]) if c["mean_test_cov_deployed"] is not None else "해당 없음",
                     B.r4(c["mean_test_cov_overall_cert_all_seeds_undeployed_as_0"]), f"{c['n_deployed_overall_cert']}/{n}",
                     B.s4(d["mean"]), B.ci(d["ci95_t"]), f"{d['n_positive']}/{d['n_negative']}",
                     ", ".join(f"{k} {v}" for k, v in c["policy_counts"].items())))
    L += B.table(["B", "인증된 구성이 있는 시드", "배포한 시드", "α_y = 0인 시드", f"시험 커버리지 평균 (분모 {n}개 시드, 미배포 0)",
                  "배포한 시드만의 평균", f"전체 위험 인증(S8 `fs_d54`)의 커버리지 평균 (분모 {n}, 미배포 0)", "전체 위험 인증 배포 시드",
                  "같은 시드 차 (클래스별 빼기 전체 위험) 평균", "95% 구간", "양수/음수 시드", "클래스별 인증의 배포 정책 분포"], rows)
    L += ["", "클래스별 시험 위험과 목표 (배포한 시드, 해당 클래스의 수락 시험 입력이 하나 이상인 시드만 평균)", ""]
    rows = []
    for Bd in B.S27.BUDGETS_REPORTED:
        c = s["by_budget"][str(Bd)]
        for y in ("0", "1"):
            k = c["class"][y]
            rows.append((Bd, y, f"{k['n_deployed_seeds_class_has_accepted_input']}", f"{k['n_deployed_seeds_class_has_no_accepted_input']}",
                         B.r4(k["coverage_mean_deployed"]) if k["coverage_mean_deployed"] is not None else "해당 없음",
                         B.r4(k["error_rate_accepted_mean"]) if k["error_rate_accepted_mean"] is not None else "해당 없음",
                         B.r4(k["target_mean_same_seeds"]) if k["target_mean_same_seeds"] is not None else "해당 없음",
                         f"{k['n_exceed_target']}/{k['n_deployed_seeds_class_has_accepted_input']}",
                         f"{k['pooled_errors_accepted']}/{k['pooled_accepted']}"))
    L += B.table(["B", "클래스", "수락 입력이 있는 배포 시드", "수락 입력이 없는 배포 시드", "클래스 커버리지 평균 (배포 시드)",
                  "클래스별 시험 위험 평균", "목표 α_y 평균 (같은 시드)", "목표를 넘은 시드", "합산한 오류 수/수락 수"], rows)
    L += ["", "전체 시험 위험(배포 시드의 평균, 전체 위험 목표 α 기준): " + ", ".join(
        f"B = {Bd}: {B.r4(s['by_budget'][str(Bd)]['overall_test_risk_mean_deployed'])} (목표를 넘은 시드 "
        f"{s['by_budget'][str(Bd)]['n_overall_test_risk_above_overall_target']}/{s['by_budget'][str(Bd)]['n_deployed_class']})"
        for Bd in B.S27.BUDGETS_REPORTED) + ".", ""]
    L += ["**읽는 규칙(계획 3절)이 정하는 갈래**", ""]
    rr = s["reading_rule"]
    label = {"all_deployed": "모든 시드가 B = 256에서 배포", "partial": "일부 시드가 B = 256에서 배포", "none_deployed": "한 시드도 배포하지 못함"}[rr["branch"]]
    L += B.table(["태그", "B = 256에서 인증하고 배포한 시드", "시험 커버리지 평균 (분모: 태그의 전체 시드, 미배포 0)", "해당하는 갈래", "그 갈래의 문장"],
                 [("MAGIC (mg_ts)", f"{rr['n_deployed']}/{rr['n_seeds']}", B.r4(rr["mean_test_cov_all_seeds_undeployed_as_0"]), label,
                   B.S27_WORDING[rr["branch"]])])
    L += [""]
    return L


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--doc", default=str(B.DEFAULT_OUT))
    a = ap.parse_args(argv)
    doc = Path(a.doc)
    text = doc.read_text(encoding="utf-8")
    if HEADING in text:
        raise SystemExit(f"REFUSED: {doc} already contains the section '{HEADING}'")
    lines = intro() + commands() + regression() + hashes() + matched() + extended() + s27()
    add = "\n".join(lines).rstrip("\n") + "\n"
    with open(doc, "a", encoding="utf-8", newline="\n") as f:
        if not text.endswith("\n"):
            f.write("\n")
        f.write("\n" + add)
    print(f"appended {len(add)} characters to {doc}")


if __name__ == "__main__":
    main()
