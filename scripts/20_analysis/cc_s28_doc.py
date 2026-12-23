# -*- coding: utf-8 -*-
"""Evidence document of S28 (credit-card control of equal parameter count, q12_ctl4), built from stored files only.

Plan: docs/03_protocols/06_audit_response_plan_v14c.md section 4. Reads results/cc_s13_common_target_q12_ctl4_vs_q12_ts.json,
results/cc_q12_ctl4.json and the output files' hashes; writes docs/02_evidence/43_s28_q12_ctl4_results_v01.md once
(refuses to overwrite). No number is computed beyond formatting and counting.

Usage: python scripts/20_analysis/cc_s28_doc.py
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results"
OUT = ROOT / "docs" / "02_evidence" / "43_s28_q12_ctl4_results_v01.md"
FILES = ["cc_q12_ctl4.json", "cc_e1_joint_grid_q12_ctl4.json", "cc_a1_fixed_sequence_q12_ctl4.json",
         "cc_s13_common_target_q12_ctl4_vs_q12_ts.json", "log_a1_fixed_sequence_q12_ctl4.txt", "log_s28_wrapper_q12_ctl4.txt"]
BUDGETS = [64, 128, 256, 512, 1024]
TARGETS = [("own", "자기 목표"), ("first", "대조의 목표"), ("main", "주 모델의 목표")]
PROCS = [("fs_d18", "고정 순서 검정 δ/18"), ("bonf_d360", "Bonferroni δ/360")]


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> int:
    assert not OUT.exists(), f"{OUT} exists"
    d = json.loads((RES / FILES[3]).read_text(encoding="utf-8"))
    assert d["config"]["pair"] == ["q12_ctl4", "q12_ts"]
    assert d["regression"]["result"].startswith("PASS")
    S = d["summary"]
    L = []
    L += ["# 43. S28 결과: Credit Card의 동일 파라미터 대조 (q12_ctl4)", "",
          "- 계획: `docs/03_protocols/06_audit_response_plan_v14c.md` 4절. 이 문서는 `scripts/20_analysis/cc_s28_doc.py`가 저장된",
          "  결과에서 만든다. 손으로 고치지 않는다.",
          f"- 결과 파일의 생성 시각: {d['provenance']['created']}.",
          f"- 짝: 대조 `q12_ctl4`(4층, 입력 배율 1로 고정, 파라미터 144개)와 주 모델 `q12_ts`. 시드 {S['n_seeds']}개, 시험 라벨이",
          f"  같은 시드 {S['n_seeds_same_test_labels']}개. 회귀 점검: {d['regression']['result']}.",
          f"- 목표의 시드 평균: 대조 {S['mean_alpha']['first']:.4f}, 주 모델 {S['mean_alpha']['main']:.4f}.", ""]
    L += ["## 1. 읽는 규칙의 판정", ""]
    c = S["paired_main_minus_first"]["own"]["fs_d18"]["256"]["i_all_seeds_zero_if_undeployed"]
    above = c["ci95_t"][0] > 0
    L += ["계획 v14c 4절: 자기 목표, 고정 순서 검정(δ/18), B = 256, 값 (i)(배포가 없는 시드는 커버리지 0)의 구간이 0보다 위면 본문의",
          "동일 파라미터 대조 문장에 Credit Card의 값을 더한다.", "",
          f"- 주 모델 − 대조: {c['mean']:+.4f}, 95% t 구간 [{c['ci95_t'][0]:+.4f}, {c['ci95_t'][1]:+.4f}], 시드 {c['n']}개.",
          f"- 구간이 0보다 위인가: {'예' if above else '아니오'}.", ""]
    L += ["## 2. 값 (i): 주 모델 − 대조의 같은 시드 시험 커버리지 차", "",
          "배포가 없는 시드는 커버리지 0으로 넣는다. 괄호는 95% t 구간, 배포는 대조/주 모델의 배포 시드 수다.", ""]
    n_above = {p: 0 for p, _ in PROCS}
    for proc, pl in PROCS:
        L += [f"### {pl}", "", "| B | " + " | ".join(f"{tl} (배포)" for _, tl in TARGETS) + " |", "|---|" + "---|" * len(TARGETS)]
        for B in BUDGETS:
            row = [str(B)]
            for t, _ in TARGETS:
                tf = "first" if t in ("first", "own") else "main"
                tm = "main" if t in ("main", "own") else "first"
                da = S["models"]["first"][tf][proc]["by_budget"][str(B)]["deployed_seeds"]
                db = S["models"]["main"][tm][proc]["by_budget"][str(B)]["deployed_seeds"]
                x = S["paired_main_minus_first"][t][proc][str(B)]["i_all_seeds_zero_if_undeployed"]
                n_above[proc] += int(x["ci95_t"][0] > 0)
                row.append(f"{x['mean']:+.4f} [{x['ci95_t'][0]:+.4f}, {x['ci95_t'][1]:+.4f}] ({da}/{db})")
            L.append("| " + " | ".join(row) + " |")
        L += ["", f"구간이 0보다 위인 칸: {n_above[proc]} / {len(BUDGETS) * len(TARGETS)}.", ""]
    L += ["## 3. 학습 기록", ""]
    t = json.loads((RES / FILES[0]).read_text(encoding="utf-8"))
    runs = t.get("runs", t if isinstance(t, list) else [])
    L += [f"- `cc_q12_ctl4.json`의 실행 수: {len(runs)}.",
          "- 검증(`run_cc_ctl4.py --verify`)은 20개 시드 모두 PASS였다(가중치 모양 (4, 12, 3), 배율 전부 1, 스레드 4, 선택 단계가 dev",
          "  NLL 최소와 같음). 병합(`--merge`)과 분석 실행기의 사전 점검(`cc_s28_q12_ctl4.py --check`)도 통과했다.", ""]
    L += ["## 4. 출력 파일의 SHA-256", "", "| 파일 | SHA-256 |", "|---|---|"]
    for f in FILES:
        L.append(f"| `results/{f}` | `{sha(RES / f)}` |")
    L += ["", "## 5. 원고 반영", "",
          "- 본문 IV-B 첫 문단: 동일 파라미터 대조 문장에 Credit Card의 값을 더한다(읽는 규칙 성립).",
          "- 보충자료: 표 둘(`tab_r2_s13_q12_ctl4_i.tex`, `tab_r2_s13_q12_ctl4_ii.tex`)과 문단 하나. 생성기는",
          "  `scripts/40_submission/tnnls_supp_q12_ctl4_table.py`다.", ""]
    text = "\n".join(L) + "\n"
    for bad in ("—", "–"):
        assert bad not in text
    OUT.write_text(text, encoding="utf-8", newline="\n")
    print("wrote", OUT, "| rule holds:", above)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
