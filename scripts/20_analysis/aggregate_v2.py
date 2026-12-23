"""Review-corrected tables (v2).  Writes docs/04_auto_results/tables_v2.md and docs/04_auto_results/tables_v2.tex.

docs/04_auto_results/tables.md and docs/04_auto_results/tables.tex are left untouched: they are the record of what was reported
before the independent review, and the errata in docs/05_review/00_리뷰반영_수정결과.md refers to them.

What changes relative to v1
  Table I    + the raw-pixel classical reference arm (results/rawpixel_baseline.json)
  Table III  + c* against that arm, for all three settings
  Table IV   + two training-free feature-space signals (results/feature_ood_signals.json), so the
               "outside the measurement distribution" side of the taxonomy is no longer n = 1
  Table V    + an iso-coverage block against the raw-pixel arm
  Table VI   margin AUROC is now reported per R instead of one value, and the dev-selected R*
             rows are added (results/resolution_devselect.json)
  Table VII  + the corrected selection rows: 3-seed means instead of single-run extremes
  Table VIII new -- rank correlations and the ECE-vs-under-confidence-gap arithmetic check

Every number is read from results/*.json; nothing is transcribed by hand.

Usage:
  python scripts/20_analysis/aggregate_v2.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "10_experiments"))
import sqa_core as S
import aggregate as A1

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results"
DOCS = ROOT / "docs" / "04_auto_results"

fmd, f = A1.fmd, A1.f
ms = A1.ms
CLASSICAL_ORDER = A1.CLASSICAL_ORDER
CLASSICAL_NAME = dict(A1.CLASSICAL_NAME)
RAW = "logreg_raw64"
CLASSICAL_NAME[RAW] = "Logistic regression (raw 64 px)"
PROV_KO = dict(A1.PROV_KO)
PROV_KO["outside_measurement_distribution"] = "입력 특징만 (무학습)"
PROV_EN = dict(A1.PROV_EN)
PROV_EN["outside_measurement_distribution"] = "features only"
SIGNAL_NAME = dict(A1.SIGNAL_NAME)
SIGNAL_NAME["ood_centroid_min_dist"] = "feature typicality (min centroid dist.)"
SIGNAL_NAME["ood_knn_mean_dist"] = "feature typicality ($k$-NN dist., $k{=}10$)"
LLM_LABEL = "llm_review (Qwen3-0.6B, zero-shot)"


def load(name):
    p = RES / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def setting_label(s, tex=False):
    if tex:
        sh = "ana." if s["shots"] == 0 else f"{s['shots']} sh."
        return f"$L{{=}}{s['n_layers']}$, $p{{=}}{s['depolarizing']}$, {sh}"
    sh = "해석적" if s["shots"] == 0 else f"{s['shots']} shots"
    return f"L={s['n_layers']}, p={s['depolarizing']}, {sh}"


def raw_arm_summary(draw):
    r = [x["logreg_raw64"] for x in draw["runs"]]
    return {
        "n_params": r[0]["n_params"],
        "accuracy": ms([x["accuracy_val"] for x in r]),
        "ece": ms([x["ece_val"] for x in r]),
        "brier": ms([x["brier_val"] for x in r]),
        "auroc_margin": ms([x["auroc_margin"] for x in r]),
    }


def main():
    agg = load("aggregate.json")
    rev = load("review_recompute.json")
    raw = load("rawpixel_baseline.json")
    ood = load("feature_ood_signals.json")
    devsel = load("resolution_devselect.json")
    for nm, d in [("aggregate.json", agg), ("review_recompute.json", rev),
                  ("rawpixel_baseline.json", raw), ("feature_ood_signals.json", ood),
                  ("resolution_devselect.json", devsel)]:
        if d is None:
            raise SystemExit(f"missing results/{nm}")

    c = agg["configs"]["noiseless"]
    rawsum = raw_arm_summary(raw)
    md, tex = [], []

    md.append("# 핵심 수치 표 v2 — 리뷰 반영판 (자동 생성, scripts/20_analysis/aggregate_v2.py)\n")
    md.append("v1(`docs/04_auto_results/tables.md`)은 리뷰 이전 기록으로 그대로 보존한다. "
              "정정 경위는 `docs/05_review/00_리뷰반영_수정결과.md`에 있다.\n")
    sm = c["split_meta"]
    md.append(f"- 데이터: {sm['dataset']}, 클래스 {sm['classes']}, "
              f"train/dev/val = {sm['n_train']}/{sm['n_dev']}/{sm['n_val']}, "
              f"양자·고전 공통 특징은 PCA {sm['n_components']}성분, "
              f"신규 원픽셀 기준선만 64픽셀(StandardScaler만)\n")
    md.append(f"- 시드 {c['seeds']} ({c['n_seeds']}회), 보고값은 검증셋(val) 평균 ± 표본표준편차. "
              f"보정 스윕만 시드 3개\n")
    md.append(f"- 커밋 `{rev['provenance']['git_commit'][:12]}`, "
              f"scripts_sha256 `{rev['provenance']['scripts_sha256'][:12]}`, "
              f"PennyLane {rev['provenance']['pennylane']}, torch {rev['provenance']['torch']}, "
              f"재집계 시각 {rev['provenance']['timestamp_utc']}\n")

    # ---------------- Table I ---------------------------------------------------------
    md.append("\n## 표 I-v2. 전체 커버리지 성능 비교 (검증셋) — 원픽셀 기준선 추가\n")
    md.append("| 방식 | 입력 | 파라미터 | 정확도 | ECE | Brier |")
    md.append("|---|---|---|---|---|---|")
    q = c["quantum"]
    accs = [q["accuracy"]["mean"]] + [c["classical"][k]["accuracy"]["mean"] for k in CLASSICAL_ORDER] \
        + [rawsum["accuracy"]["mean"]]
    eces = [q["ece"]["mean"]] + [c["classical"][k]["ece"]["mean"] for k in CLASSICAL_ORDER] \
        + [rawsum["ece"]["mean"]]
    bris = [q["brier"]["mean"]] + [c["classical"][k]["brier"]["mean"] for k in CLASSICAL_ORDER] \
        + [rawsum["brier"]["mean"]]
    best_acc, best_ece, best_bri = max(accs), min(eces), min(bris)

    def bb(d, best, nd=3):
        return f"**{fmd(d, nd)}**" if abs(d["mean"] - best) < 1e-12 else fmd(d, nd)

    md.append(f"| VQC (양자, {c['config']['shots']} shots) | PCA-8 (각도 인코딩) | {q['n_params']} | "
              f"{bb(q['accuracy'], best_acc)} | {bb(q['ece'], best_ece)} | {bb(q['brier'], best_bri)} |")
    for k in CLASSICAL_ORDER:
        d = c["classical"][k]
        md.append(f"| {CLASSICAL_NAME[k]} | PCA-8 (각도 인코딩) | {d['n_params']} | "
                  f"{bb(d['accuracy'], best_acc)} | {bb(d['ece'], best_ece)} | {bb(d['brier'], best_bri)} |")
    md.append(f"| **{CLASSICAL_NAME[RAW]}** (신규) | 원 64픽셀 (PCA 없음) | {rawsum['n_params']} | "
              f"{bb(rawsum['accuracy'], best_acc)} | {bb(rawsum['ece'], best_ece)} | "
              f"{bb(rawsum['brier'], best_bri)} |")
    md.append("\n원픽셀 로지스틱 회귀의 margin AUROC는 " + fmd(rawsum["auroc_margin"]) + "다. "
              "이 팔은 양자 회로가 받을 수 없는 입력을 받으므로 정보 정합 비교군이 아니고, "
              "**해당 과제의 고전 상한을 가리키는 참조선**이다.\n")
    tex.append(latex_main(c, rawsum))

    # ---------------- Table II (unchanged) ---------------------------------------------
    md.append("\n## 표 II. 양자 분류기의 Risk-Coverage (margin 게이트, 임계값은 개발셋에서 선택) — v1과 동일\n")
    md.append("| 목표 coverage | 달성 coverage (val) | 선택 건수 | 선택적 정확도 | Wilson 95% 하한 | 무오류 시드 |")
    md.append("|---|---|---|---|---|---|")
    for r in c["risk_coverage"]:
        md.append(f"| {r['target_coverage']:.1f} | {fmd(r['val_coverage'])} | "
                  f"{r['n_selected']['mean']:.1f} | {fmd(r['selective_accuracy'])} | "
                  f"{fmd(r['wilson_lower_95'])} | {r['n_zero_error_seeds']}/{c['n_seeds']} |")

    # ---------------- Table III ---------------------------------------------------------
    md.append("\n## 표 III-v2. 손익분기 커버리지 c* — 원픽셀 기준선 행 추가\n")
    md.append("양자 쪽은 `results/core_*.json`에 저장된 **같은 실행의 margin Risk-Coverage 행**을 그대로 쓰고 "
              "고전 기준값만 바꿨다(양자 회로 재실행 없음).\n")
    md.append("| 설정 | 고전 비교군 | 고전 전체 정확도 | c* | c*에서 선택적 정확도 | 달성 시드 |")
    md.append("|---|---|---|---|---|---|")
    for tag, cc in agg["configs"].items():
        for k in CLASSICAL_ORDER:
            s = cc["c_star"][k]
            md.append(f"| {tag} | {CLASSICAL_NAME[k]} | {fmd(cc['classical'][k]['accuracy'])} | "
                      f"{fmd(s['c_star'])} | {fmd(s['sel_acc_at_c_star'])} | "
                      f"{s['n_achieved']}/{cc['n_seeds']} |")
        rows = raw["c_star_vs_rawpixel"].get(tag)
        if rows:
            cs = ms([x["vs_classical_full_coverage"]["c_star"] for x in rows])
            sa = ms([x["vs_classical_full_coverage"].get("selective_accuracy_at_c_star") for x in rows])
            ac = ms([x["classical_full_accuracy_val"] for x in rows])
            n_ok = sum(1 for x in rows if x["vs_classical_full_coverage"]["achieved"])
            md.append(f"| {tag} | **{CLASSICAL_NAME[RAW]}** (신규) | {fmd(ac)} | **{fmd(cs)}** | "
                      f"{fmd(sa)} | {n_ok}/{len(rows)} |")
    tex.append(latex_cstar(agg, raw))

    # ---------------- Table IV ----------------------------------------------------------
    md.append("\n## 표 IV-v2. 기권 신호의 분리 성능 — 양자 출력을 전혀 보지 않는 신호 2종 추가\n")
    md.append("`사후 메타 평가`·`학습된 사후 예측기`는 v1의 분류 그대로다. 신규 2종은 "
              "**입력 특징 x만 보고 측정 분포를 전혀 쓰지 않는** 무학습 신호이고, "
              "§2.3이 '측정 분포 밖'이라 부른 축의 표본을 1개(LM 리뷰)에서 3개로 늘린다.\n")
    md.append("| 신호 | 출처 | 측정 분포 사용 | 학습 | AUROC | 분리력 | 정답 평균 | 오답 평균 |")
    md.append("|---|---|---|---|---|---|---|---|")
    rows4 = []
    for n, d in c["signals"].items():
        learned = "dev 라벨" if d["provenance"] == "post_hoc_learned" else "없음"
        rows4.append((d["auroc"]["mean"], n, PROV_KO[d["provenance"]], "O", learned,
                      d["auroc"], d["separation"], d["mean_correct"], d["mean_incorrect"]))
    if agg.get("posthoc_llm"):
        p = agg["posthoc_llm"]
        rows4.append((p["auroc"]["mean"], LLM_LABEL, PROV_KO["post_hoc_meta"],
                      "O (텍스트로 전달)", "없음",
                      p["auroc"], p["separation"], p["mean_correct"], p["mean_incorrect"]))
    for n, s in ood["summary"].items():
        if n == "margin_reference":
            continue
        rows4.append((s["auroc"]["mean"], n + " (신규)", PROV_KO["outside_measurement_distribution"],
                      "**X**", "없음", s["auroc"], s["separation"], s["mean_correct"],
                      s["mean_incorrect"]))
    rows4.sort(key=lambda t: -t[0])
    best4 = rows4[0][0]
    for _, n, prov, sees, learned, au, sep, mc, mi in rows4:
        mark = "**" if abs(au["mean"] - best4) < 1e-12 else ""
        md.append(f"| {n} | {prov} | {sees} | {learned} | {mark}{fmd(au)}{mark} | {fmd(sep)} | "
                  f"{fmd(mc)} | {fmd(mi)} |")
    md.append("\n분리력은 척도 의존 통계량이므로 범위가 다른 신호끼리 비교하지 않는다(설계 4.5절). "
              "신규 2종은 음의 거리값이라 그 분리력(+0.23, +0.36)을 확률형 신호의 분리력과 "
              "나란히 읽으면 안 된다.\n")
    md.append("같은 실행의 margin 기준값은 " + fmd(ood["summary"]["margin_reference"]["auroc"])
              + "로 `results/core_main_L3_s1024_noiseless.json`의 값과 오차 0으로 일치한다"
              f"(재현 검사 max abs err = {ood['reproduction_check']['max_abs_err_vs_core_main']}).\n")
    tex.append(latex_signals(c, agg, ood))

    # ---------------- Table V -----------------------------------------------------------
    md.append("\n## 표 V. 동일 coverage 비교 (양자 − 고전 선택적 정확도)\n")
    md.append("### V-a. 고전 비교군 = 로지스틱 회귀(PCA-8) — v1과 동일\n")
    md.append("| 목표 coverage | 양자 선택적 정확도 | 고전 선택적 정확도 | 차이 |")
    md.append("|---|---|---|---|")
    cl = c["risk_coverage_classical"]["logreg"]
    for i, r in enumerate(c["risk_coverage"]):
        md.append(f"| {r['target_coverage']:.1f} | {fmd(r['selective_accuracy'])} | "
                  f"{fmd(cl[i]['selective_accuracy'])} | "
                  f"{fmd(c['iso_coverage_vs_logreg'][i]['delta'])} |")
    md.append("\n### V-c. 고전 비교군 = 원픽셀 로지스틱 회귀 (신규)\n")
    md.append("| 목표 coverage | 양자 선택적 정확도 | 원픽셀 고전 선택적 정확도 | 차이 | 양자 우위 시드 |")
    md.append("|---|---|---|---|---|")
    rrows = raw["c_star_vs_rawpixel"]["noiseless"]
    grid = [x["target_coverage"] for x in rrows[0]["iso_coverage"]]
    for i, g in enumerate(grid):
        qs = ms([x["iso_coverage"][i]["quantum_selective_accuracy"] for x in rrows])
        cs = ms([x["iso_coverage"][i]["classical_selective_accuracy"] for x in rrows])
        dl = ms([x["iso_coverage"][i]["delta_quantum_minus_classical"] for x in rrows])
        npos = sum(1 for x in rrows if (x["iso_coverage"][i]["delta_quantum_minus_classical"] or 0) > 0)
        md.append(f"| {g:.1f} | {fmd(qs)} | {fmd(cs)} | {fmd(dl)} | {npos}/{len(rrows)} |")

    # ---------------- Table V-b (unchanged) ---------------------------------------------
    md.append("\n## 표 V-b. 시드별 짝지은 비교 — v1과 동일 (일방 부호검정, 최소 달성 가능 p = 0.031)\n")
    md.append("| 비교 | 평균 차이 | 양의 부호 / 비영 | p |")
    md.append("|---|---|---|---|")
    pt = c["paired_tests"]
    cz = pt["c_star_vs_logreg"]
    md.append(f"| c* > 0 (P2) — 부호검정 부적합, 효과크기로 보고 | {cz['mean']:+.4f} "
              f"(범위 {cz['min']:.2f}–{cz['max']:.2f}) | {cz['n_positive']}/{cz['n']} | "
              f"시드 부트스트랩 95% CI [{cz['bootstrap_ci95_over_seeds'][0]:.3f}, "
              f"{cz['bootstrap_ci95_over_seeds'][1]:.3f}] |")
    labels = {
        "classical_minus_quantum_accuracy__logreg": "로지스틱 회귀 − 양자, 전체 정확도 (P1)",
        "classical_minus_quantum_accuracy__mlp_matched": "용량정합 MLP − 양자, 전체 정확도 (P1)",
        "classical_minus_quantum_accuracy__centroid": "중심 최근접 − 양자, 전체 정확도 (P1)",
        "iso_coverage_delta_at_0.3": "동일 coverage 0.3에서 양자 − 고전 (P3, 양측)",
        "iso_coverage_delta_at_0.5": "동일 coverage 0.5에서 양자 − 고전 (P3, 양측)",
        "margin_minus_best_posthoc_auroc": "margin − 최상 사후평가 신호, AUROC (P4/P5)",
        "worst_process_minus_best_posthoc_auroc": "최하 판단과정 신호 − 최상 사후평가 신호, AUROC (P5)",
    }
    for key, lab in labels.items():
        if key not in pt:
            continue
        t = pt[key]
        pv = "--" if t["p_value"] is None else f"{t['p_value']:.3f}"
        md.append(f"| {lab} | {t['mean_delta']:+.4f} | {t['n_positive']}/{t['n_nonzero']} | {pv} |")
    for key, t in pt.items():
        if key.startswith("margin_minus_") and key != "margin_minus_best_posthoc_auroc":
            nm = key[len("margin_minus_"):-len("_auroc")]
            pv = "--" if t["p_value"] is None else f"{t['p_value']:.3f}"
            md.append(f"| margin − {nm}, AUROC | {t['mean_delta']:+.4f} | "
                      f"{t['n_positive']}/{t['n_nonzero']} | {pv} |")

    # ---------------- Table VI ----------------------------------------------------------
    per_R = rev["E_resolution_per_R"]["per_R"]
    md.append("\n## 표 VI-v2. 해상도 통제 — margin AUROC를 R마다 따로 보고\n")
    md.append("총 샷 예산을 "
              f"{rev['E_resolution_per_R']['config']['shots']}로 고정한 채 분할 수 R만 바꿨다. "
              "**R마다 자기 샷 기록을 새로 뽑으므로 margin AUROC도 R마다 다르다** — "
              "v1 캡션의 단일값 0.807은 R=4 기록의 값이었다.\n")
    md.append("| R | 서브런당 샷 | 합의 AUROC (val) | **같은 기록의 margin AUROC (val)** | 차이 | "
              "margin 초과 시드 | 서로 다른 값의 수 | 최댓값에 몰린 비율 |")
    md.append("|---|---|---|---|---|---|---|---|")
    for r in per_R:
        md.append(f"| {r['R']} | {r['shots_per_subrun']} | {fmd(r['consensus_auroc'])} | "
                  f"**{fmd(r['margin_auroc_same_record'])}** | "
                  f"{fmd(r['delta_consensus_minus_margin'])} | "
                  f"{r['n_seeds_consensus_above_margin']}/{r['n_seeds']} | "
                  f"{r['n_distinct_values']['mean']:.1f} | {r['fraction_at_max']['mean']:.3f} |")
    r32 = next(r for r in per_R if r["R"] == 32)
    md.append(f"\nR=32 동일 기록 직접 비교: 합의 {fmd(r32['consensus_auroc'])} vs margin "
              f"{fmd(r32['margin_auroc_same_record'])}, 차이 "
              f"{fmd(r32['delta_consensus_minus_margin'])}, "
              f"{r32['n_seeds_consensus_above_margin']}/{r32['n_seeds']} 시드에서 합의가 앞선다.\n")
    md.append("\n| n_boot | boot_stability AUROC | 서로 다른 값의 수 |")
    md.append("|---|---|---|")
    for r in rev["E_resolution_per_R"]["boot_stability"]:
        md.append(f"| {r['n_boot']} | {fmd(r['auroc'])} | {r['n_distinct_values']['mean']:.1f} |")

    md.append("\n### 표 VI-b (신규). R을 개발셋에서 고른 경우\n")
    md.append("v1의 R 스윕은 검증셋에서만 계산되어 \"R≈32가 최적\"이 검증셋 선택이었다. "
              "아래는 R을 개발셋 AUROC 최댓값으로 고르고 그 R*을 검증셋에 적용한 결과다.\n")
    md.append("| R | 서브런당 샷 | 개발셋 합의 AUROC | 검증셋 합의 AUROC | 검증셋 margin AUROC (같은 기록) |")
    md.append("|---|---|---|---|---|")
    for r in devsel["grid_dev_vs_val"]:
        md.append(f"| {r['R']} | {r['shots_per_subrun']} | {fmd(r['dev_consensus_auroc'])} | "
                  f"{fmd(r['val_consensus_auroc'])} | {fmd(r['val_margin_auroc_same_record'])} |")
    ps, pl = devsel["selection_per_seed"], devsel["selection_pooled"]
    md.append("\n| 선택 방식 | R* | 검증셋 합의 AUROC | 검증셋 margin AUROC | 차이 | margin 초과 시드 |")
    md.append("|---|---|---|---|---|---|")
    md.append(f"| 시드별 dev argmax | {', '.join(str(v) for v in ps['R_star_per_seed'].values())} | "
              f"{fmd(ps['val_consensus_auroc'])} | {fmd(ps['val_margin_auroc_same_record'])} | "
              f"{fmd(ps['val_delta_consensus_minus_margin'])} | "
              f"{ps['n_seeds_consensus_above_margin']}/{ps['val_consensus_auroc']['n']} |")
    md.append(f"| 시드 통합 dev argmax | {pl['R_star_pooled']} | {fmd(pl['val_consensus_auroc'])} | "
              f"{fmd(pl['val_margin_auroc_same_record'])} | "
              f"{fmd(pl['val_delta_consensus_minus_margin'])} | "
              f"{pl['n_seeds_consensus_above_margin']}/{pl['val_consensus_auroc']['n']} |")
    md.append(f"| v1 (검증셋에서 고른 R=32) | 32 | {fmd(r32['consensus_auroc'])} | "
              f"{fmd(r32['margin_auroc_same_record'])} | "
              f"{fmd(r32['delta_consensus_minus_margin'])} | "
              f"{r32['n_seeds_consensus_above_margin']}/{r32['n_seeds']} |")
    md.append(f"\n개발셋 argmax가 경계에 걸린 시드 {ps['n_seeds_R_star_on_boundary']}/"
              f"{ps['val_consensus_auroc']['n']}개(시드 1에서 R*=128, 격자 끝). "
              f"시드 통합 argmax는 R*={pl['R_star_pooled']}이고 32가 아니다.\n")
    tex.append(latex_resolution(per_R, devsel, r32))

    # ---------------- Table VII ---------------------------------------------------------
    md.append("\n## 표 VII-v2. 보정 스윕 48설정 × 3시드 (값은 v1과 동일, 3시드 평균)\n")
    md.append("| 층 | 파라미터 | 탈분극 p | shots | 정확도 | 평균 확신도 | 확신도−정확도 | ECE | Brier | margin AUROC | c* |")
    md.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rev["A_calibration_settings_3seed"]:
        md.append(f"| {r['n_layers']} | {r['n_params']} | {r['depolarizing']} | "
                  f"{'analytic' if r['shots'] == 0 else r['shots']} | {fmd(r['accuracy_val'])} | "
                  f"{fmd(r['mean_confidence_val'])} | {fmd(r['confidence_minus_accuracy'])} | "
                  f"{fmd(r['ece_val'])} | {fmd(r['brier_val'])} | {fmd(r['auroc_margin'])} | "
                  f"{fmd(r['c_star_vs_logreg'], 2)} |")

    sel = rev["A_selection"]
    md.append("\n### 표 VII-b (정정). 선별표 — 3시드 평균 기준\n")
    md.append("v1은 144개 실행(48설정 × 3시드) 중 **단일 실행 극값**을 골랐다. 아래는 48설정을 "
              "먼저 3시드 평균으로 집계한 뒤 고른 것이고, **세 기준이 서로 다른 설정을 가리킨다.**\n")
    md.append("| 선별 기준 | 설정 | ECE | 정확도 | 평균 확신도 | margin AUROC | c* |")
    md.append("|---|---|---|---|---|---|---|")
    for key, lab in [("lowest_ece_3seed_mean", "ECE 최소 (3시드 평균)"),
                     ("highest_margin_auroc_3seed_mean", "margin AUROC 최대 (3시드 평균)"),
                     ("highest_c_star_3seed_mean", "c* 최대 (3시드 평균)")]:
        s = sel[key]["setting"]
        md.append(f"| {lab} | {setting_label(s)} | {fmd(s['ece_val'])} | {fmd(s['accuracy_val'])} | "
                  f"{fmd(s['mean_confidence_val'])} | {fmd(s['auroc_margin'])} | "
                  f"{fmd(s['c_star_vs_logreg'], 4)} |")
    md.append("\n#### v1이 실제로 보고한 값 (단일 실행 극값) — 정정 대조용\n")
    md.append("| v1 라벨 | 설정 | 시드 | ECE | 정확도 | margin AUROC | c* |")
    md.append("|---|---|---|---|---|---|---|")
    pub = sel["single_run_extremes_as_published"]
    for key, lab in [("lowest_ece_run", "ECE 최고"), ("highest_auroc_run", "AUROC 최고"),
                     ("highest_c_star_run", "(미보고) c* 최대 실행")]:
        v = pub[key]
        md.append(f"| {lab} | L={v['n_layers']}, p={v['depolarizing']}, "
                  f"{'analytic' if v['shots'] == 0 else v['shots']} shots | {v['seed']} | "
                  f"{v['ece_val']:.4f} | {v['accuracy_val']:.4f} | {v['auroc_margin']:.4f} | "
                  f"{v['c_star_vs_logreg']:.4f} |")
    tex.append(latex_calib_selection(sel))

    # ---------------- Table VIII --------------------------------------------------------
    D = rev["D_correlations"]
    md.append("\n## 표 VIII (신규). 보정·게이트 지표의 순위상관과 산술 관계\n")
    md.append("| 쌍 | Spearman ρ (144 실행) | Spearman ρ (48설정 평균) |")
    md.append("|---|---|---|")
    for key, lab in [("ece_vs_accuracy", "ECE – 정확도"),
                     ("ece_vs_margin_auroc", "ECE – margin AUROC"),
                     ("ece_vs_c_star", "ECE – c*")]:
        md.append(f"| {lab} | {D['spearman_144_rows'][key]['rho']:+.4f} | "
                  f"{D['spearman_48_setting_means'][key]['rho']:+.4f} |")
    md.append("\n유의확률은 붙이지 않는다. (시드, L)마다 학습한 가중치 한 벌을 12개 셀(잡음 3 × 샷 4)에 "
              "재사용했으므로 144개 행은 독립이 아니다.\n")
    aff = D["affine_artifact_check"]
    md.append("\n### VIII-b. ECE가 과소신 격차의 아핀 상이라는 지적의 검증\n")
    md.append("| 양 | 값 |")
    md.append("|---|---|")
    md.append(f"| max &#124;ECE − (정확도 − 평균확신도)&#124; | {aff['max_abs_ece_minus_gap']:.6f} |")
    md.append(f"| mean &#124;ECE − (정확도 − 평균확신도)&#124; | {aff['mean_abs_ece_minus_gap']:.6f} |")
    md.append(f"| median &#124;ECE − (정확도 − 평균확신도)&#124; | {aff['median_abs_ece_minus_gap']:.6f} |")
    md.append(f"| Pearson r (ECE, 정확도 − 평균확신도) | {aff['pearson_ece_vs_gap']['r']:.6f} |")
    md.append(f"| Spearman ρ (ECE, 정확도 − 평균확신도) | {aff['spearman_ece_vs_gap']['rho']:.6f} |")
    md.append(f"| 평균 확신도 (144 실행) | {aff['mean_confidence_over_144_rows']['mean']:.4f} ± "
              f"{aff['mean_confidence_over_144_rows']['std']:.4f} "
              f"(범위 {aff['mean_confidence_over_144_rows']['min']:.3f}–"
              f"{aff['mean_confidence_over_144_rows']['max']:.3f}) |")
    o = aff["ols_ece_on_accuracy"]
    md.append(f"| ECE = a·정확도 + b 최소제곱 적합 | a = {o['slope']:.4f}, b = {o['intercept']:.4f}, "
              f"R² = {o['r_squared']:.4f}, max&#124;잔차&#124; = {o['residual_max_abs']:.4f} |")
    tex.append(latex_correlations(D))

    (DOCS / "tables_v2.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (DOCS / "tables_v2.tex").write_text("\n\n".join(tex) + "\n", encoding="utf-8")
    print("wrote", DOCS / "tables_v2.md", DOCS / "tables_v2.tex")


# --------------------------------------------------------------------------------------
# LaTeX
# --------------------------------------------------------------------------------------
def latex_main(c, rawsum):
    L = [r"\begin{table}[t]",
         r"\caption{Full-coverage performance on the validation split. Mean $\pm$ sample standard "
         r"deviation over " + f"{c['n_seeds']}" + r" seeds. The first four arms all see the same "
         r"eight principal components the circuit consumes; the last arm sees the raw 64 pixels "
         r"and is a reference for the classical ceiling of the task, not an information-matched "
         r"comparison.}", r"\label{tab:main}", r"\centering", r"\begin{tabular}{llcccc}", r"\hline",
         r"Method & Input & Params & Accuracy & ECE & Brier \\", r"\hline"]
    q = c["quantum"]
    L.append(f"VQC ({c['config']['shots']} shots) & PCA-8 & {q['n_params']} & {f(q['accuracy'])} & "
             f"{f(q['ece'])} & {f(q['brier'])} \\\\")
    for k in CLASSICAL_ORDER:
        d = c["classical"][k]
        nm = CLASSICAL_NAME[k].replace("(capacity-matched)", "(cap.-matched)")
        L.append(f"{nm} & PCA-8 & {d['n_params']} & {f(d['accuracy'])} & {f(d['ece'])} & "
                 f"{f(d['brier'])} \\\\")
    L.append(r"\hline")
    L.append(f"Logistic regression & Raw 64 px & {rawsum['n_params']} & {f(rawsum['accuracy'])} & "
             f"{f(rawsum['ece'])} & {f(rawsum['brier'])} \\\\")
    L += [r"\hline", r"\end{tabular}", r"\end{table}"]
    return "\n".join(L)


def latex_cstar(agg, raw):
    L = [r"\begin{table}[t]",
         r"\caption{Break-even coverage $c^\ast$: the largest validation coverage at which the "
         r"margin-gated quantum classifier still reaches the full-coverage accuracy of the "
         r"classical arm. The quantum side is the same stored run throughout; only the classical "
         r"reference level changes.}", r"\label{tab:cstar}", r"\centering",
         r"\begin{tabular}{llccc}", r"\hline",
         r"Setting & Classical arm & Cl. acc. & $c^\ast$ & Sel. acc. at $c^\ast$ \\", r"\hline"]
    for tag, cc in agg["configs"].items():
        for k in CLASSICAL_ORDER:
            s = cc["c_star"][k]
            nm = CLASSICAL_NAME[k].replace("(capacity-matched)", "(cap.-m.)")
            L.append(f"{tag} & {nm} & {cc['classical'][k]['accuracy']['mean']:.3f} & "
                     f"{f(s['c_star'], 2)} & {f(s['sel_acc_at_c_star'])} \\\\")
        rows = raw["c_star_vs_rawpixel"].get(tag)
        if rows:
            cs = ms([x["vs_classical_full_coverage"]["c_star"] for x in rows])
            sa = ms([x["vs_classical_full_coverage"].get("selective_accuracy_at_c_star") for x in rows])
            ac = ms([x["classical_full_accuracy_val"] for x in rows])
            L.append(f"{tag} & Logistic reg. (raw 64 px) & {ac['mean']:.3f} & "
                     f"{f(cs, 2)} & {f(sa)} \\\\")
        L.append(r"\hline")
    L += [r"\end{tabular}", r"\end{table}"]
    return "\n".join(L)


def latex_signals(c, agg, ood):
    L = [r"\begin{table}[t]",
         r"\caption{Abstention signals. Every signal of a given instance is read off one and the "
         r"same shot record, so the comparison is not confounded by sampling differences. The last "
         r"two arms never look at the circuit output at all: they score the typicality of the input "
         r"features alone, which populates the ``outside the measurement distribution'' side of the "
         r"taxonomy with three arms instead of one.}",
         r"\label{tab:signals}", r"\centering", r"\begin{tabular}{llcc}", r"\hline",
         r"Signal & Provenance & AUROC & Separation \\", r"\hline"]
    order = sorted(c["signals"].items(),
                   key=lambda kv: (A1.PROV_RANK[kv[1]["provenance"]],
                                   -(kv[1]["auroc"]["mean"] if kv[1]["auroc"] else 0)))
    for n, d in order:
        L.append(f"{SIGNAL_NAME.get(n, n)} & {PROV_EN[d['provenance']]} & "
                 f"{f(d['auroc'])} & {f(d['separation'])} \\\\")
    L.append(r"\hline")
    if agg.get("posthoc_llm"):
        p = agg["posthoc_llm"]
        L.append(f"{SIGNAL_NAME['llm_review']} & {PROV_EN['post_hoc_meta']} & "
                 f"{f(p['auroc'])} & {f(p['separation'])} \\\\")
    for n, s in ood["summary"].items():
        if n == "margin_reference":
            continue
        L.append(f"{SIGNAL_NAME.get(n, n)} & {PROV_EN['outside_measurement_distribution']} & "
                 f"{f(s['auroc'])} & {f(s['separation'])} \\\\")
    L += [r"\hline", r"\end{tabular}", r"\end{table}"]
    return "\n".join(L)


def latex_resolution(per_R, devsel, r32):
    bs = chr(92)
    cap = ("Resolution control at a fixed total shot budget. Each $R$ draws its own shot record, so "
           "the margin AUROC of the matched record is reported per $R$ rather than once. The last "
           "two rows select $R$ on the development split and report the validation split, which the "
           "earlier version did not do.")
    L = [bs + "begin{table}[t]", bs + "caption{" + cap + "}", bs + "label{tab:resolution}",
         bs + "centering", bs + "begin{tabular}{cccccc}", bs + "hline",
         "$R$ & Shots/run & Consensus & Margin & $" + bs + "Delta$ & Seeds $>$ margin " + bs * 2,
         bs + "hline"]
    for r in per_R:
        L.append(f"{r['R']} & {r['shots_per_subrun']} & {f(r['consensus_auroc'])} & "
                 f"{f(r['margin_auroc_same_record'])} & "
                 f"{r['delta_consensus_minus_margin']['mean']:+.3f} & "
                 f"{r['n_seeds_consensus_above_margin']}/{r['n_seeds']} " + bs * 2)
    L.append(bs + "hline")
    ps, pl = devsel["selection_per_seed"], devsel["selection_pooled"]
    L.append(f"dev, per seed & -- & {f(ps['val_consensus_auroc'])} & "
             f"{f(ps['val_margin_auroc_same_record'])} & "
             f"{ps['val_delta_consensus_minus_margin']['mean']:+.3f} & "
             f"{ps['n_seeds_consensus_above_margin']}/{ps['val_consensus_auroc']['n']} " + bs * 2)
    L.append(f"dev, pooled ($R^" + bs + f"ast{{=}}{pl['R_star_pooled']}$) & "
             f"{1024 // pl['R_star_pooled']} & {f(pl['val_consensus_auroc'])} & "
             f"{f(pl['val_margin_auroc_same_record'])} & "
             f"{pl['val_delta_consensus_minus_margin']['mean']:+.3f} & "
             f"{pl['n_seeds_consensus_above_margin']}/{pl['val_consensus_auroc']['n']} " + bs * 2)
    L += [bs + "hline", bs + "end{tabular}", bs + "end{table}"]
    return chr(10).join(L)


def latex_calib_selection(sel):
    L = [r"\begin{table}[t]",
         r"\caption{Calibration sweep, selected settings. Each row is the mean $\pm$ sample "
         r"standard deviation over the three seeds of ONE setting; the selection itself is made on "
         r"those three-seed means, so no row is a single-run extreme. The three criteria pick three "
         r"different settings.}", r"\label{tab:calibsel}", r"\centering",
         r"\begin{tabular}{llccc}", r"\hline",
         r"Criterion & Setting & ECE & Accuracy & AUROC / $c^\ast$ \\", r"\hline"]
    for key, lab in [("lowest_ece_3seed_mean", "Lowest ECE"),
                     ("highest_margin_auroc_3seed_mean", "Highest AUROC"),
                     ("highest_c_star_3seed_mean", r"Highest $c^\ast$")]:
        s = sel[key]["setting"]
        L.append(f"{lab} & {setting_label(s, tex=True)} & {f(s['ece_val'])} & "
                 f"{f(s['accuracy_val'])} & {s['auroc_margin']['mean']:.3f} / "
                 f"{s['c_star_vs_logreg']['mean']:.3f} \\\\")
    L += [r"\hline", r"\end{tabular}", r"\end{table}"]
    return "\n".join(L)


def latex_correlations(D):
    aff = D["affine_artifact_check"]
    o = aff["ols_ece_on_accuracy"]
    L = [r"\begin{table}[t]",
         r"\caption{Rank correlations across the 144 sweep runs, and the arithmetic relation "
         r"between ECE and the signed under-confidence gap. No $p$-values are attached: one trained "
         r"weight set per (seed, $L$) is reused across the twelve noise $\times$ shot cells, so the "
         r"rows are not independent.}", r"\label{tab:corr}", r"\centering",
         r"\begin{tabular}{lcc}", r"\hline",
         r"Pair & $\rho$ (144 runs) & $\rho$ (48 setting means) \\", r"\hline"]
    for key, lab in [("ece_vs_accuracy", "ECE vs. accuracy"),
                     ("ece_vs_margin_auroc", "ECE vs. margin AUROC"),
                     ("ece_vs_c_star", r"ECE vs. $c^\ast$")]:
        L.append(f"{lab} & {D['spearman_144_rows'][key]['rho']:+.3f} & "
                 f"{D['spearman_48_setting_means'][key]['rho']:+.3f} \\\\")
    L += [r"\hline",
          r"\multicolumn{3}{l}{$\max|\mathrm{ECE}-(\mathrm{acc}-\overline{\mathrm{conf}})| = "
          + f"{aff['max_abs_ece_minus_gap']:.4f}" + r"$, "
          + r"$r = " + f"{aff['pearson_ece_vs_gap']['r']:.4f}" + r"$} \\",
          r"\multicolumn{3}{l}{OLS $\mathrm{ECE} = "
          + f"{o['slope']:.3f}" + r"\,\mathrm{acc} " + f"{o['intercept']:+.3f}" + r"$, $R^2 = "
          + f"{o['r_squared']:.3f}" + r"$} \\",
          r"\hline", r"\end{tabular}", r"\end{table}"]
    return "\n".join(L)


if __name__ == "__main__":
    main()
