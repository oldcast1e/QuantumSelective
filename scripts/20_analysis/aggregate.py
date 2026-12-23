"""Aggregate the raw result JSONs into multi-seed tables (markdown + LaTeX) for the manuscript.

Usage:
  python scripts/20_analysis/aggregate.py
Outputs:
  results/aggregate.json       machine-readable aggregation
  docs/04_auto_results/tables.md               markdown tables
  docs/04_auto_results/tables.tex              LaTeX table environments ready to paste
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "10_experiments"))
import sqa_core as S

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results"
DOCS = ROOT / "docs" / "04_auto_results"

CONFIGS = {
    "noiseless": "core_main_L3_s1024_noiseless.json",
    "depol0.01": "core_noise_L3_s1024_d001.json",
    "shots128": "core_lowshot_L3_s128.json",
}
CLASSICAL_ORDER = ["centroid", "logreg", "mlp_matched"]
CLASSICAL_NAME = {"centroid": "Nearest centroid", "logreg": "Logistic regression",
                  "mlp_matched": "MLP (capacity-matched)"}
# Three provenance categories.  Legacy result files written before the taxonomy was split carry
# the old flat label "post_hoc_evaluation"; the defaults below keep those files readable.
PROV_RANK = {"judgment_process": 0, "post_hoc_meta": 1, "post_hoc_learned": 2,
             "post_hoc_evaluation": 1}
PROV_KO = {"judgment_process": "판단 과정 유래", "post_hoc_meta": "사후 메타 평가",
           "post_hoc_learned": "학습된 사후 예측기", "post_hoc_evaluation": "사후 평가"}
PROV_EN = {"judgment_process": "judgment process", "post_hoc_meta": "post-hoc meta",
           "post_hoc_learned": "post-hoc learned", "post_hoc_evaluation": "post hoc"}
SIGNAL_NAME = {
    "margin": "margin ($p_1-p_2$)", "confidence": "confidence ($p_1$)",
    "neg_entropy": "neg. norm. entropy", "neg_var_Z": "neg. read-out variance $-\\sum\\mathrm{Var}(Z_i)$",
    "boot_stability": "shot-bootstrap stability", "repeat_consensus": "repeated-run consensus",
    "aux_input": "auxiliary predictor (features)", "aux_input_probs": "auxiliary predictor (features+dist.)",
    "aux_sorted": "auxiliary predictor (features+order stats.)",
    "meta_vqc": "meta-VQC (``is it right?'')", "llm_review": "local LM review (zero-shot Choice)",
}


def load(name):
    p = RES / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def ms(vals):
    v = np.asarray([x for x in vals if x is not None and not (isinstance(x, float) and math.isnan(x))],
                   dtype=float)
    if len(v) == 0:
        return None
    return {"mean": float(v.mean()), "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
            "min": float(v.min()), "max": float(v.max()), "n": int(len(v))}


def f(d, nd=3):
    if d is None:
        return "--"
    return f"{d['mean']:.{nd}f} $\\pm$ {d['std']:.{nd}f}"


def fmd(d, nd=3):
    if d is None:
        return "--"
    return f"{d['mean']:.{nd}f} ± {d['std']:.{nd}f}"


def sign_test(deltas, alternative="greater"):
    """Exact one-sided binomial sign test over per-seed paired differences.

    With five seeds the smallest attainable p-value is 0.031, so this is reported as a consistency
    check on the direction of the effect, not as strong evidence on its own.
    """
    from scipy.stats import binomtest
    d = np.asarray([x for x in deltas if x is not None and not math.isnan(x)], dtype=float)
    nz = d[d != 0]
    if len(nz) == 0:
        return {"n": int(len(d)), "n_nonzero": 0, "n_positive": 0, "p_value": None,
                "mean_delta": float(d.mean()) if len(d) else None}
    k = int((nz > 0).sum())
    p = binomtest(k, len(nz), 0.5, alternative=alternative).pvalue
    return {"n": int(len(d)), "n_nonzero": int(len(nz)), "n_positive": k,
            "p_value": float(p), "mean_delta": float(d.mean()),
            "std_delta": float(d.std(ddof=1)) if len(d) > 1 else 0.0}


def paired_tests(runs):
    """Per-seed paired comparisons for the three headline claims."""
    out = {}
    # P1: the quantum classifier loses at full coverage against each classical arm
    for k in CLASSICAL_ORDER:
        out[f"classical_minus_quantum_accuracy__{k}"] = sign_test(
            [r["classical"][k]["accuracy_val"] - r["quantum"]["accuracy_val"] for r in runs])
    # P2: a selective advantage exists at all (c* > 0).
    # NOTE: a sign test is INVALID here -- break_even_coverage() returns c* in [0, 1] and can never
    # be negative, so "greater than zero" is not a testable hypothesis (any strictly positive c*
    # yields p = 0.031 mechanically).  We report the count of seeds achieving c* > 0 plus a
    # percentile bootstrap interval over seeds instead.
    cs = np.array([r["selective_advantage"]["logreg"]["vs_classical_full_coverage"]["c_star"]
                   for r in runs], dtype=float)
    rng = np.random.default_rng(4242)
    boot = np.array([rng.choice(cs, size=len(cs), replace=True).mean() for _ in range(20000)])
    out["c_star_vs_logreg"] = {
        "n": int(len(cs)), "n_positive": int((cs > 0).sum()),
        "mean": float(cs.mean()), "std": float(cs.std(ddof=1)) if len(cs) > 1 else 0.0,
        "min": float(cs.min()), "max": float(cs.max()),
        "bootstrap_ci95_over_seeds": [float(np.percentile(boot, 2.5)),
                                      float(np.percentile(boot, 97.5))],
        "note": "no p-value: c* is non-negative by construction, so a one-sided sign test is vacuous",
    }
    # P3: at matched coverage the quantum gate does NOT beat the classical gate.  The prediction is
    # delta <= 0, so a "greater" test cannot confirm it; we record the descriptive direction counts
    # and the two-sided test, and read the evidence from the effect size and the 0/n consistency.
    for i, g in enumerate([0.3, 0.5]):
        idx = [j for j, row in enumerate(runs[0]["signals"]["margin"]["risk_coverage"])
               if abs(row["target_coverage"] - g) < 1e-9]
        if idx:
            d = [r["selective_advantage"]["logreg"]["iso_coverage"][idx[0]]
                 ["delta_quantum_minus_classical"] for r in runs]
            t = sign_test(d, alternative="two-sided")
            t["direction_predicted"] = "delta <= 0"
            t["note"] = ("two-sided; a one-sided 'greater' test cannot provide evidence FOR a "
                         "non-positive prediction. Exact zeros are dropped from n_nonzero.")
            out[f"iso_coverage_delta_at_{g}"] = t
    # P4/P5: margin beats every post-hoc arm, seed by seed
    posthoc = [n for n, d in runs[0]["signals"].items() if d["provenance"].startswith("post_hoc")]
    for n in posthoc:
        out[f"margin_minus_{n}_auroc"] = sign_test(
            [r["signals"]["margin"]["auroc"] - r["signals"][n]["auroc"] for r in runs])
    out["margin_minus_best_posthoc_auroc"] = sign_test(
        [r["signals"]["margin"]["auroc"] - max(r["signals"][n]["auroc"] for n in posthoc)
         for r in runs])
    # process-derived group minimum vs post-hoc group maximum
    proc = [n for n, d in runs[0]["signals"].items() if d["provenance"] == "judgment_process"]
    out["worst_process_minus_best_posthoc_auroc"] = sign_test(
        [min(r["signals"][n]["auroc"] for n in proc) - max(r["signals"][n]["auroc"] for n in posthoc)
         for r in runs])
    return out


def main():
    agg = {"provenance": S.provenance(), "configs": {}}
    for tag, fn in CONFIGS.items():
        d = load(fn)
        if d is None:
            print(f"!! missing {fn}")
            continue
        runs = d["runs"]
        c = {"n_seeds": len(runs), "seeds": [r["seed"] for r in runs],
             "config": runs[0]["config"], "split_meta": runs[0]["split_meta"]}
        c["quantum"] = {
            "n_params": runs[0]["quantum"]["n_params"],
            "accuracy": ms([r["quantum"]["accuracy_val"] for r in runs]),
            "accuracy_exact": ms([r["quantum"]["accuracy_val_exact"] for r in runs]),
            "ece": ms([r["quantum"]["ece_val"] for r in runs]),
            "brier": ms([r["quantum"]["brier_val"] for r in runs]),
            "mean_confidence": ms([
                sum(b["mean_conf"] * b["n"] for b in r["quantum"]["reliability_val"] if b["n"])
                / sum(b["n"] for b in r["quantum"]["reliability_val"]) for r in runs]),
        }
        c["classical"] = {
            k: {"n_params": runs[0]["classical"][k]["n_params"],
                "accuracy": ms([r["classical"][k]["accuracy_val"] for r in runs]),
                "ece": ms([r["classical"][k]["ece_val"] for r in runs]),
                "brier": ms([r["classical"][k]["brier_val"] for r in runs]),
                "auroc_margin": ms([r["classical"][k]["auroc_margin"] for r in runs])}
            for k in CLASSICAL_ORDER}
        # risk-coverage of the quantum margin gate
        grid = [row["target_coverage"] for row in runs[0]["signals"]["margin"]["risk_coverage"]]
        c["risk_coverage"] = []
        for i, g in enumerate(grid):
            rows = [r["signals"]["margin"]["risk_coverage"][i] for r in runs]
            c["risk_coverage"].append({
                "target_coverage": g,
                "val_coverage": ms([x["val_coverage"] for x in rows]),
                "selective_accuracy": ms([x["selective_accuracy"] for x in rows]),
                "wilson_lower_95": ms([x["wilson_lower_95"] for x in rows]),
                "n_selected": ms([x["n_selected"] for x in rows]),
                "n_zero_error_seeds": int(sum(1 for x in rows if x["n_selected"] and
                                              x["n_correct"] == x["n_selected"])),
            })
        # classical gate at the same target coverages (iso-coverage reference)
        c["risk_coverage_classical"] = {}
        for k in CLASSICAL_ORDER:
            c["risk_coverage_classical"][k] = [
                {"target_coverage": g,
                 "val_coverage": ms([r["classical"][k]["risk_coverage_margin"][i]["val_coverage"]
                                     for r in runs]),
                 "selective_accuracy": ms([r["classical"][k]["risk_coverage_margin"][i]["selective_accuracy"]
                                           for r in runs])}
                for i, g in enumerate(grid)]
        c["c_star"] = {k: {
            "c_star": ms([r["selective_advantage"][k]["vs_classical_full_coverage"]["c_star"] for r in runs]),
            "n_achieved": int(sum(1 for r in runs
                                  if r["selective_advantage"][k]["vs_classical_full_coverage"]["achieved"])),
            "sel_acc_at_c_star": ms([
                r["selective_advantage"][k]["vs_classical_full_coverage"].get("selective_accuracy_at_c_star")
                for r in runs]),
            "wilson_at_c_star": ms([
                r["selective_advantage"][k]["vs_classical_full_coverage"].get("wilson_lower_95_at_c_star")
                for r in runs]),
        } for k in CLASSICAL_ORDER}
        c["iso_coverage_vs_logreg"] = [
            {"target_coverage": g,
             "delta": ms([r["selective_advantage"]["logreg"]["iso_coverage"][i]["delta_quantum_minus_classical"]
                          for r in runs])}
            for i, g in enumerate(grid)]
        names = list(runs[0]["signals"].keys())
        c["signals"] = {n: {
            "provenance": runs[0]["signals"][n]["provenance"],
            "auroc": ms([r["signals"][n]["auroc"] for r in runs]),
            "separation": ms([r["signals"][n]["separation"] for r in runs]),
            "mean_correct": ms([r["signals"][n]["mean_correct"] for r in runs]),
            "mean_incorrect": ms([r["signals"][n]["mean_incorrect"] for r in runs]),
        } for n in names}
        c["paired_tests"] = paired_tests(runs)
        agg["configs"][tag] = c

    # local-LM post-hoc arm
    dl = load("posthoc_llm_review.json")
    if dl:
        rr = dl["runs"]
        agg["posthoc_llm"] = {
            "n_seeds": len(rr), "model": rr[0]["config"]["model"],
            "auroc": ms([r["llm_review"]["auroc"] for r in rr]),
            "separation": ms([r["llm_review"]["separation"] for r in rr]),
            "mean_correct": ms([r["llm_review"]["mean_correct"] for r in rr]),
            "mean_incorrect": ms([r["llm_review"]["mean_incorrect"] for r in rr]),
            "margin_reference_auroc": ms([r["margin_reference"]["auroc"] for r in rr]),
            "value_range": [min(r["llm_review"]["value_range"][0] for r in rr),
                            max(r["llm_review"]["value_range"][1] for r in rr)],
        }

    dres = load("resolution_control.json")
    if dres:
        rr = dres["runs"]
        agg["resolution_control"] = {
            "n_seeds": len(rr), "config": dres["config"],
            "margin_auroc": ms([r["repeat_consensus"]["4"]["margin_auroc_same_record"] for r in rr]),
            "repeat_consensus": [
                {"R": R,
                 "auroc": ms([r["repeat_consensus"][str(R)]["auroc"] for r in rr]),
                 "n_distinct_values": ms([r["repeat_consensus"][str(R)]["n_distinct_values"] for r in rr]),
                 "fraction_at_max": ms([r["repeat_consensus"][str(R)]["fraction_at_max"] for r in rr]),
                 "delta_vs_margin": ms([r["repeat_consensus"][str(R)]["auroc"]
                                        - r["repeat_consensus"][str(R)]["margin_auroc_same_record"]
                                        for r in rr]),
                 "n_seeds_above_margin": int(sum(1 for r in rr
                     if r["repeat_consensus"][str(R)]["auroc"]
                        > r["repeat_consensus"][str(R)]["margin_auroc_same_record"]))}
                for R in dres["config"]["R_grid"] if str(R) in rr[0]["repeat_consensus"]],
            "boot_stability": [
                {"n_boot": b,
                 "auroc": ms([r["boot_stability"][str(b)]["auroc"] for r in rr]),
                 "n_distinct_values": ms([r["boot_stability"][str(b)]["n_distinct_values"] for r in rr])}
                for b in dres["config"]["boot_grid"]],
        }

    dc = load("calibration_sweep.json")
    if dc:
        rows = dc["rows"]
        keys = sorted({(r["n_layers"], r["depolarizing"], r["shots"]) for r in rows})
        agg["calibration"] = []
        for L, dp, sh in keys:
            sub = [r for r in rows if (r["n_layers"], r["depolarizing"], r["shots"]) == (L, dp, sh)]
            agg["calibration"].append({
                "n_layers": L, "depolarizing": dp, "shots": sh, "n_params": sub[0]["n_params"],
                "accuracy": ms([r["accuracy_val"] for r in sub]),
                "mean_confidence": ms([r["mean_confidence_val"] for r in sub]),
                "conf_minus_acc": ms([r["confidence_minus_accuracy"] for r in sub]),
                "ece": ms([r["ece_val"] for r in sub]),
                "brier": ms([r["brier_val"] for r in sub]),
                "auroc_margin": ms([r["auroc_margin"] for r in sub]),
                "c_star": ms([r["c_star_vs_logreg"] for r in sub]),
            })

    S.dump(agg, RES / "aggregate.json")
    write_tables(agg)
    print("wrote", RES / "aggregate.json", DOCS / "tables.md", DOCS / "tables.tex")


# --------------------------------------------------------------------------------------
def write_tables(agg):
    md, tex = [], []
    main_tag = "noiseless"
    c = agg["configs"].get(main_tag)
    if c is None:
        return

    sm = c["split_meta"]
    md.append("# 핵심 수치 표 (자동 생성, scripts/20_analysis/aggregate.py)\n")
    md.append(f"- 데이터: {sm['dataset']}, 클래스 {sm['classes']}, "
              f"train/dev/val = {sm['n_train']}/{sm['n_dev']}/{sm['n_val']}, PCA {sm['n_components']}성분\n")
    md.append(f"- 시드 {c['seeds']} ({c['n_seeds']}회), 보고값은 검증셋(val) 평균 ± 표본표준편차\n")
    md.append(f"- 커밋 `{agg['provenance']['git_commit'][:12]}`, PennyLane {agg['provenance']['pennylane']}, "
              f"torch {agg['provenance']['torch']}\n")

    # ---- Table I: main comparison -----------------------------------------------------
    md.append("\n## 표 I. 전체 커버리지 성능 비교 (검증셋)\n")
    md.append("| 방식 | 파라미터 | 정확도 | ECE | Brier |")
    md.append("|---|---|---|---|---|")
    q = c["quantum"]
    best_acc = max([q["accuracy"]["mean"]] + [c["classical"][k]["accuracy"]["mean"] for k in CLASSICAL_ORDER])
    best_ece = min([q["ece"]["mean"]] + [c["classical"][k]["ece"]["mean"] for k in CLASSICAL_ORDER])
    best_bri = min([q["brier"]["mean"]] + [c["classical"][k]["brier"]["mean"] for k in CLASSICAL_ORDER])
    bb = lambda d, best, nd=3: (f"**{fmd(d, nd)}**" if abs(d["mean"] - best) < 1e-12 else fmd(d, nd))
    md.append(f"| VQC (양자, {c['config']['shots']} shots) | {q['n_params']} | {bb(q['accuracy'], best_acc)} | "
              f"{bb(q['ece'], best_ece)} | {bb(q['brier'], best_bri)} |")
    for k in CLASSICAL_ORDER:
        d = c["classical"][k]
        md.append(f"| {CLASSICAL_NAME[k]} | {d['n_params']} | {bb(d['accuracy'], best_acc)} | "
                  f"{bb(d['ece'], best_ece)} | {bb(d['brier'], best_bri)} |")
    tex.append(latex_table_main(c))

    # ---- Table II: risk-coverage ------------------------------------------------------
    md.append("\n## 표 II. 양자 분류기의 Risk-Coverage (margin 게이트, 임계값은 개발셋에서 선택)\n")
    md.append("| 목표 coverage | 달성 coverage (val) | 선택 건수 | 선택적 정확도 | Wilson 95% 하한 | 무오류 시드 |")
    md.append("|---|---|---|---|---|---|")
    for r in c["risk_coverage"]:
        md.append(f"| {r['target_coverage']:.1f} | {fmd(r['val_coverage'])} | "
                  f"{r['n_selected']['mean']:.1f} | {fmd(r['selective_accuracy'])} | "
                  f"{fmd(r['wilson_lower_95'])} | {r['n_zero_error_seeds']}/{c['n_seeds']} |")
    tex.append(latex_table_rc(c))

    # ---- Table III: c* ----------------------------------------------------------------
    md.append("\n## 표 III. 손익분기 커버리지 c* (양자 선택적 정확도가 고전 전체 정확도에 도달하는 최대 coverage)\n")
    md.append("| 설정 | 고전 비교군 | 고전 전체 정확도 | c* | c*에서 선택적 정확도 | 달성 시드 |")
    md.append("|---|---|---|---|---|---|")
    for tag, cc in agg["configs"].items():
        for k in CLASSICAL_ORDER:
            s = cc["c_star"][k]
            md.append(f"| {tag} | {CLASSICAL_NAME[k]} | {fmd(cc['classical'][k]['accuracy'])} | "
                      f"{fmd(s['c_star'])} | {fmd(s['sel_acc_at_c_star'])} | "
                      f"{s['n_achieved']}/{cc['n_seeds']} |")
    tex.append(latex_table_cstar(agg))

    # ---- Table IV: signal provenance --------------------------------------------------
    md.append("\n## 표 IV. 기권 신호의 출처별 분리 성능 (같은 실행·같은 shot 기록에서 동시 추출)\n")
    md.append("| 신호 | 출처 | AUROC | 분리력 (정답평균−오답평균) | 정답 평균 | 오답 평균 |")
    md.append("|---|---|---|---|---|---|")
    order = sorted(c["signals"].items(),
                   key=lambda kv: -(kv[1]["auroc"]["mean"] if kv[1]["auroc"] else 0))
    best_auroc = max(d["auroc"]["mean"] for _, d in order)
    for n, d in order:
        prov = PROV_KO[d["provenance"]]
        mark = "**" if abs(d["auroc"]["mean"] - best_auroc) < 1e-12 else ""
        md.append(f"| {n} | {prov} | {mark}{fmd(d['auroc'])}{mark} | {fmd(d['separation'])} | "
                  f"{fmd(d['mean_correct'])} | {fmd(d['mean_incorrect'])} |")
    if agg.get("posthoc_llm"):
        p = agg["posthoc_llm"]
        md.append(f"| llm_review (Qwen3-0.6B, zero-shot) | {PROV_KO['post_hoc_meta']} | {fmd(p['auroc'])} | "
                  f"{fmd(p['separation'])} | {fmd(p['mean_correct'])} | {fmd(p['mean_incorrect'])} |")
    tex.append(latex_table_signals(agg, c))

    # ---- Table V: iso-coverage --------------------------------------------------------
    md.append("\n## 표 V. 동일 coverage 비교 (양자 − 고전 로지스틱 회귀 선택적 정확도)\n")
    md.append("| 목표 coverage | 양자 선택적 정확도 | 고전 선택적 정확도 | 차이 |")
    md.append("|---|---|---|---|")
    cl = c["risk_coverage_classical"]["logreg"]
    for i, r in enumerate(c["risk_coverage"]):
        md.append(f"| {r['target_coverage']:.1f} | {fmd(r['selective_accuracy'])} | "
                  f"{fmd(cl[i]['selective_accuracy'])} | "
                  f"{fmd(c['iso_coverage_vs_logreg'][i]['delta'])} |")

    # ---- Table V-b: paired per-seed sign tests ----------------------------------------
    md.append("\n## 표 V-b. 시드별 짝지은 비교 (일방 부호검정, 시드 5개이므로 최소 달성 가능 p = 0.031)\n")
    md.append("| 비교 | 평균 차이 | 양의 부호 / 비영 | p |")
    md.append("|---|---|---|---|")
    labels = {
        "classical_minus_quantum_accuracy__logreg": "로지스틱 회귀 − 양자, 전체 정확도 (P1)",
        "classical_minus_quantum_accuracy__mlp_matched": "용량정합 MLP − 양자, 전체 정확도 (P1)",
        "classical_minus_quantum_accuracy__centroid": "중심 최근접 − 양자, 전체 정확도 (P1)",
        "iso_coverage_delta_at_0.3": "동일 coverage 0.3에서 양자 − 고전 (P3, 양측)",
        "iso_coverage_delta_at_0.5": "동일 coverage 0.5에서 양자 − 고전 (P3, 양측)",
        "margin_minus_best_posthoc_auroc": "margin − 최상 사후평가 신호, AUROC (P4/P5)",
        "worst_process_minus_best_posthoc_auroc": "최하 판단과정 신호 − 최상 사후평가 신호, AUROC (P5)",
    }
    pt = c["paired_tests"]
    cz = pt["c_star_vs_logreg"]
    md.append(f"| c* > 0 (P2) — **부호검정 부적합, 효과크기로 보고** | {cz['mean']:+.4f} "
              f"(범위 {cz['min']:.2f}–{cz['max']:.2f}) | {cz['n_positive']}/{cz['n']} | "
              f"시드 부트스트랩 95% CI [{cz['bootstrap_ci95_over_seeds'][0]:.3f}, "
              f"{cz['bootstrap_ci95_over_seeds'][1]:.3f}] |")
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

    # ---- Table VI-pre: resolution control ---------------------------------------------
    rcx = agg.get("resolution_control")
    if rcx:
        md.append("\n## 표 VI. 해상도 통제 — 재표집 기반 두 신호의 AUROC는 출처가 아니라 해상도가 결정한다\n")
        md.append(f"총 샷 예산을 {rcx['config']['shots']}로 고정한 채 분할 수 R만 바꿨다. "
                  f"같은 샷 기록에서 계산한 margin의 AUROC는 {fmd(rcx['margin_auroc'])}다.\n")
        md.append("| R (서브런 수) | 서브런당 샷 | repeat_consensus AUROC | 서로 다른 값의 수 | 최댓값에 몰린 비율 | margin 대비 차이 | margin 초과 시드 |")
        md.append("|---|---|---|---|---|---|---|")
        for r in rcx["repeat_consensus"]:
            md.append(f"| {r['R']} | {rcx['config']['shots']//r['R']} | {fmd(r['auroc'])} | "
                      f"{r['n_distinct_values']['mean']:.1f} | {r['fraction_at_max']['mean']:.3f} | "
                      f"{r['delta_vs_margin']['mean']:+.3f} | {r['n_seeds_above_margin']}/{rcx['n_seeds']} |")
        md.append("\n| n_boot | boot_stability AUROC | 서로 다른 값의 수 |")
        md.append("|---|---|---|")
        for r in rcx["boot_stability"]:
            md.append(f"| {r['n_boot']} | {fmd(r['auroc'])} | {r['n_distinct_values']['mean']:.1f} |")
        tex.append(latex_table_resolution(rcx))

    # ---- Table VII: calibration -------------------------------------------------------
    if agg.get("calibration"):
        md.append("\n## 표 VII. 보정 측정 (회로 깊이 × 탈분극 잡음 × 샷 수)\n")
        md.append("| 층 | 파라미터 | 탈분극 p | shots | 정확도 | 평균 확신도 | 확신도−정확도 | ECE | Brier | margin AUROC | c* |")
        md.append("|---|---|---|---|---|---|---|---|---|---|---|")
        for r in agg["calibration"]:
            md.append(f"| {r['n_layers']} | {r['n_params']} | {r['depolarizing']} | "
                      f"{'analytic' if r['shots']==0 else r['shots']} | {fmd(r['accuracy'])} | "
                      f"{fmd(r['mean_confidence'])} | {fmd(r['conf_minus_acc'])} | {fmd(r['ece'])} | "
                      f"{fmd(r['brier'])} | {fmd(r['auroc_margin'])} | {fmd(r['c_star'],2)} |")
        tex.append(latex_table_calib(agg))

    (DOCS / "tables.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (DOCS / "tables.tex").write_text("\n\n".join(tex) + "\n", encoding="utf-8")


def latex_table_main(c):
    L = [r"\begin{table}[t]", r"\caption{Full-coverage performance on the validation split. "
         r"Mean $\pm$ sample standard deviation over "
         f"{c['n_seeds']} seeds." + "}", r"\label{tab:main}", r"\centering",
         r"\begin{tabular}{lcccc}", r"\hline",
         r"Method & Params & Accuracy & ECE & Brier \\", r"\hline"]
    q = c["quantum"]
    L.append(f"VQC ({c['config']['shots']} shots) & {q['n_params']} & {f(q['accuracy'])} & "
             f"{f(q['ece'])} & {f(q['brier'])} \\\\")
    for k in CLASSICAL_ORDER:
        d = c["classical"][k]
        nm = CLASSICAL_NAME[k].replace("(capacity-matched)", "(cap.-matched)")
        L.append(f"{nm} & {d['n_params']} & {f(d['accuracy'])} & {f(d['ece'])} & {f(d['brier'])} \\\\")
    L += [r"\hline", r"\end{tabular}", r"\end{table}"]
    return "\n".join(L)


def latex_table_rc(c):
    L = [r"\begin{table}[t]", r"\caption{Risk--coverage of the margin-gated quantum classifier. "
         r"Thresholds are selected on the development split and applied unchanged to the validation "
         r"split. $\mathrm{LB}_{95}$ is the Wilson 95\% lower bound on the selective accuracy.}",
         r"\label{tab:rc}", r"\centering", r"\begin{tabular}{cccccc}", r"\hline",
         r"Target & Achieved & $n$ & Selective & $\mathrm{LB}_{95}$ & Zero-error \\",
         r"cov. & cov. & sel. & accuracy & & seeds \\", r"\hline"]
    for r in c["risk_coverage"]:
        L.append(f"{r['target_coverage']:.1f} & {r['val_coverage']['mean']:.3f} & "
                 f"{r['n_selected']['mean']:.0f} & {f(r['selective_accuracy'])} & "
                 f"{r['wilson_lower_95']['mean']:.3f} & {r['n_zero_error_seeds']}/{c['n_seeds']} \\\\")
    L += [r"\hline", r"\end{tabular}", r"\end{table}"]
    return "\n".join(L)


def latex_table_cstar(agg):
    L = [r"\begin{table}[t]", r"\caption{Break-even coverage $c^\ast$: the largest validation "
         r"coverage at which the margin-gated quantum classifier still reaches the full-coverage "
         r"accuracy of the classical arm.}", r"\label{tab:cstar}", r"\centering",
         r"\begin{tabular}{llccc}", r"\hline",
         r"Setting & Classical arm & Cl. acc. & $c^\ast$ & Sel. acc. at $c^\ast$ \\", r"\hline"]
    for tag, cc in agg["configs"].items():
        for k in CLASSICAL_ORDER:
            s = cc["c_star"][k]
            nm = CLASSICAL_NAME[k].replace("(capacity-matched)", "(cap.-m.)")
            L.append(f"{tag} & {nm} & {cc['classical'][k]['accuracy']['mean']:.3f} & "
                     f"{f(s['c_star'],2)} & {f(s['sel_acc_at_c_star'])} \\\\")
    L += [r"\hline", r"\end{tabular}", r"\end{table}"]
    return "\n".join(L)


def latex_table_signals(agg, c):
    L = [r"\begin{table}[t]", r"\caption{Abstention-signal provenance. All signals for a given "
         r"instance are read off one and the same shot record, so the comparison is not confounded "
         r"by sampling differences. AUROC discriminates correct from incorrect quantum decisions; "
         r"separation is the mean-difference statistic.}", r"\label{tab:signals}", r"\centering",
         r"\begin{tabular}{llcc}", r"\hline", r"Signal & Provenance & AUROC & Separation \\", r"\hline"]
    order = sorted(c["signals"].items(),
                   key=lambda kv: (PROV_RANK[kv[1]["provenance"]],
                                   -(kv[1]["auroc"]["mean"] if kv[1]["auroc"] else 0)))
    for n, d in order:
        L.append(f"{SIGNAL_NAME.get(n, n)} & {PROV_EN[d['provenance']]} & "
                 f"{f(d['auroc'])} & {f(d['separation'])} \\\\")
    if agg.get("posthoc_llm"):
        p = agg["posthoc_llm"]
        L.append(f"{SIGNAL_NAME['llm_review']} & {PROV_EN['post_hoc_meta']} & "
                 f"{f(p['auroc'])} & {f(p['separation'])} \\\\")
    L += [r"\hline", r"\end{tabular}", r"\end{table}"]
    return "\n".join(L)


def latex_table_resolution(rcx):
    cap = ("Resolution control. The repeated-run consensus signal and the shot-bootstrap "
           "stability signal are the same statistic at two different resolutions. The total shot "
           "budget is held fixed, so no setting receives extra information; $R$ only changes how "
           "finely one record is partitioned. On the same records margin attains AUROC "
           + f"{rcx['margin_auroc']['mean']:.3f}.")
    L = [chr(92) + "begin{table}[t]",
         chr(92) + "caption{" + cap + "}",
         chr(92) + "label{tab:resolution}",
         chr(92) + "centering",
         chr(92) + "begin{tabular}{cccccc}",
         chr(92) + "hline",
         "$R$ & Shots/run & AUROC & Distinct & At max & $" + chr(92) + "Delta$ vs. margin "
         + chr(92) * 2,
         chr(92) + "hline"]
    for r in rcx["repeat_consensus"]:
        L.append(f"{r['R']} & {rcx['config']['shots'] // r['R']} & {f(r['auroc'])} & "
                 f"{r['n_distinct_values']['mean']:.1f} & {r['fraction_at_max']['mean']:.2f} & "
                 f"{r['delta_vs_margin']['mean']:+.3f} " + chr(92) * 2)
    L += [chr(92) + "hline", chr(92) + "end{tabular}", chr(92) + "end{table}"]
    return chr(10).join(L)


def latex_table_calib(agg):
    L = [r"\begin{table}[t]", r"\caption{Calibration of the quantum read-out across circuit depth, "
         r"depolarizing strength and shot budget. A negative confidence$-$accuracy gap indicates "
         r"systematic under-confidence.}", r"\label{tab:calib}", r"\centering",
         r"\begin{tabular}{cccccccc}", r"\hline",
         r"$L$ & $p$ & Shots & Acc. & Conf. & Conf.$-$Acc. & ECE & AUROC \\", r"\hline"]
    for r in agg["calibration"]:
        L.append(f"{r['n_layers']} & {r['depolarizing']} & "
                 f"{'ana.' if r['shots']==0 else r['shots']} & {r['accuracy']['mean']:.3f} & "
                 f"{r['mean_confidence']['mean']:.3f} & {r['conf_minus_acc']['mean']:+.3f} & "
                 f"{r['ece']['mean']:.3f} & {r['auroc_margin']['mean']:.3f} \\\\")
    L += [r"\hline", r"\end{tabular}", r"\end{table}"]
    return "\n".join(L)


if __name__ == "__main__":
    main()
