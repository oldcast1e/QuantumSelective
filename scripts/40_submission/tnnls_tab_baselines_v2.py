# -*- coding: utf-8 -*-
"""Baseline table of the main text, second version (plan v14, sections 2.4 and 4.1): stored results only.

Writes work_assets_ts/tables/tab_baselines_v2.tex (label tab:basecmp). Blocks:
  A  comparison grid (L=84), four stages 128..1024: CP ladder and validation-quantile ladder
     (results/cc_s10_vq_ladder_<tag>.json), exactly as in tnnls_tab_baselines_compact.py (imported).
  S  comparison grid (L=84), one shared 16-shot record per split, cap 1024 (results/cc_s23_sequential_baselines_<tag>.json):
     Q0' five-stage CP ladder, Q1 CP on nine stopping times, Q2 CP on 61 stopping times, Q3 mixture confidence
     sequence, Q4a union-bound and Q4b betting confidence sequences after Voracek (2024).
     Cov. = summary.families.<Q>.mean_test_cov_certified, Shots = mean_test_shots_certified,
     Event = faithfulness.pooled_rate_per_accepted (accepted test decisions in the event of Theorem 1).
  C  identical measurement streams, no risk certificate (results/cc_a4_baselines_<tag>.json), as before.
The ladder-only block of the first version (five-stage confidence sequence) stays in the supplement.

Assertions: every family of block S is certified in all 20 seeds; the numbers quoted in sec_eval.tex for the
betting confidence sequence (relative shot change against Q0', coverage difference) equal the stored values
rounded once; the reading-rule branch stored by S23 is (ga) with family Q4b.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tnnls_tab_baselines_compact as V1  # noqa: E402

RESULTS = V1.RESULTS
DEFAULT_OUT = V1.MANUSCRIPT / "work_assets_ts" / "tables" / "tab_baselines_v2.tex"
FAMS = [("Q0p", "CP ladder, 5 stages"), ("Q1", "CP, 9 stopping times"), ("Q2", "CP, 61 stopping times"),
        ("Q3", "Mixture conf.\\ seq.~\\cite{howard2021timeuniform}"),
        ("Q4a", "Union-bound conf.\\ seq.$^{\\S}$"), ("Q4b", "Betting conf.\\ seq.$^{\\S}$")]
QUOTED = {"q12_ts": "-12.9", "sb_ts": "-10.6"}


def s23(tag: str) -> dict:
    return json.loads((RESULTS / f"cc_s23_sequential_baselines_{tag}.json").read_text(encoding="utf-8"))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    a = ap.parse_args(argv)
    v = V1.collect()
    log = V1.assertions(v)
    seq = {}
    for tag in V1.TAGS:
        d = s23(tag)
        fam = d["summary"]["families"]
        for key, _ in FAMS:
            f = fam[key]
            V1.check(f["n_certified"] == 20 and f["n_seeds"] == 20, f"S23 {tag}/{key}: not all seeds certified")
        seq[tag] = {key: dict(cov=fam[key]["mean_test_cov_certified"], shots=fam[key]["mean_test_shots_certified"],
                              event=fam[key]["faithfulness"]["pooled_rate_per_accepted"]) for key, _ in FAMS}
        p = d["summary"]["paired_vs_Q0p"]["Q4b"]
        got = f"{100 * p['relative_shot_change_both_certified']['mean']:.1f}"
        V1.check(got == QUOTED[tag], f"S23 {tag}: Q4b relative shot change {got} vs text {QUOTED[tag]}")
        log.append(f"ok  S23 {tag}: Q4b relative shot change {got}%")
    rr = s23("q12_ts")["reading_rule"]
    V1.check(rr["branch"] == "ga" and rr["family_named"] == "Q4b", "S23 reading-rule branch changed")

    ok, no = "\\checkmark", "$\\times$"

    def cells(tag, row, dagger_event=False, all_answered=False):
        d = v[tag][row]
        cov = "1$^{\\ddagger}$" if all_answered else V1.num(d["cov"], 4)
        ev = "--" if d["event"] is None else V1.num(d["event"], 4) + ("$^{\\dagger}$" if dagger_event else "")
        return f"{cov} & {V1.num(d['shots'], 0)} & {ev}"

    def row(label, key, marks, **kw):
        return f"{label} & {cells('q12_ts', key, **kw)} & {cells('sb_ts', key, **kw)} & {marks} \\\\"

    def srow(key, label):
        c = " & ".join(f"{V1.num(seq[t][key]['cov'], 4)} & {V1.num(seq[t][key]['shots'], 0)} & {V1.num(seq[t][key]['event'], 4)}"
                       for t in V1.TAGS)
        return f"{label} & {c} & {ok} & {ok} \\\\"

    body = [
        "\\toprule",
        " & \\multicolumn{3}{c}{Credit card} & \\multicolumn{3}{c}{Spambase} & & \\\\",
        "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}",
        "Policy & Cov. & Shots & Event & Cov. & Shots & Event & R & F \\\\",
        "\\midrule",
        "\\multicolumn{9}{@{}l}{\\textit{Comparison grid ($L{=}84$), stages 128--1024}} \\\\",
        row("CP ladder", "A_cp", f"{ok} & {ok}"),
        row("Val.-quantile ladder", "A_vq", f"{ok} & {no}"),
        "\\midrule",
        "\\multicolumn{9}{@{}l}{\\textit{Comparison grid ($L{=}84$), shared 16-shot record, at most 1024 shots}} \\\\",
    ] + [srow(k, lab) for k, lab in FAMS] + [
        "\\midrule",
        "\\multicolumn{9}{@{}l}{\\textit{Identical streams, no risk certificate}} \\\\",
        row("CP ladder, resolving", "C_cp", f"{no} & ({ok})", dagger_event=True, all_answered=True),
        row("AS-VQC, $95\\%$ level", "C_as", f"{no} & {no}", dagger_event=True, all_answered=True),
        row("Conformal reject", "C_cf", f"{no} & {no}", dagger_event=True),
        "\\bottomrule",
    ]
    caption = ("Comparison of Clopper--Pearson (CP) ladders, sequential tests with finer stopping times, the "
               "validation-quantile ladder, AS-VQC, and the conformal reject option on two tasks (main seeds, means "
               "over $20$ seeds, every family certified in every seed).")
    notes = ("Cov.: certified test coverage; Event: share of accepted decisions in the event of "
             "Theorem~\\ref{thm:faithful}; R: risk certificate; F: shot-faithfulness guarantee (in parentheses: "
             "resolved records only). $^{\\S}$Confidence sequences after~\\cite{voracek2024smoothing}, checked on a "
             "16-shot grid, with non-randomized two-sided CP intervals in the union-bound variant. "
             "$^{\\ddagger}$Decides on every record. $^{\\dagger}$Share of early-stopped or accepted decisions that "
             "differ from the infinite-shot decision. Conformal reject: $M{=}256$, $\\varepsilon{=}0.10$.")
    lines = [
        "% Auto-generated by scripts/40_submission/tnnls_tab_baselines_v2.py; edit the script, not this file.",
        "% sources: results/cc_s10_vq_ladder_<tag>.json, results/cc_s23_sequential_baselines_<tag>.json "
        "(summary.families), results/cc_a4_baselines_<tag>.json; tags q12_ts, sb_ts, seeds 0..19",
        "\\begin{table}[!t]",
        "\\centering",
        "\\caption{" + caption + "}",
        "\\label{tab:basecmp}",
        "\\footnotesize",
        "\\setlength{\\tabcolsep}{1.4pt}",
        "\\begin{tabular}{@{}>{\\raggedright\\arraybackslash}p{0.31\\linewidth} ccc@{\\hspace{4pt}}ccc cc@{}}",
    ] + body + [
        "\\end{tabular}",
        "\\par\\vspace{2pt}",
        "\\begin{minipage}{\\linewidth}\\footnotesize",
        notes,
        "\\end{minipage}",
        "\\end{table}",
        "",
    ]
    Path(a.out).write_text("\n".join(lines), encoding="utf-8", newline="\n")
    sys.stdout.reconfigure(encoding="utf-8")
    print("wrote", a.out)
    for ln in log[-4:]:
        print(ln)
    for t in V1.TAGS:
        for k, _ in FAMS:
            print(t, k, {a_: round(b_, 5) for a_, b_ in seq[t][k].items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
