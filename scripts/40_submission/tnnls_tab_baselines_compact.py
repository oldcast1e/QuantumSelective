# -*- coding: utf-8 -*-
"""Compact baseline table for the main text (single column): stored results only, no new computation.

Writes work_assets_ts/tables/tab_baselines_compact.tex (label tab:basecmp). Main seeds 0..19 of both tasks
(tags q12_ts = credit card, sb_ts = Spambase). Three blocks of rows, one row per policy, the two tasks side by
side (Cov., Shots, Event) and two check-mark columns (risk certificate, shot-faithfulness guarantee):

  A  comparison grid (LTT, L=84), four stages 128..1024, results/cc_s10_vq_ladder_<tag>.json
       CP ladder (family CP4) and validation-quantile ladder (family VQ);
       Cov. = summary.families.<fam>.test_cov_certified.mean, Shots = ...test_shots_certified.mean,
       Event = summary.families.<fam>.faithfulness_seed_mean.i.mean (accepted test inputs with
       |2 p_1 - 1| <= deployed lambda, the event of Theorem 1; mean over certified seeds with an acceptance).
  B  ladder-only grid (Bonferroni, L=60), five stages 64..1024, results/cc_r1_stored_summary.json
       confidence_sequence_ladder.ladder_summary.<tag>: cp_union (the CP ladder of the paper) and cs_t256
       (time-uniform confidence sequence at level delta_shot, tuning point t*=256): coverage_C and
       shots_N_on_seeds_certified_by_both. The event rate of these two rows is not stored.
  C  identical measurement streams, no risk certificate, results/cc_a4_baselines_<tag>.json summary:
       'CP-ladder-res (dshot=0.05, stages=AS-VQC)' and 'AS-VQC-95 (tau=0.5)' (both decide on every record;
       Cov. = 1 by construction; Event = disagree_early, the share of early-stopped decisions that differ
       from the infinite-shot decision), and 'B3-conformal (M=256, eps=0.1)' (Cov. = coverage, the singleton
       share; Event = disagree_accepted).

The numbers that the text of sec_eval.tex quotes are asserted against the printed values (rounded once
from the stored value); a failing assertion stops the script without writing.

Usage: python scripts/40_submission/tnnls_tab_baselines_compact.py [--out FILE.tex]
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]                      # projects/QuantumSelective
RESULTS = ROOT / "results"
MANUSCRIPT = Path(os.environ.get(
    "TNNLS_MANUSCRIPT_DIR",
    str(ROOT.parents[1] / "publications" / "TNNLS_INIT_2027__Heonseong_Lee__Emily_Jimin_roh_")))
DEFAULT_OUT = MANUSCRIPT / "work_assets_ts" / "tables" / "tab_baselines_compact.tex"
TAGS = ("q12_ts", "sb_ts")                                      # credit card, Spambase
SEEDS = list(range(20))
COV_DP = 4


def load(name: str) -> dict:
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def collect() -> dict:
    """Every value shown, with its source (file and key path)."""
    out: dict = {}
    r1 = load("cc_r1_stored_summary.json")
    cs_block = r1["confidence_sequence_ladder"]["ladder_summary"]
    for tag in TAGS:
        s10 = load(f"cc_s10_vq_ladder_{tag}.json")
        check(s10["config"]["seeds"] == SEEDS, f"S10 {tag}: seeds are not 0..19")
        fam = s10["summary"]["families"]
        a4 = load(f"cc_a4_baselines_{tag}.json")
        check(a4["config"]["n_seeds"] == 20 and len(a4["per_seed"]) == 20, f"A4 {tag}: seed count")
        sm = a4["summary"]
        d = {}
        for key, name in (("CP4", "A_cp"), ("VQ", "A_vq")):
            f = fam[key]
            check(f["n_certified"] == 20, f"S10 {tag}/{key}: not all seeds certified")
            src = f"cc_s10_vq_ladder_{tag}.json summary.families.{key}"
            d[name] = dict(cov=f["test_cov_certified"]["mean"], shots=f["test_shots_certified"]["mean"],
                           event=f["faithfulness_seed_mean"]["i"]["mean"],
                           src=dict(cov=src + ".test_cov_certified.mean", shots=src + ".test_shots_certified.mean",
                                    event=src + ".faithfulness_seed_mean.i.mean"))
        d["paired_cov"] = s10["summary"]["paired_VQ_minus_CP4"]["cov_diff"]["mean"]
        d["paired_shots"] = s10["summary"]["paired_VQ_minus_CP4"]["shots_diff"]["mean"]
        d["dominance"] = s10["summary"]["paired_VQ_minus_CP4"]["dominance_counts_both_certified"]
        cs = cs_block[tag]
        src = f"cc_r1_stored_summary.json confidence_sequence_ladder.ladder_summary.{tag}"
        d["B_cp"] = dict(cov=cs["cp_union"]["coverage_C"], shots=cs["cp_union"]["shots_N_on_seeds_certified_by_both"],
                         n_cert=cs["cp_union"]["n_certified_seeds"], event=None,
                         src=dict(cov=src + ".cp_union.coverage_C",
                                  shots=src + ".cp_union.shots_N_on_seeds_certified_by_both"))
        d["B_cs"] = dict(cov=cs["cs_t256"]["coverage_C"], shots=cs["cs_t256"]["shots_N_on_seeds_certified_by_both"],
                         n_cert=cs["cs_t256"]["n_certified_seeds"], event=None,
                         src=dict(cov=src + ".cs_t256.coverage_C",
                                  shots=src + ".cs_t256.shots_N_on_seeds_certified_by_both"))
        check(cs["cp_union"]["cp_shots_on_same_seeds"] == cs["cp_union"]["shots_N_on_seeds_certified_by_both"],
              f"R1 {tag}: CP shots on the common seeds differ from the stored CP value")
        check(cs["cs_t256"]["cp_shots_on_same_seeds"] == cs["cp_union"]["shots_N_on_seeds_certified_by_both"],
              f"R1 {tag}: CS block compares against a different CP value")
        k = "CP-ladder-res (dshot=0.05, stages=AS-VQC)"
        d["C_cp"] = dict(cov=None, shots=sm[k]["mean_shots"]["mean"], event=sm[k]["disagree_early"]["mean"],
                         src=dict(shots=f"cc_a4_baselines_{tag}.json summary['{k}'].mean_shots.mean",
                                  event=f"cc_a4_baselines_{tag}.json summary['{k}'].disagree_early.mean"))
        k = "AS-VQC-95 (tau=0.5)"
        d["C_as"] = dict(cov=None, shots=sm[k]["mean_shots"]["mean"], event=sm[k]["disagree_early"]["mean"],
                         src=dict(shots=f"cc_a4_baselines_{tag}.json summary['{k}'].mean_shots.mean",
                                  event=f"cc_a4_baselines_{tag}.json summary['{k}'].disagree_early.mean"))
        k = "B3-conformal (M=256, eps=0.1)"
        d["C_cf"] = dict(cov=sm[k]["coverage"]["mean"], shots=sm[k]["mean_shots"]["mean"],
                         event=sm[k]["disagree_accepted"]["mean"],
                         src=dict(cov=f"cc_a4_baselines_{tag}.json summary['{k}'].coverage.mean",
                                  shots=f"cc_a4_baselines_{tag}.json summary['{k}'].mean_shots.mean",
                                  event=f"cc_a4_baselines_{tag}.json summary['{k}'].disagree_accepted.mean"))
        out[tag] = d
    return out


def assertions(v: dict) -> list[str]:
    """Numbers quoted in sec_eval.tex ('Comparison With Adaptive-Shot and Conformal Baselines')."""
    log = []

    def eq(label, got, want):
        check(got == want, f"{label}: printed {got!r}, text {want!r}")
        log.append(f"ok  {label}: {got}")

    q, s = v["q12_ts"], v["sb_ts"]
    eq("VQ-CP4 coverage difference, credit card", f"{q['paired_cov']:+.3f}", "-0.002")
    eq("VQ-CP4 coverage difference, Spambase", f"{s['paired_cov']:+.3f}", "+0.001")
    eq("VQ-CP4 shots difference, credit card", f"{q['paired_shots']:.0f}", "-50")
    eq("VQ-CP4 shots difference, Spambase", f"{s['paired_shots']:.0f}", "-59")
    eq("CP4 shots, credit card", f"{q['A_cp']['shots']:.0f}", "293")
    eq("CP4 shots, Spambase", f"{s['A_cp']['shots']:.0f}", "286")
    eq("share of CP4 shots saved, credit card", f"{-q['paired_shots'] / q['A_cp']['shots']:.0%}", "17%")
    eq("share of CP4 shots saved, Spambase", f"{-s['paired_shots'] / s['A_cp']['shots']:.0%}", "21%")
    eq("VQ dominates / CP4 dominates / neither, credit card",
       f"{q['dominance']['VQ_dominates']}/{q['dominance']['CP4_dominates']}/{q['dominance']['neither']}", "9/0/11")
    eq("VQ dominates / CP4 dominates / neither, Spambase",
       f"{s['dominance']['VQ_dominates']}/{s['dominance']['CP4_dominates']}/{s['dominance']['neither']}", "12/0/8")
    eq("event rate VQ, credit card", f"{q['A_vq']['event']:.4f}", "0.0014")
    eq("event rate VQ, Spambase", f"{s['A_vq']['event']:.4f}", "0.0029")
    eq("event rate CP4, credit card", f"{q['A_cp']['event']:.4f}", "0.0001")
    eq("event rate CP4, Spambase", f"{s['A_cp']['event']:.4f}", "0.0002")
    eq("AS-VQC-95 early-stopped disagreement, credit card", f"{q['C_as']['event']:.4f}", "0.0017")
    eq("AS-VQC-95 early-stopped disagreement, Spambase", f"{s['C_as']['event']:.4f}", "0.0032")
    eq("CP ladder (AS-VQC stages) early-stopped disagreement, credit card", f"{q['C_cp']['event']:.4f}", "0.0001")
    eq("CP ladder (AS-VQC stages) early-stopped disagreement, Spambase", f"{s['C_cp']['event']:.4f}", "0.0003")
    eq("AS-VQC-95 shots below CP ladder (AS-VQC stages), credit card",
       str(q["C_as"]["shots"] < q["C_cp"]["shots"]), "True")
    eq("AS-VQC-95 shots below CP ladder (AS-VQC stages), Spambase",
       str(s["C_as"]["shots"] < s["C_cp"]["shots"]), "True")
    eq("CS-CP coverage change, credit card", f"{q['B_cs']['cov'] - q['B_cp']['cov']:+.4f}", "+0.0015")
    eq("CS-CP coverage change, Spambase", f"{s['B_cs']['cov'] - s['B_cp']['cov']:+.4f}", "-0.0017")
    eq("CS shot change, credit card", f"{q['B_cs']['shots'] / q['B_cp']['shots'] - 1:.1%}", "2.0%")
    eq("CS shot change, Spambase", f"{s['B_cs']['shots'] / s['B_cp']['shots'] - 1:.1%}", "8.2%")
    eq("conformal answered share at eps=0.10, Spambase", f"{s['C_cf']['cov']:.0%}", "90%")
    return log


def num(x, dp):
    return f"{x:.{dp}f}"


def build(v: dict) -> str:
    def cells(tag, row, dagger_event=False, all_answered=False):
        d = v[tag][row]
        cov = "1$^{\\ddagger}$" if all_answered else num(d["cov"], COV_DP)
        ev = "--" if d["event"] is None else num(d["event"], 4) + ("$^{\\dagger}$" if dagger_event else "")
        return f"{cov} & {num(d['shots'], 0)} & {ev}"

    def row(label, key, marks, **kw):
        return (f"{label} & {cells('q12_ts', key, **kw)} & {cells('sb_ts', key, **kw)} & {marks} \\\\")

    ok, no = "\\checkmark", "$\\times$"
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
        "\\multicolumn{9}{@{}l}{\\textit{Ladder-only grid ($L{=}60$), stages 64--1024}} \\\\",
        row("CP ladder", "B_cp", f"{ok} & {ok}"),
        row("Conf.-seq. ladder", "B_cs", f"{ok} & {ok}"),
        "\\midrule",
        "\\multicolumn{9}{@{}l}{\\textit{Identical streams, no risk certificate}} \\\\",
        row("CP ladder, resolving", "C_cp", f"{no} & ({ok})", dagger_event=True, all_answered=True),
        row("AS-VQC, $95\\%$ level", "C_as", f"{no} & {no}", dagger_event=True, all_answered=True),
        row("Conformal reject", "C_cf", f"{no} & {no}", dagger_event=True),
        "\\bottomrule",
    ]
    caption = (
        "Clopper--Pearson (CP) ladders, the validation-quantile and confidence-sequence ladders, AS-VQC, "
        "and the conformal reject option (main seeds, means over $20$ seeds).")
    notes = (
        "Cov.: certified test coverage; Event: share of accepted decisions in the event of "
        "Theorem~\\ref{thm:faithful}; R: risk certificate; F: guarantee of Theorem~\\ref{thm:faithful} (in "
        "parentheses: resolved records only). Ladder-only block: one Spambase seed is not certified (coverage $0$). "
        "$^{\\ddagger}$Decides on every record. $^{\\dagger}$Share of early-stopped or accepted decisions that differ "
        "from the infinite-shot decision. Conformal: $M{=}256$, $\\varepsilon{=}0.10$.")
    lines = [
        "% Auto-generated by scripts/40_submission/tnnls_tab_baselines_compact.py; edit the script, not this file.",
        "% sources: results/cc_s10_vq_ladder_<tag>.json (summary.families.CP4/VQ), results/cc_r1_stored_summary.json "
        "(confidence_sequence_ladder.ladder_summary.<tag>), results/cc_a4_baselines_<tag>.json (summary); "
        "tags q12_ts, sb_ts, seeds 0..19",
        "\\begin{table}[!t]",
        "\\centering",
        f"\\caption{{{caption}}}",
        "\\label{tab:basecmp}",
        "\\footnotesize",
        "\\setlength{\\tabcolsep}{1.8pt}",
        "\\begin{tabular}{@{}>{\\raggedright\\arraybackslash}p{0.27\\linewidth} ccc@{\\hspace{4pt}}ccc cc@{}}",
    ] + body + ["\\end{tabular}",
                "\\par\\vspace{2pt}",
                "\\begin{minipage}{\\linewidth}\\raggedright\\footnotesize",
                notes,
                "\\end{minipage}",
                "\\end{table}", ""]
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--dump", type=Path, default=None, help="optional JSON dump of every value with its source")
    args = ap.parse_args(argv)
    v = collect()
    for line in assertions(v):
        print(line)
    tex = build(v)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(tex, encoding="utf-8", newline="\n")
    print(f"wrote {args.out}")
    if args.dump:
        args.dump.write_text(json.dumps(v, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
