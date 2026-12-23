# -*- coding: utf-8 -*-
"""Regenerate the TNNLS working-draft assets (LaTeX tables, vector figures, numbers digest)
from the result JSON files of QuantumSelective.

Everything here is post-processing.  The script only READS ``results/`` (JSON and, for the
intervention table, the per-instance probability dumps ``results/instances/cc_<tag>_seed*.npz``)
and only WRITES below ``--out``.  Dataset tags are parameters, so replacing the underlying models
(supplementary experiments) only needs a new run with the new tags.

Usage
-----
    python scripts/40_submission/tnnls_make_assets.py \
        [--cc-tag q12] [--sb-tag sb] [--out <dir>] \
        [--confirm-summary <summary.json> [<summary.json> ...]] \
        [--tscale-pairs <tag>:<ref> [<tag>:<ref> ...]]

Outputs (all below --out)
    tables/tab_cert.tex  tab_select.tex  tab_acc.tex  tab_baselines.tex
           tab_interventions.tex  tab_noise.tex
    figures/fig_hetero.pdf  fig_drift.pdf  fig_noise.pdf
    supplementary analyses S1, S2, S5 (always, from the --cc-tag and --sb-tag result files)
    tables/tab_hetero.tex  tab_ladder.tex  tab_rawclassical.tex
    figures/fig_hetero_perseed.pdf
    supplementary analyses S3 and S4 (only when the option is given; otherwise skipped and recorded)
    tables/tab_confirm.tex   from --confirm-summary (cc_s3_confirm_summary_<tag>.json files)
    tables/tab_tscale.tex    from --tscale-pairs (tag = trainable-scale model, ref = reference model)
    numbers.json    every number used (with its source key), for the text and the digest;
                    top-level keys s1, s2, s5, s3, s4 hold the supplementary numbers
    manifest.json   arguments, input file hashes, output file hashes, per-asset status

Only the tags named on the command line (and the fixed files of the original assets) are ever read.

Internal consistency checks (the script stops with an error if one fails)
    * per-seed A1 records re-aggregated here equal the summary block stored in the A1 JSON
    * the A1 Bonferroni arm equals the E1 joint-grid result (V1 regression of the A1 run)
    * balanced accuracies and margin shape statistics of the intervention tags equal the A2 JSON
    * A3 violation counts re-counted from the per-repetition rows equal the stored summary
    * S1 per-seed gains re-aggregated here equal the per_h block (mean, median, t interval, counts)
    * S2 deployments re-counted from the per-seed records equal the summary and paired blocks
    * S3 intervals recomputed from the stored mean, sd and t quantile equal the stored interval
    * S4 balanced-accuracy differences and margin shares recomputed from the dumps equal the A2 JSON
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]                      # projects/QuantumSelective
RESULTS = ROOT / "results"
DEFAULT_OUT = Path(
    r"C:/AIMLAB/publications/TNNLS_INIT_2027__Heonseong_Lee__Emily_Jimin_roh_/work_assets")
SCRIPT_REL = "scripts/40_submission/tnnls_make_assets.py"

BUDGETS = [64, 128, 256, 512, 1024]
PROCS = [("primary", "Fixed sequence"), ("bonferroni", "Bonferroni")]
DS_NAME = {"q12": "Credit card", "sb": "Spambase"}
DS_NAME.update({"q12_ts": "Credit card", "sb_ts": "Spambase"})      # trainable input scale main models (S4)
INTERV_NAME = {"sb_par": "Parity readout", "sb12_par": "Parity, 12 qubits",
               "sb_par_trn": "Parity, longer training", "sb_par_cap": "Parity, deeper circuit"}
INTERV_NAME["sb_ts"] = "Trainable input scale"
NOISE_NAME = {"q12": "Credit card, single-wire readout",
              "sb": "Spambase, single-wire readout",
              "sb_par": "Spambase, parity readout"}
NOISE_NAME.update({"q12_ts": "Credit card, single-wire readout, trainable input scale",
                   "sb_ts": "Spambase, single-wire readout, trainable input scale"})
CLOSE = 1e-9


class AssetError(RuntimeError):
    """Raised when an input is missing or an internal consistency check fails."""


# ----------------------------------------------------------------------------------------------
# I/O guards
# ----------------------------------------------------------------------------------------------
class Sources:
    """Read-only access to results/ with a hash record of every file that was read."""

    def __init__(self) -> None:
        self.used: dict[str, str] = {}

    def _rec(self, p: Path, raw: bytes) -> None:
        self.used[p.relative_to(ROOT).as_posix()] = hashlib.sha256(raw).hexdigest()

    def json(self, name: str) -> dict:
        p = RESULTS / name
        if not p.exists():
            raise AssetError(f"missing input file: {p}")
        raw = p.read_bytes()
        self._rec(p, raw)
        return json.loads(raw.decode("utf-8"))

    def json_file(self, path) -> dict:
        """Read a JSON file named by an explicit path (the --confirm-summary files)."""
        p = Path(path).expanduser()
        if not p.is_absolute() and not p.exists():
            p = ROOT / p                      # relative paths are tried against the cwd, then the project
        if not p.exists():
            raise AssetError(f"missing input file: {path}")
        p = p.resolve()
        raw = p.read_bytes()
        try:
            key = p.relative_to(ROOT.resolve()).as_posix()
        except ValueError:
            key = p.as_posix()
        self.used[key] = hashlib.sha256(raw).hexdigest()
        return json.loads(raw.decode("utf-8"))

    def npz(self, tag: str, seed: int):
        p = RESULTS / "instances" / f"cc_{tag}_seed{seed}.npz"
        if not p.exists():
            raise AssetError(f"missing dump: {p}")
        self._rec(p, p.read_bytes())
        return np.load(p)


class Out:
    """Write-only access restricted to the --out directory."""

    def __init__(self, root: Path) -> None:
        root = Path(root).expanduser().resolve()
        try:
            root.relative_to(ROOT.resolve())
            inside_project = True
        except ValueError:
            inside_project = False
        if inside_project:
            raise AssetError(f"--out must be outside the project tree (got {root}); results/, docs/ "
                             "and scripts/ are read-only for this script")
        if (root / "main_tnnls.tex").exists():
            raise AssetError("--out must be a dedicated sub-folder, not the manuscript folder itself")
        self.root = root
        self.written: list[Path] = []

    def path(self, rel: str) -> Path:
        p = (self.root / rel).resolve()
        if p != self.root and self.root not in p.parents:
            raise AssetError(f"refusing to write outside --out: {p}")
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def text(self, rel: str, s: str) -> Path:
        p = self.path(rel)
        p.write_text(s, encoding="utf-8", newline="\n")
        self.written.append(p)
        return p

    def fig(self, fig, rel: str) -> Path:
        p = self.path(rel)
        fig.savefig(p, bbox_inches="tight")
        self.written.append(p)
        return p


# ----------------------------------------------------------------------------------------------
# small helpers
# ----------------------------------------------------------------------------------------------
def mean(xs) -> float:
    xs = list(xs)
    return float(sum(xs) / len(xs)) if xs else float("nan")


def sd(xs) -> float:
    a = np.asarray(list(xs), float)
    return float(a.std(ddof=1)) if a.size > 1 else float("nan")


def fx(x: float, nd: int = 3) -> str:
    return f"{x:.{nd}f}"


def tx(x: float, nd: int = 3, signed: bool = False) -> str:
    """LaTeX number (math minus sign for negatives)."""
    if x != x:
        return "--"
    s = f"{abs(x):.{nd}f}"
    if x < 0 and float(s) != 0.0:
        return f"$-{s}$"
    if signed and float(s) != 0.0:
        return f"$+{s}$"
    return s


def pm(m: float, s: float, nd: int = 3, bold: bool = False) -> str:
    if bold:
        return "$\\mathbf{%.*f {\\pm} %.*f}$" % (nd, m, nd, s)
    return "$%.*f {\\pm} %.*f$" % (nd, m, nd, s)


def close(a: float, b: float, tol: float = CLOSE) -> bool:
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b))


def need(cond: bool, msg: str) -> None:
    if not cond:
        raise AssetError("consistency check failed: " + msg)


def policy_m(name: str) -> int:
    return int(name[1:]) if name.startswith("M") else 0     # ladder -> 0 (sorts last in ties)


def count_text(counts: dict[str, int]) -> str:
    """Selected-policy counts, ordered by count; ties: larger budget first, ladder last."""
    items = sorted(counts.items(), key=lambda kv: (-kv[1], -policy_m(kv[0])))
    return ", ".join(f"{k}:{v}" for k, v in items)


def table_env(label: str, caption: str, colspec: str, body: list[str], *, star: bool = True,
              tabcolsep: str = "2.6pt", header_comment: str = "", notes: str = "") -> str:
    env = "table*" if star else "table"
    lines = [
        "% Auto-generated by " + SCRIPT_REL + "; edit the script, not this file.",
    ]
    if header_comment:
        lines += ["% " + ln for ln in header_comment.strip().splitlines()]
    lines += [
        f"\\begin{{{env}}}[!t]",
        "\\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        "\\footnotesize",
        f"\\setlength{{\\tabcolsep}}{{{tabcolsep}}}",
        f"\\begin{{tabular}}{{{colspec}}}",
        "\\toprule",
    ] + body + [
        "\\bottomrule",
        "\\end{tabular}",
    ]
    if notes:
        lines += ["\\par\\vspace{3pt}", "\\begin{minipage}{0.97\\linewidth}\\raggedright\\footnotesize",
                  notes, "\\end{minipage}"]
    lines += [f"\\end{{{env}}}", ""]
    return "\n".join(lines)


# ----------------------------------------------------------------------------------------------
# A1 (fixed-sequence) data access
# ----------------------------------------------------------------------------------------------
def deployments(per_seed: list[dict], budget: int, proc: str | None) -> list[dict]:
    """Deployed configurations at a budget. proc=None reads the E1 layout (no 'procedures')."""
    out = []
    for ps in per_seed:
        blk = ps["procedures"][proc]["by_budget"] if proc else ps.get("by_budget")
        by = (blk or {}).get(str(budget))     # E1 stores no by_budget for uncertified seeds
        if by is not None:
            out.append({"seed": ps["seed"], "alpha": ps["alpha"], **by})
    return out


def budget_stats(per_seed: list[dict], budget: int, proc: str | None) -> dict:
    d = deployments(per_seed, budget, proc)
    viol = [x for x in d if x["test_risk"] > x["alpha"]]
    flag = [x for x in d if not x["held"]]
    need(len(viol) == len(flag), "held flag disagrees with test_risk > alpha")
    return {
        "deployed_seeds": len(d),
        "counts": dict(Counter(x["policy"] for x in d)),
        "mean_test_cov": mean(x["test_cov"] for x in d),
        "mean_test_risk": mean(x["test_risk"] for x in d),
        "mean_test_cost": mean(x["test_cost"] for x in d),
        "mean_alpha": mean(x["alpha"] for x in d),
        "violations": len(viol),
        "violating_seeds": [x["seed"] for x in viol],
        "max_risk_minus_alpha": max((x["test_risk"] - x["alpha"] for x in d), default=float("nan")),
        "seeds": [x["seed"] for x in d],
        "cov_by_seed": {x["seed"]: x["test_cov"] for x in d},
    }


class A1:
    """One dataset worth of A1 results, re-aggregated from the per-seed records."""

    def __init__(self, src: Sources, tag: str) -> None:
        self.tag = tag
        self.j = src.json(f"cc_a1_fixed_sequence_{tag}.json")
        self.e1 = src.json(f"cc_e1_joint_grid_{tag}.json")
        self.per_seed = self.j["per_seed"]
        self.n_seeds = len(self.per_seed)
        self.stats: dict[str, dict[int, dict]] = {}
        self.cert: dict[str, int] = {}
        for proc, _ in PROCS + [("dev_order", "")]:
            ps_list = [{"seed": p["seed"], "alpha": p["alpha"], "procedures": p["procedures"]}
                       for p in self.per_seed]
            self.stats[proc] = {B: budget_stats(ps_list, B, proc) for B in BUDGETS}
            self.cert[proc] = sum(1 for p in self.per_seed
                                  if p["procedures"][proc]["n_certified"] > 0)
            self._check_against_summary(proc)
        self._check_bonferroni_equals_e1()

    def _check_against_summary(self, proc: str) -> None:
        summ = self.j["summary"][proc]
        need(self.cert[proc] == summ["certified_seeds"],
             f"{self.tag}/{proc}: certified seeds {self.cert[proc]} vs {summ['certified_seeds']}")
        for B in BUDGETS:
            s, r = summ["by_budget"][str(B)], self.stats[proc][B]
            need(s["deployed_seeds"] == r["deployed_seeds"], f"{self.tag}/{proc}/B{B} deployed")
            need(s["selection_counts"] == r["counts"], f"{self.tag}/{proc}/B{B} selection counts")
            need(close(s["mean_test_cov"], r["mean_test_cov"]), f"{self.tag}/{proc}/B{B} cov")
            need(close(s["mean_test_risk"], r["mean_test_risk"]), f"{self.tag}/{proc}/B{B} risk")
            need(close(s["mean_test_cost"], r["mean_test_cost"]), f"{self.tag}/{proc}/B{B} cost")
            need(s["held"] == r["deployed_seeds"] - r["violations"], f"{self.tag}/{proc}/B{B} held")

    def _check_bonferroni_equals_e1(self) -> None:
        for B in BUDGETS:
            e = budget_stats(self.e1["per_seed"], B, None)
            b = self.stats["bonferroni"][B]
            need(e["deployed_seeds"] == b["deployed_seeds"] and e["counts"] == b["counts"]
                 and close(e["mean_test_cov"], b["mean_test_cov"]),
                 f"{self.tag}: A1 Bonferroni arm differs from E1 at B={B}")

    def paired(self, B: int) -> dict:
        p, b = self.stats["primary"][B], self.stats["bonferroni"][B]
        common = sorted(set(p["seeds"]) & set(b["seeds"]))
        diffs = [p["cov_by_seed"][s] - b["cov_by_seed"][s] for s in common]
        return {
            "n_common": len(common),
            "mean_diff": mean(diffs),
            "up": sum(1 for d in diffs if d > 1e-12),
            "same": sum(1 for d in diffs if abs(d) <= 1e-12),
            "down": sum(1 for d in diffs if d < -1e-12),
            "only_primary_seeds": sorted(set(p["seeds"]) - set(b["seeds"])),
            "only_bonferroni_seeds": sorted(set(b["seeds"]) - set(p["seeds"])),
        }

    def total(self, proc: str) -> tuple[int, int]:
        dep = sum(self.stats[proc][B]["deployed_seeds"] for B in BUDGETS)
        vio = sum(self.stats[proc][B]["violations"] for B in BUDGETS)
        return dep, vio


# ----------------------------------------------------------------------------------------------
# tables
# ----------------------------------------------------------------------------------------------
def tab_cert(a1s: dict[str, A1], cert_budget: int) -> str:
    body = [
        "Dataset & Procedure & Cert.\\ seeds & Dep.\\ seeds & Cov. & Risk & $\\bar\\alpha$ & "
        "Viol.\\ seeds & Shots & Dep./viol.\\ (all $B$) \\\\",
        "\\midrule",
    ]
    first = True
    for key, a in a1s.items():
        if not first:
            body.append("\\midrule")
        first = False
        for k, (proc, pname) in enumerate(PROCS):
            s = a.stats[proc][cert_budget]
            dep_all, vio_all = a.total(proc)
            ds = DS_NAME.get(a.tag, a.tag) if k == 0 else ""
            body.append(
                f"{ds} & {pname} & {a.cert[proc]}/{a.n_seeds} & {s['deployed_seeds']} & "
                f"{fx(s['mean_test_cov'])} & {fx(s['mean_test_risk'], 4)} & {fx(s['mean_alpha'])} & "
                f"{s['violations']}/{s['deployed_seeds']} & {fx(s['mean_test_cost'], 1)} & "
                f"{dep_all}/{vio_all} \\\\")
    caption = (
        "Certified deployment by multiple-testing procedure over the joint grid ($L{=}360$). "
        "``Cert.\\ seeds'' counts seeds with at least one certified configuration. The next columns "
        f"refer to the budget $B{{=}}{cert_budget}$: seeds with a deployed configuration, mean test "
        "coverage, mean test selective risk, mean target $\\bar\\alpha$ of the deployed seeds, seeds "
        "whose test risk exceeds $\\alpha$, and mean shots per test instance. Averages run over "
        "deployed seeds, so the denominators of the two procedures can differ. The last column "
        "gives deployments and violations summed over the five budgets.")
    return table_env("tab:cert", caption, "l l c c c c c c c c", body,
                     header_comment=f"sources: results/cc_a1_fixed_sequence_<tag>.json "
                                    f"summary.primary / summary.bonferroni, per_seed; tags "
                                    f"{', '.join(a.tag for a in a1s.values())}; budget {cert_budget}")


def tab_select_compact(a1s: dict[str, A1]) -> str:
    """Single-column version for the main text (w0.6): the columns that the result figure does not show.
    The full table with the selected policies (tab_select) goes to the supplement."""
    body = ["$B$ & Cov. & Risk & $\\bar\\alpha$ & ${>}\\alpha$ & Shots & Gain \\\\"]
    for key, a in a1s.items():
        body += ["\\midrule", f"\\multicolumn{{7}}{{l}}{{\\textit{{{DS_NAME.get(a.tag, a.tag)}}}}} \\\\",
                 "\\midrule"]
        for B in BUDGETS:
            p, b = a.stats["primary"][B], a.stats["bonferroni"][B]
            pr = a.paired(B)
            need(pr["n_common"] == p["deployed_seeds"] == b["deployed_seeds"] == a.n_seeds,
                 f"{a.tag}/B{B}: the compact table states that every seed deploys under both procedures")
            body.append(
                f"{B} & {fx(p['mean_test_cov'])} & {fx(p['mean_test_risk'])} & {fx(p['mean_alpha'])} & "
                f"{p['violations']} & {fx(p['mean_test_cost'], 1)} & {tx(pr['mean_diff'], 3, signed=True)} \\\\")
    caption = (
        "Certified deployment under fixed-sequence testing over the joint grid ($L{=}360$): mean test "
        "coverage, test selective risk, target $\\bar\\alpha$, and test shots over the $20$ seeds, all of "
        "which deploy at every budget under both procedures; ``${>}\\alpha$'' counts seeds whose test risk "
        "exceeds their target, and ``Gain'' is the mean same-seed coverage gain over Bonferroni. $B$ bounds "
        "the mean shots per instance on the calibration split and is not a cap per input.")
    return table_env("tab:select", caption, "r c c c c c c", body, star=False, tabcolsep="4pt",
                     header_comment="sources: results/cc_a1_fixed_sequence_<tag>.json per_seed "
                                    "(procedures.primary / procedures.bonferroni .by_budget, alpha); compact "
                                    "version of tab_select for the main text")


def tab_select(a1s: dict[str, A1], label: str = "tab:select") -> str:
    # w0.5 (2026-11-17): columns for the test selective risk, the target, the seeds above the target
    # and the same-seed coverage gain over Bonferroni; the budget is described as a mean (review 2).
    body = [
        "$B$ & Selected policy (count) & Dep. & Cov. & Risk & $\\bar\\alpha$ & ${>}\\alpha$ & Shots & "
        "Bonf.\\ cov.\\ (dep.) & Gain \\\\",
    ]
    for key, a in a1s.items():
        body += ["\\midrule", f"\\multicolumn{{10}}{{l}}{{\\textit{{{DS_NAME.get(a.tag, a.tag)}}}}} \\\\",
                 "\\midrule"]
        for B in BUDGETS:
            p, b = a.stats["primary"][B], a.stats["bonferroni"][B]
            pr = a.paired(B)
            need(pr["n_common"] == p["deployed_seeds"] == b["deployed_seeds"],
                 f"{a.tag}/B{B}: the gain column assumes the same deployed seeds under both procedures")
            body.append(
                f"{B} & {count_text(p['counts'])} & {p['deployed_seeds']} & "
                f"{fx(p['mean_test_cov'])} & {fx(p['mean_test_risk'])} & {fx(p['mean_alpha'])} & "
                f"{p['violations']} & {fx(p['mean_test_cost'], 1)} & "
                f"{fx(b['mean_test_cov'])} ({b['deployed_seeds']}) & {tx(pr['mean_diff'], 3, signed=True)} \\\\")
    caption = (
        "Certified policy selection under fixed-sequence testing over the joint grid ($L{=}360$) at the nominal "
        "level $\\delta$ ($\\delta/18$ per chain); $B$ bounds the mean shots per instance on the calibration "
        "split and is not a cap per input. "
        "Policy counts are over deployed seeds (ties: larger budget first, ladder last). Coverage, "
        "test selective risk, target $\\bar\\alpha$, and test shots are means over the deployed seeds; "
        "``${>}\\alpha$'' counts seeds whose test risk exceeds their target. The last two columns give "
        "the Bonferroni coverage with its deployed seeds and the mean same-seed coverage gain over it.")
    return table_env(label, caption,
                     ">{\\raggedright\\arraybackslash}p{0.05\\linewidth} "
                     ">{\\raggedright\\arraybackslash}p{0.36\\linewidth} c c c c c c c c", body,
                     header_comment="sources: results/cc_a1_fixed_sequence_<tag>.json per_seed "
                                    "(procedures.primary / procedures.bonferroni .by_budget, alpha)")


def acc_stats(base: dict) -> dict:
    runs = sorted(base["runs"], key=lambda r: r["seed"])
    getters = {
        "VQC": lambda r: r["vqc"],
        "LR": lambda r: r["classical"]["logreg"],
        "SVM": lambda r: r["classical"]["svm_rbf"],
    }
    out = {}
    for name, g in getters.items():
        for metric in ("test_acc", "test_bacc"):
            v = [g(r)[metric] for r in runs]
            out[(name, metric)] = (mean(v), sd(v), len(v))
    return out


def tab_acc(bases: dict[str, dict]) -> str:
    body = [
        " & \\multicolumn{3}{c}{Test accuracy (mean $\\pm$ sd)} & "
        "\\multicolumn{3}{c}{Test balanced accuracy (mean $\\pm$ sd)} \\\\",
        "\\cmidrule(lr){2-4} \\cmidrule(lr){5-7}",
        "Dataset & VQC & LR & SVM & VQC & LR & SVM \\\\",
        "\\midrule",
    ]
    n_all = set()
    for tag, base in bases.items():
        st = acc_stats(base)
        cells = []
        for metric in ("test_acc", "test_bacc"):
            best = max(("VQC", "LR", "SVM"), key=lambda n: round(st[(n, metric)][0], 3))
            for n in ("VQC", "LR", "SVM"):
                m, s, k = st[(n, metric)]
                n_all.add(k)
                cells.append(pm(m, s, 3, bold=(round(m, 3) == round(st[(best, metric)][0], 3))))
        body.append(f"{DS_NAME.get(tag, tag)} & " + " & ".join(cells) + " \\\\")
    n_txt = "/".join(str(k) for k in sorted(n_all))
    caption = (
        f"Full-coverage test accuracy and balanced accuracy of the variational quantum classifier "
        f"(VQC), logistic regression (LR), and a radial-basis-function support vector machine (SVM) "
        f"with identical features, splits, and seeds ({n_txt} seeds; mean and sample standard "
        "deviation over seeds). Bold marks the highest mean in each group.")
    return table_env("tab:acc", caption, "l ccc ccc", body, tabcolsep="2.6pt",
                     header_comment="sources: results/cc_<tag>.json runs[*].vqc / classical.logreg / "
                                    "classical.svm_rbf (test_acc, test_bacc); sd with ddof=1")


# ---- A4-b ------------------------------------------------------------------------------------
def a4_table_rows(a4: dict, n_seeds: int, b3_show: list[tuple[int, float]],
                  cert_budgets: tuple[int, ...] = (256, 1024)) -> list[dict]:
    S = a4["summary"]
    rows = []

    def g(key, field):
        v = S[key][field]
        return v["mean"], v["sd"]

    for B in cert_budgets:
        c = S["comparison_ii_a1"][str(B)]
        k = c["n_seeds_selected"]
        label = f"Certified selection, fixed sequence, $B{{=}}{B}$" + \
            (f" ($n{{=}}{k}$ seeds)" if k != n_seeds else "")
        rows.append(dict(
            method=label, kind="cert",
            shots=(c["mean_shots"]["mean"], c["mean_shots"]["sd"]),
            acc=c["coverage"]["mean"], risk=(c["selective_risk"]["mean"], c["selective_risk"]["sd"]),
            risk_note=False,
            dis_all=(c["disagree_all"]["mean"], c["disagree_all"]["sd"]),
            dis_sub=(c["disagree_accepted"]["mean"], c["disagree_accepted"]["sd"]),
            guar="Selective risk $\\le\\alpha$ with probability $\\ge 1-\\delta$ over calibration "
                 "(fixed-sequence testing)",
            src=f"summary.comparison_ii_a1.{B}"))
    key = "CP-ladder-res (dshot=0.05, stages=ours)"
    rows.append(dict(
        method="CP ladder, resolution mode ($\\delta_{\\rm shot}{=}0.05$)", kind="res",
        shots=g(key, "mean_shots"), acc=S[key]["frac_early"]["mean"],
        risk=g(key, "error_vs_label_all"), risk_note=True,
        dis_all=g(key, "disagree_all"), dis_sub=g(key, "disagree_early"),
        guar="Per-record shot faithfulness $\\delta_{\\rm shot}$ on resolved records",
        src=f"summary['{key}']"))
    key = "AS-VQC-95 (tau=0.5)"
    rows.append(dict(
        method="AS-VQC-95 reproduction ($\\tau^*{=}0.5$)", kind="asvqc",
        shots=g(key, "mean_shots"), acc=S[key]["frac_early"]["mean"],
        risk=g(key, "error_vs_label_all"), risk_note=True,
        dis_all=g(key, "disagree_all"), dis_sub=g(key, "disagree_early"),
        guar="None (empirical quantile margins)", src=f"summary['{key}']"))
    for key, label in (("Shuffled-AS-VQC-95 (tau=0.5)", "Budget-shuffled AS-VQC-95"),
                       ("Shuffled-CP-ladder-res (dshot=0.05, stages=ours)",
                        "Budget-shuffled CP ladder ($\\delta_{\\rm shot}{=}0.05$)")):
        rows.append(dict(
            method=label, kind="shuffle",
            shots=g(key, "mean_shots"), acc=None,
            risk=g(key, "error_vs_label_all"), risk_note=True,
            dis_all=g(key, "disagree_all"), dis_sub=None,
            guar="None (matched-budget control)", src=f"summary['{key}']"))
    for M, eps in b3_show:
        key = f"B3-conformal (M={M}, eps={eps:g})"
        if key not in S:
            raise AssetError(f"B3 cell not found in A4 JSON: {key}")
        rows.append(dict(
            method=f"Conformal reject, $M{{=}}{M}$, $\\varepsilon{{=}}{eps:.2f}$", kind="b3",
            shots=g(key, "mean_shots"), acc=S[key]["coverage"]["mean"],
            risk=g(key, "selective_risk"), risk_note=False,
            dis_all=None,      # the stored all-record value is the plug-in rule of Fixed-M, not a conformal decision
            dis_sub=g(key, "disagree_accepted"),
            guar="Marginal $\\Pr(y\\in\\Gamma)\\ge 1-\\varepsilon$ for the true label; the singleton "
                 "error rate is not set by the user",
            src=f"summary['{key}']"))
    return rows


def tab_baselines(a4s: dict[str, dict], n_seeds: dict[str, int],
                  b3_show: list[tuple[int, float]]) -> str:
    body = [
        "Method & Shots & Acc./early & Risk & Disagree.\\ (all) & Disagree.\\ (subset) & Guarantee \\\\",
        "\\midrule",
    ]
    for tag, a4 in a4s.items():
        body += [f"\\multicolumn{{7}}{{l}}{{\\textit{{{DS_NAME.get(tag, tag)}}}}} \\\\", "\\midrule"]
        for r in a4_table_rows(a4, n_seeds[tag], b3_show):
            risk = pm(r["risk"][0], r["risk"][1], 3) + ("$^{\\dagger}$" if r["risk_note"] else "")
            acc = fx(r["acc"], 3) if r["acc"] is not None else "--"
            dis_all = pm(r["dis_all"][0], r["dis_all"][1], 4) if r["dis_all"] else "--"
            dis_sub = pm(r["dis_sub"][0], r["dis_sub"][1], 4) if r["dis_sub"] else "--"
            body.append(f"{r['method']} & {pm(r['shots'][0], r['shots'][1], 1)} & {acc} & {risk} & "
                        f"{dis_all} & {dis_sub} & {r['guar']} \\\\")
        body.append("\\midrule")
    body.pop()
    notes = (
        "Entries are means $\\pm$ standard deviations over seeds. ``Acc./early'' is the accepted fraction "
        "(certified selection), the singleton fraction (conformal reject), or the fraction of records "
        "that stop before the last stage (CP ladder, AS-VQC-95); the shuffled controls have none. "
        "``Disagree.\\ (all)'' is the disagreement with the infinite-shot decision over all test "
        "records (not defined for the conformal reject rows, which do not decide on every record); "
        "``Disagree.\\ (subset)'' restricts it to accepted records (certified selection, "
        "conformal reject) or early-stopped records (CP ladder, AS-VQC-95). "
        "$^{\\dagger}$ Methods without a reject option decide on every record; the entry is their "
        "error rate against the true label. The conformal rows show two illustrative cells of the "
        "$5\\times 6$ grid in $(M,\\varepsilon)$ and no cell was selected by performance.")
    caption = (
        "Comparison with the adaptive-shot stopping rule AS-VQC, a budget-shuffled control, and "
        "split-conformal reject-option prediction on identical test measurement trajectories. "
        "The ladder rows use Clopper--Pearson (CP) intervals.")
    return table_env("tab:baselines", caption,
                     ">{\\raggedright\\arraybackslash}p{0.21\\linewidth} c c c c c "
                     ">{\\raggedright\\arraybackslash}p{0.24\\linewidth}", body, tabcolsep="2.2pt",
                     notes=notes,
                     header_comment="sources: results/cc_a4_baselines_<tag>.json summary.* "
                                    "(comparison_ii_a1, CP-ladder-res, AS-VQC-95, Shuffled-*, "
                                    "B3-conformal); self-derived singleton-error inequality "
                                    "columns are intentionally not included")


# ---- A2 interventions --------------------------------------------------------------------------
def descr(base: dict) -> dict:
    ti = base["runs"][0]["train_info"]
    sm = base["runs"][0].get("split_meta", {})
    return {
        "readout": base.get("readout", "single-wire"),
        "n_qubits": base["n_qubits"],
        "n_components": sm.get("n_components", base["n_qubits"]),
        "n_layers": ti["n_layers"],
        "steps": ti["steps"],
        "select": ti.get("select", "dev balanced accuracy"),
    }


def change_text(ref: dict, cur: dict, is_ref: bool) -> str:
    if is_ref:
        return (f"Reference: {cur['readout']} readout, {cur['n_qubits']} qubits, {cur['n_layers']} "
                f"layers, {cur['steps']} steps")
    ch = []
    if cur["readout"] != ref["readout"]:
        ch.append(f"{cur['readout']} readout")
    if cur["n_qubits"] != ref["n_qubits"]:
        ch.append(f"{cur['n_qubits']} qubits and PCA components")
    if cur["steps"] != ref["steps"]:
        ch.append(f"{cur['steps']} steps")
    if cur["select"] != ref["select"]:
        ch.append("dev-NLL checkpoint" if cur["select"] == "nll" else f"{cur['select']} checkpoint")
    if cur["n_layers"] != ref["n_layers"]:
        ch.append(f"{cur['n_layers']} layers")
    return ", ".join(ch) if ch else "no change"


# The generated change text of the trainable-input-scale model does not name the input scale; the label is
# replaced only if the generated text is exactly the expected one (so a changed run configuration is not hidden).
CHANGED_CELL_OVERRIDE = {
    "sb_ts": ("wire0 readout, 440 steps, dev-NLL checkpoint",
              "trainable input scale, single-wire readout, 440 steps, dev-NLL checkpoint"),
}


def changed_cell(tag: str, generated: str) -> str:
    if tag not in CHANGED_CELL_OVERRIDE:
        return generated
    expected, label = CHANGED_CELL_OVERRIDE[tag]
    need(generated == expected, f"{tag}: generated change text '{generated}' differs from the expected "
                                f"'{expected}'; the fixed label would no longer describe the run")
    return label


def margin_stats(probs: list[np.ndarray]) -> dict:
    m = np.concatenate([np.abs(2.0 * p[:, 1] - 1.0) for p in probs])
    return {"n": int(m.size), "mean": float(m.mean()), "frac_gt_0.9": float((m > 0.9).mean()),
            "frac_lt_0.2": float((m < 0.2).mean())}


def nll(p: np.ndarray, y: np.ndarray) -> float:
    return float(-np.mean(np.log(p[np.arange(len(y)), y.astype(int)])))


def intervention_rows(src: Sources, tags: list[str]) -> list[dict]:
    ref_tag = tags[0]
    ref_base = src.json(f"cc_{ref_tag}.json")
    ref_d = descr(ref_base)
    rows = []
    for tag in tags:
        base = src.json(f"cc_{tag}.json")
        a2 = src.json(f"cc_a2_real_task_gain_{tag}.json")
        seeds = sorted(r["seed"] for r in base["runs"])
        dumps = [src.npz(tag, s) for s in seeds]
        pv = [d["p_exact_test"] for d in dumps]
        yv = [d["y_test"] for d in dumps]
        bacc = mean(r["bacc_test"] for r in sorted(a2["per_seed"], key=lambda r: r["seed"]))
        base_bacc = mean(r["vqc"]["test_bacc"] for r in base["runs"])
        need(close(bacc, base_bacc), f"{tag}: A2 bacc_test differs from base run bacc")
        ms = margin_stats(pv)
        for k in ("mean", "frac_gt_0.9", "frac_lt_0.2"):
            need(close(ms[k], a2["margin_shape_test_pooled"][k]), f"{tag}: margin stat {k} differs from A2")
        gates = a2.get("gates_summary")
        rows.append({
            "tag": tag,
            "name": ("Single wire (reference)" if tag == ref_tag else
                     INTERV_NAME.get(tag, tag.replace("_", "\\_"))),
            "changed": changed_cell(tag, change_text(ref_d, descr(base), tag == ref_tag)),
            "bacc": bacc, "nll": mean(nll(p, y) for p, y in zip(pv, yv)),
            "margin_mean": ms["mean"], "frac_gt_0.9": ms["frac_gt_0.9"], "frac_lt_0.2": ms["frac_lt_0.2"],
            "g_mean": a2["P1"]["mean_g"], "g_pos": a2["P1"]["n_g_positive"], "n": a2["P1"]["n_seeds"],
            "p1_sign_p": a2["P1"]["sign_test_p_one_sided"], "p1_thresholds": a2["P1"]["thresholds"],
            "gates": None if gates is None else (gates["G1"], gates["G2"], gates["P1"]),
            "n_seeds": len(seeds),
        })
    # classical references on the reference tag's features
    base = ref_base
    seeds = sorted(r["seed"] for r in base["runs"])
    dumps = [src.npz(ref_tag, s) for s in seeds]
    yv = [d["y_test"] for d in dumps]
    for name, key, getter in (("Logistic regression", "p_logreg_test", lambda r: r["classical"]["logreg"]),
                              ("RBF SVM", "p_svm_test", lambda r: r["classical"]["svm_rbf"])):
        pv = [d[key] for d in dumps]
        ms = margin_stats(pv)
        rows.append({
            "tag": f"{ref_tag}:{key}", "name": name,
            "changed": f"Classical reference on the same {ref_d['n_components']} PCA components",
            "bacc": mean(getter(r)["test_bacc"] for r in base["runs"]),
            "nll": mean(nll(p, y) for p, y in zip(pv, yv)),
            "margin_mean": ms["mean"], "frac_gt_0.9": ms["frac_gt_0.9"], "frac_lt_0.2": ms["frac_lt_0.2"],
            "g_mean": None, "g_pos": None, "n": None, "p1_sign_p": None, "gates": None,
            "n_seeds": len(seeds),
        })
    return rows


def tab_interventions(rows: list[dict]) -> str:
    body = [
        "Model & Change from the reference & Test b.acc. & Test NLL & Mean margin & "
        "Margin $>0.9$ & Mean $g$ & $g>0$ \\\\",
        "\\midrule",
    ]
    for r in rows:
        g = tx(r["g_mean"], 4, signed=True) if r["g_mean"] is not None else "--"
        gp = f"{r['g_pos']}/{r['n']}" if r["g_pos"] is not None else "--"
        body.append(
            f"{r['name']} & {r['changed']} & {fx(r['bacc'])} & {fx(r['nll'])} & "
            f"{fx(r['margin_mean'])} & {fx(r['frac_gt_0.9'], 4)} & {g} & {gp} \\\\")
    # insert a rule before the classical references
    first_cl = next(i for i, r in enumerate(rows) if r["g_mean"] is None)
    body.insert(2 + first_cl, "\\midrule")
    n = rows[0]["n_seeds"]
    caption = (
        f"Variants of the Spambase single-wire reference circuit and classical references "
        f"({n} seeds). Test balanced accuracy and negative log-likelihood (NLL) are means over seeds; "
        "the margin $|2p_1-1|$ is pooled over the test samples of all seeds. $g$ is the per-seed "
        "coverage gain of the adaptive ladder over the best certified fixed-budget policy of equal "
        "or smaller shot count (mean over seeds and number of seeds with $g>0$). "
        "The classical references use the same principal component analysis (PCA) components as the "
        "circuits, and RBF SVM denotes a radial-basis-function support vector machine.")
    return table_env("tab:interventions", caption,
                     ">{\\raggedright\\arraybackslash}p{0.13\\linewidth} "
                     ">{\\raggedright\\arraybackslash}p{0.26\\linewidth} c c c c c c", body,
                     tabcolsep="2.4pt",
                     header_comment="sources: results/cc_<tag>.json (train_info), "
                                    "results/cc_a2_real_task_gain_<tag>.json (P1, gates, per_seed.bacc_test), "
                                    "results/instances/cc_<tag>_seed*.npz (p_exact_test, p_logreg_test, "
                                    "p_svm_test, y_test) for NLL and margins; tags "
                                    + ", ".join(r["tag"] for r in rows if r["gates"] is not None or r["g_mean"] is not None))


# ---- A3 noise ----------------------------------------------------------------------------------
class A3:
    def __init__(self, src: Sources, tag: str) -> None:
        self.tag = tag
        self.j = src.json(f"cc_a3_readout_noise_{tag}.json")
        self.cfg = self.j["config"]
        self.cells: dict[tuple, dict] = {}
        for name, v in self.j["settings"].items():
            s = v["setting"]
            rows = v["rows"]
            viol = sum(1 for r in rows if r.get("violated"))
            ncert = sum(1 for r in rows if r.get("certified"))
            need(viol == v["summary"]["violations"] and ncert == v["summary"]["n_certified"],
                 f"A3 {tag}/{name}: row recount differs from summary")
            key = (s["model"], s.get("mu01"), s.get("mu10"), s.get("kappa", s.get("cv")))
            self.cells[key] = {"name": name, "n": v["summary"]["n"], "n_cert": ncert, "viol": viol,
                               "summary": v["summary"], "setting": s}

    def get(self, model: str, mu: tuple, par: float | None):
        key = (model, mu[0] if mu else None, mu[1] if mu else None, par)
        if key not in self.cells:
            raise AssetError(f"A3 cell not found: {self.tag} {key}")
        return self.cells[key]


def tab_noise(a3s: list[A3]) -> str:
    cfg0 = a3s[0].cfg
    pairs = [tuple(p) for p in cfg0["mu_pairs"]]
    kappas, cvs = cfg0["kappas"], cfg0["cvs"]
    head = ("Error pair $(\\mu_{01},\\mu_{10})$ & N1 & "
            + " & ".join(f"N2 $\\kappa{{=}}{k:g}$" for k in kappas) + " & "
            + " & ".join(f"N3 $c_{{\\mathrm{{v}}}}{{=}}{c:g}$" for c in cvs) + " \\\\")
    ncol = 1 + 1 + len(kappas) + len(cvs)
    body = [head]
    for a in a3s:
        n0 = a.cells[("N0", 0.0, 0.0, None)]
        body += ["\\midrule",
                 f"\\multicolumn{{{ncol}}}{{l}}{{\\textit{{{NOISE_NAME.get(a.tag, a.tag)}}}; "
                 f"noiseless reference N0: {n0['viol']}/{n0['n_cert']}}} \\\\",
                 "\\midrule"]
        for mu in pairs:
            cells = [f"$({mu[0]:g},\\,{mu[1]:g})$"]
            c = a.get("N1", mu, None)
            cells.append(f"{c['viol']}/{c['n_cert']}")
            for k in kappas:
                c = a.get("N2", mu, k)
                cells.append(f"{c['viol']}/{c['n_cert']}")
            for cv in cvs:
                c = a.get("N3", mu, cv)
                cells.append(f"{c['viol']}/{c['n_cert']}")
            body.append(" & ".join(cells) + " \\\\")
    reps = a3s[0].cells[("N0", 0.0, 0.0, None)]["n"]
    caption = (
        "Deployments whose test selective risk exceeds the target $\\alpha$ under readout-error models, "
        "as violations/deployments, where deployments are the repetitions with a certified "
        f"configuration ({reps} repetitions per setting: {len(cfg0['seeds'])} seeds $\\times$ "
        f"{cfg0['reps']} shot redraws). The error probabilities $e_{{01}}$ (0 read as 1) and $e_{{10}}$ "
        "(1 read as 0) are applied as follows: N1, stationary in development, calibration, and test "
        "data; N2, absent in development and calibration and scaled by $\\kappa$ in test data; N3, "
        "block-wise Beta-distributed with coefficient of variation $c_{\\mathrm{v}}$ in all three splits. "
        "Repetitions share calibration and test instances within a seed and are not independent. "
        "All settings use the ladder-only grid ($L{=}60$) under Bonferroni.")
    return table_env("tab:noise", caption, "l c " + "c" * len(kappas) + " " + "c" * len(cvs), body,
                     tabcolsep="3pt",
                     header_comment="sources: results/cc_a3_readout_noise_<tag>.json settings.*.rows "
                                    "(violated, certified) recounted per setting; tags "
                                    + ", ".join(a.tag for a in a3s))


# ----------------------------------------------------------------------------------------------
# figures
# ----------------------------------------------------------------------------------------------
def mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.size": 8,
        "axes.labelsize": 8,
        "legend.fontsize": 6.5,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
    })
    return plt


def fig_hetero(src: Sources, cc_tag: str, sb_tag: str, out: Out) -> dict:
    plt = mpl()
    data = src.json(f"cc_e2_heterogeneity_{cc_tag}.json")
    by_h = data["by_h"]
    h_keys = sorted(by_h.keys(), key=float)
    h_vals = [float(k) for k in h_keys]
    ladder_cov = [by_h[k]["ladder"]["cov"] for k in h_keys]
    mean_margin = [by_h[k]["mean_margin"] for k in h_keys]
    fixed_Ms = data["config"]["fixed_Ms"]
    fixed_cov = {M: [by_h[k]["fixed"][f"M{M}"]["cov"] for k in h_keys] for M in fixed_Ms}

    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    ax.plot(h_vals, ladder_cov, color="black", linestyle="-", marker="o", markersize=4, linewidth=1.8,
            label="Adaptive ladder", zorder=5)
    styles = ["--", "-.", ":", (0, (3, 1, 1, 1)), (0, (5, 2))]
    markers = ["s", "^", "v", "D", "x"]
    grays = ["0.75", "0.6", "0.45", "0.3", "0.15"]
    for i, M in enumerate(fixed_Ms):
        ax.plot(h_vals, fixed_cov[M], color=grays[i % 5], linestyle=styles[i % 5], marker=markers[i % 5],
                markersize=3.5, linewidth=1.0, label=f"Fixed $M={M}$")
    ax.set_xlabel(r"Heterogeneity $h$")
    ax.set_ylabel("Certified mean coverage")
    ax.set_xlim(-0.03, 1.03)

    h_annot = "0.7"
    rec = by_h[h_annot]
    ladder_c, ladder_s = rec["ladder"]["cov"], rec["ladder"]["shots"]
    cands = [(int(name[1:]), v["cov"]) for name, v in rec["fixed"].items() if v["shots"] <= ladder_s]
    best_fixed_name, best_fixed_cov = max(cands, key=lambda t: t[0])
    ax.annotate(f"ladder {ladder_c:.3f}\n({ladder_s:.0f} shots/instance)", xy=(float(h_annot), ladder_c),
                xytext=(float(h_annot) - 0.30, ladder_c + 0.17), fontsize=6, ha="center",
                arrowprops=dict(arrowstyle="->", lw=0.7, color="black"))
    ax.annotate(f"best fixed-at-budget\n{best_fixed_cov:.3f}", xy=(float(h_annot), best_fixed_cov),
                xytext=(float(h_annot) + 0.22, best_fixed_cov - 0.22), fontsize=6, ha="center",
                arrowprops=dict(arrowstyle="->", lw=0.7, color="0.3"))

    # markers for the real tasks: h at which the mean margin of the sweep equals the task's mean margin
    order = np.argsort(h_vals)
    h_inc = np.asarray(h_vals)[order][::-1]
    m_inc = np.asarray(mean_margin)[order][::-1]
    real = {}
    for tag in (cc_tag, sb_tag):
        a2 = src.json(f"cc_a2_real_task_gain_{tag}.json")
        mm = a2["margin_shape_test_pooled"]["mean"]
        h_est = float(np.interp(mm, m_inc, h_inc))
        real[tag] = {"mean_margin": mm, "h_interp": h_est}
        ax.axvline(h_est, color="0.5", linestyle=":", linewidth=0.8, zorder=1)
        ax.text(h_est, 1.0, DS_NAME.get(tag, tag), rotation=90, fontsize=6, ha="right", va="top",
                color="0.3")
    ax.set_ylim(0.0, 1.05)
    ax.legend(loc="lower left", frameon=False, ncol=1, handlelength=2.2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    out.fig(fig, "figures/fig_hetero.pdf")
    plt.close(fig)
    return {"h": h_vals, "ladder_cov": ladder_cov, "ladder_shots_at_0.7": ladder_s,
            "best_fixed_at_0.7": {"M": best_fixed_name, "cov": best_fixed_cov}, "real_task_markers": real}


def fig_drift(src: Sources, cc_tag: str, out: Out) -> dict:
    plt = mpl()
    data = src.json(f"cc_e3_drift_{cc_tag}.json")
    by_eps = data["by_eps"]
    keys = sorted(by_eps.keys(), key=float)
    eps = [float(k) for k in keys]
    cov = [by_eps[k]["mean_cov"] for k in keys]
    risk = [by_eps[k]["mean_risk"] for k in keys]
    # violations re-counted from the rows
    viol = [sum(1 for r in by_eps[k]["rows"] if r["violated"]) for k in keys]
    need(viol == [by_eps[k]["violations"] for k in keys], "E3 violation recount differs from summary")
    mean_alpha = [mean(r["alpha"] for r in by_eps[k]["rows"]) for k in keys]
    total = sum(viol)
    alpha_bar = mean(mean_alpha)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(3.5, 2.6), sharex=True)
    ax1.plot(eps, cov, color="black", linestyle="-", marker="o", markersize=4, linewidth=1.5)
    ax1.set_ylabel("Mean coverage")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    # panel labels sit in the empty upper-right corner (the original layout put them on the data)
    ax1.text(0.98, 0.92, "(a)", transform=ax1.transAxes, fontsize=7, fontweight="bold", ha="right", va="top")
    ax2.plot(eps, risk, color="black", linestyle="-", marker="s", markersize=4, linewidth=1.5,
             label="Mean test risk")
    ax2.axhline(alpha_bar, color="0.4", linestyle="--", linewidth=1.0,
                label=r"mean certified level $\bar{\alpha}$")
    ax2.set_xlabel(r"Drift strength $\varepsilon$")
    ax2.set_ylabel("Selective risk")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    lo, hi = min(risk), alpha_bar
    ax2.set_ylim(lo - 0.55 * (hi - lo), hi + 0.12 * (hi - lo))     # room for the legend below the data
    ax2.legend(loc="lower left", frameon=False, handlelength=2.2)
    ax2.text(0.98, 0.90, "(b)", transform=ax2.transAxes, fontsize=7, fontweight="bold", ha="right", va="top")
    n_dep = sum(len(by_eps[k]["rows"]) for k in keys)
    ax2.text(0.5, 0.80, f"{total} violations in {n_dep} deployments", transform=ax2.transAxes, fontsize=6,
             ha="center", va="center", color="0.2")
    fig.tight_layout()
    out.fig(fig, "figures/fig_drift.pdf")
    plt.close(fig)
    return {"eps": eps, "mean_cov": cov, "mean_risk": risk, "violations": viol,
            "total_violations": total, "n_deployments": n_dep, "alpha_bar": alpha_bar}


def fig_noise(a3_cc: A3, a3_sb: A3, out: Out) -> dict:
    plt = mpl()
    kappas = a3_cc.cfg["kappas"]
    pairs = [tuple(p) for p in a3_cc.cfg["mu_pairs"]]
    fig, axes = plt.subplots(2, 1, figsize=(3.5, 3.3), sharex=True)
    # darkest line for the largest error pair (the only one that departs from zero)
    grays = ["0.65", "0.45", "0.25", "0.0"]
    styles = [":", "-.", "--", "-"]
    markers = ["D", "^", "s", "o"]
    delta = a3_cc.cfg["delta_fwer"]
    data = {}
    for ax, a, lab in zip(axes, (a3_cc, a3_sb), ("(a)", "(b)")):
        data[a.tag] = {}
        for i, mu in enumerate(pairs):
            frac = []
            for k in kappas:
                c = a.get("N2", mu, k)
                frac.append(c["viol"] / c["n_cert"])
            data[a.tag][f"{mu[0]:g},{mu[1]:g}"] = frac
            ax.plot(kappas, frac, color=grays[i], linestyle=styles[i], marker=markers[i], markersize=3.5,
                    linewidth=1.2, label=rf"$(\mu_{{01}},\mu_{{10}})=({mu[0]:g},{mu[1]:g})$")
        ax.axhline(delta, color="0.6", linestyle=":", linewidth=0.8)
        ax.text(kappas[0], delta, rf"$\delta={delta:g}$", fontsize=6, color="0.4", va="bottom", ha="left")
        ax.set_ylabel("Violation fraction")
        ax.set_xscale("log", base=2)
        ax.set_xticks(kappas)
        ax.set_xticklabels([f"{k:g}" for k in kappas])
        ax.minorticks_off()
        ax.set_ylim(-0.02, 0.62)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.text(0.02, 0.92, f"{lab} {DS_NAME.get(a.tag, a.tag)}", transform=ax.transAxes, fontsize=7,
                fontweight="bold", va="top")
    axes[0].legend(loc="center left", bbox_to_anchor=(0.0, 0.62), frameon=False, handlelength=2.2)
    axes[1].set_xlabel(r"Drift multiplier $\kappa$ (test error $=\kappa\,\mu$)")
    fig.tight_layout()
    out.fig(fig, "figures/fig_noise.pdf")
    plt.close(fig)
    return {"kappas": kappas, "violation_fraction": data}


# ----------------------------------------------------------------------------------------------
# numbers digest (machine readable)
# ----------------------------------------------------------------------------------------------
def a2_numbers(src: Sources, tag: str) -> dict:
    a2 = src.json(f"cc_a2_real_task_gain_{tag}.json")
    base = src.json(f"cc_{tag}.json")
    ps = sorted(a2["per_seed"], key=lambda r: r["seed"])
    lad_cov = [r["ladder"]["test_cov"] for r in ps if r["ladder"]["certified"]]
    lad_shots = [r["ladder"]["test_shots"] for r in ps if r["ladder"]["certified"]]
    matched = []
    for r in ps:
        if not r["ladder"]["certified"]:
            continue
        pool = [v["test_cov"] for M, v in r["fixed"].items()
                if v["certified"] and int(M) <= r["ladder"]["test_shots"]]
        matched.append(max(pool) if pool else 0.0)
    g = [r["g"] for r in ps]
    need(close(mean(g), a2["P1"]["mean_g"]), f"A2 {tag}: recomputed mean g differs")
    need(sum(1 for x in g if x > 0) == a2["P1"]["n_g_positive"], f"A2 {tag}: recomputed g>0 count differs")
    out = {
        "source": f"results/cc_a2_real_task_gain_{tag}.json (P1, G1, G2, margin_shape_test_pooled, per_seed)",
        "P1": a2["P1"], "margin_shape_test_pooled": a2["margin_shape_test_pooled"],
        "ladder_certified_seeds": sum(1 for r in ps if r["ladder"]["certified"]),
        "ladder_mean_test_cov": mean(lad_cov), "ladder_mean_test_shots": mean(lad_shots),
        "matched_fixed_mean_test_cov": mean(matched),
        "mean_g_recomputed": mean(g), "median_g": float(np.median(g)),
        "mean_bacc_test": mean(r["bacc_test"] for r in ps),
        "vqc_test_acc_mean": mean(r["vqc"]["test_acc"] for r in base["runs"]),
    }
    for k in ("G1", "G2", "gates_summary"):
        if k in a2:
            out[k] = a2[k] if k != "G1" else {kk: vv for kk, vv in a2["G1"].items() if kk != "d_s"}
    out["secondary_selection_counts"] = a2.get("secondary_selection_counts")
    return out


def a3_numbers(a3: A3) -> dict:
    cells = {}
    for key, c in a3.cells.items():
        s = c["summary"]
        cells[c["name"]] = {k: s.get(k) for k in (
            "n", "n_certified", "violations", "seeds_with_violation", "max_violations_one_seed",
            "mean_alpha", "mean_test_cov", "mean_test_risk", "max_gap", "mean_shots",
            "disagree_clean_pooled", "disagree_noisy_pooled", "disp_cal_mean", "disp_test_mean")}
    by_model = {}
    for key, c in a3.cells.items():
        m = key[0]
        d = by_model.setdefault(m, {"settings": 0, "violations": 0, "deployments": 0})
        d["settings"] += 1
        d["violations"] += c["viol"]
        d["deployments"] += c["n_cert"]
    return {"source": f"results/cc_a3_readout_noise_{a3.tag}.json settings.*.summary and rows",
            "by_model_totals": by_model, "settings": cells}


def a4_numbers(a4: dict, tag: str, n_seeds: int) -> dict:
    S = a4["summary"]
    keep = {}
    for key, v in S.items():
        if key.startswith(("Fixed", "AS-VQC", "CP-ladder", "Shuffled", "B3-conformal")):
            keep[key] = {k: (x if not isinstance(x, dict) or "mean" not in x else
                             {"mean": x["mean"], "sd": x["sd"]})
                         for k, x in v.items() if k != "finite_sample_guarantee"}
    return {"source": f"results/cc_a4_baselines_{tag}.json summary",
            "summary": keep, "comparison_ii_e1": S["comparison_ii_e1"], "comparison_ii_a1": S["comparison_ii_a1"],
            "guarantee_strings": a4["finite_sample_guarantee"],
            "n_seeds": n_seeds}


def collect_numbers(src: Sources, args, a1s: dict[str, A1], bases: dict[str, dict],
                    a3s: dict[str, A3], a4s: dict[str, dict], extra: dict) -> dict:
    N: dict = {"meta": {"created": datetime.now().isoformat(timespec="seconds"),
                        "cc_tag": args.cc_tag, "sb_tag": args.sb_tag,
                        "script": SCRIPT_REL}}
    # --- A1
    A1n = {}
    for key, a in a1s.items():
        d = {"source": f"results/cc_a1_fixed_sequence_{a.tag}.json (summary, per_seed); "
                       f"results/cc_e1_joint_grid_{a.tag}.json for the Bonferroni identity",
             "n_seeds": a.n_seeds, "procedures": {}}
        for proc, _ in PROCS + [("dev_order", "")]:
            dep, vio = a.total(proc)
            d["procedures"][proc] = {
                "certified_seeds": a.cert[proc],
                "mean_n_certified_configs": a.j["summary"][proc]["mean_n_certified"],
                "total_deployments_over_budgets": dep, "total_violations_over_budgets": vio,
                "by_budget": {str(B): {k: v for k, v in a.stats[proc][B].items() if k != "cov_by_seed"}
                              for B in BUDGETS},
                "max_risk_minus_alpha": max(a.stats[proc][B]["max_risk_minus_alpha"] for B in BUDGETS),
            }
        d["paired_primary_minus_bonferroni"] = {str(B): a.paired(B) for B in BUDGETS}
        d["config"] = {k: a.j["config"][k] for k in
                       ("delta", "level_fixed_sequence", "level_bonferroni", "n_chains", "L_joint",
                        "primary_order")}
        d["v1_regression"] = a.j["v1_regression"]
        A1n[key] = d
    A1n["fwer_synthetic"] = {"source": "results/cc_a1_fwer_synthetic.json (results, exact, checks)",
                             "results": src.json("cc_a1_fwer_synthetic.json")["results"],
                             "exact": src.json("cc_a1_fwer_synthetic.json")["exact"],
                             "checks": src.json("cc_a1_fwer_synthetic.json")["checks"]}
    mc = src.json(args.fwer_mc_file)
    A1n["fwer_mc"] = {"source": f"results/{args.fwer_mc_file} (combos, criterion1_pass, criterion2_pass)",
                      "criterion1_pass": mc["criterion1_pass"], "criterion2_pass": mc["criterion2_pass"],
                      "pass": mc["pass"], "n_combos": len(mc["combos"]),
                      "max_fwer_hat": max(c["fwer_hat"] for c in mc["combos"]),
                      "max_cp_lower": max(c["cp_lower"] for c in mc["combos"]),
                      "combos": mc["combos"]}
    # same procedure on the intervention tags (the manuscript model itself is the sb_tag)
    A1n["intervention_tags"] = {}
    for t in args.interv_tags:
        if t in (args.cc_tag, args.sb_tag):
            continue
        a = A1(src, t)
        A1n["intervention_tags"][t] = {
            "source": f"results/cc_a1_fixed_sequence_{t}.json",
            "n_seeds": a.n_seeds,
            "procedures": {proc: {
                "certified_seeds": a.cert[proc],
                "total_deployments_over_budgets": a.total(proc)[0],
                "total_violations_over_budgets": a.total(proc)[1],
                "violating_seeds_by_budget": {str(B): a.stats[proc][B]["violating_seeds"] for B in BUDGETS},
                "max_risk_minus_alpha": max(a.stats[proc][B]["max_risk_minus_alpha"] for B in BUDGETS),
            } for proc, _ in PROCS}}
    N["A1"] = A1n
    # --- old-manuscript style counting of certified deployments
    base_dep = {}
    for key, a in a1s.items():
        cw = src.json(args.compare_cw_file)[a.tag]["theorem1"]
        cert = [r for r in cw if not (isinstance(r["vqc_cov"], float) and math.isnan(r["vqc_cov"]))]
        base_dep[a.tag] = {"certified": len(cert), "held": sum(1 for r in cert if r["held"]),
                           "violations": sum(1 for r in cert if not r["held"]),
                           "mean_cov": mean(r["vqc_cov"] for r in cert),
                           "mean_risk": mean(r["vqc_risk"] for r in cert),
                           "mean_alpha_certified": mean(r["alpha"] for r in cert),
                           "mean_alpha_all": mean(r["alpha"] for r in cw),
                           "mean_savings": mean(r["savings"] for r in cert),
                           "seeds": len(cw)}
    e3 = src.json(f"cc_e3_drift_{args.cc_tag}.json")["by_eps"]
    e3_dep = sum(len(v["rows"]) for v in e3.values())
    e3_vio = sum(1 for v in e3.values() for r in v["rows"] if r["violated"])
    e1_dep = sum(a.stats["bonferroni"][B]["deployed_seeds"] for a in a1s.values() for B in BUDGETS)
    e1_vio = sum(a.stats["bonferroni"][B]["violations"] for a in a1s.values() for B in BUDGETS)
    fs_dep = sum(a.total("primary")[0] for a in a1s.values())
    fs_vio = sum(a.total("primary")[1] for a in a1s.values())
    b_dep = sum(v["certified"] for v in base_dep.values())
    b_vio = sum(v["violations"] for v in base_dep.values())
    N["counting"] = {
        "definition": ("A certified deployment is one (dataset, seed) result in which a configuration was "
                       "certified and deployed on the test split; a violation is a deployment whose test "
                       "selective risk exceeds the seed's target alpha. Components: (1) base ladder "
                       f"deployments (L=60, Bonferroni delta/60, results/{args.compare_cw_file} theorem1), "
                       "(2) the five-budget joint-grid sweep, (3) the drift sweep E3 (q12 only, "
                       "7 eps x 20 seeds, L=60 Bonferroni)."),
        "base": base_dep, "base_deployments": b_dep, "base_violations": b_vio,
        "joint_grid_bonferroni_E1": {"deployments": e1_dep, "violations": e1_vio},
        "joint_grid_fixed_sequence_A1_primary": {"deployments": fs_dep, "violations": fs_vio},
        "drift_E3": {"deployments": e3_dep, "violations": e3_vio},
        "total_old_manuscript_scheme_bonferroni": {"deployments": b_dep + e1_dep + e3_dep,
                                                   "violations": b_vio + e1_vio + e3_vio},
        "total_with_fixed_sequence_in_joint_grid": {"deployments": b_dep + fs_dep + e3_dep,
                                                    "violations": b_vio + fs_vio + e3_vio},
        "total_both_joint_grid_procedures_counted_once_each": {
            "deployments": b_dep + e1_dep + fs_dep + e3_dep, "violations": b_vio + e1_vio + fs_vio + e3_vio},
    }
    # --- A2
    N["A2"] = {t: a2_numbers(src, t) for t in args.interv_tags + [args.cc_tag]}
    # --- A3
    N["A3"] = {t: a3_numbers(a) for t, a in a3s.items()}
    # --- A4
    N["A4"] = {t: a4_numbers(a4s[t], t, a1s[k].n_seeds) for k, t in
               ((k, a.tag) for k, a in a1s.items())}
    # --- A5
    a5 = src.json(args.a5_file)
    N["A5"] = {"source": f"results/{args.a5_file}",
               "checks": a5["checks"],
               "exhaustive": {k: v for k, v in a5["exhaustive"].items() if k not in ("rows",)},
               "mc": {k: (v if k != "per_tag" else {t: {kk: vv for kk, vv in x.items() if kk != "per_delta_shot"}
                                                  for t, x in v.items()}) for k, v in a5["mc"].items()},
               "cs_adoption": a5["cs"]["adoption"], "cs_source": a5["cs"]["source"]}
    # --- E1 (Bonferroni, delta/360)
    N["E1"] = {}
    for key, a in a1s.items():
        N["E1"][a.tag] = {"source": f"results/cc_e1_joint_grid_{a.tag}.json per_seed.by_budget",
                          "by_budget": {str(B): {k: v for k, v in budget_stats(a.e1["per_seed"], B, None).items()
                                                 if k != "cov_by_seed"} for B in BUDGETS},
                          "certified_seeds": sum(1 for p in a.e1["per_seed"] if p["certified"] > 0)}
    # --- E2
    e2 = src.json(f"cc_e2_heterogeneity_{args.cc_tag}.json")
    N["E2"] = {"source": f"results/cc_e2_heterogeneity_{args.cc_tag}.json by_h", "config": e2["config"],
               "by_h": {h: {"mean_margin": v["mean_margin"], "ladder_cov": v["ladder"]["cov"],
                            "ladder_shots": v["ladder"]["shots"],
                            "fixed_cov": {m: x["cov"] for m, x in v["fixed"].items()},
                            "matched_fixed_cov": max([x["cov"] for m, x in v["fixed"].items()
                                                      if x["shots"] <= v["ladder"]["shots"]], default=None),
                            "ladder_nondominated_seeds": v["ladder_nondominated_seeds"],
                            "seeds_evaluated": v["seeds_evaluated"]} for h, v in e2["by_h"].items()}}
    # --- E3
    N["E3"] = {"source": f"results/cc_e3_drift_{args.cc_tag}.json by_eps",
               "by_eps": {k: {"mean_cov": v["mean_cov"], "mean_risk": v["mean_risk"],
                              "violations": sum(1 for r in v["rows"] if r["violated"]), "n": len(v["rows"]),
                              "mean_alpha": mean(r["alpha"] for r in v["rows"]), "max_gap": v["max_gap"]}
                          for k, v in e3.items()},
               "total_violations": e3_vio, "total_deployments": e3_dep}
    # --- E6 (normal-approximation ceiling)
    e6 = src.json(f"cc_e6_ceiling_{args.cc_tag}.json")
    N["E6"] = {"source": f"results/cc_e6_ceiling_{args.cc_tag}.json (cp_savings, ceiling_savings, n_seeds)",
               "cp_savings": e6["cp_savings"], "ceiling_savings": e6["ceiling_savings"],
               "ratio": e6["cp_savings"] / e6["ceiling_savings"], "n_seeds": e6["n_seeds"]}
    # --- model accuracies
    N["accuracy"] = {tag: {f"{n}/{m}": {"mean": v[0], "sd": v[1], "n": v[2]}
                           for (n, m), v in acc_stats(b).items()} for tag, b in bases.items()}
    N["figures"] = extra
    return N


# ----------------------------------------------------------------------------------------------
# supplementary analyses S1, S2, S5, S3, S4 (plan v08, section 3)
# ----------------------------------------------------------------------------------------------
VARIANT_NAME = {"orig": "Original construction", "relabel": "Label-resampling variant"}
S2_PROCS = [("fixed_sequence", "Fixed sequence"), ("bonferroni", "Bonferroni")]
TAG_RE = re.compile(r"[A-Za-z0-9_]+")
JITTER_SEED = 20261114            # fixed seed of the horizontal jitter in fig_hetero_perseed
MARGIN_HI, MARGIN_LO = 0.9, 0.2   # margin shares of the S4 table (checked against the A2 JSON)
NLL_FLOOR = 1e-12                 # probability floor of the S4 negative log-likelihood (as in s4_coordinator_report)


def tex_tag(tag: str) -> str:
    return tag.replace("_", "\\_")


def ds_label(tag: str) -> str:
    """Dataset name of a result tag (cf_/ts_ suffixes keep the dataset of their prefix)."""
    for pre, name in DS_NAME.items():
        if tag == pre or tag.startswith(pre + "_"):
            return name
    return tex_tag(tag)


def t_crit(n: int, level: float = 0.95) -> float:
    """Two-sided Student t quantile with n-1 degrees of freedom."""
    from scipy.stats import t as tdist
    return float(tdist.ppf(0.5 + level / 2.0, n - 1))


def t_interval(xs, level: float = 0.95) -> dict:
    """Mean, sample sd (ddof=1) and two-sided t interval of the mean; NaN interval for n < 2."""
    a = np.asarray(list(xs), float)
    n = int(a.size)
    nan = float("nan")
    if n == 0:
        return {"n": 0, "mean": nan, "sd": nan, "lo": nan, "hi": nan}
    m = float(a.mean())
    if n < 2:
        return {"n": n, "mean": m, "sd": nan, "lo": nan, "hi": nan}
    s = float(a.std(ddof=1))
    half = t_crit(n, level) * s / math.sqrt(n)
    return {"n": n, "mean": m, "sd": s, "lo": m - half, "hi": m + half}


def paired_diff(a: dict, b: dict) -> dict:
    """Same-seed difference a - b over the seeds that hold a value in both dicts (None = no deployment).

    Returns n (seeds in both), mean, sd, the 95% t interval, the number of seeds with a > b, the means of
    a and b over those common seeds, and the number of seeds holding a value in a and in b separately.
    """
    common = sorted(s for s in a if a[s] is not None and b.get(s) is not None)
    d = [a[s] - b[s] for s in common]
    out = t_interval(d)
    out.update({
        "seeds": common,
        "n_a": sum(1 for v in a.values() if v is not None),
        "n_b": sum(1 for v in b.values() if v is not None),
        "higher": sum(1 for x in d if x > 0),
        "mean_a": mean(a[s] for s in common), "mean_b": mean(b[s] for s in common),
    })
    return out


def stack(top: str, bottom: str) -> str:
    """Two-line table cell (nested tabular, no extra package)."""
    return "\\begin{tabular}[c]{@{}c@{}}" + top + " \\\\[0pt] " + bottom + "\\end{tabular}"


def interval_text(lo: float, hi: float, nd: int) -> str:
    if lo != lo or hi != hi:
        return "--"
    return f"[{tx(lo, nd, signed=True)}, {tx(hi, nd, signed=True)}]"


# ---- S1: per-seed heterogeneity re-analysis ----------------------------------------------------
class S1:
    """cc_e2r_perseed_<tag>.json, re-checked against its own per-seed rows."""

    KEEP = ("mean_g", "sd_g_ddof1", "ci95_t", "ci95_boot_pct", "median_g", "n_g_positive",
            "sign_test_p_one_sided", "n_ladder_certified", "n_ladder_nondominated", "ci95_t_excludes_0",
            "mean_alpha")

    def __init__(self, src: Sources, tag: str) -> None:
        self.tag = tag
        self.j = src.json(f"cc_e2r_perseed_{tag}.json")
        cfg = self.j["config"]
        need(cfg["tag"] == tag, f"S1 {tag}: config tag is {cfg['tag']}")
        self.variants: list[str] = list(cfg["variants"])
        self.n_seeds = int(cfg["n_seeds"])
        self.t_easy, self.t_hard = cfg["t_easy"], cfg["t_hard"]
        self.h_keys = sorted(self.j["per_h"][self.variants[0]], key=float)
        need([float(k) for k in self.h_keys] == [float(x) for x in cfg["h"]],
             f"S1 {tag}: h grid of per_h differs from the config")
        self.cell: dict[tuple[str, str], dict] = {}
        for v in self.variants:
            need(sorted(self.j["per_h"][v], key=float) == self.h_keys
                 and sorted(self.j["per_seed"][v], key=float) == self.h_keys,
                 f"S1 {tag}/{v}: per_h and per_seed list different h values")
            for k in self.h_keys:
                ph, rows = self.j["per_h"][v][k], self.j["per_seed"][v][k]
                lab = f"S1 {tag}/{v}/h={k}"
                g = [float(r["g"]) for r in rows]
                need(len(g) == ph["n_seeds"] == self.n_seeds, f"{lab}: seed count")
                need(close(mean(g), ph["mean_g"]), f"{lab}: mean g re-aggregated from per_seed")
                need(close(float(np.median(g)), ph["median_g"]), f"{lab}: median g re-aggregated from per_seed")
                need(sum(1 for x in g if x > 0) == ph["n_g_positive"], f"{lab}: count of g > 0")
                ti = t_interval(g)
                need(close(ti["lo"], ph["ci95_t"][0]) and close(ti["hi"], ph["ci95_t"][1]),
                     f"{lab}: t interval re-computed from per_seed")
                need(sum(1 for r in rows if r["ladder"]["certified"]) == ph["n_ladder_certified"],
                     f"{lab}: ladder-certified seeds")
                c = {kk: ph[kk] for kk in self.KEEP}
                c.update({"g": g, "seeds": [int(r["seed"]) for r in rows], "g_min": min(g), "g_max": max(g)})
                oa = ph.get("old_aggregate") or {}
                c["old_gain_abs"], c["old_gain_rel"] = oa.get("old_gain_abs"), oa.get("old_gain_rel")
                self.cell[(v, k)] = c


def tab_hetero(s1s: dict[str, S1]) -> str:
    first = next(iter(s1s.values()))
    for s in s1s.values():
        need(s.variants == first.variants and s.h_keys == first.h_keys,
             "S1: the datasets differ in their variants or h grid")
    ncol = 1 + 5 * len(s1s)
    head1 = " & " + " & ".join(f"\\multicolumn{{5}}{{c}}{{{DS_NAME.get(s.tag, tex_tag(s.tag))}}}"
                               for s in s1s.values()) + " \\\\"
    rules = " ".join(f"\\cmidrule(lr){{{2 + 5 * i}-{6 + 5 * i}}}" for i in range(len(s1s)))
    head2 = "$h$ & " + " & ".join("Mean $g$ & 95\\% $t$ interval & Median & $g{>}0$ & Cert."
                                  for _ in s1s) + " \\\\"
    body = [head1, rules, head2]
    for v in first.variants:
        body += ["\\midrule", f"\\multicolumn{{{ncol}}}{{l}}{{\\textit{{{VARIANT_NAME.get(v, tex_tag(v))}}}}} \\\\",
                 "\\midrule"]
        for k in first.h_keys:
            cells = [f"{float(k):g}"]
            for s in s1s.values():
                c = s.cell[(v, k)]
                cells += [tx(c["mean_g"], 4, signed=True), interval_text(c["ci95_t"][0], c["ci95_t"][1], 4),
                          tx(c["median_g"], 4, signed=True), f"{c['n_g_positive']}/{s.n_seeds}",
                          f"{c['n_ladder_certified']}/{s.n_seeds}"]
            body.append(" & ".join(cells) + " \\\\")
    n_txt = "/".join(str(n) for n in sorted({s.n_seeds for s in s1s.values()}))
    caption = ("Per-seed coverage gain $g$ of the adaptive ladder over the best certified fixed budget at "
               "matched cost, by the share $h$ of low-margin instances in controlled mixtures.")
    notes = (
        f"Instances are drawn from a mixture of an easy component (temperature {first.t_easy:g}) and a "
        f"hard, low-margin component (temperature {first.t_hard:g}) applied to the stored class "
        "probabilities; $h$ is the share of the hard component. For each $h$ the table gives the mean of "
        f"$g$ over {n_txt} seeds, its two-sided 95\\% $t$ interval, the median, the number of seeds with "
        "$g>0$, and the number of seeds in which the adaptive ladder is certified (Cert.). For a seed "
        "with a certified ladder, $g$ is the ladder test coverage minus the largest test coverage among "
        "certified fixed budgets whose shot count does not exceed the mean shots per instance of the "
        "ladder (zero if there is none). For a seed without a certified ladder, $g$ is minus the largest "
        "test coverage of a certified fixed budget (zero if there is none). Means run over all seeds, "
        "including seeds without a certified ladder. The original construction keeps the labels; the "
        "label-resampling variant redraws the labels from the transformed class probabilities, so the "
        "target risk level $\\alpha$ changes with $h$ and only comparisons within one $h$ are "
        "meaningful. The intervals are not adjusted for multiplicity.")
    return table_env("tab:hetero", caption, "r " + " ".join(["c c c c c"] * len(s1s)), body,
                     star=True, tabcolsep="2.2pt", notes=notes,
                     header_comment="sources: results/cc_e2r_perseed_<tag>.json per_h.<variant>.<h> "
                                    "(mean_g, ci95_t, median_g, n_g_positive, n_ladder_certified), "
                                    "re-checked against per_seed; tags " + ", ".join(s.tag for s in s1s.values()))


def fig_hetero_perseed(s1s: dict[str, S1], out: Out) -> dict:
    """Per-seed gains (light markers), mean with 95% t interval (dark), zero line; original construction."""
    plt = mpl()
    rng = np.random.default_rng(JITTER_SEED)
    variant = "orig"
    fig, axes = plt.subplots(1, len(s1s), figsize=(7.0, 2.3))
    axes = np.atleast_1d(axes)
    summary: dict = {}
    linthresh = 0.02
    for ax, (key, s), lab in zip(axes, s1s.items(), ("(a)", "(b)", "(c)", "(d)")):
        need(variant in s.variants, f"S1 {s.tag}: variant '{variant}' not in the JSON")
        hv = [float(k) for k in s.h_keys]
        means, lo, hi = [], [], []
        for k, h in zip(s.h_keys, hv):
            c = s.cell[(variant, k)]
            g = np.asarray(c["g"], float)
            jit = rng.uniform(-0.03, 0.03, g.size)
            ax.scatter(h + jit, g, s=7, color="0.62", alpha=0.75, linewidths=0, zorder=2)
            means.append(c["mean_g"])
            lo.append(c["ci95_t"][0])
            hi.append(c["ci95_t"][1])
        m = np.asarray(means)
        ax.errorbar(hv, m, yerr=[m - np.asarray(lo), np.asarray(hi) - m], color="black", marker="o",
                    markersize=3.2, linewidth=1.1, capsize=2.2, capthick=0.9, zorder=4)
        ax.axhline(0.0, color="0.35", linestyle="--", linewidth=0.8, zorder=1)
        ax.set_yscale("symlog", linthresh=linthresh, linscale=1.0)
        allv = np.concatenate([np.asarray(s.cell[(variant, k)]["g"], float) for k in s.h_keys]
                              + [np.asarray(lo), np.asarray(hi)])
        ymin = float(allv.min()) * 1.3 if allv.min() < -linthresh else float(allv.min()) - 0.4 * linthresh
        ymax = float(allv.max()) * 1.3 if allv.max() > linthresh else float(allv.max()) + 0.4 * linthresh
        ax.set_ylim(ymin, ymax)
        cand = [-0.4, -0.1, -0.02, 0.0, 0.02, 0.1, 0.4]
        ticks = [t for t in cand if ymin <= t <= ymax]
        ax.set_yticks(ticks)
        ax.set_yticklabels([f"{t:g}".replace("-", "\N{MINUS SIGN}") for t in ticks])
        ax.minorticks_off()
        ax.set_xticks(hv)
        ax.set_xticklabels([f"{x:g}" for x in hv])
        ax.set_xlim(-0.07, 1.07)
        ax.set_xlabel(r"Share of low-margin instances $h$")
        ax.set_ylabel(r"Per-seed gain $g$ (symlog)")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.text(0.02, 0.97, f"{lab} {DS_NAME.get(s.tag, tex_tag(s.tag))}", transform=ax.transAxes,
                fontsize=7, fontweight="bold", va="top", ha="left")
        summary[s.tag] = {"h": hv, "mean_g": means, "ci95_t_low": lo, "ci95_t_high": hi,
                          "n_points": s.n_seeds * len(hv), "variant": variant}
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker="o", linestyle="", markersize=3, color="0.62",
                      label="Per-seed gain"),
               Line2D([], [], marker="o", linestyle="-", markersize=3.2, color="black", linewidth=1.1,
                      label="Mean with 95% $t$ interval"),
               Line2D([], [], linestyle="--", color="0.35", linewidth=0.8, label="Zero gain")]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, handlelength=2.2,
               bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    out.fig(fig, "figures/fig_hetero_perseed.pdf")
    plt.close(fig)
    return {"variant": variant, "jitter_seed": JITTER_SEED, "yscale": f"symlog, linthresh {linthresh:g}",
            "datasets": summary}


# ---- S2: ladder-only grid ----------------------------------------------------------------------
class S2:
    """cc_s2_ladder_fs_<tag>.json: summary and paired blocks, re-counted from the per-seed records."""

    def __init__(self, src: Sources, tag: str) -> None:
        self.tag = tag
        self.j = src.json(f"cc_s2_ladder_fs_{tag}.json")
        cfg = self.j["config"]
        need(cfg["tag"] == tag, f"S2 {tag}: config tag is {cfg['tag']}")
        self.cfg = cfg
        self.n_seeds = int(cfg["n_seeds"])
        self.n_chains = len(cfg["dshot_grid"])
        self.L = len(cfg["lambda_grid"]) * self.n_chains
        self.delta = cfg["delta"]
        need(close(cfg["level_fixed_sequence"], self.delta / self.n_chains), f"S2 {tag}: chain level")
        need(close(cfg["level_bonferroni"], self.delta / self.L), f"S2 {tag}: Bonferroni level")
        need("descending" in cfg["order"], f"S2 {tag}: chain order is not descending in the threshold")
        self.summ, self.paired = self.j["summary"], self.j["paired"]
        dep: dict[str, dict[int, dict]] = {}
        for proc, _ in S2_PROCS:
            d = {int(r["seed"]): r["procedures"][proc].get("deployed") for r in self.j["per_seed"]}
            d = {s: x for s, x in d.items() if x is not None}
            sm = self.summ[proc]
            need(len(d) == sm["certified_seeds"], f"S2 {tag}/{proc}: certified seeds recount")
            need(sum(1 for x in d.values() if x["test_risk"] > x["alpha"]) == sm["violations"],
                 f"S2 {tag}/{proc}: violations recount")
            need(close(mean(x["test_cov"] for x in d.values()), sm["mean_test_cov"]),
                 f"S2 {tag}/{proc}: mean test coverage recount")
            need(close(mean(x["mean_test_shots"] for x in d.values()), sm["mean_test_shots"]),
                 f"S2 {tag}/{proc}: mean test shots recount")
            dep[proc] = d
        fs, bf = dep["fixed_sequence"], dep["bonferroni"]
        pdiff = paired_diff({s: x["test_cov"] for s, x in fs.items()},
                            {s: x["test_cov"] for s, x in bf.items()})
        self.pd = pdiff
        self.n_both, self.n_higher = pdiff["n"], pdiff["higher"]
        need(self.n_both == self.paired["seeds_certified_by_both"], f"S2 {tag}: seeds deployed by both")
        need(close(pdiff["mean"], self.paired["mean_diff_test_cov"]), f"S2 {tag}: paired mean coverage difference")
        sh = [fs[s]["mean_test_shots"] - bf[s]["mean_test_shots"] for s in pdiff["seeds"]]
        need(close(mean(sh), self.paired["mean_diff_mean_test_shots"]), f"S2 {tag}: paired mean shot difference")


def tab_ladder(s2s: dict[str, S2]) -> str:
    first = next(iter(s2s.values()))
    for s in s2s.values():
        need(s.L == first.L and s.n_chains == first.n_chains and close(s.delta, first.delta),
             "S2: the datasets differ in grid size or delta")
    body = ["Dataset & Procedure & Cert.\\ seeds & Cov. & Shots & Viol. & Seeds higher \\\\", "\\midrule"]
    for i, s in enumerate(s2s.values()):
        if i:
            body.append("\\midrule")
        for k, (proc, name) in enumerate(S2_PROCS):
            sm = s.summ[proc]
            ds = DS_NAME.get(s.tag, tex_tag(s.tag)) if k == 0 else ""
            body.append(f"{ds} & {name} & {sm['certified_seeds']}/{s.n_seeds} & {fx(sm['mean_test_cov'])} & "
                        f"{fx(sm['mean_test_shots'], 1)} & {sm['violations']}/{sm['certified_seeds']} & -- \\\\")
        p = s.paired
        body.append(f" & Paired difference & {s.n_both} & {tx(p['mean_diff_test_cov'], 4, signed=True)} & "
                    f"{tx(p['mean_diff_mean_test_shots'], 1, signed=True)} & -- & {s.n_higher}/{s.n_both} \\\\")
    caption = (f"Certified deployment on the ladder-only grid ($L{{=}}{first.L}$ configurations) under "
               "chainwise fixed-sequence and Bonferroni testing.")
    notes = (
        f"The grid holds {first.n_chains} interval budgets $\\delta_{{\\rm shot}}$ times "
        f"{len(first.cfg['lambda_grid'])} thresholds $\\lambda$, and each procedure certifies it at the "
        f"family-wise error level $\\delta{{=}}{first.delta:.2f}$ and deploys, for each seed, the certified "
        "configuration with the largest calibration coverage. Fixed-sequence testing tests every chain "
        "(one per $\\delta_{\\rm shot}$) in descending order of $\\lambda$ at level "
        f"$\\delta/{first.n_chains}$ and stops at the first non-rejection; Bonferroni testing tests all "
        f"configurations at level $\\delta/{first.L}$. Cert.\\ seeds is the number of seeds with at least "
        "one certified configuration. Cov. and Shots are the mean test coverage and the mean number of "
        "shots per test instance of the deployed configurations (means over certified seeds). Viol. is the "
        "number of deployments whose test selective risk exceeds the target $\\alpha$, out of the number "
        "of deployments. The paired row gives same-seed differences (fixed sequence minus Bonferroni) over "
        "the seeds deployed under both procedures, whose number replaces the certified-seed count: the "
        "mean test-coverage difference, the mean shot difference, and, as Seeds higher, the number of "
        "those seeds with a higher test coverage under fixed-sequence testing.")
    return table_env("tab:ladder", caption, "l l c c c c c", body, star=True, tabcolsep="3pt", notes=notes,
                     header_comment="sources: results/cc_s2_ladder_fs_<tag>.json summary.fixed_sequence / "
                                    "summary.bonferroni / paired, re-counted from per_seed; tags "
                                    + ", ".join(s.tag for s in s2s.values()))


class S2Drift:
    """cc_s2_drift_fs_<tag>.json (numbers digest only)."""

    def __init__(self, src: Sources, tag: str) -> None:
        self.tag = tag
        self.j = src.json(f"cc_s2_drift_fs_{tag}.json")
        need(self.j["config"]["tag"] == tag, f"S2 drift {tag}: config tag")
        for proc, _ in S2_PROCS:
            for k, v in self.j["by_eps"][proc].items():
                rows = v["rows"]
                need(sum(1 for r in rows if r["violated"]) == v["violations"] and len(rows) == v["n"],
                     f"S2 drift {tag}/{proc}/eps={k}: violation recount")


# ---- S5: raw-feature classical references -----------------------------------------------------
class S5:
    FEATURE_SETS = [("standardized_raw", "(a) Standardized raw features"),
                    ("log1p_standardized_raw", "(b) $\\log(1{+}x)$, then standardized"),
                    ("stored", "(c) PCA components")]

    def __init__(self, src: Sources, tag: str) -> None:
        self.tag = tag
        self.j = src.json(f"cc_s5_raw_classical_{tag}.json")
        need(self.j["config"]["tag"] == tag, f"S5 {tag}: config tag")
        self.n_raw = self.j["config"]["n_features_raw"]
        self.n_pca = descr(src.json(f"cc_{tag}.json"))["n_components"]
        self.summ = self.j["summary"]
        ns = {v[m]["n"] for v in self.summ.values() for m in ("test_acc", "test_bacc", "test_nll")}
        need(len(ns) == 1, f"S5 {tag}: unequal seed counts across rows {sorted(ns)}")
        self.n_seeds = ns.pop()
        need(len(self.j["per_seed"]) == self.n_seeds, f"S5 {tag}: per_seed length")
        # (row label, summary key) in table order; VQC last
        self.rows: list[tuple[str, str, str]] = []
        for fs, lab in self.FEATURE_SETS:
            for model, mname in (("logreg", "Logistic regression"), ("svm_rbf", "RBF SVM")):
                key = f"{fs}:{model}" if fs != "stored" else f"stored:pca_{model}"
                if key in self.summ:
                    self.rows.append((fs, mname, key))
        need("stored:vqc" in self.summ, f"S5 {tag}: no stored VQC row")
        for fs, _, key in self.rows:
            for m in ("test_acc", "test_bacc", "test_nll"):
                need(self.summ[key][m]["n"] == self.n_seeds, f"S5 {tag}/{key}: n")
        # per-seed raw minus PCA balanced accuracy (same seed, same model)
        self.raw_minus_pca: dict[str, dict] = {}
        for fs, _ in self.FEATURE_SETS[:2]:
            for model in ("logreg", "svm_rbf"):
                if f"{fs}:{model}" not in self.summ:
                    continue
                d = [r["raw"][fs][model]["test_bacc"] - r["stored"][f"pca_{model}"]["test_bacc"]
                     for r in self.j["per_seed"]]
                self.raw_minus_pca[f"{fs}:{model}"] = {"n": len(d), "mean": mean(d), "min": min(d),
                                                       "max": max(d), "n_positive": sum(1 for x in d if x > 0)}


def tab_rawclassical(s5s: dict[str, S5]) -> str:
    body = ["Model & Accuracy & Balanced acc. & NLL \\\\", "\\midrule"]
    metrics = (("test_acc", False), ("test_bacc", False), ("test_nll", True))
    for i, s in enumerate(s5s.values()):
        if i:
            body.append("\\midrule")
        body += [f"\\multicolumn{{4}}{{l}}{{\\textit{{{DS_NAME.get(s.tag, tex_tag(s.tag))}: {s.n_raw} raw "
                 f"features, {s.n_pca} PCA components}}}} \\\\", "\\midrule"]
        keys = [k for _, _, k in s.rows] + ["stored:vqc"]
        best = {}
        for m, low in metrics:
            vals = [round(s.summ[k][m]["mean"], 3) for k in keys]
            best[m] = min(vals) if low else max(vals)
        last_fs = None
        for fs, mname, key in s.rows + [("vqc", "VQC", "stored:vqc")]:
            if fs != last_fs:
                if fs == "vqc":
                    body.append("\\midrule")
                else:
                    lab = dict(S5.FEATURE_SETS)[fs]
                    body.append(f"\\multicolumn{{4}}{{l}}{{{lab}}} \\\\")
                last_fs = fs
            cells = []
            for m, low in metrics:
                v = s.summ[key][m]
                cells.append(pm(v["mean"], v["sd"], 3, bold=(round(v["mean"], 3) == best[m])))
            body.append(f"{mname} & " + " & ".join(cells) + " \\\\")
    n_txt = "/".join(str(n) for n in sorted({s.n_seeds for s in s5s.values()}))
    caption = ("Test accuracy, balanced accuracy, and negative log-likelihood (NLL) of logistic regression and "
               "a radial-basis-function (RBF) support vector machine (SVM) on raw features and on the "
               "principal component analysis (PCA) components of the variational quantum classifier (VQC).")
    notes = (
        "Entries are the test accuracy, the test balanced accuracy (Balanced acc.), and the test NLL, with "
        f"the VQC in the last row of each dataset (mean $\\pm$ sample standard deviation over {n_txt} seeds, "
        "identical splits). Rows (a) use the standardized raw features. Rows (b), Spambase only, apply "
        "$\\log(1{+}x)$ before standardizing. Rows (c) and the VQC row are the stored results of the main "
        "experiments on the PCA components that form the VQC input. Standardization is fitted on the "
        "training split only. The raw-feature rows are descriptive references for the effect of the PCA "
        "restriction; they are not gated or certified, and the test split is used once per model. Bold "
        "marks the best mean of each column within a dataset (highest accuracy, lowest NLL).")
    return table_env("tab:rawclassical", caption, "l c c c", body, star=False, tabcolsep="2.4pt", notes=notes,
                     header_comment="sources: results/cc_s5_raw_classical_<tag>.json summary.* (test_acc, "
                                    "test_bacc, test_nll; mean and sd over seeds), results/cc_<tag>.json "
                                    "for the PCA component count; tags " + ", ".join(s.tag for s in s5s.values()))


# ---- S3: confirmation seeds --------------------------------------------------------------------
def load_confirm(src: Sources, paths: list[str]) -> list[dict]:
    """One entry per tag of the confirmation summary files; each file is read through Sources."""
    entries: list[dict] = []
    seen: set[str] = set()
    for p in paths:
        j = src.json_file(p)
        budget = j["config"]["rule_budget"]
        for tag, blk in j["tags"].items():
            need(tag not in seen, f"S3: tag {tag} appears in more than one summary file")
            seen.add(tag)
            need(blk["tag"] == tag, f"S3: block of tag {tag} is labelled {blk['tag']}")
            budgets = sorted(int(b) for b in blk["c2_by_budget"])
            need(budgets == sorted(int(b) for b in blk["c3_by_budget"]), f"S3 {tag}: budgets of C2 and C3 differ")
            c1 = blk["c1"]
            need(c1["n_seeds"] == blk["n_seeds"], f"S3 {tag}: seed count of C1")
            for B in budgets:
                c2, c3 = blk["c2_by_budget"][str(B)], blk["c3_by_budget"][str(B)]
                dmin = min(c3["primary"]["deployed"], c3["bonferroni"]["deployed"])
                need(c2["n"] <= dmin, f"S3 {tag}/B={B}: more paired seeds than deployments")
                for proc in ("primary", "bonferroni"):
                    need(c3[proc]["test_risk_above_alpha"] <= c3[proc]["deployed"], f"S3 {tag}/B={B}/{proc}: counts")
                if c2.get("status") == "computed":
                    half = c2["t_crit"] * c2["sd"] / math.sqrt(c2["n"])
                    need(close(c2["ci_low"], c2["mean"] - half) and close(c2["ci_high"], c2["mean"] + half),
                         f"S3 {tag}/B={B}: interval differs from mean, sd and t quantile")
                    need(close(c2["t_crit"], t_crit(c2["n"])), f"S3 {tag}/B={B}: t quantile")
            seeds = sorted({s for B in budgets for s in blk["c2_by_budget"][str(B)].get("seeds", [])})
            entries.append({"tag": tag, "file": p, "rule_budget": int(budget), "blk": blk, "budgets": budgets,
                            "seed_span": (seeds[0], seeds[-1]) if seeds else None})
    return entries


def tab_confirm(entries: list[dict]) -> str:
    rule_budgets = {e["rule_budget"] for e in entries}
    need(len(rule_budgets) == 1, f"S3: the summary files use different decision budgets {sorted(rule_budgets)}")
    body = [" & & \\multicolumn{2}{c}{Coverage difference} & \\multicolumn{2}{c}{Risk $>\\alpha$} \\\\",
            "\\cmidrule(lr){3-4} \\cmidrule(lr){5-6}",
            "$B$ & Both & Mean & 95\\% $t$ interval & Fixed & Bonf. \\\\"]
    for e in entries:
        blk, c1 = e["blk"], e["blk"]["c1"]
        span = f", seeds {e['seed_span'][0]}--{e['seed_span'][1]}" if e["seed_span"] else ""
        body += ["\\midrule",
                 f"\\multicolumn{{6}}{{l}}{{\\textit{{{ds_label(e['tag'])}}} ({tex_tag(e['tag'])}{span})}} \\\\",
                 f"\\multicolumn{{6}}{{l}}{{Certified seeds: {c1['certified_seeds_fixed_sequence']}/{c1['n_seeds']} "
                 f"fixed sequence, {c1['certified_seeds_bonferroni']}/{c1['n_seeds']} Bonferroni}} \\\\",
                 "\\midrule"]
        for B in e["budgets"]:
            c2, c3 = blk["c2_by_budget"][str(B)], blk["c3_by_budget"][str(B)]
            if c2.get("status") == "computed":
                mean_c, ci_c = tx(c2["mean"], 4, signed=True), interval_text(c2["ci_low"], c2["ci_high"], 4)
            else:
                mean_c, ci_c = "--", "--"
            fs_, bf_ = c3["primary"], c3["bonferroni"]
            body.append(f"{B} & {c2['n']} & {mean_c} & {ci_c} & "
                        f"{fs_['test_risk_above_alpha']}/{fs_['deployed']} & "
                        f"{bf_['test_risk_above_alpha']}/{bf_['deployed']} \\\\")
    caption = ("Fixed-sequence versus Bonferroni testing on fresh seeds, by budget $B$ on mean "
               "calibration shots per instance. The fresh seeds are new splits and initializations of the same data. "
               "The last two columns count the "
               "deployments whose estimated test selective risk exceeds the target $\\alpha$.")
    notes = (
        "Both is the number of seeds with a deployed configuration under both procedures. Mean and the "
        "95\\% $t$ interval refer to the same-seed difference in test coverage (fixed sequence minus "
        "Bonferroni) over those seeds; a dash marks a budget whose interval is not computed (fewer than "
        "three paired seeds or zero spread). Risk $>\\alpha$ gives the number of deployments whose test "
        "selective risk exceeds the target $\\alpha$ out of the number of deployments, for fixed-sequence "
        "testing (Fixed) and Bonferroni testing (Bonf.). Certified seeds counts the seeds with at least one "
        "certified configuration.")
    return table_env("tab:confirm", caption, "r c c c c c", body, star=False, tabcolsep="2.6pt", notes=notes,
                     header_comment="sources: " + "; ".join(e["file"] for e in entries)
                                    + " (c1, c2_by_budget, c3_by_budget); tags "
                                    + ", ".join(e["tag"] for e in entries))


# ---- S4: trainable input scale ------------------------------------------------------------------
def parse_pair(s: str) -> tuple[str, str]:
    """'<tag>:<ref>' -> (tag, ref); refuses anything else (tags are file-name stems)."""
    parts = s.split(":")
    if len(parts) != 2 or not all(TAG_RE.fullmatch(p) for p in parts):
        raise AssetError(f"--tscale-pairs entries must look like <tag>:<ref> with letters, digits and "
                         f"underscores only (got '{s}')")
    return parts[0], parts[1]


def s4_model_stats(src: Sources, tag: str, seeds: list[int]) -> list[dict]:
    """Per-seed test accuracy, balanced accuracy, NLL and margin (|2 p1 - 1|) of the exact class probabilities."""
    rows = []
    for s in seeds:
        d = src.npz(tag, s)
        try:
            y = d["y_test"].astype(int)
            p = d["p_exact_test"]
        finally:
            d.close()
        pr = np.argmax(p, 1)
        rows.append({
            "seed": s, "y": y,
            "acc": float((pr == y).mean()),
            "bacc": float(0.5 * ((pr[y == 0] == 0).mean() + (pr[y == 1] == 1).mean())),
            "nll": float(-np.mean(np.log(np.clip(p[np.arange(len(y)), y], NLL_FLOOR, 1.0)))),
            "m": np.abs(2.0 * p[:, 1] - 1.0),
        })
    return rows


def e1_cov(r: dict, B) -> float | None:
    """Test coverage of the joint-grid Bonferroni deployment at budget B; None when nothing is deployed."""
    x = (r.get("by_budget") or {}).get(str(B))
    return x["test_cov"] if x is not None and x.get("policy") is not None else None


class S4Pair:
    def __init__(self, src: Sources, tag: str, ref: str) -> None:
        self.tag, self.ref = tag, ref
        e1 = {"t": src.json(f"cc_e1_joint_grid_{tag}.json"), "r": src.json(f"cc_e1_joint_grid_{ref}.json")}
        self.a2 = src.json(f"cc_a2_real_task_gain_{tag}.json")
        a2_ref = src.json(f"cc_a2_real_task_gain_{ref}.json")
        self.L = e1["t"]["config"].get("L_joint")
        seeds_t = sorted(int(r["seed"]) for r in e1["t"]["per_seed"])
        seeds_r = sorted(int(r["seed"]) for r in e1["r"]["per_seed"])
        need(seeds_t == seeds_r, f"S4 {tag}:{ref}: seed sets of the two E1 files differ")
        self.seeds = seeds_t
        self.n_seeds = len(seeds_t)
        need(self.a2["G1"]["reference_tag"] == ref,
             f"S4 {tag}: the A2 file names reference '{self.a2['G1']['reference_tag']}', not '{ref}'")
        st, sr = s4_model_stats(src, tag, self.seeds), s4_model_stats(src, ref, self.seeds)
        for x, y in zip(st, sr):
            need(np.array_equal(x["y"], y["y"]), f"S4 {tag}:{ref}: y_test differs at seed {x['seed']}")
        d_s = [x["bacc"] - y["bacc"] for x, y in zip(st, sr)]
        need(max(abs(d - self.a2["G1"]["d_s"][str(s)]) for d, s in zip(d_s, self.seeds)) < 1e-12,
             f"S4 {tag}:{ref}: balanced-accuracy differences differ from the A2 JSON")

        def model(rows: list[dict], a2: dict, lab: str) -> dict:
            m = np.concatenate([r["m"] for r in rows])
            out = {"acc": mean(r["acc"] for r in rows), "bacc": mean(r["bacc"] for r in rows),
                   "bacc_sd": sd(r["bacc"] for r in rows), "nll": mean(r["nll"] for r in rows),
                   "hi": float((m > MARGIN_HI).mean()), "lo": float((m < MARGIN_LO).mean()),
                   "n_margin": int(m.size)}
            need(close(out["hi"], a2["margin_shape_test_pooled"]["frac_gt_0.9"])
                 and close(out["lo"], a2["margin_shape_test_pooled"]["frac_lt_0.2"]),
                 f"S4 {lab}: margin shares differ from the A2 JSON")
            return out

        self.model_t, self.model_r = model(st, self.a2, tag), model(sr, a2_ref, ref)
        sh_r = {"hi": [float((r["m"] > MARGIN_HI).mean()) for r in sr],
                "lo": [float((r["m"] < MARGIN_LO).mean()) for r in sr]}
        sh_t = {"hi": [float((r["m"] > MARGIN_HI).mean()) for r in st],
                "lo": [float((r["m"] < MARGIN_LO).mean()) for r in st]}
        self.diff = {
            "acc": mean(x["acc"] - y["acc"] for x, y in zip(st, sr)),
            "bacc": mean(d_s),
            "nll": mean(x["nll"] - y["nll"] for x, y in zip(st, sr)),
            "hi": mean(a - b for a, b in zip(sh_t["hi"], sh_r["hi"])),
            "lo": mean(a - b for a, b in zip(sh_t["lo"], sh_r["lo"])),
        }
        self.diff_ci = {"bacc": t_interval(d_s),
                        "nll": t_interval([x["nll"] - y["nll"] for x, y in zip(st, sr)])}
        # joint-grid Bonferroni coverage by budget
        self.cov: dict[int, dict] = {}
        for B in BUDGETS:
            ct = {int(r["seed"]): e1_cov(r, B) for r in e1["t"]["per_seed"]}
            cr = {int(r["seed"]): e1_cov(r, B) for r in e1["r"]["per_seed"]}
            pd_ = paired_diff(ct, cr)
            own_t = mean(v for v in ct.values() if v is not None)
            own_r = mean(v for v in cr.values() if v is not None)
            for lab, tg, own, n_dep in ((tag, e1["t"], own_t, pd_["n_a"]), (ref, e1["r"], own_r, pd_["n_b"])):
                bs = budget_stats(tg["per_seed"], B, None)
                need(bs["deployed_seeds"] == n_dep and close(bs["mean_test_cov"], own),
                     f"S4 {lab}/B={B}: E1 coverage differs from the A1-style re-aggregation")
            self.cov[B] = {"mean_t": own_t, "n_t": pd_["n_a"], "mean_r": own_r, "n_r": pd_["n_b"], "paired": pd_}
        # P1 of the trainable-scale tag
        g = [float(r["g"]) for r in self.a2["per_seed"]]
        p1 = self.a2["P1"]
        need(close(mean(g), p1["mean_g"]) and sum(1 for x in g if x > 0) == p1["n_g_positive"],
             f"S4 {tag}: P1 re-aggregated from per_seed differs from the stored P1")
        need(p1["n_seeds"] == self.n_seeds, f"S4 {tag}: P1 seed count")
        self.p1 = p1
        self.g1 = {k: v for k, v in self.a2["G1"].items() if k != "d_s"}


def tab_tscale(pairs: list[S4Pair]) -> str:
    body: list[str] = []
    head_a = "Model & Test acc. & Test bal.\\ acc. & Test NLL & " \
             f"Margin $>{MARGIN_HI:g}$ & Margin $<{MARGIN_LO:g}$ \\\\"
    head_b = "Model & " + " & ".join(f"$B{{=}}{B}$" for B in BUDGETS) + " \\\\"
    for i, p in enumerate(pairs):
        if i:
            body.append("\\midrule")
        body += [f"\\multicolumn{{6}}{{l}}{{\\textit{{{ds_label(p.tag)}}} (reference {tex_tag(p.ref)}, "
                 f"trainable scale {tex_tag(p.tag)}, {p.n_seeds} seeds)}} \\\\",
                 "\\midrule", head_a, "\\midrule"]
        for name, m in (("Reference", p.model_r), ("Trainable scale", p.model_t)):
            body.append(f"{name} & {fx(m['acc'])} & {pm(m['bacc'], m['bacc_sd'], 3)} & {fx(m['nll'])} & "
                        f"{fx(m['hi'])} & {fx(m['lo'])} \\\\")
        d = p.diff
        body.append("Paired difference & " + " & ".join(tx(d[k], 3, signed=True)
                                                        for k in ("acc", "bacc", "nll", "hi", "lo")) + " \\\\")
        body += ["\\midrule",
                 "\\multicolumn{6}{l}{\\textit{Mean test coverage of the Bonferroni joint-grid deployment "
                 "(deployed seeds)}} \\\\",
                 "\\midrule", head_b, "\\midrule"]
        body.append("Reference & " + " & ".join(f"{fx(p.cov[B]['mean_r'])} ({p.cov[B]['n_r']})"
                                                for B in BUDGETS) + " \\\\")
        body.append("Trainable scale & " + " & ".join(f"{fx(p.cov[B]['mean_t'])} ({p.cov[B]['n_t']})"
                                                      for B in BUDGETS) + " \\\\")
        cells = []
        for B in BUDGETS:
            pd_ = p.cov[B]["paired"]
            cells.append(stack(f"{tx(pd_['mean'], 3, signed=True)} ({pd_['n']})",
                               interval_text(pd_["lo"], pd_["hi"], 3)))
        body.append("Paired difference & " + " & ".join(cells) + " \\\\")
    crit = []
    for p in pairs:
        crit.append(
            f"For the {ds_label(p.tag)} pair, the mean gain in coverage of the adaptive ladder over the best "
            "certified fixed budget at matched cost is "
            f"{tx(p.p1['mean_g'], 4, signed=True)}, and the gain is positive in {p.p1['n_g_positive']} of "
            f"{p.p1['n_seeds']} seeds.")
    l_txt = f" ($L{{=}}{pairs[0].L}$ configurations)" if pairs[0].L else ""
    notes = (
        "The first block gives the test accuracy (Test acc.), the test balanced accuracy (Test bal.\\ acc.; "
        "mean $\\pm$ sample standard deviation over seeds), and the test NLL of the "
        "exact class probabilities, averaged over seeds, and the shares of test instances with margin "
        f"$|2p_1-1|$ above {MARGIN_HI:g} and below {MARGIN_LO:g}, pooled over seeds ($p_1$ is the class-1 "
        f"probability). The second block gives the "
        f"mean test coverage of the configuration certified by Bonferroni testing over the joint grid{l_txt} "
        "and selected at the budget $B$ on mean calibration shots per instance, averaged over the seeds with a "
        "deployment "
        "(their number in parentheses). In the paired difference rows, the first block gives same-seed mean "
        "differences (trainable scale minus reference) and the second block gives the mean coverage "
        "difference over the seeds deployed under both models (their number in parentheses) with its "
        "two-sided 95\\% $t$ interval. " + " ".join(crit))
    return table_env("tab:tscale", "Reference model versus a model with trainable input scale: accuracy, "
                                   "negative log-likelihood (NLL), confidence, and certified coverage.",
                     "l c c c c c", body, star=True, tabcolsep="3pt", notes=notes,
                     header_comment="sources: results/instances/cc_<tag>_seed*.npz (p_exact_test, y_test), "
                                    "results/cc_e1_joint_grid_<tag>.json per_seed.by_budget, "
                                    "results/cc_a2_real_task_gain_<tag>.json (P1, G1, margin shares); pairs "
                                    + ", ".join(f"{p.tag}:{p.ref}" for p in pairs)
                                    + "; definitions as in scripts/90_spike/s4_coordinator_report.py")


# ---- numbers digest of the supplementary assets -----------------------------------------------
def s1_numbers(s1s: dict[str, S1], fig: dict) -> dict:
    out: dict = {"source": "results/cc_e2r_perseed_<tag>.json (per_h, per_seed)",
                 "figure": {k: v for k, v in fig.items() if k != "datasets"}, "datasets": {}}
    for key, s in s1s.items():
        d: dict = {"tag": s.tag, "n_seeds": s.n_seeds, "t_easy": s.t_easy, "t_hard": s.t_hard, "variants": {}}
        for v in s.variants:
            by_h = {}
            for k in s.h_keys:
                c = s.cell[(v, k)]
                by_h[k] = {kk: c[kk] for kk in (*S1.KEEP, "g_min", "g_max", "old_gain_abs", "old_gain_rel")}
            ks = s.h_keys
            best = max(ks, key=lambda k: s.cell[(v, k)]["mean_g"])
            npos_max = max(s.cell[(v, k)]["n_g_positive"] for k in ks)
            d["variants"][v] = {
                "by_h": by_h,
                "h_largest_mean_g": {"h": float(best), "mean_g": s.cell[(v, best)]["mean_g"],
                                     "ci95_t": s.cell[(v, best)]["ci95_t"],
                                     "median_g": s.cell[(v, best)]["median_g"],
                                     "n_g_positive": s.cell[(v, best)]["n_g_positive"]},
                "h_ci_above_0": [float(k) for k in ks if s.cell[(v, k)]["ci95_t"][0] > 0],
                "h_ci_below_0": [float(k) for k in ks if s.cell[(v, k)]["ci95_t"][1] < 0],
                "h_most_positive_seeds": {"n_g_positive": npos_max,
                                          "h": [float(k) for k in ks if s.cell[(v, k)]["n_g_positive"] == npos_max]},
                "n_h_mean_g_positive": sum(1 for k in ks if s.cell[(v, k)]["mean_g"] > 0),
                "n_h_with_uncertified_ladder_seeds": sum(1 for k in ks if s.cell[(v, k)]["n_ladder_certified"] < s.n_seeds),
            }
        out["datasets"][s.tag] = d
    return out


def s2_numbers(s2s: dict[str, S2], drift: S2Drift | None) -> dict:
    out: dict = {"source": "results/cc_s2_ladder_fs_<tag>.json (summary, paired, per_seed); "
                           "results/cc_s2_drift_fs_<cc_tag>.json (by_eps)", "datasets": {}}
    for key, s in s2s.items():
        d: dict = {"tag": s.tag, "n_seeds": s.n_seeds, "L": s.L, "delta": s.delta,
                   "level_fixed_sequence": s.cfg["level_fixed_sequence"], "level_bonferroni": s.cfg["level_bonferroni"],
                   "label": s.cfg["label"], "procedures": {}}
        for proc, _ in S2_PROCS:
            d["procedures"][proc] = {k: v for k, v in s.summ[proc].items() if k != "deployed_configs"}
        d["paired_fixed_sequence_minus_bonferroni"] = dict(
            s.paired, n_seeds_fixed_sequence_higher=s.n_higher, n_seeds_in_both=s.n_both)
        out["datasets"][s.tag] = d
    if drift is not None:
        by = {}
        for proc, _ in S2_PROCS:
            by[proc] = {k: {kk: vv for kk, vv in v.items() if kk != "rows"}
                        for k, v in drift.j["by_eps"][proc].items()}
        diff = {}
        for k in drift.j["by_eps"]["fixed_sequence"]:
            diff[k] = (drift.j["by_eps"]["fixed_sequence"][k]["mean_cov"]
                       - drift.j["by_eps"]["bonferroni"][k]["mean_cov"])
        out["drift"] = {"tag": drift.tag, "eps_grid": drift.j["config"]["eps_grid"], "by_eps": by,
                        "mean_cov_difference_fixed_sequence_minus_bonferroni": diff,
                        "total_violations": {p: sum(v["violations"] for v in drift.j["by_eps"][p].values())
                                             for p, _ in S2_PROCS}}
    return out


def s5_numbers(s5s: dict[str, S5]) -> dict:
    out: dict = {"source": "results/cc_s5_raw_classical_<tag>.json (summary, per_seed)", "datasets": {}}
    for key, s in s5s.items():
        rows = {k: {m: {"mean": v[m]["mean"], "sd": v[m]["sd"], "n": v[m]["n"]}
                    for m in ("test_acc", "test_bacc", "test_nll")} for k, v in s.summ.items()}
        out["datasets"][s.tag] = {
            "tag": s.tag, "n_seeds": s.n_seeds, "n_raw_features": s.n_raw, "n_pca_components": s.n_pca,
            "rows": rows, "per_seed_raw_minus_pca_test_bacc": s.raw_minus_pca,
            "vqc_minus_pca_logreg_test_bacc_of_means": s.summ["stored:vqc"]["test_bacc"]["mean"]
            - s.summ["stored:pca_logreg"]["test_bacc"]["mean"],
        }
    return out


def s3_numbers(entries: list[dict]) -> dict:
    out: dict = {"source": "confirmation summary files given by --confirm-summary", "tags": {}}
    for e in entries:
        blk = e["blk"]
        out["tags"][e["tag"]] = {
            "file": e["file"], "n_seeds": blk["n_seeds"], "seed_span": e["seed_span"],
            "rule_budget": e["rule_budget"], "c1": blk["c1"],
            "c2_by_budget": {str(B): {k: v for k, v in blk["c2_by_budget"][str(B)].items() if k != "seeds"}
                             for B in e["budgets"]},
            "c3_by_budget": {str(B): {p: {k: v for k, v in blk["c3_by_budget"][str(B)][p].items()}
                                      for p in ("primary", "bonferroni")} for B in e["budgets"]},
            "rule": blk["rule"]}
    return out


def s4_numbers(pairs: list[S4Pair]) -> dict:
    out: dict = {"source": "results/instances/cc_<tag>_seed*.npz, cc_e1_joint_grid_<tag>.json, "
                           "cc_a2_real_task_gain_<tag>.json (definitions of s4_coordinator_report.py)", "pairs": {}}
    for p in pairs:
        out["pairs"][f"{p.tag}:{p.ref}"] = {
            "tag": p.tag, "ref": p.ref, "n_seeds": p.n_seeds, "L_joint": p.L,
            "reference": p.model_r, "trainable_scale": p.model_t,
            "paired_difference": p.diff, "paired_difference_ci": p.diff_ci,
            "coverage_by_budget": {str(B): {
                "reference_mean": p.cov[B]["mean_r"], "reference_deployed": p.cov[B]["n_r"],
                "trainable_mean": p.cov[B]["mean_t"], "trainable_deployed": p.cov[B]["n_t"],
                "paired": {k: v for k, v in p.cov[B]["paired"].items() if k != "seeds"}} for B in BUDGETS},
            "P1": p.p1, "G1": p.g1}
    return out


# ---- driver of the supplementary assets --------------------------------------------------------
def build_supplements(src: Sources, out: Out, cc_tag: str, sb_tag: str, confirm_paths: list[str],
                      tscale_pairs: list[tuple[str, str]]) -> dict:
    """Write the S1, S2, S5 assets always and the S3, S4 assets when their inputs are given.

    Returns {"numbers": {...s1, s2, s5, s3, s4}, "manifest": {asset: status}}.
    """
    tags = {"cc": cc_tag, "sb": sb_tag}
    s1s = {k: S1(src, t) for k, t in tags.items()}
    s2s = {k: S2(src, t) for k, t in tags.items()}
    s5s = {k: S5(src, t) for k, t in tags.items()}
    drift = S2Drift(src, cc_tag)
    status: dict = {}

    out.text("tables/tab_hetero.tex", tab_hetero(s1s))
    status["tables/tab_hetero.tex"] = "written (S1, both variants of the JSON)"
    fig = fig_hetero_perseed(s1s, out)
    status["figures/fig_hetero_perseed.pdf"] = ("written (S1, original construction only; the label-resampling "
                                                "variant is in tables/tab_hetero.tex)")
    out.text("tables/tab_ladder.tex", tab_ladder(s2s))
    status["tables/tab_ladder.tex"] = "written (S2)"
    out.text("tables/tab_rawclassical.tex", tab_rawclassical(s5s))
    status["tables/tab_rawclassical.tex"] = "written (S5)"
    numbers = {"s1": s1_numbers(s1s, fig), "s2": s2_numbers(s2s, drift), "s5": s5_numbers(s5s)}

    if confirm_paths:
        entries = load_confirm(src, confirm_paths)
        out.text("tables/tab_confirm.tex", tab_confirm(entries))
        numbers["s3"] = s3_numbers(entries)
        status["tables/tab_confirm.tex"] = "written (S3, tags " + ", ".join(e["tag"] for e in entries) + ")"
    else:
        numbers["s3"] = {"status": "skipped: no --confirm-summary given"}
        status["tables/tab_confirm.tex"] = "skipped: no --confirm-summary given"

    if tscale_pairs:
        pairs = [S4Pair(src, t, r) for t, r in tscale_pairs]
        out.text("tables/tab_tscale.tex", tab_tscale(pairs))
        numbers["s4"] = s4_numbers(pairs)
        status["tables/tab_tscale.tex"] = ("written (S4, pairs " + ", ".join(f"{t}:{r}" for t, r in tscale_pairs)
                                           + ")")
    else:
        numbers["s4"] = {"status": "skipped: no --tscale-pairs given"}
        status["tables/tab_tscale.tex"] = "skipped: no --tscale-pairs given"
    return {"numbers": numbers, "manifest": status}


# ----------------------------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------------------------
def parse_b3(s: str) -> list[tuple[int, float]]:
    out = []
    for part in s.split(","):
        m, e = part.split(":")
        out.append((int(m), float(e)))
    return out


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cc-tag", default="q12", help="Credit card result tag (default q12)")
    ap.add_argument("--sb-tag", default="sb", help="Spambase single-wire reference tag (default sb)")
    ap.add_argument("--out", default=str(DEFAULT_OUT), help="output folder (the only place written)")
    ap.add_argument("--cert-budget", type=int, default=1024, help="budget used in tab_cert (default 1024)")
    ap.add_argument("--interv-tags", default=None,
                    help="comma list for tab_interventions, first = reference "
                         "(default: <sb-tag>,sb_par,sb12_par,sb_par_trn,sb_par_cap)")
    ap.add_argument("--noise-extra-tags", default="sb_par",
                    help="extra tags for tab_noise after cc and sb (default sb_par; '' for none)")
    ap.add_argument("--b3-show", default="256:0.10,256:0.20",
                    help="conformal (M:eps) cells shown in tab_baselines (default 256:0.10,256:0.20)")
    ap.add_argument("--confirm-summary", nargs="+", default=[], metavar="PATH",
                    help="S3: one or more cc_s3_confirm_summary_<tag>.json files for tab_confirm "
                         "(default: none, the table is skipped and the manifest records it)")
    ap.add_argument("--tscale-pairs", nargs="+", default=[], metavar="TAG:REF",
                    help="S4: <trainable-scale tag>:<reference tag> pairs for tab_tscale, for example "
                         "sb_ts:sb (default: none, the table is skipped and the manifest records it)")
    ap.add_argument("--compare-cw-file", default="cc_compare_cw.json",
                    help="results/ file of the base ladder deployments (default cc_compare_cw.json)")
    ap.add_argument("--a5-file", default="cc_a5_theory_checks.json",
                    help="results/ file of the A5 theory checks (default cc_a5_theory_checks.json)")
    ap.add_argument("--fwer-mc-file", default="cc_a1_fwer_mc.json",
                    help="results/ file of the dump-based FWER Monte Carlo (default cc_a1_fwer_mc.json)")
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    args.interv_tags = (args.interv_tags.split(",") if args.interv_tags else
                        [args.sb_tag, "sb_par", "sb12_par", "sb_par_trn", "sb_par_cap"])
    noise_extra = [t for t in args.noise_extra_tags.split(",") if t]
    b3_show = parse_b3(args.b3_show)
    tscale_pairs = [parse_pair(x) for x in args.tscale_pairs]

    out = Out(Path(args.out))
    src = Sources()

    tags = {"cc": args.cc_tag, "sb": args.sb_tag}
    a1s = {k: A1(src, t) for k, t in tags.items()}
    bases = {t: src.json(f"cc_{t}.json") for t in tags.values()}
    a4s = {t: src.json(f"cc_a4_baselines_{t}.json") for t in tags.values()}
    n_seeds = {a.tag: a.n_seeds for a in a1s.values()}
    a3s = {t: A3(src, t) for t in [args.cc_tag, args.sb_tag] + noise_extra}

    out.text("tables/tab_cert.tex", tab_cert({k: a for k, a in a1s.items()}, args.cert_budget))
    out.text("tables/tab_select.tex", tab_select(a1s))
    out.text("tables/tab_acc.tex", tab_acc(bases))
    out.text("tables/tab_baselines.tex", tab_baselines(a4s, n_seeds, b3_show))
    rows = intervention_rows(src, args.interv_tags)
    out.text("tables/tab_interventions.tex", tab_interventions(rows))
    out.text("tables/tab_noise.tex", tab_noise(list(a3s.values())))

    figs = {"hetero": fig_hetero(src, args.cc_tag, args.sb_tag, out),
            "drift": fig_drift(src, args.cc_tag, out),
            "noise": fig_noise(a3s[args.cc_tag], a3s[args.sb_tag], out)}

    numbers = collect_numbers(src, args, a1s, bases, a3s, a4s, figs)
    numbers["A2_intervention_table_rows"] = rows
    supp = build_supplements(src, out, args.cc_tag, args.sb_tag, args.confirm_summary, tscale_pairs)
    numbers.update(supp["numbers"])           # new top-level keys s1, s2, s5, s3, s4 (existing keys untouched)
    out.text("numbers.json", json.dumps(numbers, indent=1, ensure_ascii=False, default=float))

    manifest = {
        "script": SCRIPT_REL, "created": datetime.now().isoformat(timespec="seconds"),
        "argv": {k: v for k, v in vars(args).items()},
        "supplementary_assets": supp["manifest"],
        "inputs_sha256": dict(sorted(src.used.items())),
        "outputs_sha256": {p.relative_to(out.root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                           for p in out.written},
    }
    out.text("manifest.json", json.dumps(manifest, indent=1, ensure_ascii=False))
    print("written below", out.root)
    for p in out.written:
        print("  ", p.relative_to(out.root).as_posix(), p.stat().st_size, "bytes")
    print("inputs read:", len(src.used), "files")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except AssetError as e:
        print("ERROR:", e, file=sys.stderr)
        sys.exit(2)
