# -*- coding: utf-8 -*-
"""LaTeX tables, text macros and number register for the analyses added in revision (supplement).

Reads the finished result files of the audit-response plan v11 (read-only) and writes, one file each,

  tab_r2_s8_main.tex, tab_r2_s8_fresh.tex            S8   fixed-sequence testing at lower family-wise levels
  tab_r2_s11_gain.tex, tab_r2_s11_ladder.tex         S11  finer fixed budgets and the matched budget
  tab_r2_s10_families.tex, tab_r2_s10_paired.tex     S10  validation-quantile ladder
  tab_r2_s13_i.tex, tab_r2_s13_ii.tex, tab_r2_s13_cells.tex   S12a/S13  scale controls, common targets
  tab_r2_s14_q12_ts.tex, tab_r2_s14_sb_ts.tex        S14  class-wise coverage and error rate
  tab_r2_s16_q12_ts.tex, tab_r2_s16_sb_ts.tex, tab_r2_s16_ref.tex,
  tab_r2_s16_cause_comp.tex, tab_r2_s16_cause_excess.tex     S16  readout noise under the main procedure
  r2_macros.tex                                      \\rv{<key>} macros for every printed number (used in the text)
  r2_numbers.json                                    every printed number with the JSON path it came from

No number is typed by hand: every figure in a table or in a text macro is read from a result file (or computed
from values read from one; such numbers are marked "derived" in r2_numbers.json together with their inputs).
The wording branches that the supplement text assumes are re-derived from the data and the run stops if a branch
differs from the one the text was written for.

Usage: python scripts/40_submission/tnnls_r2_supp_tables.py [--out DIR]
The default output folder is <publication>/supplement/r2_tables and can be set with QS_R2_SUPP_OUT.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]                                   # projects/QuantumSelective
RESULTS = ROOT / "results"
SCRIPT_REL = "scripts/40_submission/tnnls_r2_supp_tables.py"
DEFAULT_OUT = (ROOT.parents[1] / "publications" / "TNNLS_INIT_2027__Heonseong_Lee__Emily_Jimin_roh_"
               / "supplement" / "r2_tables")

MAIN_TAGS = ["q12_ts", "sb_ts"]
FRESH_TAGS = ["q12_ts_cf", "sb_ts_cf"]
ALL_TAGS = MAIN_TAGS + FRESH_TAGS
BUDGETS = [64, 128, 256, 512, 1024]
DELTA = 0.1


class Mismatch(RuntimeError):
    pass


def need(cond: bool, msg: str) -> None:
    if not cond:
        raise Mismatch("consistency check failed: " + msg)


# ----------------------------------------------------------------------------------------------
# number formatting and the register of printed numbers
# ----------------------------------------------------------------------------------------------
def fnum(x: float, nd: int, signed: bool = False) -> str:
    s = f"{abs(x):.{nd}f}"
    if signed:
        if x > 0:
            return "+" + s
        if x < 0:
            return "-" + s
        return s
    return ("-" if (x < 0 and float(s) != 0.0) else "") + s


def tex_table(p: str) -> str:
    if p and p[0] in "+-":
        return "$" + p + "$"
    return p


def tex_macro(p: str) -> str:
    if p and p[0] in "+-":
        return "\\ensuremath{" + p + "}"
    return p


def macro_name(key: str) -> str:
    return key.replace("_", "").replace(".", "p").replace("|", ":")


def jp(path) -> str:
    return "/" + "/".join(str(p) for p in path)


class Register:
    def __init__(self) -> None:
        self.files: dict[str, dict] = {}
        self.rows: dict[str, dict] = {}
        self.texts: dict[str, str] = {}
        self.table_src: dict[str, set] = {}
        self.cur: str | None = None

    # --- reading ---
    def load(self, name: str) -> dict:
        if name not in self.files:
            raw = (RESULTS / name).read_bytes()
            try:
                txt = raw.decode("utf-8")
            except UnicodeDecodeError:
                txt = raw.decode("cp949", errors="replace")
            self.files[name] = {"sha256": hashlib.sha256(raw).hexdigest(), "data": json.loads(txt)}
        return self.files[name]["data"]

    def at(self, name: str, path):
        d = self.load(name)
        for p in path:
            d = d[p]
        return d

    def begin(self, table: str) -> None:
        self.cur = table
        self.table_src.setdefault(table, set())

    # --- registering ---
    def _add(self, key, printed, value, source, path, kind, derivation=None, inputs=None):
        ent = self.rows.get(key)
        if ent is not None:
            need(ent["printed"] == printed and ent["json_path"] == path and ent["source"] == source,
                 f"key {key} registered twice with different content")
            if self.cur and self.cur not in ent["tables"]:
                ent["tables"].append(self.cur)
            return
        self.rows[key] = {"key": key, "tables": [self.cur] if self.cur else [], "printed": printed,
                          "value": value, "source": source, "json_path": path, "kind": kind}
        if derivation:
            self.rows[key]["derivation"] = derivation
            self.rows[key]["inputs"] = inputs or []

    def n(self, key, src, path, nd, signed=False) -> str:
        """A number read from a JSON file at `path`; returns its table TeX."""
        v = self.at(src, path)
        if self.cur:
            self.table_src[self.cur].add(src)
        if v is None:
            self._add(key, "--", None, src, jp(path), "json")
            return "--"
        p = fnum(float(v), nd, signed)
        self._add(key, p, float(v), src, jp(path), "json")
        return tex_table(p)

    def i(self, key, src, path) -> str:
        v = self.at(src, path)
        if self.cur:
            self.table_src[self.cur].add(src)
        p = str(int(v))
        self._add(key, p, int(v), src, jp(path), "json")
        return p

    def ci(self, key, src, path, nd, signed=False) -> str:
        lo = self.n(key + ":lo", src, tuple(path) + (0,), nd, signed)
        hi = self.n(key + ":hi", src, tuple(path) + (1,), nd, signed)
        return "[" + lo + ", " + hi + "]"

    def d(self, key, value, nd, derivation, inputs, signed=False, integer=False) -> str:
        """A derived number: `inputs` is a list of (file, json pointer) the value was computed from."""
        if self.cur:
            for f, _ in inputs:
                self.table_src[self.cur].add(f)
        if integer:
            p = f"{int(value):+d}" if signed else str(int(value))
        else:
            p = fnum(float(value), nd, signed)
        self._add(key, p, float(value), inputs[0][0] if inputs else None,
                  inputs[0][1] if inputs else None, "derived", derivation,
                  [{"file": f, "json_path": q} for f, q in inputs])
        return tex_table(p)

    def text(self, key: str, tex: str) -> None:
        self.texts[key] = tex

    def combo(self, key: str, mean_key: str, lo_key: str, hi_key: str) -> None:
        """Text macro `mean [lo, hi]` built from three registered numbers."""
        self.texts[key] = "%s [%s, %s]" % (self.macro_tex(mean_key), self.macro_tex(lo_key), self.macro_tex(hi_key))

    def printed(self, key: str) -> str:
        return self.rows[key]["printed"]

    def macro_tex(self, key: str) -> str:
        return tex_macro(self.rows[key]["printed"])

    def table_sources(self, table: str) -> list[str]:
        return sorted(self.table_src.get(table, ()))


def seed_range(seeds) -> str:
    s = sorted(seeds)
    need(s == list(range(s[0], s[-1] + 1)), "seeds are not contiguous")
    return f"{s[0]}--{s[-1]}"


def ds_name(tag: str) -> str:
    return "Credit card" if tag.startswith("q12") else "Spambase"


def tag_tex(tag: str) -> str:
    return tag.replace("_", "\\_")


def table_env(R: Register, name: str, label: str, caption: str, colspec: str, body: list[str],
              tabcolsep: str = "2pt", notes: str = "") -> str:
    srcs = ", ".join("results/" + s for s in R.table_sources(name))
    lines = [
        "% Auto-generated by " + SCRIPT_REL + "; edit the script, not this file.",
        "% sources: " + srcs,
        "\\begin{table*}[!t]",
        "\\centering",
        "\\caption{" + caption + "}",
        "\\label{" + label + "}",
        "\\footnotesize",
        "\\setlength{\\tabcolsep}{" + tabcolsep + "}",
        "\\begin{tabular}{" + colspec + "}",
        "\\toprule",
    ] + body + ["\\bottomrule", "\\end{tabular}"]
    if notes:
        lines += ["\\par\\vspace{3pt}", "\\begin{minipage}{0.97\\linewidth}\\raggedright\\footnotesize", notes,
                  "\\end{minipage}"]
    lines += ["\\end{table*}", ""]
    return "\n".join(lines)


# ----------------------------------------------------------------------------------------------
# S8: fixed-sequence testing at lower family-wise levels
# ----------------------------------------------------------------------------------------------
S8_PROCS = [
    ("fs_d18", "FS, $\\delta/18$ (main table)", 18, 1),
    ("fs_d36", "FS, $\\delta/36$\\,$^{\\dagger}$", 18, 2),
    ("fs_d54", "FS, $\\delta/54$\\,$^{\\ddagger}$", 18, 3),
    ("bonf_d360", "Bonferroni, $\\delta/360$ (baseline)", 360, 1),
    ("bonf_d1080", "Bonferroni, $\\delta/1080$", 360, 3),
    ("dev_d18", "Development order, $\\delta/18$", 18, 1),
    ("dev_d54", "Development order, $\\delta/54$", 18, 3),
]


def s8_table(R: Register, name: str, label: str, tags: list[str]) -> str:
    R.begin(name)
    files = {t: f"cc_s8_fs_levels_{t}.json" for t in tags}
    cfgs = {t: R.load(files[t])["config"] for t in tags}
    colspec = "l " + "c c c c l " * 2
    colspec = colspec.strip()
    body = []
    head1 = " & " + " & ".join(
        "\\multicolumn{5}{c}{%s, seeds %s}" % (ds_name(t), seed_range(cfgs[t]["seeds"])) for t in tags) + " \\\\"
    body.append(head1)
    body.append("\\cmidrule(lr){2-6} \\cmidrule(lr){7-11}")
    head2 = "$B$ & " + " & ".join(["Dep./pair & Cov. & Risk & $>\\alpha$ & Diff.\\ to Bonferroni $\\delta/360$"] * 2) + " \\\\"
    body.append(head2)
    body.append("\\midrule")
    for proc, plabel, nchain, kfam in S8_PROCS:
        # per-chain / per-configuration level and the implied family-wise level
        for t in tags:
            lvl = R.at(files[t], ("summary", "procedures", proc, "level"))
            need(abs(lvl * nchain * kfam - DELTA) < 1e-12,
                 f"{t} {proc}: level {lvl} x {nchain} is not delta/{kfam}")
        cert = []
        for t in tags:
            cert.append(R.i(f"s8:{t}:{proc}:cert", files[t], ("summary", "procedures", proc, "certified_seeds")))
        ncert = " and ".join(f"{c}\\,/\\,{len(cfgs[t]['seeds'])}" for c, t in zip(cert, tags))
        body.append("\\multicolumn{11}{l}{\\textit{%s}; certified seeds: %s (%s, %s)} \\\\" % (
            plabel, ncert, ds_name(tags[0]), ds_name(tags[1])))
        for B in BUDGETS:
            cells = [str(B)]
            for t in tags:
                f = files[t]
                bp = ("summary", "procedures", proc, "by_budget", str(B))
                dep = R.i(f"s8:{t}:{proc}:{B}:dep", f, bp + ("deployed_seeds",))
                cov = R.n(f"s8:{t}:{proc}:{B}:cov", f, bp + ("mean_test_cov",), 4)
                risk = R.n(f"s8:{t}:{proc}:{B}:risk", f, bp + ("mean_test_risk",), 4)
                above = R.i(f"s8:{t}:{proc}:{B}:above", f, bp + ("test_risk_above_alpha",))
                need(R.at(f, bp + ("test_risk_above_alpha",)) == R.at(f, bp + ("a1_held_false",)),
                     f"{t} {proc} {B}: above-target count differs from the A1 held flag")
                need(R.at(f, bp + ("test_risk_above_alpha",)) == len(R.at(f, bp + ("seeds_test_risk_above_alpha",))),
                     f"{t} {proc} {B}: seed list length")
                if proc == "bonf_d360":
                    cells += [dep, cov, risk, above, "reference"]
                else:
                    pp = ("summary", "paired_vs_bonf_d360", proc, str(B))
                    need(R.at(f, pp + ("status",)) == "computed", f"{t} {proc} {B}: paired status")
                    n = R.i(f"s8:{t}:{proc}:{B}:pairn", f, pp + ("n",))
                    m = R.n(f"s8:{t}:{proc}:{B}:dmean", f, pp + ("mean",), 4, True)
                    lo = R.n(f"s8:{t}:{proc}:{B}:dlo", f, pp + ("ci_low",), 4, True)
                    hi = R.n(f"s8:{t}:{proc}:{B}:dhi", f, pp + ("ci_high",), 4, True)
                    R.combo(f"s8:{t}:{proc}:{B}:diff", f"s8:{t}:{proc}:{B}:dmean", f"s8:{t}:{proc}:{B}:dlo",
                            f"s8:{t}:{proc}:{B}:dhi")
                    cells += [f"{dep}/{n}", cov, risk, above, f"{m} [{lo}, {hi}]"]
            body.append(" & ".join(cells) + " \\\\")
        if proc != S8_PROCS[-1][0]:
            body.append("\\midrule")
    cap = (
        "Fixed-sequence (FS) testing at lower family-wise levels, Bonferroni testing, and testing in a "
        "development-split order, on the joint grid ($L{=}360$, 18 chains), by budget $B$, for the %s seeds. "
        "The level of a procedure is the per-chain level for FS and development order and the per-configuration "
        "level for Bonferroni; the family-wise level is $\\delta$ for $\\delta/18$ and $\\delta/360$, $\\delta/2$ for "
        "$\\delta/36$, and $\\delta/3$ for $\\delta/54$ and $\\delta/1080$, with $\\delta=0.1$. "
        "$^{\\dagger}$Covers a choice between two of the three procedures. "
        "$^{\\ddagger}$The selection-covering level: it covers any choice among the three procedures by a union bound. "
        "Dep./pair: seeds with a deployed configuration and seeds deployed under both the row's procedure and the "
        "baseline. Cov.\\ and Risk: mean test coverage and mean test selective risk over the deployed seeds. "
        "$>\\alpha$: deployed seeds whose test risk exceeds their target $\\alpha$. Diff.: same-seed difference in "
        "test coverage to Bonferroni $\\delta/360$ (row minus baseline) over the seeds deployed under both, mean "
        "with its $95\\%%$ $t$ interval. The rows of $\\delta/18$ are the procedures of the main text." % (
            "main" if tags == MAIN_TAGS else "fresh"))
    return table_env(R, name, label, cap, colspec, body, tabcolsep="1.6pt")


# ----------------------------------------------------------------------------------------------
# S11: finer fixed budgets and the matched budget
# ----------------------------------------------------------------------------------------------
S11_GAINS = [("g5", "g5", "$g_5$"), ("g_fine", "gfine", "$g_{\\mathrm{fine}}$"), ("g_cal", "gcal", "$g_{\\mathrm{cal}}$"),
             ("g_match", "gmatch", "$g_{\\mathrm{match}}$")]


def s11_gain_table(R: Register) -> str:
    name = "tab_r2_s11_gain"
    R.begin(name)
    body = ["Gain & Mean & 95\\% $t$ interval & Positive seeds & Median & Min. & Max. \\\\", "\\midrule"]
    for ti, t in enumerate(ALL_TAGS):
        f = f"cc_s11_fine_fixed_{t}.json"
        cfg = R.load(f)["config"]
        n = R.i(f"s11:{t}:nseeds", f, ("summary", "n_seeds"))
        body.append("\\multicolumn{7}{l}{\\textit{%s, %s seeds %s}} \\\\" % (
            ds_name(t), "main" if t in MAIN_TAGS else "fresh", seed_range(cfg["seeds"])))
        for g, gk, glabel in S11_GAINS:
            gp = ("summary", "gain", g)
            m = R.n(f"s11:{t}:{gk}:mean", f, gp + ("mean",), 4, True)
            ci = R.ci(f"s11:{t}:{gk}", f, gp + ("ci95_t",), 4, True)
            npos = R.i(f"s11:{t}:{gk}:npos", f, gp + ("n_positive",))
            med = R.n(f"s11:{t}:{gk}:median", f, gp + ("median",), 4, True)
            mn = R.n(f"s11:{t}:{gk}:min", f, gp + ("min",), 4, True)
            mx = R.n(f"s11:{t}:{gk}:max", f, gp + ("max",), 4, True)
            R.combo(f"s11:{t}:{gk}:ci", f"s11:{t}:{gk}:mean", f"s11:{t}:{gk}:lo", f"s11:{t}:{gk}:hi")
            body.append(f"{glabel} & {m} & {ci} & {npos}/{n} & {med} & {mn} & {mx} \\\\")
        if ti < len(ALL_TAGS) - 1:
            body.append("\\midrule")
    cap = (
        "Gain of the certified ladder over the best certified fixed budget at matched cost, with the five fixed "
        "budgets of the main text and with finer fixed budgets, mean over seeds with its $95\\%$ $t$ interval, "
        "number of seeds with a positive gain, median, minimum, and maximum. For a seed, the gain is the test "
        "coverage of the ladder minus the largest test coverage among the certified fixed budgets in a pool "
        "(the ladder was certified in every seed). $g_5$: pool of the budgets $64,128,256,512,1024$ not above the "
        "mean test shots of the ladder (the gain of the main text). $g_{\\mathrm{fine}}$: the same rule with the nine "
        "budgets $64,96,128,192,256,384,512,768,1024$. $g_{\\mathrm{cal}}$: nine budgets not above the mean "
        "calibration shots $c_s$ of the deployed ladder configuration. $g_{\\mathrm{match}}$: the pool of "
        "$g_{\\mathrm{cal}}$ together with a fixed-budget family at $M^{*}_s=\\lfloor c_s\\rfloor$. The four added "
        "budgets and the matched budget $M^{*}_s$ are for comparison only and are not part of the joint grid of "
        "$360$ configurations; every family is certified separately ($84$ configurations, $\\delta/84$ within the "
        "family). The comparator is the pool member with the largest test coverage.")
    return table_env(R, name, "tab:r2_s11_gain", cap, "l c c c c c c", body, tabcolsep="3pt")


def s11_ladder_table(R: Register) -> str:
    name = "tab_r2_s11_ladder"
    R.begin(name)
    body = [
        " & & \\multicolumn{3}{c}{Ladder} & \\multicolumn{3}{c}{Comparator budget / mean test shots} & \\\\",
        "\\cmidrule(lr){3-5} \\cmidrule(lr){6-8}",
        "Seeds & Cert.\\ seeds & Test shots & Cal.\\ shots & Cov. & $g_{\\mathrm{fine}}$ & $g_{\\mathrm{cal}}$ & "
        "$g_{\\mathrm{match}}$ & Min.\\ cert.\\ seeds of a fixed family \\\\", "\\midrule"]
    for t in ALL_TAGS:
        f = f"cc_s11_fine_fixed_{t}.json"
        cfg = R.load(f)["config"]
        lad = ("summary", "ladder")
        n = R.i(f"s11:{t}:nladder", f, ("summary", "n_ladder_certified"))
        ts = R.n(f"s11:{t}:ladder:testshots", f, lad + ("mean_test_shots",), 1)
        cs = R.n(f"s11:{t}:ladder:calshots", f, lad + ("mean_cal_shots",), 1)
        cov = R.n(f"s11:{t}:ladder:cov", f, lad + ("mean_test_cov",), 4)
        rat = []
        for g, gk, _ in S11_GAINS[1:]:
            rat.append(R.n(f"s11:{t}:{gk}:ratio", f, ("summary", "comparators", g, "ratio_to_ladder_test_shots",
                                                       "mean"), 3))
        fam = R.at(f, ("summary", "fixed_certified_seeds"))
        mn = min(list(fam.values()) + [R.at(f, ("summary", "M_star_certified_seeds"))])
        mnc = R.d(f"s11:{t}:mincert", mn, 0, "minimum over the nine fixed budgets and the matched-budget family of "
                  "the number of certified seeds", [(f, "/summary/fixed_certified_seeds"),
                                                   (f, "/summary/M_star_certified_seeds")], integer=True)
        nseeds = len(cfg["seeds"])
        body.append(f"{ds_name(t)} ({seed_range(cfg['seeds'])}) & {n}/{nseeds} & {ts} & {cs} & {cov} & "
                    f"{rat[0]} & {rat[1]} & {rat[2]} & {mnc}/{nseeds} \\\\")
    cap = (
        "Ladder and comparator quantities behind Table~\\ref{tab:r2_s11_gain}: certified seeds of the ladder, "
        "mean test shots and mean calibration shots $c_s$ of the ladder, its mean test coverage, the mean over seeds "
        "of the comparator budget divided by the mean test shots of the ladder for each definition of the gain, and "
        "the smallest number of certified seeds over the nine fixed budgets and the matched-budget family.")
    return table_env(R, name, "tab:r2_s11_ladder", cap, "l c c c c c c c c", body, tabcolsep="3pt")


# ----------------------------------------------------------------------------------------------
# S10: validation-quantile ladder
# ----------------------------------------------------------------------------------------------
S10_FAMS = [("VQ", "vq", "Validation-quantile ladder"), ("CP4", "cp4", "CP ladder, same four stages"),
            ("CPM", "cpm", "CP ladder of the paper")]


def s10_families_table(R: Register) -> str:
    name = "tab_r2_s10_families"
    R.begin(name)
    body = ["Family & Cert. & Test coverage & Test shots & Risk & $>\\alpha$ & (i) & (ii) & (iii) \\\\", "\\midrule"]
    for ti, t in enumerate(ALL_TAGS):
        f = f"cc_s10_vq_ladder_{t}.json"
        cfg = R.load(f)["config"]
        body.append("\\multicolumn{9}{l}{\\textit{%s, %s seeds %s}} \\\\" % (
            ds_name(t), "main" if t in MAIN_TAGS else "fresh", seed_range(cfg["seeds"])))
        for fam, fk, flabel in S10_FAMS:
            fp = ("summary", "families", fam)
            nc = R.i(f"s10:{t}:{fk}:cert", f, fp + ("n_certified",))
            ns = R.i(f"s10:{t}:{fk}:nseeds", f, fp + ("n_seeds",))
            cm = R.n(f"s10:{t}:{fk}:cov", f, fp + ("test_cov_certified", "mean"), 4)
            cci = R.ci(f"s10:{t}:{fk}:cov", f, fp + ("test_cov_certified", "ci95_t"), 4)
            sm = R.n(f"s10:{t}:{fk}:shots", f, fp + ("test_shots_certified", "mean"), 1)
            sci = R.ci(f"s10:{t}:{fk}:shots", f, fp + ("test_shots_certified", "ci95_t"), 1)
            rk = R.n(f"s10:{t}:{fk}:risk", f, fp + ("test_risk_certified", "mean"), 4)
            ab = R.i(f"s10:{t}:{fk}:above", f, fp + ("deployments_risk_over_alpha",))
            need(R.at(f, fp + ("deployments_risk_over_alpha",)) == len(R.at(f, fp + ("seeds_risk_over_alpha",))),
                 f"{t} {fam}: above-target seed list")
            fi = R.n(f"s10:{t}:{fk}:fi", f, fp + ("faithfulness_seed_mean", "i", "mean"), 4)
            fii = R.n(f"s10:{t}:{fk}:fii", f, fp + ("faithfulness_seed_mean", "ii", "mean"), 4)
            fiii = R.n(f"s10:{t}:{fk}:fiii", f, fp + ("faithfulness_seed_mean", "iii", "mean"), 4)
            R.combo(f"s10:{t}:{fk}:covci", f"s10:{t}:{fk}:cov", f"s10:{t}:{fk}:cov:lo", f"s10:{t}:{fk}:cov:hi")
            R.combo(f"s10:{t}:{fk}:shotsci", f"s10:{t}:{fk}:shots", f"s10:{t}:{fk}:shots:lo",
                    f"s10:{t}:{fk}:shots:hi")
            body.append(f"{flabel} & {nc}/{ns} & {cm} {cci} & {sm} {sci} & {rk} & {ab} & {fi} & {fii} & {fiii} \\\\")
        if ti < len(ALL_TAGS) - 1:
            body.append("\\midrule")
    cap = (
        "Validation-quantile ladder and the Clopper--Pearson (CP) ladders on the same comparison grid ($28$ thresholds $\\times$ $3$ "
        "levels $=84$ configurations, $\\delta/84$ within each family; every family is certified separately), by "
        "dataset and seed set. The validation-quantile ladder is a variant defined for this comparison: it has no "
        "guarantee of Theorem~1 of the main text, its level, one of $0.90$, $0.95$, and $0.99$, is a per-stage quantile "
        "level pooled over development inputs and repetitions without a union bound over the stages and is paired "
        "with $\\delta_{\\mathrm{shot}}\\in\\{0.10,0.05,0.01\\}$ as a label only, and its margins are estimated from "
        "exact development-split probabilities, which a device does not provide. The CP ladder on the same four "
        "stages ($128$ to $1024$ shots) uses the level $\\delta_{\\mathrm{shot}}/4$ per stage; the CP ladder of the "
        "paper uses the stages $64$ to $1024$ and $\\delta_{\\mathrm{shot}}/5$. Cert.: certified seeds. Test "
        "coverage, test shots (mean shots per test input), and Risk: means over the certified seeds with $95\\%$ "
        "$t$ intervals for the first two. $>\\alpha$: seeds whose test risk exceeds their target. Among the accepted "
        "test inputs, with $p_1$ the exact class-1 probability of an input, (i) is the share whose infinite-shot "
        "margin satisfies $|2p_1-1|\\le\\lambda$ at the deployed threshold $\\lambda$, (ii) the share whose label "
        "differs from $\\mathbf{1}\\{p_1\\ge 1/2\\}$, and (iii) the "
        "share for which (i) or (ii) holds, each averaged over the seeds with an accepted input. "
        "The values belong to the comparison grid and are not part of the deployment certificate.")
    return table_env(R, name, "tab:r2_s10_families", cap, "l c c c c c c c c", body, tabcolsep="2.6pt")


def s10_paired_table(R: Register) -> str:
    name = "tab_r2_s10_paired"
    R.begin(name)
    body = [
        " & & \\multicolumn{2}{c}{Difference, VQ minus CP4} & \\multicolumn{3}{c}{Pareto (seeds)} \\\\",
        "\\cmidrule(lr){3-4} \\cmidrule(lr){5-7}",
        "Dataset, seeds & Both cert. & Test coverage & Test shots & VQ & CP4 & Neither \\\\", "\\midrule"]
    for t in ALL_TAGS:
        f = f"cc_s10_vq_ladder_{t}.json"
        cfg = R.load(f)["config"]
        pp = ("summary", "paired_VQ_minus_CP4")
        nb = R.i(f"s10:{t}:pair:nboth", f, pp + ("n_seeds_both_certified",))
        cm = R.n(f"s10:{t}:pair:covmean", f, pp + ("cov_diff", "mean"), 4, True)
        cci = R.ci(f"s10:{t}:pair:cov", f, pp + ("cov_diff", "ci95_t"), 4, True)
        sm = R.n(f"s10:{t}:pair:shmean", f, pp + ("shots_diff", "mean"), 1, True)
        sci = R.ci(f"s10:{t}:pair:sh", f, pp + ("shots_diff", "ci95_t"), 1, True)
        dv = R.i(f"s10:{t}:pair:domvq", f, pp + ("dominance_counts_both_certified", "VQ_dominates"))
        dc = R.i(f"s10:{t}:pair:domcp4", f, pp + ("dominance_counts_both_certified", "CP4_dominates"))
        dn = R.i(f"s10:{t}:pair:domnone", f, pp + ("dominance_counts_both_certified", "neither"))
        need(int(dv) + int(dc) + int(dn) == int(nb), f"{t}: dominance counts do not add up")
        # all seeds certified in both families, so the all-seed value with uncertified = 0 equals the paired value
        need(R.at(f, pp + ("cov_diff_all_seeds_uncertified_as_0", "mean")) == R.at(f, pp + ("cov_diff", "mean")),
             f"{t}: uncertified-as-0 difference differs from the paired difference")
        R.combo(f"s10:{t}:pair:covci", f"s10:{t}:pair:covmean", f"s10:{t}:pair:cov:lo", f"s10:{t}:pair:cov:hi")
        R.combo(f"s10:{t}:pair:shci", f"s10:{t}:pair:shmean", f"s10:{t}:pair:sh:lo", f"s10:{t}:pair:sh:hi")
        nseed = len(cfg["seeds"])
        body.append(f"{ds_name(t)}, {seed_range(cfg['seeds'])} & {nb}/{nseed} & {cm} {cci} & {sm} {sci} & "
                    f"{dv} & {dc} & {dn} \\\\")
    cap = (
        "Same-seed differences between the validation-quantile ladder (VQ) and the Clopper--Pearson ladder on the same four stages "
        "(CP4), over the seeds certified in both families (all seeds in every row, so the all-seed mean with an "
        "uncertified family counted as zero coverage equals the paired mean): test coverage and mean test shots, "
        "mean with its $95\\%$ $t$ interval. Pareto comparison: seeds in which VQ reaches at least the coverage of CP4 with at "
        "most its mean test shots and one of the two is strict (VQ), the reverse (CP4), and neither of the two.")
    return table_env(R, name, "tab:r2_s10_paired", cap, "l c c c c c c", body, tabcolsep="3pt")


# ----------------------------------------------------------------------------------------------
# S12a / S13: scale controls and common targets
# ----------------------------------------------------------------------------------------------
S13_PAIRS = [("sb", "sb_ts", "sb_vs_sb_ts"), ("q12", "q12_ts", "q12_vs_q12_ts"),
             ("sb_ctl", "sb_ts", "sb_ctl_vs_sb_ts"), ("sb_ctl4", "sb_ts", "sb_ctl4_vs_sb_ts")]
S13_TARGETS = [("first", "first model's $\\alpha$"), ("main", "main classifier's $\\alpha$"), ("own", "own $\\alpha$")]
S13_PROCS = [("fs_d18", "FS $\\delta/18$"), ("bonf_d360", "Bonf.\\ $\\delta/360$")]


def s13_dep(R, f, pname, target, proc, B):
    """Deployed seeds (first model, main classifier) under a target."""
    tf = "first" if target in ("first", "own") else "main"
    tm = "main" if target in ("main", "own") else "first"
    a = R.i(f"s13:{pname}:{target}:{proc}:{B}:depf", f,
            ("summary", "models", "first", tf, proc, "by_budget", str(B), "deployed_seeds"))
    b = R.i(f"s13:{pname}:{target}:{proc}:{B}:depm", f,
            ("summary", "models", "main", tm, proc, "by_budget", str(B), "deployed_seeds"))
    return a, b


def s13_i_table(R: Register) -> str:
    name = "tab_r2_s13_i"
    R.begin(name)
    body = [" & & " + " & ".join("\\multicolumn{2}{c}{Target: %s}" % tl for _, tl in S13_TARGETS) + " \\\\",
            "\\cmidrule(lr){3-4} \\cmidrule(lr){5-6} \\cmidrule(lr){7-8}",
            "Procedure & $B$ & Dep. & Value (i) & Dep. & Value (i) & Dep. & Value (i) \\\\", "\\midrule"]
    for k, (first, main, pname) in enumerate(S13_PAIRS):
        f = f"cc_s13_common_target_{pname}.json"
        cfg = R.load(f)["config"]
        ma = ("summary", "mean_alpha")
        a1 = R.n(f"s13:{pname}:alpha_first", f, ma + ("first",), 4)
        a2 = R.n(f"s13:{pname}:alpha_main", f, ma + ("main",), 4)
        body.append("\\multicolumn{8}{l}{\\textit{%s: %s (first model) and %s (main classifier); mean target %s "
                    "(first), %s (main)}} \\\\" % (ds_name(main), tag_tex(first), tag_tex(main), a1, a2))
        for proc, plabel in S13_PROCS:
            for j, B in enumerate(BUDGETS):
                cells = [plabel if j == 0 else "", str(B)]
                for target, _ in S13_TARGETS:
                    da, db = s13_dep(R, f, pname, target, proc, B)
                    pp = ("summary", "paired_main_minus_first", target, proc, str(B),
                          "i_all_seeds_zero_if_undeployed")
                    m = R.n(f"s13:{pname}:{target}:{proc}:{B}:i_mean", f, pp + ("mean",), 4, True)
                    ci = R.ci(f"s13:{pname}:{target}:{proc}:{B}:i", f, pp + ("ci95_t",), 4, True)
                    nn = R.at(f, pp + ("n",))
                    need(nn == len(cfg["seeds"]), f"{pname}: value (i) must use every seed")
                    R.combo(f"s13:{pname}:{target}:{proc}:{B}:ici", f"s13:{pname}:{target}:{proc}:{B}:i_mean",
                            f"s13:{pname}:{target}:{proc}:{B}:i:lo", f"s13:{pname}:{target}:{proc}:{B}:i:hi")
                    cells += [f"{da}/{db}", f"{m} {ci}"]
                body.append(" & ".join(cells) + " \\\\")
        if k < len(S13_PAIRS) - 1:
            body.append("\\midrule")
    cap = (
        "Common-target comparison of the main classifier with the first model of each pair (reference circuit, or "
        "control with the input scale fixed or with four layers), value (i): same-seed difference in test coverage "
        "(main classifier minus first model) over all seeds of the pair, where a model without a deployed "
        "configuration at that budget counts as zero coverage, mean with its $95\\%$ $t$ interval; the denominator is "
        "the number of seeds ($20$). Joint grid, FS (fixed-sequence testing, $\\delta/18$ per chain) and Bonferroni "
        "($\\delta/360$ per configuration); both models are certified at the same per-seed target $\\alpha$, which is "
        "that of the first model, that of the main classifier, or each model's own (the stored result of each model). "
        "Dep.: seeds with a deployed configuration, first model/main classifier. sb and q12: reference circuits with "
        "the input scale fixed at one; sb\\_ts and q12\\_ts: main classifiers with a trainable input scale; sb\\_ctl: "
        "Spambase control with the scale fixed ($72$ parameters); sb\\_ctl4: four-layer Spambase control ($96$ "
        "parameters). The classifiers of a pair share the test labels of every seed.")
    return table_env(R, name, "tab:r2_s13_i", cap, "l l c c c c c c", body, tabcolsep="2.2pt")


def s13_ii_table(R: Register) -> str:
    name = "tab_r2_s13_ii"
    R.begin(name)
    body = [" & & " + " & ".join("\\multicolumn{2}{c}{Target: %s}" % tl for _, tl in S13_TARGETS) + " \\\\",
            "\\cmidrule(lr){3-4} \\cmidrule(lr){5-6} \\cmidrule(lr){7-8}",
            "Procedure & $B$ & Value (ii) & $n$ & Value (ii) & $n$ & Value (ii) & $n$ \\\\", "\\midrule"]
    for k, (first, main, pname) in enumerate(S13_PAIRS):
        f = f"cc_s13_common_target_{pname}.json"
        body.append("\\multicolumn{8}{l}{\\textit{%s: %s and %s}} \\\\" % (ds_name(main), tag_tex(first), tag_tex(main)))
        for proc, plabel in S13_PROCS:
            for j, B in enumerate(BUDGETS):
                cells = [plabel if j == 0 else "", str(B)]
                for target, _ in S13_TARGETS:
                    pp = ("summary", "paired_main_minus_first", target, proc, str(B), "ii_both_deployed")
                    m = R.n(f"s13:{pname}:{target}:{proc}:{B}:ii_mean", f, pp + ("mean",), 4, True)
                    ci = R.ci(f"s13:{pname}:{target}:{proc}:{B}:ii", f, pp + ("ci95_t",), 4, True)
                    nn = R.i(f"s13:{pname}:{target}:{proc}:{B}:ii_n", f, pp + ("n",))
                    R.combo(f"s13:{pname}:{target}:{proc}:{B}:iici", f"s13:{pname}:{target}:{proc}:{B}:ii_mean",
                            f"s13:{pname}:{target}:{proc}:{B}:ii:lo", f"s13:{pname}:{target}:{proc}:{B}:ii:hi")
                    cells += [f"{m} {ci}", nn]
                body.append(" & ".join(cells) + " \\\\")
        if k < len(S13_PAIRS) - 1:
            body.append("\\midrule")
    cap = (
        "Common-target comparison, value (ii): the same difference in test coverage (main classifier minus first "
        "model) over the seeds in which both models have a deployed configuration at that budget, mean with its "
        "$95\\%$ $t$ interval, and the number $n$ of these seeds. Notation as in Table~\\ref{tab:r2_s13_i}.")
    return table_env(R, name, "tab:r2_s13_ii", cap, "l l c c c c c c", body, tabcolsep="2.2pt")


def s13_cells_table(R: Register) -> str:
    name = "tab_r2_s13_cells"
    R.begin(name)
    body = [" & & & & \\multicolumn{5}{c}{Deployed seeds at $B$} & \\multicolumn{3}{c}{$B{=}256$} \\\\",
            "\\cmidrule(lr){5-9} \\cmidrule(lr){10-12}",
            "Model & Target & Procedure & Cert. & 64 & 128 & 256 & 512 & 1024 & Cov.\\ (0 if undep.) & "
            "Cov.\\ (deployed) & $>\\alpha$ \\\\", "\\midrule"]
    for k, (first, main, pname) in enumerate(S13_PAIRS):
        f = f"cc_s13_common_target_{pname}.json"
        body.append("\\multicolumn{12}{l}{\\textit{%s: %s and %s}} \\\\" % (ds_name(main), tag_tex(first), tag_tex(main)))
        for model, mtag in (("first", first), ("main", main)):
            for target in ("first", "main"):
                tlabel = ("own" if (model == target) else ("first model's $\\alpha$" if target == "first"
                                                          else "main classifier's $\\alpha$"))
                for proc, plabel in S13_PROCS:
                    mp = ("summary", "models", model, target, proc)
                    cert = R.i(f"s13:{pname}:cells:{model}:{target}:{proc}:cert", f, mp + ("certified_seeds",))
                    deps = [R.i(f"s13:{pname}:cells:{model}:{target}:{proc}:{B}:dep", f,
                                mp + ("by_budget", str(B), "deployed_seeds")) for B in BUDGETS]
                    bp = mp + ("by_budget", "256")
                    c0 = R.n(f"s13:{pname}:cells:{model}:{target}:{proc}:cov0", f,
                             bp + ("mean_test_cov_zero_if_undeployed",), 4)
                    cd = R.n(f"s13:{pname}:cells:{model}:{target}:{proc}:covdep", f,
                             bp + ("mean_test_cov_deployed",), 4)
                    ab = R.i(f"s13:{pname}:cells:{model}:{target}:{proc}:above", f,
                             bp + ("test_risk_above_target",))
                    need(R.at(f, bp + ("test_risk_above_target",)) == R.at(f, bp + ("a1_held_false",)),
                         f"{pname}: above-target count differs from the A1 held flag")
                    body.append(" & ".join([tag_tex(mtag), tlabel, plabel, cert] + deps + [c0, cd, ab]) + " \\\\")
        if k < len(S13_PAIRS) - 1:
            body.append("\\midrule")
    cap = (
        "Deployments of every model of the four pairs at every target used in Table~\\ref{tab:r2_s13_i}, joint grid "
        "(Cert.: seeds with at least one certified configuration; deployed seeds at each budget $B$; at $B{=}256$ the "
        "mean test coverage with an undeployed seed counted as zero and over the deployed seeds only, and the number "
        "of deployed seeds whose test risk exceeds the target $\\alpha$). ``Own'' is the model at its own target "
        "(the stored result of the model). Notation as in Table~\\ref{tab:r2_s13_i}.")
    return table_env(R, name, "tab:r2_s13_cells", cap, "l l l c c c c c c c c c", body, tabcolsep="2pt")


# ----------------------------------------------------------------------------------------------
# S14: class-wise coverage and error rate
# ----------------------------------------------------------------------------------------------
def s14_table(R: Register, tag: str) -> str:
    name = f"tab_r2_s14_{tag}"
    R.begin(name)
    f = f"cc_s14_classwise_{tag}.json"
    cfg = R.load(f)["config"]
    pshare = R.n(f"s14:{tag}:posshare", f, ("summary", "positive_share_test", "mean"), 4)
    need(R.at(f, ("summary", "positive_share_test", "min")) == R.at(f, ("summary", "positive_share_test", "max")),
         f"{tag}: the positive share of the test split differs between seeds")
    body = [" & & \\multicolumn{2}{c}{Overall} & \\multicolumn{3}{c}{Class 1 (minority, positive)} & "
            "\\multicolumn{3}{c}{Class 0 (negative)} \\\\",
            "\\cmidrule(lr){3-4} \\cmidrule(lr){5-7} \\cmidrule(lr){8-10}",
            "$B$ & Dep. & Coverage & Selective risk & Coverage & Error rate & Accepted/errors & Coverage & "
            "Error rate & Accepted/errors \\\\", "\\midrule"]
    for B in (256, 1024):
        bp = ("summary", "by_budget", str(B))
        dep = R.i(f"s14:{tag}:{B}:dep", f, bp + ("deployed_seeds",))
        oc = R.n(f"s14:{tag}:{B}:ocov", f, bp + ("overall_coverage_mean",), 4)
        orisk = R.n(f"s14:{tag}:{B}:orisk", f, bp + ("overall_risk_mean",), 4)
        cells = [str(B), dep, oc, orisk]
        for c in ("1", "0"):
            cp = bp + ("class", c)
            cv = R.n(f"s14:{tag}:{B}:c{c}:cov", f, cp + ("coverage_mean",), 4)
            er = R.n(f"s14:{tag}:{B}:c{c}:err", f, cp + ("error_rate_accepted_mean",), 4)
            acc = R.i(f"s14:{tag}:{B}:c{c}:acc", f, cp + ("pooled_accepted",))
            ers = R.i(f"s14:{tag}:{B}:c{c}:errs", f, cp + ("pooled_errors_accepted",))
            need(R.at(f, cp + ("n_seeds_error_rate_defined",)) == R.at(f, bp + ("deployed_seeds",)),
                 f"{tag} {B} class {c}: error rate undefined in some seed")
            cells += [cv, er, f"{acc}/{ers}"]
        body.append(" & ".join(cells) + " \\\\")
    cap = (
        "Class-wise coverage and error rate of the main classifier on %s (%s seeds, fixed-sequence testing at the "
        "nominal level, $\\delta/18$ per chain, joint grid). For every deployed seed, the coverage of a class "
        "is the share of the test inputs of that class that are accepted, and the error rate is the share of the "
        "accepted inputs of that class whose predicted label is wrong; the table gives means over the deployed seeds "
        "(Dep.), next to the overall coverage and the overall selective risk. Accepted/errors: accepted inputs of the "
        "class and their errors summed over the seeds. Class 1 holds a share of %s of the test inputs in every seed. "
        "The certificate concerns the overall selective risk and gives no guarantee for either class." % (
            ds_name(tag), "main " + seed_range(cfg["seeds"]), pshare))
    return table_env(R, name, f"tab:r2_s14_{tag}", cap, "l c c c c c c c c c", body, tabcolsep="2.4pt")


# ----------------------------------------------------------------------------------------------
# S16: readout noise under the main procedure
# ----------------------------------------------------------------------------------------------
PROCS16 = [("fixed_sequence", "FS"), ("bonferroni", "BF")]
S16_REF_SETTING = "N2_mu0.02_0.1_k2.0"


def s16_label(name: str) -> str:
    if name == "N0":
        return "N0 (noiseless)"
    m = re.fullmatch(r"N1_mu([\d.]+)_([\d.]+)", name)
    if m:
        return "N1, $(%s,\\,%s)$" % m.groups()
    m = re.fullmatch(r"N2_mu([\d.]+)_([\d.]+)_k([\d.]+)", name)
    if m:
        return "N2, $(%s,\\,%s)$, $\\kappa{=}%s$" % m.groups()
    m = re.fullmatch(r"N3_mu([\d.]+)_([\d.]+)_c([\d.]+)", name)
    if m:
        return "N3, $(%s,\\,%s)$, $c_{\\mathrm{v}}{=}%s$" % m.groups()
    raise Mismatch("unknown setting " + name)


def s16_main_table(R: Register, tag: str) -> str:
    name = f"tab_r2_s16_{tag}"
    R.begin(name)
    f = f"cc_s16_noise_joint_{tag}.json"
    cfg = R.load(f)["config"]
    sm = ("summary",)
    wc = R.load(f)["wording_counts"]
    body = [
        " & \\multicolumn{4}{c}{Seeds above target (exceeding/deployed)} & \\multicolumn{4}{c}{Seeds above target "
        "minus N0} & \\multicolumn{2}{c}{FS minus BF, seeds} & \\multicolumn{2}{c}{FS minus BF, deployments} \\\\",
        "\\cmidrule(lr){2-5} \\cmidrule(lr){6-9} \\cmidrule(lr){10-11} \\cmidrule(lr){12-13}",
        "Setting & FS 256 & BF 256 & FS 1024 & BF 1024 & FS 256 & BF 256 & FS 1024 & BF 1024 & 256 & 1024 & 256 "
        "& 1024 \\\\", "\\midrule"]
    order = [("fixed_sequence", 256), ("bonferroni", 256), ("fixed_sequence", 1024), ("bonferroni", 1024)]
    for si, sname in enumerate(cfg["settings"]):
        cells = [s16_label(sname)]
        seeds = {}
        for proc, B in order:
            ep = ("summary", sname, proc, str(B))
            ns = R.i(f"s16:{tag}:{sname}:{proc}:{B}:seeds", f, ep + ("n_seeds_with_exceedance",))
            ed = R.i(f"s16:{tag}:{sname}:{proc}:{B}:exc", f, ep + ("exceed_deployments",))
            dp = R.i(f"s16:{tag}:{sname}:{proc}:{B}:dep", f, ep + ("deployed",))
            need(R.at(f, ep + ("runs",)) == 60 and R.at(f, ep + ("zero_acceptance_deployments",)) == 0,
                 f"{tag} {sname}: unexpected run count or zero-acceptance deployments")
            need(R.at(f, ep + ("exceed_deployments",)) == R.at(f, ep + ("not_held_A1_flag",)),
                 f"{tag} {sname}: exceedances differ from the A1 held flag")
            need(len(R.at(f, ep + ("seeds_with_exceedance",))) == R.at(f, ep + ("n_seeds_with_exceedance",)),
                 f"{tag} {sname}: seed list")
            seeds[(proc, B)] = (int(ns), int(ed))
            cells.append(f"{ns} ({ed}/{dp})")
        # differences to N0 (recomputed from the summary, checked against the stored counts)
        for proc, B in order:
            n0 = int(R.at(f, ("summary", "N0", proc, str(B), "n_seeds_with_exceedance")))
            diff = seeds[(proc, B)][0] - n0
            key = "fixed_sequence_seeds_minus_N0" if proc == "fixed_sequence" else "bonferroni_seeds_minus_N0"
            need(wc[sname][str(B)][key] == diff, f"{tag} {sname}: difference to N0 differs from the stored count")
            if sname == "N0":
                cells.append("--")
            else:
                cells.append(R.d(f"s16:{tag}:{sname}:{proc}:{B}:dn0", diff, 0,
                                 "seeds above target minus the value at N0 of the same procedure and budget",
                                 [(f, jp(("summary", sname, proc, str(B), "n_seeds_with_exceedance"))),
                                  (f, jp(("summary", "N0", proc, str(B), "n_seeds_with_exceedance")))],
                                 signed=True, integer=True))
        for B in (256, 1024):
            ds_ = seeds[("fixed_sequence", B)][0] - seeds[("bonferroni", B)][0]
            need(wc[sname][str(B)]["fs_minus_bonferroni_seeds"] == ds_, f"{tag} {sname}: FS-BF seeds")
            cells.append(R.d(f"s16:{tag}:{sname}:{B}:fsbf_seeds", ds_, 0, "FS seeds above target minus BF seeds "
                             "above target",
                             [(f, jp(("summary", sname, "fixed_sequence", str(B), "n_seeds_with_exceedance"))),
                              (f, jp(("summary", sname, "bonferroni", str(B), "n_seeds_with_exceedance")))],
                             signed=True, integer=True))
        for B in (256, 1024):
            dd = seeds[("fixed_sequence", B)][1] - seeds[("bonferroni", B)][1]
            need(wc[sname][str(B)]["fs_minus_bonferroni_deployments"] == dd, f"{tag} {sname}: FS-BF deployments")
            cells.append(R.d(f"s16:{tag}:{sname}:{B}:fsbf_dep", dd, 0, "FS exceeding deployments minus BF exceeding "
                             "deployments",
                             [(f, jp(("summary", sname, "fixed_sequence", str(B), "exceed_deployments"))),
                              (f, jp(("summary", sname, "bonferroni", str(B), "exceed_deployments")))],
                             signed=True, integer=True))
        body.append(" & ".join(cells) + " \\\\")
        if sname == "N0":
            body.append("\\midrule")
    cap = (
        "Readout noise on the joint grid at the nominal level ($L{=}360$) for the main classifier on %s: seeds (of "
        "$20$) with a deployed configuration whose test selective risk exceeds the per-seed target $\\alpha$, then, in "
        "parentheses, the number of exceeding deployments over the number of deployments, where a deployment is a "
        "(seed, repetition) pair with a certified configuration (three repetitions per seed, $60$ runs per setting; "
        "the repetitions redraw the shots and share the instances of a seed, so they are not independent). FS: "
        "fixed-sequence testing ($\\delta/18$ per chain), BF: Bonferroni ($\\delta/360$ per configuration), each at "
        "the budgets $B{=}256$ and $B{=}1024$. The error pair $(\\mu_{01},\\mu_{10})$ gives the probabilities of "
        "reading $0$ as $1$ and $1$ as $0$: N1 is stationary in the development, calibration, and test data; N2 is "
        "absent in development and calibration and scaled by $\\kappa$ in the test data; N3 is block-wise "
        "Beta-distributed with coefficient of variation $c_{\\mathrm{v}}$ in all three splits. N0 is the noiseless "
        "setting run with the same streams and procedures; the columns ``minus N0'' give the change in the number of "
        "seeds relative to N0 of the same procedure and budget, and the last four columns the difference between FS "
        "and BF in seeds and in exceeding deployments." % ds_name(tag))
    return table_env(R, name, f"tab:r2_s16_{tag}", cap, "l " + "c " * 12, body, tabcolsep="1.4pt")


def s16_ref_table(R: Register) -> str:
    name = "tab_r2_s16_ref"
    R.begin(name)
    body = [" & & & \\multicolumn{5}{c}{$B{=}256$} & \\multicolumn{5}{c}{$B{=}1024$} \\\\",
            "\\cmidrule(lr){4-8} \\cmidrule(lr){9-13}",
            "Circuit & Setting & Proc. & Dep. & Seeds & Dep.\\ above & Cov. & Risk & Dep. & Seeds & Dep.\\ above & "
            "Cov. & Risk \\\\", "\\midrule"]
    tags = [("q12_ts", "main"), ("q12", "reference"), ("sb_ts", "main"), ("sb", "reference")]
    for ti, (tag, role) in enumerate(tags):
        f = f"cc_s16_noise_joint_{tag}.json"
        for sname in ("N0", S16_REF_SETTING):
            for pi, (proc, plabel) in enumerate(PROCS16):
                cells = [f"{ds_name(tag)}, {role}" if (sname == "N0" and pi == 0) else "",
                         ("N0" if sname == "N0" else "N2, $(0.02,\\,0.1)$, $\\kappa{=}2$") if pi == 0 else "", plabel]
                for B in (256, 1024):
                    ep = ("summary", sname, proc, str(B))
                    dp = R.i(f"s16:{tag}:{sname}:{proc}:{B}:dep", f, ep + ("deployed",))
                    ns = R.i(f"s16:{tag}:{sname}:{proc}:{B}:seeds", f, ep + ("n_seeds_with_exceedance",))
                    ed = R.i(f"s16:{tag}:{sname}:{proc}:{B}:exc", f, ep + ("exceed_deployments",))
                    cv = R.n(f"s16:{tag}:{sname}:{proc}:{B}:cov", f, ep + ("mean_test_cov",), 4)
                    rk = R.n(f"s16:{tag}:{sname}:{proc}:{B}:risk", f, ep + ("mean_test_risk",), 4)
                    cells += [f"{dp}/{R.at(f, ep + ('runs',))}", ns, f"{ed}/{dp}", cv, rk]
                body.append(" & ".join(cells) + " \\\\")
        if ti < len(tags) - 1:
            body.append("\\midrule")
    cap = (
        "Main classifiers and reference circuits (input scale fixed at one) in the noiseless setting N0 and in the "
        "single setting N2 with error pair $(0.02,\\,0.1)$ and $\\kappa{=}2$, for both procedures (FS: "
        "fixed-sequence testing, BF: Bonferroni) and both budgets, joint grid, three repetitions per seed. Dep.: "
        "deployments over the $60$ (seed, repetition) runs; Seeds: seeds (of $20$) with a deployment whose test risk "
        "exceeds the target; Dep.\\ above: exceeding deployments over deployments; Cov.\\ and Risk: mean test "
        "coverage and mean test selective risk over the deployments. The comparison of main classifiers and "
        "reference circuits is confined to this setting.")
    return table_env(R, name, "tab:r2_s16_ref", cap, "l l l c c c c c c c c c c", body, tabcolsep="2pt")


S16_CAUSE_TAGS = [("q12_ts", "main"), ("sb_ts", "main"), ("q12", "reference"), ("sb", "reference")]


def s16_cause_rows(R: Register):
    """All cause-decomposition rows: (tag, role, setting, B, record)."""
    out = []
    for tag, role in S16_CAUSE_TAGS:
        f = f"cc_s16_noise_joint_{tag}.json"
        for sname in ("N0", S16_REF_SETTING):
            for B in (256, 1024):
                out.append((tag, role, sname, B, f))
    return out


def s16_cause_comp_table(R: Register) -> str:
    name = "tab_r2_s16_cause_comp"
    R.begin(name)
    body = [" & & & & & \\multicolumn{2}{c}{Cell F} & \\multicolumn{2}{c}{Cell L} & \\multicolumn{2}{c}{Cell H} \\\\",
            "\\cmidrule(lr){6-7} \\cmidrule(lr){8-9} \\cmidrule(lr){10-11}",
            "Circuit & Setting & $B$ & Runs & Accepted & Share & Error rate & Share & Error rate & Share & "
            "Error rate \\\\", "\\midrule"]
    prev = None
    for tag, role, sname, B, f in s16_cause_rows(R):
        if prev is not None and prev != tag:
            body.append("\\midrule")
        prev = tag
        cp = ("cause_decomposition", sname, str(B))
        runs = R.i(f"s16:{tag}:{sname}:{B}:cause:runs", f, cp + ("deployed_runs",))
        acc = R.i(f"s16:{tag}:{sname}:{B}:cause:accepted", f, cp + ("accepted_total",))
        cells = [f"{ds_name(tag)}, {role}", "N0" if sname == "N0" else "N2", str(B), runs, acc]
        for c in ("F", "L", "H"):
            sh = R.n(f"s16:{tag}:{sname}:{B}:cause:{c}:share", f, cp + ("cells", c, "share_of_accepted"), 4)
            er = R.n(f"s16:{tag}:{sname}:{B}:cause:{c}:err", f, cp + ("cells", c, "error_rate"), 4)
            cells += [sh, er]
        body.append(" & ".join(cells) + " \\\\")
    cap = (
        "Composition of the accepted test inputs by cell, for the deployments of fixed-sequence testing "
        "($\\delta/18$ per chain, joint grid) at the budgets $B{=}256$ and $B{=}1024$, over all deployed (seed, "
        "repetition) runs, in the noiseless setting N0 and in the setting N2 with error pair $(0.02,\\,0.1)$ and "
        "$\\kappa{=}2$. With $p_1$ the class-1 probability of an input without readout noise and $p_1'$ the same "
        "probability with readout noise, the accepted inputs are split into three disjoint cells: F, the noisy "
        "infinite-shot decision $\\mathbf{1}\\{p_1'\\ge 1/2\\}$ differs from the noiseless decision "
        "$\\mathbf{1}\\{p_1\\ge 1/2\\}$; L, not F and "
        "the noiseless margin $|2p_1-1|$ is below $0.2$; H, all other inputs. Share: fraction of the accepted inputs "
        "in the cell; Error rate: fraction of the accepted inputs in the cell whose predicted label is wrong (a dash "
        "marks an empty cell). Runs and accepted inputs are summed over seeds and repetitions.")
    return table_env(R, name, "tab:r2_s16_cause_comp", cap, "l l c c c c c c c c c", body, tabcolsep="2.4pt")


def s16_cause_excess_table(R: Register) -> str:
    name = "tab_r2_s16_cause_excess"
    R.begin(name)
    body = ["Circuit & Setting & $B$ & $e_F$ & $e_L$ & $e_H$ & $E$ & $e_F/E$ & $e_L/E$ & $e_H/E$ & "
            "Cells with $E>0$ and $e_c>E/2$ \\\\", "\\midrule"]
    prev = None
    for tag, role, sname, B, f in s16_cause_rows(R):
        if prev is not None and prev != tag:
            body.append("\\midrule")
        prev = tag
        cp = ("cause_decomposition", sname, str(B))
        es = {}
        cells = [f"{ds_name(tag)}, {role}", "N0" if sname == "N0" else "N2", str(B)]
        for c in ("F", "L", "H"):
            es[c] = float(R.at(f, cp + ("cells", c, "e")))
            cells.append(R.n(f"s16:{tag}:{sname}:{B}:cause:{c}:e", f, cp + ("cells", c, "e"), 1, True))
        E = float(R.at(f, cp + ("E",)))
        need(abs(E - sum(es.values())) < 1e-6 * max(1.0, abs(E)), f"{tag} {sname} {B}: E is not the sum of the cells")
        cells.append(R.n(f"s16:{tag}:{sname}:{B}:cause:E", f, cp + ("E",), 1, True))
        for c in ("F", "L", "H"):
            cells.append(R.n(f"s16:{tag}:{sname}:{B}:cause:{c}:eoverE", f, cp + ("cells", c, "e_over_E"), 3, True))
            need(abs(es[c] / E - float(R.at(f, cp + ("cells", c, "e_over_E")))) < 1e-9,
                 f"{tag} {sname} {B} {c}: e/E")
        over = [c for c in ("F", "L", "H") if (E > 0 and es[c] > E / 2)]
        key = f"s16:{tag}:{sname}:{B}:cause:over"
        txt = ", ".join(over) if over else ("none ($E\\le0$)" if E <= 0 else "none")
        R.d(key + ":n", len(over), 0, "number of cells with E>0 and e_c>E/2 (recomputed from e_c and E; the stored "
            "`branch` field is not used)", [(f, jp(cp + ("E",))), (f, jp(cp + ("cells",)))], integer=True)
        R.text(key, txt)
        cells.append(txt)
        body.append(" & ".join(cells) + " \\\\")
    cap = (
        "Excess contribution of the cells F, L, and H of Table~\\ref{tab:r2_s16_cause_comp}. For a cell $c$, "
        "$e_c=\\sum(k_c-\\alpha_s m_c)$, where $m_c$ is the number of accepted inputs in the cell, $k_c$ the number of "
        "errors among them, $\\alpha_s$ the target of the seed, and the sum runs over all deployed (seed, repetition) "
        "runs; $E=e_F+e_L+e_H$ is the total excess of errors over the target. A negative value of $E$ means that the "
        "pooled error count is below the pooled target. The ratios $e_c/E$ are not bounded by one when another cell "
        "has a negative contribution. The last column lists the cells with $E>0$ and $e_c>E/2$.")
    return table_env(R, name, "tab:r2_s16_cause_excess", cap, "l l c c c c c c c c l", body, tabcolsep="2.6pt")


# ----------------------------------------------------------------------------------------------
# derived numbers and wording branches used by the text
# ----------------------------------------------------------------------------------------------
def budgets_text(bs: list[int]) -> str:
    if not bs:
        return "no budget"
    if len(bs) == 1:
        return "$B{=}%d$" % bs[0]
    return "$B\\in\\{%s\\}$" % ",\\,".join(str(b) for b in bs)


def derive_s8(R: Register) -> None:
    R.begin("derived")
    for t in ALL_TAGS:
        f = f"cc_s8_fs_levels_{t}.json"
        wr = ("summary", "wording_rule")
        need(R.at(f, wr + ("a_holds",)) is True and R.at(f, wr + ("b_holds",)) is True,
             f"{t}: S8 wording rule is not the branch the supplement text assumes (both conditions hold)")
        for B in BUDGETS:
            need(R.at(f, ("summary", "paired_vs_bonf_d360", "fs_d54", str(B), "interval_side")) == "above",
                 f"{t}: S8 fs_d54 interval at B={B} is not above zero")
        # target-exceeding deployments at B=256, delta/3 run versus Bonferroni delta
        for proc in ("fs_d54", "bonf_d360"):
            R.i(f"s8:{t}:{proc}:256:above", f, ("summary", "procedures", proc, "by_budget", "256",
                                                 "test_risk_above_alpha"))
        # statements of the text: every seed certified and deployed under both procedures at B=256, and the mean
        # difference of Bonferroni at delta/1080 to Bonferroni at delta is negative at every budget
        n = len(R.at(f, ("config", "seeds")))
        for proc in ("fs_d54", "bonf_d360"):
            need(R.at(f, ("summary", "procedures", proc, "certified_seeds")) == n, f"{t} {proc}: not every seed certified")
            need(R.at(f, ("summary", "procedures", proc, "by_budget", "256", "deployed_seeds")) == n,
                 f"{t} {proc}: not every seed deployed at B=256")
        need(R.at(f, ("summary", "paired_vs_bonf_d360", "fs_d54", "256", "n")) == n, f"{t}: paired n at B=256")
        for B in BUDGETS:
            need(R.at(f, ("summary", "paired_vs_bonf_d360", "bonf_d1080", str(B), "mean")) < 0,
                 f"{t}: Bonferroni at delta/1080 is not below Bonferroni at delta at B={B}")


def derive_s11(R: Register) -> dict:
    R.begin("derived")
    branch = {}
    for t in ALL_TAGS:
        f = f"cc_s11_fine_fixed_{t}.json"
        # the side of each interval, recomputed from its bounds and compared with the stored label
        rec = []
        for g in ("g_fine", "g_cal", "g_match"):
            lo, hi = R.at(f, ("summary", "gain", g, "ci95_t"))
            rec.append("above" if lo > 0 else ("below" if hi < 0 else "contains_0"))
            need(rec[-1] == R.at(f, ("summary", "gain", g, "interval_side")),
                 f"{t} {g}: stored interval side differs from the recomputed one")
        if all(r == "above" for r in rec):
            branch[t] = 1
        elif any(r == "below" for r in rec):
            branch[t] = 3
        elif any(r == "contains_0" for r in rec):
            branch[t] = 2
        else:
            branch[t] = 0
    need(branch == {"q12_ts": 2, "sb_ts": 2, "q12_ts_cf": 1, "sb_ts_cf": 2},
         f"S11 branches differ from those the text assumes: {branch}")
    # the text says that all three intervals contain zero on the main seeds and on the fresh Spambase seeds, and lie
    # above zero for the fresh credit-card seeds
    for t, side in (("q12_ts", "contains_0"), ("sb_ts", "contains_0"), ("q12_ts_cf", "above"),
                    ("sb_ts_cf", "contains_0")):
        for g in ("g_fine", "g_cal", "g_match"):
            need(R.at(f"cc_s11_fine_fixed_{t}.json", ("summary", "gain", g, "interval_side")) == side,
                 f"S11 {t} {g}: interval side is not '{side}'")
    for t in ALL_TAGS:
        f = f"cc_s11_fine_fixed_{t}.json"
        n = len(R.at(f, ("config", "seeds")))
        need(R.at(f, ("summary", "n_ladder_certified")) == n, f"{t}: ladder not certified in every seed")
        need(all(v == n for v in R.at(f, ("summary", "fixed_certified_seeds")).values())
             and R.at(f, ("summary", "M_star_certified_seeds")) == n, f"{t}: a fixed-budget family is not certified "
             "in every seed")
    f = "cc_s11_fine_fixed_sb_ts.json"
    hi = R.at(f, ("summary", "gain", "g_match", "ci95_t", 1))
    R.d("s11:sb_ts:gmatch:hi_sci", hi * 1e5, 1, "upper end of the g_match interval, in units of 1e-5",
        [(f, "/summary/gain/g_match/ci95_t/1")])
    need(0 < hi < 5e-5, "g_match upper end of Spambase main seeds is expected to be a small positive number")
    return branch


def derive_s10(R: Register) -> None:
    R.begin("derived")
    for t in ALL_TAGS:
        f = f"cc_s10_vq_ladder_{t}.json"
        pp = ("summary", "paired_VQ_minus_CP4")
        clo, chi = R.at(f, pp + ("cov_diff", "ci95_t"))
        slo, shi = R.at(f, pp + ("shots_diff", "ci95_t"))
        need(clo < 0 < chi, f"{t}: S10 coverage-difference interval is expected to contain zero")
        need(shi < 0, f"{t}: S10 shot-difference interval is expected to lie below zero")
        need(R.at(f, ("summary", "wording_rule", "branch")).startswith("trade_off"), f"{t}: S10 branch")
        need(R.at(f, pp + ("dominance_counts_both_certified", "CP4_dominates")) == 0, f"{t}: CP4 dominance count")
        n = len(R.at(f, ("config", "seeds")))
        for fam, _fk, _lab in S10_FAMS:
            need(R.at(f, ("summary", "families", fam, "n_certified")) == n, f"{t} {fam}: not certified in every seed")
        # the text says: the validation-quantile ladder uses fewer mean test shots than the CP ladder on the same four
        # stages in every seed (both certified in every seed), and quotes the relative differences in percent
        recs = R.at(f, ("per_seed",))
        nf = sum(1 for ps in recs if ps["families"]["VQ"]["certified"] and ps["families"]["CP4"]["certified"]
                 and ps["families"]["VQ"]["test_shots"] < ps["families"]["CP4"]["test_shots"])
        need(nf == len(recs) == n, f"{t}: the validation-quantile ladder does not use fewer mean test shots than the "
             f"CP ladder on the same stages in every seed ({nf} of {n})")
        R.d(f"s10:{t}:nfewer", nf, 0, "seeds in which VQ has fewer mean test shots than CP4 (both certified)",
            [(f, "/per_seed")], integer=True)
        shp = ("summary", "families")
        vq = R.at(f, shp + ("VQ", "test_shots_certified", "mean"))
        cp4 = R.at(f, shp + ("CP4", "test_shots_certified", "mean"))
        cpm = R.at(f, shp + ("CPM", "test_shots_certified", "mean"))
        dmean = R.at(f, pp + ("shots_diff", "mean"))
        need(abs(dmean - (vq - cp4)) < 1e-9 * max(1.0, abs(cp4)), f"{t}: paired shot difference differs from the "
             "difference of the family means")
        ins = [(f, jp(shp + ("VQ", "test_shots_certified", "mean"))),
               (f, jp(shp + ("CP4", "test_shots_certified", "mean"))),
               (f, jp(pp + ("shots_diff", "mean")))]
        pct_cp4 = -dmean / cp4 * 100.0
        pct_cpm = (cpm - vq) / cpm * 100.0
        R.d(f"s10:{t}:pct_cp4", pct_cp4, 0, "(CP4 mean shots minus VQ mean shots) / CP4 mean shots, percent, integer",
            ins)
        R.d(f"s10:{t}:pct_cp4_d1", pct_cp4, 1, "same, one decimal", ins)
        ins2 = [(f, jp(shp + ("VQ", "test_shots_certified", "mean"))),
                (f, jp(shp + ("CPM", "test_shots_certified", "mean")))]
        R.d(f"s10:{t}:pct_cpm", pct_cpm, 0, "(CPM mean shots minus VQ mean shots) / CPM mean shots, percent, integer",
            ins2)
        R.d(f"s10:{t}:pct_cpm_d1", pct_cpm, 1, "same, one decimal", ins2)


def derive_s13(R: Register) -> None:
    R.begin("derived")
    for first, main, pname in S13_PAIRS:
        f = f"cc_s13_common_target_{pname}.json"
        zero = {}
        for target, _ in S13_TARGETS:
            for proc, _p in S13_PROCS:
                for val in ("i_all_seeds_zero_if_undeployed", "ii_both_deployed"):
                    zs = []
                    for B in BUDGETS:
                        lo, hi = R.at(f, ("summary", "paired_main_minus_first", target, proc, str(B), val, "ci95_t"))
                        if lo <= 0 <= hi:
                            zs.append(B)
                    zero[(target, proc, val)] = zs
                    key = f"s13:{pname}:{target}:{proc}:{val[:2] if val.startswith('ii') else 'i'}:zero"
                    R.text(key, budgets_text(zs))
        for target in ("first", "main"):
            need(zero[(target, "fs_d18", "i_all_seeds_zero_if_undeployed")] == [],
                 f"{pname}: an FS (i) interval contains zero on the common target {target}")
            for B in BUDGETS:
                lo = R.at(f, ("summary", "paired_main_minus_first", target, "fs_d18", str(B),
                              "i_all_seeds_zero_if_undeployed", "ci95_t", 0))
                need(lo > 0, f"{pname}: an FS (i) interval on the common target {target} is not above zero (B={B})")
        need(R.at(f, ("summary", "mean_alpha", "main")) < R.at(f, ("summary", "mean_alpha", "first")),
             f"{pname}: the mean target of the main classifier is not below that of the first model")
        # the stored wording rule must agree with the recomputation
        wr = R.at(f, ("summary", "wording_rule"))
        need(wr["first"]["interval_side"] == "above" and wr["main"]["interval_side"] == "above",
             f"{pname}: sentence cell is expected to lie above zero on both common targets")
        need(wr["own"]["budgets_whose_interval_contains_0"] == zero[("own", "fs_d18", "i_all_seeds_zero_if_undeployed")],
             f"{pname}: own-target zero-containing budgets differ from the stored list")
        expect_own = {"sb_vs_sb_ts": [], "q12_vs_q12_ts": [64, 128], "sb_ctl_vs_sb_ts": [],
                      "sb_ctl4_vs_sb_ts": [128, 512, 1024]}[pname]
        need(zero[("own", "fs_d18", "i_all_seeds_zero_if_undeployed")] == expect_own,
             f"{pname}: own-target zero-containing budgets are not those the text names")
    # number of intervals that contain zero, over all pairs, procedures, budgets and both values
    for target, _ in S13_TARGETS:
        cnt = tot = 0
        ins = []
        for first, main, pname in S13_PAIRS:
            f = f"cc_s13_common_target_{pname}.json"
            for proc, _p in S13_PROCS:
                for B in BUDGETS:
                    for val in ("i_all_seeds_zero_if_undeployed", "ii_both_deployed"):
                        lo, hi = R.at(f, ("summary", "paired_main_minus_first", target, proc, str(B), val, "ci95_t"))
                        cnt += int(lo <= 0 <= hi)
                        tot += 1
            ins.append((f, "/summary/paired_main_minus_first/%s" % target))
        R.d(f"s13:{target}:zerocount", cnt, 0, "number of 95% t intervals (values (i) and (ii), both procedures, "
            "five budgets, four pairs) that contain zero", ins, integer=True)
        R.d(f"s13:{target}:zerototal", tot, 0, "number of intervals counted", ins, integer=True)


def derive_s16(R: Register) -> None:
    R.begin("derived")
    for tag in ("q12_ts", "sb_ts"):
        f = f"cc_s16_noise_joint_{tag}.json"
        d = R.load(f)
        names = d["config"]["settings"]
        noisy = [n for n in names if n != "N0"]
        R.d(f"s16:{tag}:nnoisy", len(noisy), 0, "number of noisy settings (settings other than N0)",
            [(f, "/config/settings")], integer=True)
        for B in (256, 1024):
            for proc, pl in PROCS16:
                n0 = d["summary"]["N0"][proc][str(B)]["n_seeds_with_exceedance"]
                gt = [n for n in noisy if d["summary"][n][proc][str(B)]["n_seeds_with_exceedance"] > n0]
                lt = [n for n in noisy if d["summary"][n][proc][str(B)]["n_seeds_with_exceedance"] < n0]
                ins = [(f, jp(("summary", n, proc, str(B), "n_seeds_with_exceedance"))) for n in (["N0"] + noisy)]
                R.d(f"s16:{tag}:{pl}:{B}:ngtN0", len(gt), 0, f"settings with more seeds above target than N0 "
                    f"({pl}, B={B})", ins, integer=True)
                R.d(f"s16:{tag}:{pl}:{B}:nltN0", len(lt), 0, f"settings with fewer seeds above target than N0 "
                    f"({pl}, B={B})", ins, integer=True)
                R.text(f"s16:{tag}:{pl}:{B}:gtN0list", ", ".join(s16_label(n) for n in gt) if gt else "none")
            gtbf = [n for n in names if d["summary"][n]["fixed_sequence"][str(B)]["n_seeds_with_exceedance"]
                    > d["summary"][n]["bonferroni"][str(B)]["n_seeds_with_exceedance"]]
            ltbf = [n for n in names if d["summary"][n]["fixed_sequence"][str(B)]["n_seeds_with_exceedance"]
                    < d["summary"][n]["bonferroni"][str(B)]["n_seeds_with_exceedance"]]
            ins = [(f, jp(("summary", n, p, str(B), "n_seeds_with_exceedance"))) for n in names for p in
                   ("fixed_sequence", "bonferroni")]
            R.d(f"s16:{tag}:{B}:nFSgtBF", len(gtbf), 0, f"settings (of {len(names)}) in which FS has more seeds above "
                f"target than BF at B={B}", ins, integer=True)
            R.d(f"s16:{tag}:{B}:nFSltBF", len(ltbf), 0, f"settings in which FS has fewer seeds above target than BF "
                f"at B={B}", ins, integer=True)
            eqbf = [n for n in names if d["summary"][n]["fixed_sequence"][str(B)]["n_seeds_with_exceedance"]
                    == d["summary"][n]["bonferroni"][str(B)]["n_seeds_with_exceedance"]]
            R.text(f"s16:{tag}:{B}:FSeqBFlist", "; ".join(s16_label(n) for n in eqbf) if eqbf else "none")
            R.d(f"s16:{tag}:{B}:nFSeqBF", len(eqbf), 0, f"settings in which FS and BF have equal seeds above target "
                f"at B={B}", ins, integer=True)
        R.d(f"s16:{tag}:nsettings", len(names), 0, "number of settings including N0", [(f, "/config/settings")],
            integer=True)
        mx = max(d["summary"][n][p][str(B)]["n_seeds_with_exceedance"] for n in names for p, _ in PROCS16
                 for B in (256, 1024))
        R.d(f"s16:{tag}:maxseeds", mx, 0, "largest number of seeds above target over all settings, procedures, "
            "budgets", [(f, "/summary")], integer=True)
        # statements of the text: FS never has fewer seeds above target than BF; FS never has fewer than N0
        for B in (256, 1024):
            need(R.rows[f"s16:{tag}:{B}:nFSltBF"]["value"] == 0, f"{tag}: FS below BF in some setting at B={B}")
            need(R.rows[f"s16:{tag}:FS:{B}:nltN0"]["value"] == 0, f"{tag}: FS below N0 in some setting at B={B}")
    # credit card: the only cell with more seeds than N0 is FS at B=1024 in the reference setting
    need(R.rows["s16:q12_ts:FS:1024:ngtN0"]["value"] == 1 and R.rows["s16:q12_ts:FS:256:ngtN0"]["value"] == 0
         and R.rows["s16:q12_ts:BF:256:ngtN0"]["value"] == 0 and R.rows["s16:q12_ts:BF:1024:ngtN0"]["value"] == 0
         and R.rows["s16:q12_ts:maxseeds"]["value"] == 1, "S16 credit card: unexpected pattern of seeds above target")
    need(R.texts["s16:q12_ts:FS:1024:gtN0list"]
         == s16_label(S16_REF_SETTING), "S16 credit card: the cell is not the reference setting")
    # Spambase: N0 has two seeds above target under FS and one under Bonferroni at both budgets
    for B in (256, 1024):
        for proc, n0 in (("fixed_sequence", 2), ("bonferroni", 1)):
            need(R.at("cc_s16_noise_joint_sb_ts.json", ("summary", "N0", proc, str(B), "n_seeds_with_exceedance")) == n0,
                 f"S16 Spambase N0: seeds above target under {proc} at B={B} are not {n0}")
    # Spambase: the largest count of seeds above target occurs in the reference setting (FS, both budgets)
    for B in (256, 1024):
        need(R.at("cc_s16_noise_joint_sb_ts.json", ("summary", S16_REF_SETTING, "fixed_sequence", str(B),
                                                      "n_seeds_with_exceedance")) == R.rows["s16:sb_ts:maxseeds"]["value"],
             "S16 Spambase: the largest count is not the reference setting")
    # cause wording: the branches the supplement text assumes
    for tag in ("q12_ts", "sb_ts", "q12", "sb"):
        f = f"cc_s16_noise_joint_{tag}.json"
        for B in (256, 1024):
            cp = ("cause_decomposition", S16_REF_SETTING, str(B))
            E = R.at(f, cp + ("E",))
            es = {c: R.at(f, cp + ("cells", c, "e")) for c in "FLH"}
            over = [c for c in "FLH" if E > 0 and es[c] > E / 2]
            expect = {"q12_ts": [], "sb_ts": [], "q12": ["L"], "sb": ["F", "L"]}[tag]
            need(over == expect, f"S16 cause branch of {tag} B={B} is {over}, the text assumes {expect}")
            if tag in ("q12_ts", "sb_ts"):
                need(E <= 0, f"{tag} B={B}: E is expected to be non-positive")
            n0 = R.at(f, ("cause_decomposition", "N0", str(B), "E"))
            need(n0 <= 0, f"{tag} B={B}: E at N0 is expected to be non-positive")
            R.begin("derived")
    # reference circuit on the ladder-only grid (stored A3 result)
    for tag in ("sb", "q12"):
        f = f"cc_a3_readout_noise_{tag}.json"
        st = R.load(f)["settings"]
        main = S16_REF_SETTING
        viol = {n: v["summary"]["violations"] for n, v in st.items()}
        cert = {n: v["summary"]["n_certified"] for n, v in st.items()}
        others = [n for n in st if n not in ("N0", main) and viol[n] > 0]
        ins = [(f, jp(("settings", n, "summary", "violations"))) for n in st]
        R.d(f"a3:{tag}:main:viol", viol[main], 0, "violations at the reference setting (ladder-only grid, "
            "Bonferroni, ten repetitions)", [(f, jp(("settings", main, "summary", "violations")))], integer=True)
        R.d(f"a3:{tag}:main:cert", cert[main], 0, "deployments at the reference setting (ladder-only grid)",
            [(f, jp(("settings", main, "summary", "n_certified")))], integer=True)
        R.d(f"a3:{tag}:nother", len(others), 0, "settings other than N0 and the reference setting with at least one "
            "violation (ladder-only grid)", ins, integer=True)
        R.d(f"a3:{tag}:nsettings", len(st) - 1, 0, "noisy settings", ins, integer=True)
        R.d(f"a3:{tag}:n0viol", viol["N0"], 0, "violations at N0 (ladder-only grid)", ins, integer=True)


def write_macros(R: Register, path: Path) -> None:
    lines = ["% Auto-generated by " + SCRIPT_REL + "; edit the script, not this file.",
             "% \\rv{key} expands to a number printed by the generator; keys are listed in r2_numbers.json.",
             "\\providecommand{\\rv}[1]{\\ifcsname r2v:#1\\endcsname\\csname r2v:#1\\endcsname\\else"
             "\\PackageError{r2}{Undefined r2 key #1}{}\\fi}"]
    for key in sorted(R.rows):
        lines.append("\\expandafter\\gdef\\csname r2v:%s\\endcsname{%s}" % (macro_name(key), R.macro_tex(key)))
    for key in sorted(R.texts):
        lines.append("\\expandafter\\gdef\\csname r2v:%s\\endcsname{%s}" % (macro_name(key), R.texts[key]))
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8", newline="\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=os.environ.get("QS_R2_SUPP_OUT", str(DEFAULT_OUT)))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    R = Register()

    tables = {
        "tab_r2_s8_main": lambda: s8_table(R, "tab_r2_s8_main", "tab:r2_s8_main", MAIN_TAGS),
        "tab_r2_s8_fresh": lambda: s8_table(R, "tab_r2_s8_fresh", "tab:r2_s8_fresh", FRESH_TAGS),
        "tab_r2_s11_gain": lambda: s11_gain_table(R),
        "tab_r2_s11_ladder": lambda: s11_ladder_table(R),
        "tab_r2_s10_families": lambda: s10_families_table(R),
        "tab_r2_s10_paired": lambda: s10_paired_table(R),
        "tab_r2_s13_i": lambda: s13_i_table(R),
        "tab_r2_s13_ii": lambda: s13_ii_table(R),
        "tab_r2_s13_cells": lambda: s13_cells_table(R),
        "tab_r2_s14_q12_ts": lambda: s14_table(R, "q12_ts"),
        "tab_r2_s14_sb_ts": lambda: s14_table(R, "sb_ts"),
        "tab_r2_s16_q12_ts": lambda: s16_main_table(R, "q12_ts"),
        "tab_r2_s16_sb_ts": lambda: s16_main_table(R, "sb_ts"),
        "tab_r2_s16_ref": lambda: s16_ref_table(R),
        "tab_r2_s16_cause_comp": lambda: s16_cause_comp_table(R),
        "tab_r2_s16_cause_excess": lambda: s16_cause_excess_table(R),
    }
    content = {name: fn() for name, fn in tables.items()}
    derive_s8(R)
    branch11 = derive_s11(R)
    derive_s10(R)
    derive_s13(R)
    derive_s16(R)
    # the header comment lists the sources collected while the table was built; rebuild once the derived numbers
    # are registered would not change it, so the files are written as built.
    for name, txt in content.items():
        (out / (name + ".tex")).write_text(txt, encoding="utf-8", newline="\n")
    write_macros(R, out / "r2_macros.tex")
    src_hash = {n: v["sha256"] for n, v in sorted(R.files.items())}
    doc = {
        "script": SCRIPT_REL,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "note": "every number printed in a table or available through \\rv{key}; kind 'json' numbers are read from "
                "the result file at json_path (JSON pointer), kind 'derived' numbers are computed from the listed "
                "inputs",
        "wording_branches_assumed_by_text": {"S11": branch11},
        "source_sha256": src_hash,
        "numbers": [R.rows[k] for k in sorted(R.rows)],
        "text_macros": dict(sorted(R.texts.items())),
    }
    (out / "r2_numbers.json").write_text(json.dumps(doc, indent=1, ensure_ascii=False), encoding="utf-8",
                                        newline="\n")
    print(f"wrote {len(content)} tables, {len(R.rows)} numbers, {len(R.texts)} text macros to {out}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Mismatch as e:
        print("STOP:", e, file=sys.stderr)
        sys.exit(2)
