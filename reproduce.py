# -*- coding: utf-8 -*-
"""Regenerate the tables and figures of the paper from the stored result files.

Everything here is post-processing: the generator scripts read results/ and nothing in the repository is
changed. No quantum simulation and no training is run; the whole script takes about half a minute on the
authors' machine.

Usage (from the repository root):
  python reproduce.py                 main text and supplement, written to out/
  python reproduce.py --main-only     Tables II, III and Figs. 4, 5 only
  python reproduce.py --out <folder>  another output folder (it must not exist yet)

Some generators refuse to write inside the repository, so the run works in a temporary folder and moves
it to --out when every step has passed. The script stops at the first generator that fails, prints its
last lines and names the temporary folder that holds the logs.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SUB = "scripts/40_submission/"
FIG = "scripts/30_figures/"


def steps(out: Path, main_only: bool):
    assets, tables = out / "assets", out / "assets" / "tables"
    main, supp = out / "main", out / "supplement"
    s = [
        ("paper assets (supplement tables of the certification runs)",
         [SUB + "tnnls_make_assets.py", "--cc-tag", "q12_ts", "--sb-tag", "sb_ts", "--out", str(assets),
          "--interv-tags", "sb,sb_par,sb12_par,sb_par_trn,sb_par_cap,sb_ts",
          "--confirm-summary", "results/cc_s3_confirm_summary_final.json",
          "--tscale-pairs", "sb_ts:sb", "q12_ts:q12",
          "--compare-cw-file", "cc_compare_cw_ts.json", "--a5-file", "cc_a5_theory_checks_ts.json",
          "--fwer-mc-file", "cc_a1_fwer_mc_ts.json"]),
        ("nominal-level deployment table (input of the Table II check)",
         [SUB + "tnnls_tab_select_compact.py", "--out-dir", str(tables)]),
        ("Table II (main text, three budgets)",
         [SUB + "tnnls_tab_select_d3.py", "--tags", "q12_ts", "sb_ts", "mg_ts", "--main-budgets", "64", "256", "1024",
          "--out", str(main / "tab2_certified_deployment.tex")]),
        ("Table III (main text)",
         [SUB + "tnnls_tab_baselines_v2.py", "--out", str(main / "tab3_baselines.tex")]),
        ("Fig. 4 (main text)",
         [FIG + "tnnls_fig2_main.py", "--out", str(main / "fig4_results.pdf")]),
        ("Fig. 5 (main text)",
         [FIG + "tnnls_fig_equal_coverage.py", "--out", str(main / "fig5_equal_coverage.pdf"), "--preview", "none",
          "--dump", str(main / "fig5_equal_coverage_values.json")]),
    ]
    if main_only:
        return s
    s += [
        ("Table II with all five budgets (supplement)",
         [SUB + "tnnls_tab_select_d3.py", "--tags", "q12_ts", "sb_ts", "mg_ts", "--out", str(tables / "tab_select_d3.tex")]),
        ("gain-summary table (supplement)",
         [SUB + "tnnls_tab_gain_summary.py", "--third", "mg_ts", "--third-ctl", "mg_ctl", "--third-name", "MAGIC",
          "--out", str(tables / "tab_gain_summary.tex")]),
        ("supplement tables, analyses S6 to S16",
         [SUB + "tnnls_r2_supp_tables.py", "--out", str(supp)]),
        ("supplement tables, analyses S17 to S19",
         [SUB + "tnnls_supp_s17_s19_tables.py", "--out", str(supp)]),
        ("supplement tables, analyses S29 to S31",
         [SUB + "tnnls_supp_s29_s31_tables.py", "--out", str(supp)]),
        ("supplement tables, analyses S32 and S34",
         [SUB + "tnnls_supp_s32_s34_tables.py", "--out", str(supp)]),
        ("supplement tables, credit-card scale control",
         [SUB + "tnnls_supp_q12_ctl_table.py", "--out", str(supp)]),
        ("supplement tables, credit-card equal-parameter control",
         [SUB + "tnnls_supp_q12_ctl4_table.py", "--out", str(supp)]),
        ("supplement table, alternative ladder schedules (S37)",
         [SUB + "tnnls_supp_s37_schedule_table.py", "--out", str(tables)]),
        ("supplement figures, coverage against cost",
         [FIG + "tnnls_fig_r2_coverage_cost.py", "--out", str(supp)]),
        ("supplement figure, readout noise",
         [FIG + "tnnls_fig_noise_joint.py", "--out", str(supp / "fig_noise.pdf")]),
    ]
    return s


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="out", help="output folder, created by this script (default: out)")
    ap.add_argument("--main-only", action="store_true", help="only Tables II, III and Figs. 4, 5")
    a = ap.parse_args(argv)
    out = Path(a.out)
    if not out.is_absolute():
        out = ROOT / out
    if out.exists():
        raise SystemExit(f"REFUSED: {out} already exists; choose another --out or remove it")
    work = Path(tempfile.mkdtemp(prefix="qs_reproduce_"))      # outside the repository, see the docstring
    for sub in ("main", "supplement", "assets/tables", "logs"):
        (work / sub).mkdir(parents=True)
    env = dict(os.environ)
    env["AIMLAB_TNNLS_ASSET_DIR"] = str(work / "assets" / "tables")
    env["MPLBACKEND"] = "Agg"
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    todo = steps(work, a.main_only)
    t_all = time.time()
    for i, (label, cmd) in enumerate(todo, 1):
        t0 = time.time()
        r = subprocess.run([sys.executable] + cmd, cwd=ROOT, env=env, capture_output=True, text=True,
                           encoding="utf-8", errors="replace")
        with open(work / "logs" / f"{i:02d}_{Path(cmd[0]).stem}.log", "w", encoding="utf-8") as f:
            f.write("$ python " + " ".join(cmd) + "\n\n" + r.stdout + "\n" + r.stderr)
        state = "ok" if r.returncode == 0 else f"FAILED (exit {r.returncode})"
        print(f"[{i:2d}/{len(todo)}] {state:6s} {time.time() - t0:5.1f} s  {label}", flush=True)
        if r.returncode != 0:
            tail = (r.stderr or r.stdout).strip().splitlines()[-8:]
            print("\n".join("      " + x for x in tail))
            print(f"      outputs so far and logs: {work}")
            return 1
    n = sum(1 for p in work.rglob("*") if p.is_file() and p.parent.name != "logs")
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(work), str(out))
    print(f"done in {time.time() - t_all:.0f} s: {n} files below {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
