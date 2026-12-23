# -*- coding: utf-8 -*-
"""Thin runner for S35 (plan v17): calls the main() of one S35 analysis once per tag, in the order given, and stops at the
first failure.

Plan:  docs/03_protocols/06_audit_response_plan_v17.md section 1 (new scripts: cc_s35_resplit.py, cc_s35_design_validity.py
       and this runner with --tags and --workers)
The runner computes nothing itself and edits no script. It
  1. refuses unless the plan file has the SHA-256 embedded below (each analysis script checks it again);
  2. imports cc_s35_resplit (--analysis resplit) or cc_s35_design_validity (--analysis design);
  3. calls its main(["--tag", <tag>, "--workers", N[, "--out-dir", D]]) once per tag, in order; a SystemExit or any other
     exception, or a return value other than 0 (or None), stops the run before the next tag.
At most 4 worker processes, one BLAS thread each.

Usage:  python scripts/20_analysis/run_s35.py --analysis resplit --tags q12_ts sb_ts mg_ts q12_ts_cf sb_ts_cf --workers 4
                                              [--out-dir D]
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse  # noqa: E402
import hashlib  # noqa: E402
import importlib  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))

PLAN_REL = "docs/03_protocols/06_audit_response_plan_v17.md"
PLAN_SHA256 = "d88054db3e48eaf125fe7657fc617a39647fe20c15646b1da41fa5b1686b855f"
MODULES = {"resplit": "cc_s35_resplit", "design": "cc_s35_design_validity"}
ALL_TAGS = ("q12_ts", "sb_ts", "mg_ts", "q12_ts_cf", "sb_ts_cf")


def sha256_file(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def build_parser():
    ap = argparse.ArgumentParser(description="S35 runner: one analysis, several tags in order, stop at the first failure")
    ap.add_argument("--analysis", required=True, choices=sorted(MODULES))
    ap.add_argument("--tags", required=True, nargs="+", help="tags in run order (space or comma separated)")
    ap.add_argument("--workers", type=int, default=2, help="worker processes passed to the analysis (1 to 4)")
    ap.add_argument("--out-dir", default=None, help="passed to the analysis (default: the analysis' own default)")
    return ap


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    tags = [t for x in a.tags for t in x.split(",") if t]
    if not tags or any(t not in ALL_TAGS for t in tags):
        raise SystemExit(f"REFUSED: --tags must come from {ALL_TAGS}, got {tags}")
    if len(set(tags)) != len(tags):
        raise SystemExit(f"REFUSED: a tag is repeated in {tags}")
    if not 1 <= a.workers <= 4:
        raise SystemExit("REFUSED: 1 to 4 worker processes")
    h = sha256_file(ROOT / PLAN_REL)
    name = MODULES[a.analysis]
    print(f"run_s35.py analysis={a.analysis} ({name}) tags={tags} workers={a.workers} out_dir={a.out_dir}", flush=True)
    print(f"SHA-256 {PLAN_REL} {h}", flush=True)
    print(f"SHA-256 run_s35.py (this runner) {sha256_file(__file__)}", flush=True)
    if h != PLAN_SHA256:
        raise SystemExit(f"REFUSED: plan SHA-256 differs from the embedded {PLAN_SHA256}")
    mod = importlib.import_module(name)
    mod_file = getattr(mod, "__file__", None)
    print(f"=== {name}" + (f" (SHA-256 {sha256_file(mod_file)})" if mod_file else ""), flush=True)
    t0 = time.time()
    for i, tag in enumerate(tags):
        argv_t = ["--tag", tag, "--workers", str(a.workers)]
        if a.out_dir is not None:
            argv_t += ["--out-dir", a.out_dir]
        print(f"--- {a.analysis} {tag} ({i + 1}/{len(tags)}): {name}.main({argv_t})", flush=True)
        ts = time.time()
        try:
            rc = mod.main(argv_t)
        except BaseException as e:
            print(f"STOPPED at {tag} ({type(e).__name__}: {e}); tags not run: {tags[i + 1:]}", flush=True)
            raise
        if rc not in (0, None):
            raise SystemExit(f"STOPPED at {tag}: {name}.main returned {rc!r}; tags not run: {tags[i + 1:]}")
        print(f"--- {a.analysis} {tag} done ({time.time() - ts:.1f}s)", flush=True)
    print(f"done: {len(tags)} tags ({time.time() - t0:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
