# -*- coding: utf-8 -*-
"""Thin runner for S36 to S38 (plan v18): calls the main() of one analysis once per tag, in the order given, and stops at the
first failure.

Plan:  docs/03_protocols/06_audit_response_plan_v18.md section 1 (runner with --analysis {s36,s36fwer,s37,s38}, --tags, --workers,
       --checks-only) and section 6 (run order: S36 synthetic check -> five tags -> unit population, then S37, then S38)
The runner computes nothing itself and edits no script. It
  1. refuses unless the plan file has the SHA-256 embedded in cc_s36_fallback.py (each analysis script checks it again);
  2. imports cc_s36_fallback (s36), cc_s36_fwer_check (s36fwer), cc_s37_regime_map (s37) or cc_s38_calibration_budget (s38);
  3. calls its main([...]) once per tag, in order. For s36fwer the tag 'synthetic' runs --mode synthetic and a main tag runs
     --mode population --tag <tag>. A SystemExit or any other exception, or a return value other than None, 0 or a dict, stops
     the run before the next tag.
At most 4 worker processes, one BLAS thread each.

Usage:  python scripts/20_analysis/run_s36_s38.py --analysis s36fwer --tags synthetic
        python scripts/20_analysis/run_s36_s38.py --analysis s36 --tags q12_ts sb_ts mg_ts q12_ts_cf sb_ts_cf --workers 2
        python scripts/20_analysis/run_s36_s38.py --analysis s36fwer --tags sb_ts q12_ts mg_ts --workers 2
        python scripts/20_analysis/run_s36_s38.py --analysis s37 --tags q12_ts sb_ts mg_ts q12_ts_cf sb_ts_cf --workers 2
        python scripts/20_analysis/run_s36_s38.py --analysis s38 --tags q12_ts sb_ts mg_ts q12_ts_cf sb_ts_cf --workers 2
        [--checks-only] [--out-dir D] [--results-dir D] [--min-free-gb X]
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

PLAN_REL = "docs/03_protocols/06_audit_response_plan_v18.md"
MODULES = {"s36": "cc_s36_fallback", "s36fwer": "cc_s36_fwer_check", "s37": "cc_s37_regime_map",
           "s38": "cc_s38_calibration_budget"}
ALL_TAGS = ("q12_ts", "sb_ts", "mg_ts", "q12_ts_cf", "sb_ts_cf")
MAIN_TAGS = ("q12_ts", "sb_ts", "mg_ts")
ALLOWED = {"s36": ALL_TAGS, "s36fwer": ("synthetic",) + MAIN_TAGS, "s37": ALL_TAGS, "s38": ALL_TAGS}


def sha256_file(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def build_parser():
    ap = argparse.ArgumentParser(description="S36 to S38 runner: one analysis, several tags in order, stop at the first failure")
    ap.add_argument("--analysis", required=True, choices=sorted(MODULES))
    ap.add_argument("--tags", required=True, nargs="+", help="tags in run order (space or comma separated); s36fwer also "
                                                             "takes 'synthetic'")
    ap.add_argument("--workers", type=int, default=2, help="worker processes passed to the analysis (1 to 4)")
    ap.add_argument("--checks-only", action="store_true", help="passed to the analysis: checks only, nothing written")
    ap.add_argument("--out-dir", default=None, help="passed to the analysis (default: the analysis' own default)")
    ap.add_argument("--results-dir", default=None, help="passed to the analysis (default: the analysis' own default)")
    ap.add_argument("--min-free-gb", default=None, help="passed to the analysis (default: the analysis' own default)")
    return ap


def argv_for(analysis: str, tag: str, a) -> list:
    if analysis == "s36fwer":
        argv = ["--mode", "synthetic"] if tag == "synthetic" else ["--mode", "population", "--tag", tag]
    else:
        argv = ["--tag", tag]
    argv += ["--workers", str(a.workers)]
    for opt, val in (("--out-dir", a.out_dir), ("--results-dir", a.results_dir), ("--min-free-gb", a.min_free_gb)):
        if val is not None:
            argv += [opt, str(val)]
    if a.checks_only:
        argv.append("--checks-only")
    return argv


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    tags = [t for x in a.tags for t in x.split(",") if t]
    allowed = ALLOWED[a.analysis]
    if not tags or any(t not in allowed for t in tags):
        raise SystemExit(f"REFUSED: --tags for {a.analysis} must come from {allowed}, got {tags}")
    if len(set(tags)) != len(tags):
        raise SystemExit(f"REFUSED: a tag is repeated in {tags}")
    if not 1 <= a.workers <= 4:
        raise SystemExit("REFUSED: 1 to 4 worker processes")
    if a.analysis == "s36fwer" and "synthetic" in tags and tags[0] != "synthetic":
        raise SystemExit("REFUSED: the synthetic check comes before the unit population (plan section 6)")
    import cc_s36_fallback as S36
    h = sha256_file(ROOT / PLAN_REL)
    name = MODULES[a.analysis]
    print(f"run_s36_s38.py analysis={a.analysis} ({name}) tags={tags} workers={a.workers} checks_only={a.checks_only} "
          f"out_dir={a.out_dir}", flush=True)
    print(f"SHA-256 {PLAN_REL} {h}", flush=True)
    print(f"SHA-256 run_s36_s38.py (this runner) {sha256_file(__file__)}", flush=True)
    if h != S36.PLAN_SHA256:
        raise SystemExit(f"REFUSED: plan SHA-256 differs from the embedded {S36.PLAN_SHA256}")
    mod = importlib.import_module(name)
    print(f"=== {name} (SHA-256 {sha256_file(mod.__file__)})", flush=True)
    t0 = time.time()
    for i, tag in enumerate(tags):
        argv_t = argv_for(a.analysis, tag, a)
        print(f"--- {a.analysis} {tag} ({i + 1}/{len(tags)}): {name}.main({argv_t})", flush=True)
        ts = time.time()
        try:
            rc = mod.main(argv_t)
        except BaseException as e:
            print(f"STOPPED at {tag} ({type(e).__name__}: {e}); tags not run: {tags[i + 1:]}", flush=True)
            raise
        if not (rc is None or rc == 0 or isinstance(rc, dict)):
            raise SystemExit(f"STOPPED at {tag}: {name}.main returned {rc!r}; tags not run: {tags[i + 1:]}")
        print(f"--- {a.analysis} {tag} done ({time.time() - ts:.1f}s)", flush=True)
    print(f"done: {len(tags)} tags ({time.time() - t0:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
