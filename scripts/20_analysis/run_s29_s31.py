# -*- coding: utf-8 -*-
"""Thin runner for S29, S30 and S31 over the tags of plan v15 (registers the third dataset mg_ts, seeds 0-19).

Plan:  docs/03_protocols/06_audit_response_plan_v15.md section 0 item 5 (tags and seeds; registration through TAG_SEEDS by a
       runner, as run_s26_s27_third.py does) and section 1 part (b) (the S23 tables are built once per process and shared by
       all tags)
The runner computes nothing itself and edits no script. It
  1. refuses unless the plan file has the SHA-256 embedded below (each analysis script checks it again);
  2. adds mg_ts to the TAG_SEEDS / DATASET registries of the requested analysis scripts;
  3. for S29, builds the S23 tables once (S23.build_tables) and injects them into every S29 call (each call compares the table
     digest with the stored S23 digest of its tag);
  4. calls each script's main() once per tag, in the order given (--checks-only and --label are passed through).
At most 4 worker processes, one BLAS thread each.

Usage:  python scripts/20_analysis/run_s29_s31.py --analyses s30 --tags q12_ts,sb_ts,q12_ts_cf,sb_ts_cf,mg_ts [--workers 2]
                                                  [--checks-only] [--label X]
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

PLAN_REL = "docs/03_protocols/06_audit_response_plan_v15.md"
PLAN_SHA256 = "e7df56e7a9242bbbd05deffc5569f7db2efdfa3bb765d5dcf399729e401cc4b3"
THIRD_TAG = "mg_ts"
THIRD_SEEDS = list(range(20))
THIRD_DATASET = "mg"
MODULES = {"s29": "cc_s29_round_charge", "s30": "cc_s30_stage_risk", "s31": "cc_s31_conformal_tuned"}
ALL_TAGS = ("q12_ts", "sb_ts", "q12_ts_cf", "sb_ts_cf", "mg_ts")


def sha256_file(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def register(mod) -> None:
    if THIRD_TAG not in mod.TAG_SEEDS:
        mod.TAG_SEEDS[THIRD_TAG] = list(THIRD_SEEDS)
    if THIRD_TAG not in mod.DATASET:
        mod.DATASET[THIRD_TAG] = THIRD_DATASET
    assert mod.TAG_SEEDS[THIRD_TAG] == THIRD_SEEDS


def main(argv=None):
    ap = argparse.ArgumentParser(description="S29, S30, S31 over the plan v15 tags (registers mg_ts)")
    ap.add_argument("--analyses", default="s30,s29,s31", help="comma list of s29, s30, s31")
    ap.add_argument("--tags", default=",".join(ALL_TAGS), help="comma list of tags")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--checks-only", action="store_true")
    ap.add_argument("--label", default=None)
    ap.add_argument("--min-free-gb", default=None)
    a = ap.parse_args(argv)
    analyses = [x for x in a.analyses.split(",") if x]
    tags = [x for x in a.tags.split(",") if x]
    if any(x not in MODULES for x in analyses) or any(t not in ALL_TAGS for t in tags):
        raise SystemExit(f"--analyses must come from {sorted(MODULES)} and --tags from {ALL_TAGS}")
    if not 1 <= a.workers <= 4:
        raise SystemExit("REFUSED: 1 to 4 worker processes")
    h = sha256_file(ROOT / PLAN_REL)
    print(f"run_s29_s31.py analyses={analyses} tags={tags} workers={a.workers} checks_only={a.checks_only} "
          f"label={a.label}", flush=True)
    print(f"SHA-256 {PLAN_REL} {h}", flush=True)
    print(f"SHA-256 run_s29_s31.py (this runner) {sha256_file(__file__)}", flush=True)
    if h != PLAN_SHA256:
        raise SystemExit(f"REFUSED: plan SHA-256 differs from the embedded {PLAN_SHA256}")
    t0 = time.time()
    for name in analyses:
        mod = importlib.import_module(MODULES[name])
        register(mod)
        print(f"=== {name} ({MODULES[name]}.py, SHA-256 {sha256_file(HERE / (MODULES[name] + '.py'))})", flush=True)
        tables = None
        if name == "s29":
            import cc_s23_sequential_baselines as S23
            tb = time.time()
            tables = S23.build_tables(a.workers, lambda m: print(m, flush=True))
            print(f"S23 tables built once for {len(tags)} tags ({time.time() - tb:.1f}s), digest "
                  f"{S23.table_digest(tables)}", flush=True)
        for tag in tags:
            argv_t = ["--tag", tag, "--workers", str(a.workers)]
            if a.checks_only:
                argv_t.append("--checks-only")
            if a.label:
                argv_t += ["--label", a.label]
            if a.min_free_gb is not None:
                argv_t += ["--min-free-gb", str(a.min_free_gb)]
            print(f"--- {name} {tag}", flush=True)
            if tables is not None:
                mod.main(argv_t, tables=tables)
            else:
                mod.main(argv_t)
    print(f"done ({time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
