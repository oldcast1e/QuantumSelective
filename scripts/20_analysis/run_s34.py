# -*- coding: utf-8 -*-
"""Thin runner for S34 over the tags of plan v16 (registers the third dataset mg_ts, seeds 0-19).

Plan:  docs/03_protocols/06_audit_response_plan_v16.md section 0 item 5 (tags and seeds; registration through TAG_SEEDS by a
       runner, as run_s29_s31.py does) and section 3 (S34)
The runner computes nothing itself and edits no script. It
  1. refuses unless the plan file has the SHA-256 embedded below (the analysis script checks it again);
  2. adds mg_ts to the TAG_SEEDS / DATASET registries of cc_s34_prior_threshold;
  3. calls its main() once per tag, in the order given (--checks-only and --label are passed through).
At most 4 worker processes, one BLAS thread each.

Usage:  python scripts/20_analysis/run_s34.py --tags q12_ts,sb_ts,q12_ts_cf,sb_ts_cf,mg_ts [--workers 2] [--checks-only]
                                              [--label X]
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

PLAN_REL = "docs/03_protocols/06_audit_response_plan_v16.md"
PLAN_SHA256 = "c6e6656e95525ad95985266d388503c49fad023b8c30d2413d089e533ca21616"
THIRD_TAG = "mg_ts"
THIRD_SEEDS = list(range(20))
THIRD_DATASET = "mg"
MODULE = "cc_s34_prior_threshold"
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
    ap = argparse.ArgumentParser(description="S34 over the plan v16 tags (registers mg_ts)")
    ap.add_argument("--tags", default=",".join(ALL_TAGS), help="comma list of tags")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--checks-only", action="store_true")
    ap.add_argument("--label", default=None)
    ap.add_argument("--min-free-gb", default=None)
    ap.add_argument("--results-dir", default=None)
    ap.add_argument("--out-dir", default=None)
    a = ap.parse_args(argv)
    tags = [x for x in a.tags.split(",") if x]
    if any(t not in ALL_TAGS for t in tags):
        raise SystemExit(f"--tags must come from {ALL_TAGS}")
    if not 1 <= a.workers <= 4:
        raise SystemExit("REFUSED: 1 to 4 worker processes")
    h = sha256_file(ROOT / PLAN_REL)
    print(f"run_s34.py tags={tags} workers={a.workers} checks_only={a.checks_only} label={a.label}", flush=True)
    print(f"SHA-256 {PLAN_REL} {h}", flush=True)
    print(f"SHA-256 run_s34.py (this runner) {sha256_file(__file__)}", flush=True)
    if h != PLAN_SHA256:
        raise SystemExit(f"REFUSED: plan SHA-256 differs from the embedded {PLAN_SHA256}")
    t0 = time.time()
    mod = importlib.import_module(MODULE)
    register(mod)
    print(f"=== s34 ({MODULE}.py, SHA-256 {sha256_file(HERE / (MODULE + '.py'))})", flush=True)
    outs = {}
    for tag in tags:
        argv_t = ["--tag", tag, "--workers", str(a.workers)]
        if a.checks_only:
            argv_t.append("--checks-only")
        if a.label:
            argv_t += ["--label", a.label]
        if a.min_free_gb is not None:
            argv_t += ["--min-free-gb", str(a.min_free_gb)]
        if a.results_dir is not None:
            argv_t += ["--results-dir", a.results_dir]
        if a.out_dir is not None:
            argv_t += ["--out-dir", a.out_dir]
        print(f"--- s34 {tag}", flush=True)
        ts = time.time()
        outs[tag] = mod.main(argv_t)
        print(f"--- s34 {tag} done ({time.time() - ts:.1f}s)", flush=True)
    print(f"done ({time.time() - t0:.1f}s)", flush=True)
    return outs


if __name__ == "__main__":
    main()
