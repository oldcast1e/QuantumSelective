# -*- coding: utf-8 -*-
"""Thin runner for S32 and S33 over the tags of plan v16 (registers the third dataset mg_ts, seeds 0-19).

Plan:  docs/03_protocols/06_audit_response_plan_v16.md section 0 item 5 (tags and seeds; registration through TAG_SEEDS by a
       runner, as run_s29_s31.py does)
The runner computes nothing itself and edits no script. It
  1. refuses unless the plan file has the SHA-256 embedded below (each analysis script checks it again);
  2. adds mg_ts to the TAG_SEEDS / DATASET registries of the requested analysis scripts;
  3. calls each script's main() once per tag, in the order given (--checks-only and --label are passed through);
  4. with --write-logs (full runs only), copies the console output of each analysis to results/log_<analysis>.txt
     (log_s32_budget_certificate.txt, log_s33_procedures.txt; created exclusively, never overwritten) and prints the SHA-256
     of every output file written.
At most 4 worker processes, one BLAS thread each.

Usage:  python scripts/20_analysis/run_s32_s33.py --analyses s32,s33 --tags q12_ts,sb_ts,q12_ts_cf,sb_ts_cf,mg_ts
                                                  [--workers 2] [--checks-only] [--label X] [--write-logs]
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse  # noqa: E402
import datetime as _dt  # noqa: E402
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
MODULES = {"s32": "cc_s32_budget_certificate", "s33": "cc_s33_procedures"}
ALL_TAGS = ("q12_ts", "sb_ts", "q12_ts_cf", "sb_ts_cf", "mg_ts")


def sha256_file(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def register(mod) -> None:
    if THIRD_TAG not in mod.TAG_SEEDS:
        mod.TAG_SEEDS[THIRD_TAG] = list(THIRD_SEEDS)
    if THIRD_TAG not in mod.DATASET:
        mod.DATASET[THIRD_TAG] = THIRD_DATASET
    assert mod.TAG_SEEDS[THIRD_TAG] == THIRD_SEEDS


class _Tee:
    """Duplicates the console output into a log file opened exclusively."""

    def __init__(self, stream, fh):
        self.stream, self.fh = stream, fh

    def write(self, s):
        self.stream.write(s)
        self.fh.write(s)
        return len(s)

    def flush(self):
        self.stream.flush()
        self.fh.flush()


def main(argv=None):
    ap = argparse.ArgumentParser(description="S32, S33 over the plan v16 tags (registers mg_ts)")
    ap.add_argument("--analyses", default="s32,s33", help="comma list of s32, s33")
    ap.add_argument("--tags", default=",".join(ALL_TAGS), help="comma list of tags")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--checks-only", action="store_true")
    ap.add_argument("--label", default=None)
    ap.add_argument("--min-free-gb", default=None)
    ap.add_argument("--results-dir", default=None, help="passed through to the analysis scripts")
    ap.add_argument("--out-dir", default=None, help="passed through to the analysis scripts")
    ap.add_argument("--write-logs", action="store_true",
                    help="full runs only: results/log_<analysis>.txt per analysis (exclusive, never overwritten)")
    a = ap.parse_args(argv)
    analyses = [x for x in a.analyses.split(",") if x]
    tags = [x for x in a.tags.split(",") if x]
    if any(x not in MODULES for x in analyses) or any(t not in ALL_TAGS for t in tags):
        raise SystemExit(f"--analyses must come from {sorted(MODULES)} and --tags from {ALL_TAGS}")
    if not 1 <= a.workers <= 4:
        raise SystemExit("REFUSED: 1 to 4 worker processes")
    if a.write_logs and a.checks_only:
        raise SystemExit("REFUSED: --write-logs is for full runs (--checks-only writes nothing)")
    log_dir = Path(a.out_dir) if a.out_dir else ROOT / "results"
    log_paths = {name: log_dir / f"log_{MODULES[name][3:]}{'_' + a.label if a.label else ''}.txt" for name in analyses}
    if a.write_logs:
        for p in log_paths.values():
            if p.exists():
                raise SystemExit(f"REFUSED: log {p} already exists")
    h = sha256_file(ROOT / PLAN_REL)
    if h != PLAN_SHA256:
        raise SystemExit(f"REFUSED: plan SHA-256 {h} differs from the embedded {PLAN_SHA256}")
    t0 = time.time()
    written = []
    for name in analyses:
        fh = None
        old = sys.stdout
        if a.write_logs:
            log_paths[name].parent.mkdir(parents=True, exist_ok=True)
            fh = open(log_paths[name], "x", encoding="utf-8")
            sys.stdout = _Tee(old, fh)
        try:
            ta = time.time()
            print(f"run_s32_s33.py analyses={analyses} tags={tags} workers={a.workers} checks_only={a.checks_only} "
                  f"label={a.label} | {name} start {_dt.datetime.now().isoformat(timespec='seconds')}", flush=True)
            print(f"SHA-256 {PLAN_REL} {h}", flush=True)
            print(f"SHA-256 run_s32_s33.py (this runner) {sha256_file(__file__)}", flush=True)
            mod = importlib.import_module(MODULES[name])
            register(mod)
            print(f"=== {name} ({MODULES[name]}.py, SHA-256 {sha256_file(HERE / (MODULES[name] + '.py'))})", flush=True)
            for tag in tags:
                argv_t = ["--tag", tag, "--workers", str(a.workers)]
                if a.checks_only:
                    argv_t.append("--checks-only")
                if a.label:
                    argv_t += ["--label", a.label]
                if a.min_free_gb is not None:
                    argv_t += ["--min-free-gb", str(a.min_free_gb)]
                if a.results_dir:
                    argv_t += ["--results-dir", a.results_dir]
                if a.out_dir:
                    argv_t += ["--out-dir", a.out_dir]
                print(f"--- {name} {tag}", flush=True)
                mod.main(argv_t)
                if not a.checks_only:
                    od = Path(a.out_dir) if a.out_dir else mod.RESULTS
                    op = od / (f"{MODULES[name]}_{tag}" + (f"_{a.label}" if a.label else "") + ".json")
                    written.append(op)
                    print(f"SHA-256 {op.name} {sha256_file(op)}", flush=True)
            print(f"{name} done ({time.time() - ta:.1f}s, end {_dt.datetime.now().isoformat(timespec='seconds')})", flush=True)
        finally:
            sys.stdout = old
            if fh is not None:
                fh.close()
    print(f"done ({time.time() - t0:.1f}s)", flush=True)
    return written


if __name__ == "__main__":
    main()
