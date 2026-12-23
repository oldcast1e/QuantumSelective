# -*- coding: utf-8 -*-
"""Compare a re-run result file with the stored one (read only).

Every analysis script writes one JSON file. This tool walks two such files side by side and reports
whether the computed content is the same. Fields that describe the run and not the result are skipped:
time stamps, elapsed time, command line, file paths, library versions, and recorded SHA-256 values of
source files and notes (any key that contains "sha256").

Usage:
  python scripts/20_analysis/compare_stored_result.py <stored.json> <rerun.json> [--tol 0] [--show 20]

Exit code 0 when no value differs by more than --tol (default 0: exact equality), 1 otherwise.
"""
from __future__ import annotations

import argparse
import json
import math
import sys

SKIP_KEYS = {
    "provenance", "created", "created_utc", "started", "finished", "timestamp", "elapsed_sec", "elapsed_s",
    "elapsed", "runtime_sec", "wall_sec", "seconds", "command_line", "process_argv", "argv", "log", "log_file",
    "out_path", "out_dir", "results_dir", "path", "folder", "file", "files", "host", "platform", "python",
    "numpy", "torch", "versions", "threads", "workers", "label",
}


def walk(a, b, path, out, tol):
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b), key=str):
            if k in SKIP_KEYS or "sha256" in str(k).lower():
                out["skipped"] += 1
                continue
            if k not in a or k not in b:
                out["diffs"].append((f"{path}.{k}", "only in " + ("stored" if k in a else "rerun")))
                continue
            walk(a[k], b[k], f"{path}.{k}", out, tol)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out["diffs"].append((path, f"list length {len(a)} vs {len(b)}"))
            return
        for i, (x, y) in enumerate(zip(a, b)):
            walk(x, y, f"{path}[{i}]", out, tol)
    elif isinstance(a, bool) or isinstance(b, bool) or a is None or b is None or isinstance(a, str) or isinstance(b, str):
        out["leaves"] += 1
        if a != b:
            out["diffs"].append((path, f"{a!r} vs {b!r}"))
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)):
        out["leaves"] += 1
        out["numbers"] += 1
        if math.isnan(a) and math.isnan(b):
            return
        d = abs(a - b)
        out["max_abs_diff"] = max(out["max_abs_diff"], d)
        if d > tol:
            out["diffs"].append((path, f"{a!r} vs {b!r}"))
    else:
        out["leaves"] += 1
        out["diffs"].append((path, f"type {type(a).__name__} vs {type(b).__name__}"))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stored")
    ap.add_argument("rerun")
    ap.add_argument("--tol", type=float, default=0.0, help="largest absolute difference accepted for numbers")
    ap.add_argument("--show", type=int, default=20, help="how many differences to print")
    a = ap.parse_args(argv)
    with open(a.stored, encoding="utf-8") as f:
        x = json.load(f)
    with open(a.rerun, encoding="utf-8") as f:
        y = json.load(f)
    out = {"leaves": 0, "numbers": 0, "skipped": 0, "max_abs_diff": 0.0, "diffs": []}
    walk(x, y, "", out, a.tol)
    print(f"values compared: {out['leaves']} ({out['numbers']} numbers), run-description fields skipped: {out['skipped']}")
    print(f"largest absolute difference between numbers: {out['max_abs_diff']:.3g}")
    print(f"differences beyond the tolerance {a.tol:g}: {len(out['diffs'])}")
    for p, msg in out["diffs"][: a.show]:
        print(f"   {p}: {msg}")
    print("SAME" if not out["diffs"] else "DIFFERENT")
    return 0 if not out["diffs"] else 1


if __name__ == "__main__":
    sys.exit(main())
