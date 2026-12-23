# -*- coding: utf-8 -*-
"""S28 analysis wrapper for the pair (q12_ctl4, q12_ts): equal-parameter control vs main model on Credit Card.

Plan: docs/03_protocols/06_audit_response_plan_v14c.md section 4 ("analysis" item; audit docs/05_review/26_fable_audit_plan_v14c.md
trap 19 and 20), in the order of plan v12 section 2.3 (E1, then A1 with its own log, then S13).

This file has no computation code. It does three things, once, in this order:

  0. pre-checks (nothing is run if one fails; every problem is listed):
       * no results/_pieces/cc_q12_ctl4_seed*.lock and no *.npz.part: a training process may still run or was killed;
       * exactly the 20 dumps results/instances/cc_q12_ctl4_seed0.npz ... seed19.npz and no other cc_q12_ctl4_seed* file
         (cc_e1_joint_grid.py and cc_a1_fixed_sequence.py read sorted(glob)[:20] and do not count the seeds);
       * the reference tag q12_ts is complete (its 20 dumps and results/cc_a1_fixed_sequence_q12_ts.json, which S13 needs);
       * none of the outputs exists: cc_e1_joint_grid_q12_ctl4.json (E1 would overwrite it), cc_a1_fixed_sequence_q12_ctl4.json,
         log_a1_fixed_sequence_q12_ctl4.txt, cc_s13_common_target_q12_ctl4_vs_q12_ts.json;
       * the SHA-256 of cc_s13_common_target.py starts with fcfde9b8e330cb4f (the value stored in the stored S13 results).
  1. `cc_e1_joint_grid.py --tag q12_ctl4`, then
     `cc_a1_fixed_sequence.py --mode main --tag q12_ctl4 --log results/log_a1_fixed_sequence_q12_ctl4.txt`
     (each in its own process; A1 checks its Bonferroni rows against the E1 output of the same tag).
  2. cc_s13_common_target is imported (its file is never edited), ("q12_ctl4", "q12_ts") is appended to its PAIRS and its
     PLAN label is set in this process only, and its main(["--pair", "q12_ctl4", "q12_ts"]) is called.

Main value (read from the S13 output, field summary.wording_rule): fixed-sequence test at nominal level delta/18, B = 256,
coverage difference (i) at the own target (main model minus control, undeployed seeds count 0).

Usage:
  python scripts/20_analysis/cc_s28_q12_ctl4.py            run the analysis (once)
  python scripts/20_analysis/cc_s28_q12_ctl4.py --check    pre-checks only; writes and runs nothing
"""
from __future__ import annotations

import hashlib
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESULTS = ROOT / "results"
S13_PATH = HERE / "cc_s13_common_target.py"
EXPECTED_SHA256_PREFIX = "fcfde9b8e330cb4f"
TAG, MAIN_TAG = "q12_ctl4", "q12_ts"
PAIR = (TAG, MAIN_TAG)
S13_ARGV = ["--pair", TAG, MAIN_TAG]
PLAN_LABEL = "docs/03_protocols/06_audit_response_plan_v14c.md section 4 (S28, pair q12_ctl4 vs q12_ts)"
SEEDS = list(range(20))
OUT_E1 = f"cc_e1_joint_grid_{TAG}.json"
OUT_A1 = f"cc_a1_fixed_sequence_{TAG}.json"
OUT_A1_LOG = f"log_a1_fixed_sequence_{TAG}.txt"
OUT_S13 = f"cc_s13_common_target_{TAG}_vs_{MAIN_TAG}.json"
OUTPUT_NAME = OUT_S13


def check_module_hash(path=None, prefix=None) -> str:
    """Stop unless the SHA-256 of cc_s13_common_target.py starts with the stored prefix. Returns the full digest."""
    path = S13_PATH if path is None else Path(path)
    prefix = EXPECTED_SHA256_PREFIX if prefix is None else prefix
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if not digest.startswith(prefix):
        raise SystemExit(f"REFUSED: SHA-256 of {path.name} is {digest[:16]}..., expected prefix {prefix} "
                         f"(the value stored in the S13 results)")
    return digest


def problems(results=None) -> list[str]:
    """Every pre-check that fails, as text. Reads file names and sizes only, never the content of a dump."""
    res = RESULTS if results is None else Path(results)
    inst, pieces = res / "instances", res / "_pieces"
    out = []
    locks = sorted(pieces.glob(f"cc_{TAG}_seed*.lock")) if pieces.exists() else []
    parts = sorted(pieces.glob(f"cc_{TAG}_seed*.npz.part")) if pieces.exists() else []
    if locks or parts:
        out.append("a training process may still run or was killed (lock or partial files): "
                   + ", ".join(p.name for p in locks + parts))
    pat = re.compile(rf"^cc_{re.escape(TAG)}_seed(\d+)\.npz$")
    seen, other = {}, []
    for p in sorted(inst.glob(f"cc_{TAG}_seed*")) if inst.exists() else []:
        m = pat.match(p.name)
        if m:
            seen[int(m.group(1))] = p
        else:
            other.append(p.name)
    if sorted(seen) != SEEDS or other:
        out.append(f"dumps of {TAG}: found seeds {sorted(seen)}"
                   f"{' and other files ' + str(other) if other else ''}, expected exactly the 20 dumps of seeds 0..19")
    ref = {int(m.group(1)) for p in (inst.glob(f"cc_{MAIN_TAG}_seed*.npz") if inst.exists() else [])
           for m in [re.match(rf"^cc_{re.escape(MAIN_TAG)}_seed(\d+)\.npz$", p.name)] if m}
    if sorted(ref) != SEEDS:
        out.append(f"dumps of the reference tag {MAIN_TAG}: found seeds {sorted(ref)}, expected 0..19")
    a1_ref = res / f"cc_a1_fixed_sequence_{MAIN_TAG}.json"
    if not a1_ref.exists():
        out.append(f"stored A1 result of the reference tag is missing: {a1_ref.name}")
    for name in (OUT_E1, OUT_A1, OUT_A1_LOG, OUT_S13):
        if (res / name).exists():
            out.append(f"output already exists (never overwritten): {name}")
    return out


def prechecks(results=None) -> None:
    bad = problems(results)
    if bad:
        raise SystemExit("REFUSED: pre-checks failed:\n  - " + "\n  - ".join(bad))
    check_module_hash()


def run_step(argv: list) -> int:
    """Run one analysis script in its own process (the interpreter of this process, from the project root)."""
    return subprocess.run([sys.executable, *map(str, argv)], cwd=str(ROOT)).returncode


def prepare():
    """Import cc_s13_common_target and add the pair and the plan label (this process only)."""
    check_module_hash()
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    import cc_s13_common_target as S13
    if Path(S13.__file__).resolve() != S13_PATH.resolve():
        raise SystemExit(f"REFUSED: imported cc_s13_common_target from {S13.__file__}, not from {S13_PATH}")
    if PAIR not in S13.PAIRS:
        S13.PAIRS.append(PAIR)
    S13.PLAN = PLAN_LABEL
    return S13


def _step(argv: list, expect: Path | None = None) -> None:
    print(f"[S28] run: {' '.join(map(str, argv))}", flush=True)
    code = run_step(argv)
    if code != 0:
        raise SystemExit(f"STOP: {Path(str(argv[0])).name} exited with code {code}; its partial outputs, if any, are left "
                         f"in place and the wrapper is not rerun over them")
    if expect is not None and not expect.exists():
        raise SystemExit(f"STOP: {Path(str(argv[0])).name} finished without writing {expect}")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv not in ([], ["--check"]):
        raise SystemExit(f"REFUSED: this wrapper takes no arguments except --check (got {argv}); it always runs E1, A1 "
                         f"and S13 for tag {TAG}")
    prechecks()
    if argv:
        print("[S28] pre-checks PASS: 20 dumps, no lock, no output, S13 hash matches; nothing was run", flush=True)
        return None
    log = RESULTS / OUT_A1_LOG
    _step([HERE / "cc_e1_joint_grid.py", "--tag", TAG], RESULTS / OUT_E1)
    _step([HERE / "cc_a1_fixed_sequence.py", "--mode", "main", "--tag", TAG, "--log", log], RESULTS / OUT_A1)
    S13 = prepare()
    out_path = Path(S13.RESULTS) / OUT_S13
    if out_path.exists():
        raise SystemExit(f"REFUSED: output {out_path} already exists")
    return S13.main(list(S13_ARGV))


if __name__ == "__main__":
    main()
