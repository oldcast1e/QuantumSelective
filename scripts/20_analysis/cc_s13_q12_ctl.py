# -*- coding: utf-8 -*-
"""S13 wrapper for the pair (q12_ctl, q12_ts): scale control vs main model on Credit Card.

Plan: docs/03_protocols/06_audit_response_plan_v12.md section 2.3 item 2 (audit docs/05_review/17_fable_audit_plan_v12_v01.md,
required change G1).

cc_s13_common_target.py refuses every pair except the four planned in plan v11 (PAIRS, main()). That file must not be
edited: its SHA-256 is recorded in the four stored S13 results and the plan requires it to be unchanged. This wrapper
therefore does only three things, in its own process and without touching the file on disk:

  1. imports cc_s13_common_target and appends ("q12_ctl", "q12_ts") to its PAIRS,
  2. sets its PLAN label to a string that points at section 2.3 of plan v12,
  3. calls its main(["--pair", "q12_ctl", "q12_ts"]).

No computation is done here. Before anything is imported or called, the wrapper checks that the SHA-256 of
cc_s13_common_target.py starts with fcfde9b8e330cb4f (the value stored in the four S13 results under
provenance.modules.sha256) and stops otherwise, and that the output
results/cc_s13_common_target_q12_ctl_vs_q12_ts.json does not exist yet.

The wrapper lives in scripts/20_analysis/, so cc_s13_common_target.module_hashes() writes its SHA-256 into the output.

Usage:  python scripts/20_analysis/cc_s13_q12_ctl.py        (no arguments)
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODULE_PATH = HERE / "cc_s13_common_target.py"
EXPECTED_SHA256_PREFIX = "fcfde9b8e330cb4f"
PAIR = ("q12_ctl", "q12_ts")
PLAN_LABEL = "docs/03_protocols/06_audit_response_plan_v12.md section 2.3 (S13, pair q12_ctl vs q12_ts)"
S13_ARGV = ["--pair", "q12_ctl", "q12_ts"]
OUTPUT_NAME = "cc_s13_common_target_q12_ctl_vs_q12_ts.json"


def check_module_hash(path=None, prefix=None) -> str:
    """Stop unless the SHA-256 of cc_s13_common_target.py starts with the stored prefix. Returns the full digest."""
    path = MODULE_PATH if path is None else Path(path)
    prefix = EXPECTED_SHA256_PREFIX if prefix is None else prefix
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if not digest.startswith(prefix):
        raise SystemExit(f"REFUSED: SHA-256 of {path.name} is {digest[:16]}..., expected prefix {prefix} "
                         f"(the value stored in the S13 results)")
    return digest


def prepare():
    """Hash check, then import cc_s13_common_target and add the pair and the plan label (this process only)."""
    check_module_hash()
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    import cc_s13_common_target as S13
    if Path(S13.__file__).resolve() != MODULE_PATH.resolve():
        raise SystemExit(f"REFUSED: imported cc_s13_common_target from {S13.__file__}, not from {MODULE_PATH}")
    if PAIR not in S13.PAIRS:
        S13.PAIRS.append(PAIR)
    S13.PLAN = PLAN_LABEL
    return S13


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv:
        raise SystemExit(f"REFUSED: this wrapper takes no arguments (got {argv}); it always runs "
                         f"cc_s13_common_target.main({S13_ARGV})")
    S13 = prepare()
    out_path = Path(S13.RESULTS) / OUTPUT_NAME
    if out_path.exists():
        raise SystemExit(f"REFUSED: output {out_path} already exists")
    return S13.main(list(S13_ARGV))


if __name__ == "__main__":
    main()
