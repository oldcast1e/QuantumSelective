# -*- coding: utf-8 -*-
"""Compact nominal-level deployment table and the full deployment table under its supplement label.

Writes two files into --out-dir, from stored results only (results/cc_a1_fixed_sequence_<tag>.json):
  tab_select_compact.tex   fixed-sequence testing at the nominal level against Bonferroni, one row per budget
  tab_select_full.tex      the same deployments with the selected policies (label tab:selectfull)

tnnls_tab_select_d3.py cross-checks its "Nom." column against tab_select_compact.tex, which it looks for in
the folder named by the environment variable AIMLAB_TNNLS_ASSET_DIR. Run this script first with that folder
as --out-dir. Both tables are built by functions of tnnls_make_assets.py; nothing is recomputed here.

Usage:
  python scripts/40_submission/tnnls_tab_select_compact.py --out-dir <folder> [--cc-tag q12_ts] [--sb-tag sb_ts]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tnnls_make_assets as mk  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", required=True, help="folder for the two tables (existing files are not overwritten)")
    ap.add_argument("--cc-tag", default="q12_ts", help="Credit card result tag (default q12_ts)")
    ap.add_argument("--sb-tag", default="sb_ts", help="Spambase result tag (default sb_ts)")
    a = ap.parse_args(argv)
    out = Path(a.out_dir)
    targets = {"tab_select_compact.tex": None, "tab_select_full.tex": None}
    for name in targets:
        if (out / name).exists():
            raise SystemExit(f"REFUSED: output {out / name} already exists")
    src = mk.Sources()
    a1s = {"cc": mk.A1(src, a.cc_tag), "sb": mk.A1(src, a.sb_tag)}
    targets["tab_select_compact.tex"] = mk.tab_select_compact(a1s)
    targets["tab_select_full.tex"] = mk.tab_select(a1s, label="tab:selectfull")
    out.mkdir(parents=True, exist_ok=True)
    for name, text in targets.items():
        with open(out / name, "x", encoding="utf-8", newline="\n") as f:
            f.write(text.rstrip("\n") + "\n")
        print(f"wrote {out / name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
