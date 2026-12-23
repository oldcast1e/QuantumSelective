# -*- coding: utf-8 -*-
"""Thin runner for the third dataset (tag mg_ts, seeds 0-19): S26 (both parts) and S27.

Plan:  docs/03_protocols/06_audit_response_plan_v14c.md section 1 (the runs on mg_ts follow the recorded output hashes of the
       S24 analysis chain and verdict, decision-log entry D44)
The runner only extends the tag and seed registries (TAG_SEEDS, DATASET, TASK_MAIN_TAG) of cc_s26_early_deferral_family.py,
cc_s27_classwise_certificate.py and of the project modules they import, and then calls their `main`. It computes nothing and edits
no script, so the SHA-256 of the two scripts stays equal to the one recorded in the outputs of the four earlier tags.

Before any analysis the runner
  1. prints the SHA-256 of the two scripts, of this runner and of the plan, and refuses unless the two script hashes equal the
     `provenance.script_sha256` of the outputs of the earlier tags (sb_ts, sb_ts_cf, q12_ts_cf, q12_ts) and the plan hash is the
     recorded one;
  2. checks that decision-log entry D44 exists and that every file listed with a SHA-256 in D44 which is present has that hash;
  3. evaluates the S27 task criterion (mean `runs[].train_info.selected_dev_bacc` of results/cc_mg_ts.json >= 0.70) and prints it;
     S27 is run only when it is met.
Each analysis is run once (exclusive create of its output). Up to 4 worker processes, one BLAS thread each.

Usage:  python scripts/20_analysis/run_s26_s27_third.py [--verify-only] [--steps matched,extended,s27] [--workers 4]
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESULTS = ROOT / "results"
sys.path.insert(0, str(HERE))

TAG = "mg_ts"
SEEDS = list(range(20))
DATASET_LABEL = "mg"
EARLIER_TAGS = ("sb_ts", "sb_ts_cf", "q12_ts_cf", "q12_ts")
S27_EARLIER_TAGS = ("sb_ts", "sb_ts_cf")
PLAN_REL = "docs/03_protocols/06_audit_response_plan_v14c.md"
PLAN_SHA256 = "56aaf207794b11a4ca6eb741ac50b5af1897f051fe9080a2eb397831c055de4b"
DECISION_LOG_REL = "docs/00_handoff/02_decision_log.md"
SCRIPT_S26 = HERE / "cc_s26_early_deferral_family.py"
SCRIPT_S27 = HERE / "cc_s27_classwise_certificate.py"
STEPS = ("matched", "extended", "s27")


def sha256_file(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def check_script_hashes() -> dict:
    """Print the hashes; refuse unless the two scripts and the plan equal the values of the earlier runs."""
    h26, h27, hrun, hplan = sha256_file(SCRIPT_S26), sha256_file(SCRIPT_S27), sha256_file(__file__), sha256_file(ROOT / PLAN_REL)
    print(f"SHA-256 cc_s26_early_deferral_family.py     {h26}")
    print(f"SHA-256 cc_s27_classwise_certificate.py      {h27}")
    print(f"SHA-256 run_s26_s27_third.py (this runner)   {hrun}")
    print(f"SHA-256 06_audit_response_plan_v14c.md       {hplan}")
    if hplan != PLAN_SHA256:
        raise SystemExit(f"REFUSED: plan file SHA-256 differs from the recorded {PLAN_SHA256}")
    earlier26, earlier27 = {}, {}
    for t in EARLIER_TAGS:
        for stem in ("cc_s26_ed_matched_cost", "cc_s26_extended_grid"):
            p = RESULTS / f"{stem}_{t}.json"
            earlier26[p.name] = json.loads(p.read_text(encoding="utf-8"))["provenance"]["script_sha256"]
    for t in S27_EARLIER_TAGS:
        p = RESULTS / f"cc_s27_classwise_certificate_{t}.json"
        earlier27[p.name] = json.loads(p.read_text(encoding="utf-8"))["provenance"]["script_sha256"]
    if set(earlier26.values()) != {h26}:
        raise SystemExit(f"REFUSED: cc_s26_early_deferral_family.py ({h26}) differs from the script hash recorded in the "
                         f"earlier outputs {sorted(set(earlier26.values()))}")
    if set(earlier27.values()) != {h27}:
        raise SystemExit(f"REFUSED: cc_s27_classwise_certificate.py ({h27}) differs from the script hash recorded in the "
                         f"earlier outputs {sorted(set(earlier27.values()))}")
    print(f"  both script hashes equal the hash recorded in the {len(earlier26)} S26 and {len(earlier27)} S27 outputs of the "
          f"earlier tags; plan hash equals the recorded one")
    return {"s26": h26, "s27": h27, "runner": hrun, "plan": hplan}


def check_decision_log() -> dict:
    """D44 exists and every file it lists with a SHA-256 that is present has that hash."""
    text = (ROOT / DECISION_LOG_REL).read_text(encoding="utf-8")
    m = re.search(r"^## D44 .*$", text, flags=re.M)
    if not m:
        raise SystemExit("REFUSED: decision-log entry D44 is missing")
    block = text[m.start():]
    nxt = re.search(r"^## D\d+ ", block[3:], flags=re.M)
    if nxt:
        block = block[:nxt.start() + 3]
    rows = re.findall(r"\|\s*`(results/[^`]+)`\s*\|\s*`([0-9a-f]{64})`", block)
    if not rows:
        raise SystemExit("REFUSED: D44 lists no output hashes")
    n_ok, missing = 0, []
    for rel, h in rows:
        p = ROOT / rel
        if not p.exists():
            missing.append(rel)
            continue
        if sha256_file(p) != h:
            raise SystemExit(f"REFUSED: {rel} differs from the SHA-256 recorded in D44")
        n_ok += 1
    print(f"decision-log D44 found ({m.group(0)[:60]}...): {n_ok} listed files present and equal to the recorded SHA-256"
          + (f"; not present: {missing}" if missing else ""))
    return {"n_listed": len(rows), "n_verified": n_ok, "not_present": missing}


def register_tag() -> None:
    """Add mg_ts to every tag registry of the two scripts and of the project modules they import."""
    import cc_s26_early_deferral_family as S26
    import cc_s27_classwise_certificate as S27
    S27.TASK_MAIN_TAG.setdefault(TAG, TAG)
    n = 0
    for mod in list(sys.modules.values()):
        f = getattr(mod, "__file__", None)
        if not f or Path(f).resolve().parent != HERE or mod.__name__ == "__main__":
            continue
        reg = getattr(mod, "TAG_SEEDS", None)
        if isinstance(reg, dict) and TAG not in reg:
            reg[TAG] = list(SEEDS)
            n += 1
        ds = getattr(mod, "DATASET", None)
        if isinstance(ds, dict) and TAG not in ds:
            ds[TAG] = DATASET_LABEL
    assert S26.TAG_SEEDS[TAG] == SEEDS and S27.TAG_SEEDS[TAG] == SEEDS
    print(f"tag {TAG} (seeds {SEEDS[0]}..{SEEDS[-1]}) registered in {n} module registries")


def main(argv=None):
    ap = argparse.ArgumentParser(description="S26 and S27 for the third dataset (mg_ts)")
    ap.add_argument("--steps", default=",".join(STEPS), help="comma list of: matched, extended, s27")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--verify-only", action="store_true", help="hash checks, D44 check and the S27 criterion only")
    a = ap.parse_args(argv)
    steps = [s for s in a.steps.split(",") if s]
    if any(s not in STEPS for s in steps):
        raise SystemExit(f"--steps must be a comma list of {STEPS}")
    if a.workers > 4:
        raise SystemExit("REFUSED: at most 4 worker processes")
    t0 = time.time()
    print(f"run_s26_s27_third.py tag={TAG} steps={steps} workers={a.workers} verify_only={a.verify_only}", flush=True)
    check_script_hashes()
    check_decision_log()
    register_tag()
    import cc_s26_early_deferral_family as S26
    import cc_s27_classwise_certificate as S27
    crit = S27.dev_bacc_criterion(TAG, RESULTS)
    print(f"S27 criterion [{TAG}]: mean selected_dev_bacc = {crit['mean_selected_dev_bacc']:.6f} "
          f"(threshold {crit['threshold']}, {crit['n_runs']} runs, {crit['file']}) -> "
          f"{'met' if crit['meets'] else 'not met'}", flush=True)
    if a.verify_only:
        print("verify only: no analysis run")
        return
    common = ["--tag", TAG, "--workers", str(a.workers)]
    if "matched" in steps:
        print("=== S26 part 1 (matched cost)", flush=True)
        S26.main(["--mode", "matched", *common])
    if "extended" in steps:
        print("=== S26 part 2 (extended grid)", flush=True)
        S26.main(["--mode", "extended", *common])
    if "s27" in steps:
        if not crit["meets"]:
            print(f"=== S27 not run: the task criterion is not met ({crit['mean_selected_dev_bacc']:.6f} < {crit['threshold']})")
        else:
            print("=== S27 (class-wise certificate)", flush=True)
            S27.main(common)
    print(f"done ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
