"""E0: the fixed public bundle of v02 section 2.4.1.

Why a bundle and not just hashes
--------------------------------
v01 of the design called `sqa_core_sha256` and `code_hashes` "the basis of reproduction".  The
first audit rejected that: a hash tells a reader that something changed, it does not give back the
code.  The public unit of this project is therefore a bundle that is built once at the point where
the P1 artifacts are fixed and then not edited:

    release/src/        every `.py` actually used, as files, at that moment
    release/env/        pip freeze, python and platform strings, library versions
    release/config/     the frozen pre-registration and the frozen constants
    release/manifest.json  relative path + sha256 of everything, plus which result JSON came from
                           which sources and config
    release/commands.md  one reproduction command per artifact

Result JSONs carry the manifest hash in `provenance.release_bundle` (section 2.4), so a number can
be traced to the exact bundle that produced it.  This project directory is not git-tracked
(existing limitation 16), which is precisely why the bundle, not a commit, is the public unit.

Skeleton mode
-------------
The pre-registration (`docs/04_사전등록_P1_v01.md`) is frozen after E0 and before the external test
evaluation, so at E0 time it does not exist yet.  The builder then writes the full structure with
an explicit `PENDING` record instead of pretending the bundle is final: `manifest.json` carries
`"status": "skeleton"` and names what is still missing.  Re-running after the freeze produces
`"status": "final"`.

Usage:
  python scripts/10_experiments/p1_release_bundle.py                 # build (or rebuild) release/
  python scripts/10_experiments/p1_release_bundle.py --verify        # check an existing bundle
  python scripts/10_experiments/p1_release_bundle.py --out release_p1_v01
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sqa_core as S          # noqa: E402
import p1_core_ext as X       # noqa: E402

# which sources and configuration produced which result file (section 2.4.1 manifest requirement).
# Entries for files that do not exist yet are kept and marked, so the table shows the full plan.
RESULT_PROVENANCE_MAP = {
    "core_main_L3_s1024_noiseless.json": {
        "sources": ["scripts/10_experiments/run_core.py", "scripts/10_experiments/sqa_core.py"],
        "command": "python scripts/10_experiments/run_core.py --seeds 0 1 2 3 4 --layers 3 "
                   "--shots 1024 --depol 0.0 --tag main_L3_s1024_noiseless",
        "note": "pre-existing run; provenance block has 9 keys (hash keys predate it)"},
    "core_noise_L3_s1024_d001.json": {
        "sources": ["scripts/10_experiments/run_core.py", "scripts/10_experiments/sqa_core.py"],
        "command": "python scripts/10_experiments/run_core.py --seeds 0 1 2 3 4 --layers 3 "
                   "--shots 1024 --depol 0.01 --tag noise_L3_s1024_d001",
        "note": "file name 'd001' means depolarizing p = 0.01, not 0.001 (v02 section 12.1)"},
    "core_lowshot_L3_s128.json": {
        "sources": ["scripts/10_experiments/run_core.py", "scripts/10_experiments/sqa_core.py"],
        "command": "python scripts/10_experiments/run_core.py --seeds 0 1 2 3 4 --layers 3 "
                   "--shots 128 --tag lowshot_L3_s128"},
    "calibration_sweep.json": {
        "sources": ["scripts/10_experiments/run_calibration.py",
                    "scripts/10_experiments/sqa_core.py"],
        "command": "python scripts/10_experiments/run_calibration.py"},
    "resolution_control.json": {
        "sources": ["scripts/10_experiments/run_resolution.py"],
        "command": "python scripts/10_experiments/run_resolution.py --seeds 0 1 2 3 4"},
    "resolution_devselect.json": {
        "sources": ["scripts/10_experiments/run_resolution_devselect.py"],
        "command": "python scripts/10_experiments/run_resolution_devselect.py --seeds 0 1 2 3 4"},
    "rawpixel_baseline.json": {
        "sources": ["scripts/10_experiments/run_rawpixel_baseline.py"],
        "command": "python scripts/10_experiments/run_rawpixel_baseline.py --seeds 0 1 2 3 4"},
    "feature_ood_signals.json": {
        "sources": ["scripts/10_experiments/run_feature_ood.py"],
        "command": "python scripts/10_experiments/run_feature_ood.py --seeds 0 1 2 3 4"},
    "posthoc_llm_review.json": {
        "sources": ["scripts/10_experiments/run_posthoc_llm.py"],
        "command": "python scripts/10_experiments/run_posthoc_llm.py --seeds 0 1 2 3 4",
        "note": "needs the local Qwen3-0.6B directory; see ICOIN_SQA_LLM_DIR"},
    "aggregate.json": {
        "sources": ["scripts/20_analysis/aggregate.py"],
        "command": "python scripts/20_analysis/aggregate.py"},
    "review_recompute.json": {
        "sources": ["scripts/20_analysis/recompute_review.py"],
        "command": "python scripts/20_analysis/recompute_review.py"},
    # P1 additions (E0)
    "p1_dump_p1_main_L3_s1024_noiseless.json": {
        "sources": ["scripts/10_experiments/p1_dump_core.py",
                    "scripts/10_experiments/p1_core_ext.py",
                    "scripts/10_experiments/run_core.py",
                    "scripts/10_experiments/run_feature_ood.py",
                    "scripts/10_experiments/sqa_core.py"],
        "command": "python scripts/10_experiments/p1_dump_core.py --seeds 0 1 2 3 4 "
                   "--tag p1_main_L3_s1024_noiseless",
        "note": "E0 instance dump; writes results/instances, splits, preproc, models"},
    "p1_selftest.json": {
        "sources": ["scripts/10_experiments/p1_selftest.py",
                    "scripts/10_experiments/p1_core_ext.py"],
        "command": "python scripts/10_experiments/p1_selftest.py"},
}

PENDING = {
    "docs/04_사전등록_P1_v01.md": "pre-registration freeze (v02 section 2.2); due after E0 and "
                                  "before any external-test evaluation",
    "release/config/task_cells.json": "E5 task-cell list, frozen together with the "
                                      "pre-registration",
    "results/test_eval_ledger.jsonl": "created by the first one-shot test evaluation (E1/E5)",
}


def _copy_sources(out: Path) -> list[str]:
    src = out / "src"
    if src.exists():
        shutil.rmtree(src)
    copied = []
    for p in sorted((S.ROOT / "scripts").rglob("*.py")):
        rel = p.relative_to(S.ROOT)
        dst = out / "src" / rel.relative_to("scripts")
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, dst)
        copied.append(dst.relative_to(out).as_posix())
    return copied


def _write_env(out: Path, snap: dict) -> list[str]:
    env = out / "env"
    env.mkdir(parents=True, exist_ok=True)
    rest = {k: v for k, v in snap.items() if k != "pip_freeze"}
    (env / "pip_freeze.txt").write_text(snap["pip_freeze"], encoding="utf-8")
    (env / "environment.json").write_text(json.dumps(rest, indent=2), encoding="utf-8")
    return ["env/pip_freeze.txt", "env/environment.json"]


def _write_config(out: Path) -> tuple[list[str], dict]:
    cfg = out / "config"
    cfg.mkdir(parents=True, exist_ok=True)
    files = []
    (cfg / "frozen_constants.json").write_text(
        json.dumps(X.frozen_config(), indent=2, ensure_ascii=False), encoding="utf-8")
    files.append("config/frozen_constants.json")

    prereg = X.PREREG_PATH
    if prereg.exists():
        shutil.copy2(prereg, cfg / prereg.name)
        files.append(f"config/{prereg.name}")
        prereg_state = {"present": True, "sha256": X.sha256_file(prereg)}
    else:
        (cfg / "PREREG_PENDING.md").write_text(
            "# Pre-registration not frozen yet\n\n"
            f"`{X.rel(prereg)}` does not exist at the time this bundle was built.\n"
            "v02 section 2.2 freezes it after E0 and before any test-split evaluation; the test "
            "evaluation script refuses to run when its hash does not match the frozen file.\n"
            "Re-run `p1_release_bundle.py` after the freeze to turn this bundle from `skeleton` "
            "into `final`.\n", encoding="utf-8")
        files.append("config/PREREG_PENDING.md")
        prereg_state = {"present": False, "sha256": None}
    return files, prereg_state


def _write_commands(out: Path, results_map: dict) -> str:
    lines = [
        "# Reproduction commands",
        "",
        "Environment: `%USERPROFILE%/miniconda3/envs/qja/python.exe` (see `env/environment.json`",
        "for the exact versions). Run every command from the project root.",
        "",
        "| artifact | status | command |",
        "|---|---|---|",
    ]
    for name, d in sorted(results_map.items()):
        lines.append(f"| `results/{name}` | {d['status']} | `{d['command']}` |")
    lines += [
        "",
        "## Order",
        "",
        "1. `p1_selftest.py` -- schema, split-loader and metric checks, no quantum execution.",
        "2. `p1_dump_core.py` -- E0 instance dump and reproduction check against the stored",
        "   aggregates. Do not continue if its `max_abs_err_overall` is not 0 (v02 section 2.5).",
        "3. `p1_dump_llm.py` -- the 13th signal (`llm_review`), merged onto the instance files by",
        "   `instance_id`. Skipping it leaves E2 with 12 signals, which must be stated in the",
        "   caption rather than silently assumed away.",
        "4. Freeze `docs/04_사전등록_P1_v01.md`, then rebuild this bundle, then run the external",
        "   test evaluation once (E1/E5 share one execution, logged in",
        "   `results/test_eval_ledger.jsonl`).",
        "",
        "## What this bundle is not",
        "",
        "It is not a git commit: this project directory is untracked (existing limitation 16).",
        "The hashes in `manifest.json` are the change-tracking aid; `src/` is the recoverable",
        "source.",
        "",
    ]
    p = out / "commands.md"
    p.write_text("\n".join(lines), encoding="utf-8")
    return "commands.md"


def build(out_dir: Path) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    snap = X.environment_snapshot()
    files = []
    files += _copy_sources(out)
    files += _write_env(out, snap)
    cfg_files, prereg_state = _write_config(out)
    files += cfg_files

    planned = dict(RESULT_PROVENANCE_MAP)
    # any P1 artifact actually on disk that the static table does not name (extra tags, smoke runs)
    # is added rather than omitted, so the correspondence table cannot quietly miss a result file
    for p in sorted(S.RESULTS.glob("p1_*.json")):
        if p.name not in planned:
            planned[p.name] = {
                "sources": ["scripts/10_experiments/p1_dump_core.py",
                            "scripts/10_experiments/p1_dump_llm.py",
                            "scripts/10_experiments/p1_core_ext.py"],
                "command": "see the `tag` and `config` fields inside the file",
                "note": "discovered on disk, not in the planned table (extra tag or smoke run)"}
    results_map = {}
    for name, d in planned.items():
        p = S.RESULTS / name
        row = dict(d)
        row["status"] = "present" if p.exists() else "not produced yet"
        if p.exists():
            row["sha256"] = X.sha256_file(p)
            row["bytes"] = p.stat().st_size
            row["mtime_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                             time.gmtime(p.stat().st_mtime))
        results_map[name] = row

    # the E0 artifact directories: instance records, split indices, preprocessors, model state
    artifact_dirs = {}
    for sub in ("instances", "splits", "preproc", "models"):
        d = S.RESULTS / sub
        found = [f for f in sorted(d.rglob("*")) if f.is_file()] if d.exists() else []
        artifact_dirs[f"results/{sub}"] = {
            "n_files": len(found),
            "files": {X.rel(f): {"sha256": X.sha256_file(f), "bytes": f.stat().st_size}
                      for f in found},
        }
    # commands.md is written after the result table so that it can report each artifact's status
    files.append(_write_commands(out, results_map))

    pending = {k: v for k, v in PENDING.items() if not (S.ROOT / k).exists()}
    manifest = {
        "bundle": "QuantumSelective P1 release bundle",
        "design_source": "docs/03_protocols/02_P1P2_보강실험_설계_v02.md section 2.4.1",
        "built_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "final" if (prereg_state["present"] and not pending) else "skeleton",
        "pending": pending,
        "prereg": prereg_state,
        "project_git_tracked": False,
        "public_unit": "this bundle, not a commit (existing limitation 16)",
        "files": {f: {"sha256": X.sha256_file(out / f), "bytes": (out / f).stat().st_size}
                  for f in sorted(files)},
        "results_map": results_map,
        "artifact_dirs": artifact_dirs,
        "scripts_sha256_bundle": S.provenance()["scripts_sha256"],
        "sqa_core_sha256": X.sha256_file(S.ROOT / "scripts" / "10_experiments" / "sqa_core.py"),
        "code_hashes": X.code_hashes(),
        "environment": {k: v for k, v in snap.items() if k != "pip_freeze"},
    }
    mp = out / "manifest.json"
    mp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return {"out_dir": X.rel(out), "status": manifest["status"],
            "manifest": {"path": X.rel(mp), "sha256": X.sha256_file(mp)},
            "n_files": len(files), "pending": list(pending)}


def verify(out_dir: Path) -> dict:
    out = Path(out_dir)
    mp = out / "manifest.json"
    if not mp.exists():
        raise SystemExit(f"no manifest at {mp}")
    man = json.loads(mp.read_text(encoding="utf-8"))
    bad, missing = {}, []
    for f, d in man["files"].items():
        p = out / f
        if not p.exists():
            missing.append(f)
        elif X.sha256_file(p) != d["sha256"]:
            bad[f] = {"expected": d["sha256"], "found": X.sha256_file(p)}
    drift = {f: {"bundle": h, "working_tree": X.code_hashes().get(f)}
             for f, h in man["code_hashes"].items() if X.code_hashes().get(f) != h}
    return {"manifest_sha256": X.sha256_file(mp), "status": man["status"],
            "n_files": len(man["files"]), "missing": missing, "hash_mismatch": bad,
            "source_drift_vs_working_tree": drift,
            "ok": not missing and not bad}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=str, default=str(X.RELEASE_DIR))
    ap.add_argument("--verify", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    if not out.is_absolute():
        out = S.ROOT / out
    res = verify(out) if a.verify else build(out)
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
