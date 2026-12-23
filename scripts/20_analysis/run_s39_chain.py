# -*- coding: utf-8 -*-
"""S39 chain runner (plan docs/03_protocols/06_audit_response_plan_v18b.md section 2; audit
docs/05_review/39_fable_audit_plan_v18b.md recommendation 3, section 4, traps 11 and 12).

Two modes.

  --regress --out-root <empty folder outside C:/AIMLAB>
      The plan's regressions on the main tags, written only into the out-root folder:
        (1)  sb_ts: A1 (--mode main) and S8 run through this runner on copies of the sb_ts dumps, with A1.RESULTS and
             A1.LOG_PATH pointed at <out-root>/r1 (A1 appends its console log; trap 11) and S8 given --results-dir and
             --out-dir there; the per_seed and summary blocks of both outputs must equal the stored
             cc_a1_fixed_sequence_sb_ts.json and cc_s8_fs_levels_sb_ts.json exactly; the class counts of the (a) redraw at
             fs_d54 must equal the stored cc_s34_prior_threshold_sb_ts.json per_seed[].half_threshold_fs_d54.
        (2)  sb_ts, mg_ts: the path of (b) (tau = 1/2, targets 1{p_1 >= 1/2}, delta/54) against the stored
             cc_s27_classwise_certificate_<tag>.json (the fields of S34's regression (2)).
        (3)  sb_ts, mg_ts, q12_ts: the stored S34 tau and alpha_y put into the same function path; fs_d54 n_certified and
             the five budgets (nine keys and class counts) against the stored S34 per_seed[].levels.fs_d54 (reals 1e-12).
        s34_1 every seed of the three main tags: config_decisions_tau(1/2) equals A1.config_decisions exactly.
      Prints PASS / FAIL per regression with the elapsed time and writes <out-root>/s39_regress_record.json. Files of the
      main tags in results/ must be unchanged afterwards (names with "_tsw" and results/_pieces are not looked at).

  --tag {q12_tsw, sb_tsw, mg_tsw} --regress-record <record.json>
      Refuses unless results/cc_<tag>.json (the merged training file: 20 seeds, written only after --verify passed)
      exists and is complete, the 20 dumps exist, no lock file of the tag is left, and the record is a passing --regress
      run made with the same module files. Registers the tag (S8.TAG_SEEDS, S39.TAG_SEEDS, S39.DATASET; values only,
      every change recorded) and runs
        A1   cc_a1_fixed_sequence --mode main --tag <tag>
        S8   cc_s8_fs_levels --tag <tag>
        S39  cc_s39_class_weight --tag <tag> --workers W --regress-record <record>
      Each script refuses to overwrite its output. A record is written to results/cc_s39_chain_<tag>.json (exclusive;
      with --from-step the name gets _from_<step>).

Module hash table: before anything is imported, the SHA-256 of every module in MODULE_SHA256 is compared with the table;
after the run the hashes are checked again and the run fails if a project module outside the table was imported.
The four frozen files (decision D21) are checked by every analysis script through S17.frozen_state as well.

At most 2 worker processes, one BLAS thread each, CPU only.

Usage:
  python scripts/20_analysis/run_s39_chain.py --regress --out-root <scratch>/s39_regress
  python scripts/20_analysis/run_s39_chain.py --tag sb_tsw --regress-record <scratch>/s39_regress/s39_regress_record.json
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"                                  # before numpy is imported (by any analysis module)

import argparse                                           # noqa: E402
import datetime as _dt                                    # noqa: E402
import hashlib                                            # noqa: E402
import importlib                                          # noqa: E402
import json                                               # noqa: E402
import platform                                           # noqa: E402
import re                                                 # noqa: E402
import shutil                                             # noqa: E402
import sys                                                # noqa: E402
import time                                               # noqa: E402
import traceback                                          # noqa: E402
from pathlib import Path                                  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXP = ROOT / "scripts" / "10_experiments"
RESULTS = ROOT / "results"
WORKSPACE = ROOT.parents[1]                               # C:/AIMLAB: no temporary output inside it
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
THIS_FILE = Path(__file__).resolve()

PLAN = "docs/03_protocols/06_audit_response_plan_v18b.md section 2 (S39 analysis chain)"
N_SEEDS = 20
SEEDS = list(range(N_SEEDS))
NEW = {"q12_tsw": {"main": "q12_ts", "key": "cc"}, "sb_tsw": {"main": "sb_ts", "key": "sb"},
       "mg_tsw": {"main": "mg_ts", "key": "mg"}}
MAIN_TAGS = ("q12_ts", "sb_ts", "mg_ts")
REG1_TAG = "sb_ts"
REG2_TAGS = ("sb_ts", "mg_ts")
REG3_TAGS = ("sb_ts", "mg_ts", "q12_ts")
ALLOWED_REGISTRIES = ("TAG_SEEDS", "DATASET")
STEP_NAMES = ("A1", "S8", "S39")
IGNORED_KEYS = {"elapsed_sec"}

# (folder, file) -> SHA-256 (2026-12-08). The 18 modules shared with run_third_chain.py equal its table (2026-11-20).
MODULE_SHA256 = {
    ("20_analysis", "cc_a1_fixed_sequence.py"): "98614a513f85d544853ec1aa417f3e65951e2c72bd90020643407a936ff36a82",
    ("20_analysis", "cc_a2_real_task_gain.py"): "9fc65e300aba5c749bbf4e4b743135e6d990a11573b72126365eea93f8b3dd06",
    ("20_analysis", "cc_e1_joint_grid.py"): "8f3ac2344b3f0d72d99e1f50faeae50125bad23446bdaa017bc9be517696d435",
    ("20_analysis", "cc_e2_heterogeneity.py"): "c40f9c43e749b36525f32aa593e4385b62bb9aad13acdcd969248015eff8e165",
    ("20_analysis", "cc_e2r_perseed.py"): "d60448b0df43f423948831031044bb6bd0aef899318ff75191a364bfca3f69aa",
    ("20_analysis", "cc_ladder_dp.py"): "ce9fb7c3d94ca5d464848e225f045d0dc08a41e8953c9c2ac821959349cc8f47",
    ("20_analysis", "cc_risk_control.py"): "dd60b3edf6f87504b3742ff070f50647907bee3f153b1c33c3b603058d40789a",
    ("20_analysis", "cc_s11_fine_fixed.py"): "1f849ef7925fd9e3a05a60fc7cfee1b463f9eadfcdac0294e989bcf0f1ba68c8",
    ("20_analysis", "cc_s14_classwise.py"): "0f554d3ed5ed3ef5baea867e20e11aad020e4821cd9138e35cf8bcfa7577a886",
    ("20_analysis", "cc_s17_frontier_gap.py"): "4080ff2379b67fd7db22ec64610bebbfeb9a43f7868c2131ad0fe2481098a715",
    ("20_analysis", "cc_s20_cal_selected_comparator.py"): "2e192673ef58c0d94fbc48b6b929de2d270650abb319b40d51bd14d9bf6a628d",
    ("20_analysis", "cc_s21_fixed_only_grid.py"): "1a6869d157979a7a849ea1749aed8a1548ea0859b28077b6cf8c970275ce5068",
    ("20_analysis", "cc_s27_classwise_certificate.py"): "74b0b914dc5223dd720ba24c3fb395ab5c7a2e57bcc6dcbf5af31f08da443355",
    ("20_analysis", "cc_s34_prior_threshold.py"): "9e491d9283a8a744c08425ca0e0affe9c225599390082516a8703b442195580c",
    ("20_analysis", "cc_s3_confirm_summary.py"): "5d0ee99e6a618a4c27f91ae6f898d9af9699717fcaa3ec650b71a7a27f64cdc9",
    ("20_analysis", "cc_s6_early_deferral.py"): "d958406464197615c8f77141f71e658b19873613a9bfab9ea0263ac7e3c31cf9",
    ("20_analysis", "cc_s7_cost_diagnostics.py"): "32a852af29ebf9ec5b7c677e61bda9cbf150f19bfb2367dc5ec588c077ab2290",
    ("20_analysis", "cc_s8_fs_levels.py"): "fda9908b603326fc85ad789fcda96152f23c933019fcdd35713779a689f18f0f",
    ("20_analysis", "cc_s39_class_weight.py"): "3fb463c78280b7996e1a59aeee1e8ec49118df719b9c0e04a87ad4370a4accb2",
}


# ------------------------------------------------------------------------------------- helpers
def now() -> str:
    return _dt.datetime.now().astimezone().isoformat(timespec="seconds")


def sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def module_path(folder: str, name: str) -> Path:
    return (HERE if folder == "20_analysis" else EXP) / name


def check_module_hashes() -> dict:
    got, bad = {}, []
    for (folder, name), exp in MODULE_SHA256.items():
        h = sha256_file(module_path(folder, name))
        got[f"{folder}/{name}"] = h
        if h != exp:
            bad.append(f"{folder}/{name}: {h} != table {exp}")
    if bad:
        raise SystemExit("REFUSED: module hash differs from the runner table:\n  " + "\n  ".join(bad))
    return got


def project_modules() -> dict:
    out = {}
    for mod in list(sys.modules.values()):
        f = getattr(mod, "__file__", None)
        if f:
            p = Path(f).resolve()
            if p.parent in (HERE, EXP.resolve()):
                out[f"{p.parent.name}/{p.name}"] = p
    return out


def import_checked(name: str):
    mod = importlib.import_module(name)
    if Path(mod.__file__).resolve() != (HERE / f"{name}.py").resolve():
        raise SystemExit(f"REFUSED: imported {name} from {mod.__file__}")
    return mod


def _jsonable(v):
    return json.loads(json.dumps(v, default=str))


def apply_registry(mod, reg: str, key, value, changes: list) -> None:
    if reg not in ALLOWED_REGISTRIES:
        raise SystemExit(f"REFUSED: {reg} is not a tag registry the plan allows to change")
    cur = getattr(mod, reg)
    rec = {"module": Path(mod.__file__).name, "name": reg, "key": key, "old": _jsonable(cur.get(key, "<absent>")),
           "new": _jsonable(value)}
    cur[key] = value
    changes.append(rec)
    print(f"  registry change: {rec['module']}.{reg}[{key!r}] {rec['old']} -> {rec['new']}", flush=True)


def call_main(mod, argv: list, sys_argv: bool) -> None:
    if sys_argv:
        old = sys.argv
        sys.argv = [Path(mod.__file__).name] + list(argv)
        try:
            mod.main()
        finally:
            sys.argv = old
    else:
        mod.main(list(argv))


def file_record(p: Path) -> dict:
    st = p.stat()
    return {"file": p.name, "sha256": sha256_file(p), "bytes": st.st_size,
            "mtime": _dt.datetime.fromtimestamp(st.st_mtime).astimezone().isoformat(timespec="seconds")}


def deep_compare(a, b, path="", out=None):
    """Exact comparison of two JSON trees (keys in IGNORED_KEYS skipped)."""
    if out is None:
        out = {"n_leaves": 0, "n_mismatch": 0, "first": []}
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k in IGNORED_KEYS:
                continue
            if k not in a or k not in b:
                out["n_mismatch"] += 1
                if len(out["first"]) < 8:
                    out["first"].append(f"{path}/{k}: present only in {'new run' if k in a else 'stored'}")
                continue
            deep_compare(a[k], b[k], f"{path}/{k}", out)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out["n_mismatch"] += 1
            out["first"].append(f"{path}: length {len(a)} vs {len(b)}")
            return out
        for i, (x, y) in enumerate(zip(a, b)):
            deep_compare(x, y, f"{path}[{i}]", out)
    else:
        out["n_leaves"] += 1
        if a != b:
            out["n_mismatch"] += 1
            if len(out["first"]) < 8:
                out["first"].append(f"{path}: new run {a!r} vs stored {b!r}")
    return out


def main_results_snapshot() -> dict:
    """(size, mtime_ns) of the files of results/ and results/instances whose name has a main tag (no "_tsw" name is looked at,
    results/_pieces is skipped) plus the A1 log."""
    pats = [re.compile(rf"(^|_){re.escape(t)}(_|\.|$)") for t in MAIN_TAGS]
    out = {}
    for folder in (RESULTS, RESULTS / "instances"):
        for p in folder.iterdir():
            if not p.is_file() or "_tsw" in p.name:
                continue
            if p.name == "log_a1_fixed_sequence.txt" or any(pt.search(p.name) for pt in pats):
                st = p.stat()
                out[str(p.relative_to(RESULTS)).replace("\\", "/")] = (st.st_size, st.st_mtime_ns)
    return out


def finish_hashes(record: dict, hashes_before: dict) -> list:
    record["module_sha256_after"] = {k: sha256_file(module_path(*k.split("/", 1))) for k in hashes_before}
    record["module_hashes_unchanged"] = record["module_sha256_after"] == hashes_before
    imported = project_modules()
    allowed = {f"{f}/{n}" for f, n in MODULE_SHA256} | {f"20_analysis/{THIS_FILE.name}"}
    extra = sorted(set(imported) - allowed)
    record["imported_project_modules"] = {k: sha256_file(p) for k, p in sorted(imported.items())}
    record["imported_outside_table"] = extra
    problems = []
    if not record["module_hashes_unchanged"]:
        problems.append("a module file changed during the run")
    if extra:
        problems.append(f"project modules outside the table were imported: {extra}")
    return problems


def write_record(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "x", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(record, indent=1, ensure_ascii=False, default=str))
    print(f"record: {path}  status: {record['status']}", flush=True)


# ------------------------------------------------------------------------------------- regress mode
def _stored_rows(path: Path) -> dict:
    return {int(r["seed"]): r for r in json.loads(path.read_text(encoding="utf-8"))["per_seed"]}


def regression_1(out_root: Path, mods: dict, record: dict) -> dict:
    """(1) sb_ts through the runner in <out-root>/r1 (copies of the dumps; A1 paths redirected; S8 with explicit folders)."""
    import numpy as np
    A1, S8, S39 = mods["cc_a1_fixed_sequence"], mods["cc_s8_fs_levels"], mods["cc_s39_class_weight"]
    tag = REG1_TAG
    r1 = out_root / "r1"
    (r1 / "instances").mkdir(parents=True)
    pat = re.compile(rf"^cc_{re.escape(tag)}_seed(\d+)\.npz$")
    copied = []
    for p in sorted((RESULTS / "instances").glob(f"cc_{tag}_seed*.npz")):
        if pat.match(p.name):
            shutil.copy2(p, r1 / "instances" / p.name)
            copied.append(p.name)
    res = {"tag": tag, "folder": str(r1), "copied_dumps": len(copied)}
    if len(copied) != N_SEEDS:
        return {**res, "pass": False, "error": f"{len(copied)} dumps of {tag}"}
    apply_registry(S8, "TAG_SEEDS", tag, list(SEEDS), record["registry_changes"])
    old = (A1.RESULTS, A1.LOG_PATH)
    A1.RESULTS, A1.LOG_PATH = r1, r1 / "log_a1_fixed_sequence.txt"
    record["redirects"].append({"module": "cc_a1_fixed_sequence.py", "RESULTS": [str(old[0]), str(r1)],
                                "LOG_PATH": [str(old[1]), str(A1.LOG_PATH)]})
    t0 = time.time()
    try:
        call_main(A1, ["--mode", "main", "--tag", tag, "--log", str(A1.LOG_PATH)], sys_argv=True)
        res["a1_elapsed_sec"] = round(time.time() - t0, 1)
        t1 = time.time()
        call_main(S8, ["--tag", tag, "--results-dir", str(r1), "--out-dir", str(r1)], sys_argv=False)
        res["s8_elapsed_sec"] = round(time.time() - t1, 1)
    finally:
        A1.RESULTS, A1.LOG_PATH = old
    comp = {}
    for stem in ("cc_a1_fixed_sequence", "cc_s8_fs_levels"):
        a = json.loads((r1 / f"{stem}_{tag}.json").read_text(encoding="utf-8"))
        b = json.loads((RESULTS / f"{stem}_{tag}.json").read_text(encoding="utf-8"))
        comp[stem] = {k: deep_compare(a[k], b[k]) for k in ("per_seed", "summary")}
    res["comparison_with_stored"] = comp
    ok = all(v["n_mismatch"] == 0 for c in comp.values() for v in c.values())
    # the (a) redraw of S39 on the new S8 output: class counts at fs_d54 equal the stored S34 half_threshold_fs_d54
    s8rows = _stored_rows(r1 / f"cc_s8_fs_levels_{tag}.json")
    s34rows = _stored_rows(RESULTS / f"cc_s34_prior_threshold_{tag}.json")
    bad, n_cells = [], 0
    for s in SEEDS:
        with np.load(r1 / "instances" / f"cc_{tag}_seed{s}.npz") as d:
            pt, yt = np.asarray(d["p_exact_test"]), np.asarray(d["y_test"]).astype(int)
            alpha = A1.alpha_from_dev(d)
        blk = S39.redraw_levels(pt, yt, s8rows[s], s, alpha, None)
        for B in A1.BUDGETS:
            x, st = blk["fs_d54"]["by_budget"][str(B)], s34rows[s]["half_threshold_fs_d54"].get(str(B))
            n_cells += 1
            if (x is None) != (st is None) or (x is not None and S39.counts_of(x) != S39.counts_of(st)):
                bad.append(f"seed {s} B={B}")
    res["a_class_counts_vs_stored_s34"] = {"n_cells": n_cells, "mismatches": bad[:8], "pass": not bad}
    res["elapsed_sec"] = round(time.time() - t0, 1)
    res["pass"] = bool(ok and not bad)
    return res


def run_regress(a) -> int:
    out_root = Path(a.out_root).resolve()
    try:
        out_root.relative_to(WORKSPACE.resolve())
        raise SystemExit(f"REFUSED: --out-root {out_root} is inside {WORKSPACE} (temporary output goes outside it)")
    except ValueError:
        pass
    if out_root.exists() and any(out_root.iterdir()):
        raise SystemExit(f"REFUSED: --out-root {out_root} is not empty")
    hashes_before = check_module_hashes()
    rec_path = out_root / "s39_regress_record.json"
    record = {"runner": f"scripts/20_analysis/{THIS_FILE.name}", "runner_sha256": sha256_file(THIS_FILE), "plan": PLAN,
              "mode": "regress", "out_root": str(out_root), "started": now(), "python": platform.python_version(),
              "omp_num_threads": os.environ.get("OMP_NUM_THREADS"), "workers": a.workers,
              "module_sha256_before": hashes_before, "registry_changes": [], "redirects": [], "regressions": {},
              "status": "running"}
    snap0 = main_results_snapshot()
    out_root.mkdir(parents=True, exist_ok=True)
    mods = {n: import_checked(n) for n in ("cc_a1_fixed_sequence", "cc_s8_fs_levels", "cc_s39_class_weight")}
    S17, S39 = importlib.import_module("cc_s17_frontier_gap"), mods["cc_s39_class_weight"]
    print(f"=== S39 regressions on the main tags, outputs in {out_root} ({now()}) ===", flush=True)
    failed = []
    # ---- (1)
    t0 = time.time()
    try:
        r1 = regression_1(out_root, mods, record)
    except BaseException:
        r1 = {"pass": False, "error": traceback.format_exc(limit=8)}
    r1.setdefault("elapsed_sec", round(time.time() - t0, 1))
    record["regressions"]["1"] = r1
    print(f"[regression (1) sb_ts: A1 and S8 through the runner equal the stored files] {'PASS' if r1['pass'] else 'FAIL'} "
          f"({r1['elapsed_sec']}s)", flush=True)
    if not r1["pass"]:
        failed.append("1")
    # ---- (2), (3), S34 (1)
    tasks = []
    for tag in MAIN_TAGS:
        dumps = S17.seed_files(RESULTS / "instances", tag)
        s34 = _stored_rows(RESULTS / f"cc_s34_prior_threshold_{tag}.json")
        s27 = _stored_rows(RESULTS / f"cc_s27_classwise_certificate_{tag}.json") if tag in REG2_TAGS else None
        if sorted(dumps) != SEEDS or sorted(s34) != SEEDS or (s27 is not None and sorted(s27) != SEEDS):
            raise SystemExit(f"REFUSED: dumps or stored files of {tag} do not cover seeds 0..19")
        for s in SEEDS:
            tasks.append({"h": tag, "tag": tag, "seed": s, "dump": str(dumps[s]), "stored_s34": s34[s],
                          "stored_s27": (s27[s] if s27 is not None else None)})
    t0 = time.time()
    try:
        res = S17.run_tasks(S39.regress_task, tasks, a.workers, "regression seeds", lambda m: print(m, flush=True))
        rows = [res[(t["tag"], t["seed"])] for t in tasks]
        err = None
    except BaseException:
        rows, err = [], traceback.format_exc(limit=8)
    el = round(time.time() - t0, 1)
    if err is not None:
        for k in ("2", "3", "s34_1"):
            record["regressions"][k] = {"pass": False, "error": err, "elapsed_sec": el}
        failed += ["2", "3", "s34_1"]
    else:
        by_tag = {tag: [r for r in rows if r["tag"] == tag] for tag in MAIN_TAGS}
        s34_1 = {tag: {"n_seeds": len(v), "n_equal": int(sum(r["s34_1_equal"] for r in v))} for tag, v in by_tag.items()}
        reg2 = {tag: {"n_seeds": len(by_tag[tag]), "n_pass": int(sum(r["reg2"]["pass"] for r in by_tag[tag])),
                      "max_abs_diff": max(r["reg2"]["max_abs_diff"] for r in by_tag[tag]),
                      "n_seeds_dev_p1_exactly_half": int(sum(r["n_dev_p1_exactly_half"] > 0 for r in by_tag[tag])),
                      "mismatches": {str(r["seed"]): r["reg2"]["mismatches"] for r in by_tag[tag] if not r["reg2"]["pass"]}}
                for tag in REG2_TAGS}
        reg3 = {tag: {"n_seeds": len(by_tag[tag]), "n_pass": int(sum(r["reg3"]["pass"] for r in by_tag[tag])),
                      "max_abs_diff": max((r["reg3"]["max_abs_diff"] or 0.0) for r in by_tag[tag]),
                      "mismatches": {str(r["seed"]): r["reg3"]["mismatches"] for r in by_tag[tag] if not r["reg3"]["pass"]}}
                for tag in REG3_TAGS}
        p1 = all(v["n_equal"] == v["n_seeds"] == N_SEEDS for v in s34_1.values())
        p2 = all(v["n_pass"] == v["n_seeds"] == N_SEEDS for v in reg2.values())
        p3 = all(v["n_pass"] == v["n_seeds"] == N_SEEDS for v in reg3.values())
        record["regressions"]["2"] = {"tags": list(REG2_TAGS), "by_tag": reg2, "pass": p2, "elapsed_sec": el,
                                      "compared": "S34.compare_s27: alpha_class (1e-12), n_certified_class, "
                                                  "chain_prefix_len_class, at B = 256 and 1024 deployed, policy, reals "
                                                  "(1e-12), class counts"}
        record["regressions"]["3"] = {"tags": list(REG3_TAGS), "by_tag": reg3, "pass": p3, "elapsed_sec": el,
                                      "compared": "fs_d54 n_certified, chain_prefix_len, five budgets: policy, held exact, "
                                                  "lambda, dshot, cal_cov, cal_cost, test_cov, test_risk, test_cost within "
                                                  "1e-12, class[y].n_accepted and n_errors_accepted exact"}
        record["regressions"]["s34_1"] = {"tags": list(MAIN_TAGS), "by_tag": s34_1, "pass": p1, "elapsed_sec": el}
        for k, ok in (("2", p2), ("3", p3), ("s34_1", p1)):
            if not ok:
                failed.append(k)
        print(f"[regression (2) sb_ts, mg_ts: path of (b) equals the stored S27] {'PASS' if p2 else 'FAIL'} "
              + ", ".join(f"{t} {v['n_pass']}/{v['n_seeds']}" for t, v in reg2.items()), flush=True)
        print(f"[regression (3) sb_ts, mg_ts, q12_ts: stored tau and alpha_y on the same path equal the stored S34] "
              f"{'PASS' if p3 else 'FAIL'} " + ", ".join(f"{t} {v['n_pass']}/{v['n_seeds']}" for t, v in reg3.items()),
              flush=True)
        print(f"[S34 regression (1) config_decisions_tau(1/2) equals A1.config_decisions] {'PASS' if p1 else 'FAIL'} "
              + ", ".join(f"{t} {v['n_equal']}/{v['n_seeds']}" for t, v in s34_1.items()) + f" ({el}s for (2), (3), S34 (1))",
              flush=True)
    problems = finish_hashes(record, hashes_before)
    snap1 = main_results_snapshot()
    diff = {k for k in set(snap0) | set(snap1) if snap0.get(k) != snap1.get(k)}
    record["main_tag_files_in_results_unchanged"] = not diff
    record["main_tag_files_changed"] = sorted(diff)
    if diff:
        problems.append(f"files of the main tags in results/ changed: {sorted(diff)[:5]}")
    record["finished"] = now()
    record["failed"] = failed
    record["status"] = "ok" if not failed and not problems else f"FAILED: {failed} {problems}"
    write_record(rec_path, record)
    print("PASS" if record["status"] == "ok" else "FAIL", flush=True)
    return 0 if record["status"] == "ok" else 1


# ------------------------------------------------------------------------------------- tag mode
def steps(tag: str, workers: int, reg_record: str) -> list:
    return [{"name": "A1", "module": "cc_a1_fixed_sequence", "sys_argv": True, "argv": ["--mode", "main", "--tag", tag],
             "outputs": [f"cc_a1_fixed_sequence_{tag}.json"]},
            {"name": "S8", "module": "cc_s8_fs_levels", "sys_argv": False, "argv": ["--tag", tag],
             "outputs": [f"cc_s8_fs_levels_{tag}.json"]},
            {"name": "S39", "module": "cc_s39_class_weight", "sys_argv": False,
             "argv": ["--tag", tag, "--workers", str(workers), "--regress-record", reg_record],
             "outputs": [f"cc_s39_class_weight_{tag}.json"]}]


def tag_guards(tag: str) -> dict:
    """The tag may be analysed only after its 20 seeds are merged (the merge needs --verify to pass for every seed)."""
    merged = RESULTS / f"cc_{tag}.json"
    if not merged.exists():
        raise SystemExit(f"REFUSED: {merged} does not exist; the tag is analysed only after 20 seeds and --verify / --merge")
    m = json.loads(merged.read_text(encoding="utf-8"))
    if m.get("complete") is not True or list(m.get("seeds", [])) != SEEDS:
        raise SystemExit(f"REFUSED: {merged.name} is not a complete merge of seeds 0..19")
    pat = re.compile(rf"^cc_{re.escape(tag)}_seed(\d+)\.npz$")
    dumps = sorted(int(pat.match(p.name).group(1)) for p in (RESULTS / "instances").glob(f"cc_{tag}_seed*.npz")
                   if pat.match(p.name))
    if dumps != SEEDS:
        raise SystemExit(f"REFUSED: dumps of {tag} cover seeds {dumps}, expected 0..19")
    locks = sorted(p.name for p in (RESULTS / "_pieces").glob(f"cc_{tag}_seed*.lock"))
    if locks:
        raise SystemExit(f"REFUSED: lock files of {tag} are left: {locks}")
    return {"merged": file_record(merged), "n_dumps": len(dumps)}


def run_tag(a) -> int:
    tag = a.tag
    reg_record = str(Path(a.regress_record).resolve())
    plan_steps = steps(tag, a.workers, reg_record)
    names = [s["name"] for s in plan_steps]
    start = names.index(a.from_step) if a.from_step else 0
    rec_path = RESULTS / (f"cc_s39_chain_{tag}" + (f"_from_{a.from_step}" if a.from_step else "") + ".json")
    hashes_before = check_module_hashes()
    if rec_path.exists():
        raise SystemExit(f"REFUSED: chain record {rec_path} already exists")
    guards = tag_guards(tag)
    for s in plan_steps[:start]:
        miss = [o for o in s["outputs"] if not (RESULTS / o).exists()]
        if miss:
            raise SystemExit(f"REFUSED: --from-step {a.from_step}: earlier step {s['name']} has no output {miss}")
    exist = [o for s in plan_steps[start:] for o in s["outputs"] if (RESULTS / o).exists()]
    if exist:
        raise SystemExit("REFUSED: outputs of steps to run already exist:\n  " + "\n  ".join(exist))
    rr = json.loads(Path(reg_record).read_text(encoding="utf-8")) if Path(reg_record).exists() else None
    if rr is None or rr.get("status") != "ok" or rr.get("module_sha256_before") != hashes_before:
        raise SystemExit(f"REFUSED: {reg_record} is not a passing --regress record made with the current module files")
    record = {"runner": f"scripts/20_analysis/{THIS_FILE.name}", "runner_sha256": sha256_file(THIS_FILE), "plan": PLAN,
              "mode": "new tag", "tag": tag, "main_tag": NEW[tag]["main"], "from_step": a.from_step, "started": now(),
              "python": platform.python_version(), "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
              "workers": a.workers, "guards": guards, "regress_record": {"path": reg_record, "sha256": sha256_file(reg_record)},
              "module_sha256_before": hashes_before, "registry_changes": [], "steps": [], "status": "running"}

    def finish(status: str) -> int:
        problems = finish_hashes(record, hashes_before)
        record["finished"] = now()
        record["status"] = status if not problems else f"FAILED: {problems}"
        write_record(rec_path, record)
        return 0 if record["status"] == "ok" else 1

    mods = {s["module"]: import_checked(s["module"]) for s in plan_steps}
    print(f"=== S39 chain {tag} (main {NEW[tag]['main']}), outputs in {RESULTS} ({now()}) ===", flush=True)
    apply_registry(mods["cc_s8_fs_levels"], "TAG_SEEDS", tag, list(SEEDS), record["registry_changes"])
    apply_registry(mods["cc_s39_class_weight"], "TAG_SEEDS", tag, list(SEEDS), record["registry_changes"])
    apply_registry(mods["cc_s39_class_weight"], "DATASET", tag, NEW[tag]["key"], record["registry_changes"])
    for i, s in enumerate(plan_steps):
        srec = {"step": s["name"], "module": s["module"], "argv": s["argv"]}
        if i < start:
            srec.update({"status": "skipped (--from-step)", "outputs": [file_record(RESULTS / o) for o in s["outputs"]]})
            record["steps"].append(srec)
            continue
        print(f"\n[{s['name']}] {s['module']} {' '.join(s['argv'])}  ({now()})", flush=True)
        t0, srec["started"] = time.time(), now()
        err = None
        try:
            call_main(mods[s["module"]], s["argv"], s["sys_argv"])
        except SystemExit as e:
            if e.code not in (None, 0):
                err = str(e.code)
        except Exception:
            err = traceback.format_exc(limit=8)
        srec["finished"], srec["elapsed_sec"] = now(), round(time.time() - t0, 1)
        miss = [o for o in s["outputs"] if not (RESULTS / o).exists()]
        if err is None and miss:
            err = f"expected output missing: {miss}"
        if err is not None:
            srec.update({"status": "FAILED", "error": err})
            record["steps"].append(srec)
            print(f"[{s['name']}] FAILED: {err}", flush=True)
            return finish(f"FAILED at {s['name']}")
        srec.update({"status": "ok", "outputs": [file_record(RESULTS / o) for o in s["outputs"]]})
        record["steps"].append(srec)
        print(f"[{s['name']}] ok ({srec['elapsed_sec']}s)", flush=True)
    return finish("ok")


# ------------------------------------------------------------------------------------- driver
def build_parser():
    ap = argparse.ArgumentParser(description="S39 chain runner (A1, S8, S39) and the plan regressions on the main tags")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--tag", choices=sorted(NEW), help="new tag (after its 20 seeds are merged)")
    g.add_argument("--regress", action="store_true", help="plan regressions (1), (2), (3) and S34 (1) on the main tags")
    ap.add_argument("--out-root", default=None, help="--regress only: empty folder outside C:/AIMLAB")
    ap.add_argument("--regress-record", default=None, help="--tag only: record of a passing --regress run")
    ap.add_argument("--workers", type=int, default=2, help="worker processes (1 or 2)")
    ap.add_argument("--from-step", choices=STEP_NAMES[1:], default=None, help="--tag only: resume after a failure")
    return ap


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    if not 1 <= a.workers <= 2:
        raise SystemExit("REFUSED: 1 or 2 worker processes")
    if a.regress:
        if not a.out_root or a.regress_record or a.from_step:
            raise SystemExit("REFUSED: --regress needs --out-root and takes no --regress-record or --from-step")
        return run_regress(a)
    if a.out_root or not a.regress_record:
        raise SystemExit("REFUSED: --tag needs --regress-record and takes no --out-root")
    return run_tag(a)


if __name__ == "__main__":
    sys.exit(main())
