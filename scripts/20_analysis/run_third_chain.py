# -*- coding: utf-8 -*-
"""S24 analysis chain runner for the third dataset (plan docs/03_protocols/06_audit_response_plan_v14.md, sections 3.4, 3.5).

Runs the existing analysis scripts once per tag, in the fixed order of the plan, by importing them and calling main():

  A1_main     cc_a1_fixed_sequence  --mode main --tag <main>
  A1_control  cc_a1_fixed_sequence  --mode main --tag <control>          (S13 reads both A1 results)
  S8          cc_s8_fs_levels       --tag <main>                          (P1, P2)
  A2          cc_a2_real_task_gain  --tag <main>                          (S6, S7, S11 read it)
  S6          cc_s6_early_deferral  --tag <main>                          (P4 inputs)
  S11         cc_s11_fine_fixed     --tag <main>
  S7          cc_s7_cost_diagnostics --tag <main>
  S18         cc_s18_equal_coverage_shots --tag <main>                    (P3)
  S14         cc_s14_classwise      --tag <main>
  S13         cc_s13_common_target  --pair <control> <main>
  hooks       cc_s20_cal_selected_comparator, cc_s21_fixed_only_grid, cc_s23_sequential_baselines: only if the file exists
              at run time, with --tag <main>

What the runner changes (plan 3.5): only tag and seed registry values of the imported modules, among TAG_SEEDS, TAG_INFO,
DATASET, PAIRS, TAGS, MAIN_TAGS. Every change is printed and recorded (old and new value). For the third-dataset tags:
  S8.TAG_SEEDS, S6.TAG_SEEDS, S11.TAG_SEEDS, S18.TAG_SEEDS, S14.TAG_SEEDS  <main> -> seeds 0..19
  A2.TAG_INFO   <main> -> {"ref": None, "dataset": <key>, "n_qubits": 8}   (no single-wire reference and no E1 file exist,
                so A2's gates G1 and G2 are not defined; P1 of A2 is still computed)
  S6.DATASET, S11.DATASET <main> -> <key>;  S14.DATASET <main> -> display name
  S7.TAGS += (<main>,);  S18.MAIN_TAGS += (<main>,) (S18 then reads (lambda, dshot, c_lad, B) from the S7 output of the
                chain and checks it against S11, the same path as the existing main tags);  S13.PAIRS += [(<control>, <main>)]
  hooks: TAG_SEEDS <main> -> 0..19 and, where it exists, DATASET <main> -> <key>; a hook's TAGS / MAIN_TAGS are never
         changed (S23's MAIN_TAGS defines its two-task reading rule)
No --label and no --out-dir is passed; every script writes its default results/ path and refuses to overwrite.

Before anything is imported the SHA-256 of every module in MODULE_SHA256 is compared with the table below (fixed when
the runner was written; the four frozen files equal decision D21); after the run the hashes are checked again and the run
fails if a project module outside the table was imported. A hook runs only if its SHA-256 equals HOOK_SHA256[name] or a
value given with --hook-sha256 NAME=HEX (the hook scripts were still being written when this runner was written).

S18 has no rule for a seed whose ladder is not certified (it stops). The runner therefore reads the S11 output first: if a
ladder is not certified, S18 is skipped (P3 does not hold by plan 3.4) and the S18 functions (`scan_task18`,
`summarise_tag`, imported) are applied to the certified seeds only, written to cc_s24_s18_certified_subset_<main>.json
(the "values of the certified seeds" that plan 3.4 lists as a reported item).

The chain stops at the first failure. A record with every step, output SHA-256 and real time is written to
results/cc_s24_chain_<main>.json (exclusive create; with --from-step the name gets _from_<step>).

Test mode (existing tags only, sb_ts with control sb_ctl or q12_ts with control q12_ctl):
  --dry-tag sb_ts --out-root <empty folder outside results/>
copies the dumps of both tags (and the merged training JSON of the main tag) into <out-root>/instances, then runs the
same chain with every imported module's RESULTS (and paths derived from it, e.g. A1.LOG_PATH) monkeypatched to
<out-root>, so nothing in results/ is read for outputs or written. Afterwards it checks that the files of these tags in
results/ are unchanged and compares the outputs with the stored results (per_seed and summary blocks, exact).

Usage:
  python scripts/20_analysis/run_third_chain.py --tag mg_ts
  python scripts/20_analysis/run_third_chain.py --dry-tag sb_ts --out-root C:/AIMLAB/.tmp/qs_s24_dry/run1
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
for _p in (str(EXP), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

PLAN = "docs/03_protocols/06_audit_response_plan_v14.md sections 3.4 and 3.5 (S24 analysis chain)"
N_SEEDS = 20
ALLOWED_REGISTRIES = ("TAG_SEEDS", "TAG_INFO", "DATASET", "PAIRS", "TAGS", "MAIN_TAGS")

THIRD = {"mg_ts": {"control": "mg_ctl", "key": "mg", "n_qubits": 8, "display": "MAGIC Gamma Telescope"},
         "ht_ts": {"control": "ht_ctl", "key": "ht", "n_qubits": 8, "display": "HTRU2"}}
DRY = {"sb_ts": {"control": "sb_ctl", "key": "sb", "n_qubits": 8, "display": "Spambase"},
       "q12_ts": {"control": "q12_ctl", "key": "cc", "n_qubits": 12, "display": "Credit Card"}}

# (folder, file) -> SHA-256, computed 2026-11-20 from the files that produced the stored sb_ts / q12_ts results
MODULE_SHA256 = {
    ("20_analysis", "cc_a1_fixed_sequence.py"): "98614a513f85d544853ec1aa417f3e65951e2c72bd90020643407a936ff36a82",
    ("20_analysis", "cc_a2_real_task_gain.py"): "9fc65e300aba5c749bbf4e4b743135e6d990a11573b72126365eea93f8b3dd06",
    ("20_analysis", "cc_e1_joint_grid.py"): "8f3ac2344b3f0d72d99e1f50faeae50125bad23446bdaa017bc9be517696d435",
    ("20_analysis", "cc_e2_heterogeneity.py"): "c40f9c43e749b36525f32aa593e4385b62bb9aad13acdcd969248015eff8e165",
    ("20_analysis", "cc_e2r_perseed.py"): "d60448b0df43f423948831031044bb6bd0aef899318ff75191a364bfca3f69aa",
    ("20_analysis", "cc_ladder_dp.py"): "ce9fb7c3d94ca5d464848e225f045d0dc08a41e8953c9c2ac821959349cc8f47",
    ("20_analysis", "cc_risk_control.py"): "dd60b3edf6f87504b3742ff070f50647907bee3f153b1c33c3b603058d40789a",
    ("20_analysis", "cc_s11_fine_fixed.py"): "1f849ef7925fd9e3a05a60fc7cfee1b463f9eadfcdac0294e989bcf0f1ba68c8",
    ("20_analysis", "cc_s13_common_target.py"): "fcfde9b8e330cb4fc3e0424f48195d2a897bb2e84a27e56bb3239804d48717ef",
    ("20_analysis", "cc_s14_classwise.py"): "0f554d3ed5ed3ef5baea867e20e11aad020e4821cd9138e35cf8bcfa7577a886",
    ("20_analysis", "cc_s17_frontier_gap.py"): "4080ff2379b67fd7db22ec64610bebbfeb9a43f7868c2131ad0fe2481098a715",
    ("20_analysis", "cc_s18_equal_coverage_shots.py"): "6b83e480734c65f3e250b13a30efd2f3eb3180c170fdc5a9e9f82f4a1a79144a",
    ("20_analysis", "cc_s3_confirm_summary.py"): "5d0ee99e6a618a4c27f91ae6f898d9af9699717fcaa3ec650b71a7a27f64cdc9",
    ("20_analysis", "cc_s6_early_deferral.py"): "d958406464197615c8f77141f71e658b19873613a9bfab9ea0263ac7e3c31cf9",
    ("20_analysis", "cc_s7_cost_diagnostics.py"): "32a852af29ebf9ec5b7c677e61bda9cbf150f19bfb2367dc5ec588c077ab2290",
    ("20_analysis", "cc_s8_fs_levels.py"): "fda9908b603326fc85ad789fcda96152f23c933019fcdd35713779a689f18f0f",
    ("10_experiments", "cc_core.py"): "c5e7cbac9747044d3aac431b901efb0e6ab3e22487eb7d51aa03999fce39c522",
}
FROZEN_D21 = ("cc_s6_early_deferral.py", "cc_e2_heterogeneity.py", "cc_risk_control.py", "cc_a2_real_task_gain.py")
HOOKS = (("S20", "cc_s20_cal_selected_comparator"), ("S21", "cc_s21_fixed_only_grid"),
         ("S23", "cc_s23_sequential_baselines"))
HOOK_SHA256 = {"S20": None, "S21": None, "S23": None}    # fill at the freeze if the hook scripts are final by then
STEP_NAMES = ("A1_main", "A1_control", "S8", "A2", "S6", "S11", "S7", "S18", "S14", "S13")
COMPARE_KEYS = {"A1_main": ("per_seed", "summary"), "A1_control": ("per_seed", "summary"),
                "S8": ("per_seed", "summary"), "A2": ("per_seed", "P1", "margin_shape_test_pooled"),
                "S6": ("per_seed", "summary", "checks"), "S11": ("per_seed", "summary"),
                "S7": ("per_seed", "summary"), "S18": ("per_seed", "summary"), "S14": ("per_seed", "summary"),
                "S13": ("per_seed", "summary")}
IGNORED_KEYS = {"elapsed_sec"}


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
    """SHA-256 of every table module; SystemExit on a difference (called before the modules are imported)."""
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
            if p.parent in (HERE, EXP):
                out[f"{p.parent.name}/{p.name}"] = p
    return out


def import_checked(name: str):
    mod = importlib.import_module(name)
    exp = (HERE / f"{name}.py").resolve()
    if Path(mod.__file__).resolve() != exp:
        raise SystemExit(f"REFUSED: imported {name} from {mod.__file__}, not from {exp}")
    return mod


def _jsonable(v):
    return json.loads(json.dumps(v, default=str))


def apply_registry(mod, reg: str, op: str, key, value, changes: list) -> None:
    """Change one registry value of `mod` (dict set or sequence add) and record it."""
    if reg not in ALLOWED_REGISTRIES:
        raise SystemExit(f"REFUSED: {reg} is not a tag or seed registry the plan allows to change")
    cur = getattr(mod, reg)
    rec = {"module": Path(mod.__file__).name, "name": reg, "op": op}
    if op == "dict_set":
        rec.update({"key": key, "old": _jsonable(cur.get(key, "<absent>")), "new": _jsonable(value)})
        cur[key] = value
    elif op == "seq_add":
        rec.update({"item": _jsonable(value), "old": _jsonable(list(cur))})
        if value in cur:
            rec["note"] = "already present, unchanged"
        elif isinstance(cur, tuple):
            setattr(mod, reg, tuple(cur) + (value,))
        else:
            cur.append(value)
        rec["new"] = _jsonable(list(getattr(mod, reg)))
    else:
        raise ValueError(op)
    changes.append(rec)
    print(f"  registry change: {rec['module']}.{reg} {op} "
          + (f"[{key!r}] {rec['old']} -> {rec['new']}" if op == "dict_set" else f"+ {value!r} -> {rec['new']}"),
          flush=True)


def registry_plan(main: str, info: dict) -> dict:
    seeds = list(range(N_SEEDS))
    return {
        "cc_s8_fs_levels": [("TAG_SEEDS", "dict_set", main, seeds)],
        "cc_a2_real_task_gain": [("TAG_INFO", "dict_set", main,
                                  {"ref": None, "dataset": info["key"], "n_qubits": info["n_qubits"]})],
        "cc_s6_early_deferral": [("TAG_SEEDS", "dict_set", main, seeds), ("DATASET", "dict_set", main, info["key"])],
        "cc_s11_fine_fixed": [("TAG_SEEDS", "dict_set", main, seeds), ("DATASET", "dict_set", main, info["key"])],
        "cc_s7_cost_diagnostics": [("TAGS", "seq_add", None, main)],
        "cc_s18_equal_coverage_shots": [("TAG_SEEDS", "dict_set", main, seeds), ("MAIN_TAGS", "seq_add", None, main)],
        "cc_s14_classwise": [("TAG_SEEDS", "dict_set", main, seeds), ("DATASET", "dict_set", main, info["display"])],
        "cc_s13_common_target": [("PAIRS", "seq_add", None, (info["control"], main))],
    }


def steps(main: str, ctl: str) -> list:
    return [
        {"name": "A1_main", "module": "cc_a1_fixed_sequence", "sys_argv": True,
         "argv": ["--mode", "main", "--tag", main], "outputs": [f"cc_a1_fixed_sequence_{main}.json"]},
        {"name": "A1_control", "module": "cc_a1_fixed_sequence", "sys_argv": True,
         "argv": ["--mode", "main", "--tag", ctl], "outputs": [f"cc_a1_fixed_sequence_{ctl}.json"]},
        {"name": "S8", "module": "cc_s8_fs_levels", "argv": ["--tag", main], "outputs": [f"cc_s8_fs_levels_{main}.json"]},
        {"name": "A2", "module": "cc_a2_real_task_gain", "sys_argv": True, "argv": ["--tag", main],
         "outputs": [f"cc_a2_real_task_gain_{main}.json"]},
        {"name": "S6", "module": "cc_s6_early_deferral", "argv": ["--tag", main],
         "outputs": [f"cc_s6_early_deferral_{main}.json"]},
        {"name": "S11", "module": "cc_s11_fine_fixed", "argv": ["--tag", main], "outputs": [f"cc_s11_fine_fixed_{main}.json"]},
        {"name": "S7", "module": "cc_s7_cost_diagnostics", "argv": ["--tag", main],
         "outputs": [f"cc_s7_cost_diagnostics_{main}.json"]},
        {"name": "S18", "module": "cc_s18_equal_coverage_shots", "argv": ["--tag", main],
         "outputs": [f"cc_s18_equal_coverage_shots_{main}.json"]},
        {"name": "S14", "module": "cc_s14_classwise", "argv": ["--tag", main], "outputs": [f"cc_s14_classwise_{main}.json"]},
        {"name": "S13", "module": "cc_s13_common_target", "argv": ["--pair", ctl, main],
         "outputs": [f"cc_s13_common_target_{ctl}_vs_{main}.json"]},
    ]


def call_main(mod, spec: dict) -> None:
    if spec.get("sys_argv"):
        old = sys.argv
        sys.argv = [Path(mod.__file__).name] + list(spec["argv"])
        try:
            mod.main()
        finally:
            sys.argv = old
    else:
        mod.main(list(spec["argv"]))


def file_record(p: Path) -> dict:
    st = p.stat()
    return {"file": p.name, "sha256": sha256_file(p), "bytes": st.st_size,
            "mtime": _dt.datetime.fromtimestamp(st.st_mtime).astimezone().isoformat(timespec="seconds")}


THIS_FILE = Path(__file__).resolve()


def redirect_results(real: Path, new: Path, changes: list) -> None:
    """Dry mode only: every imported project module's Path attributes under real results/ are re-rooted to `new`.

    The runner itself is excluded (it keeps the real results/ path for the safety snapshot and the comparison).
    """
    real_r = real.resolve()
    for mod in list(sys.modules.values()):
        f = getattr(mod, "__file__", None)
        if not f:
            continue
        p = Path(f).resolve()
        if p.parent not in (HERE, EXP) or p == THIS_FILE:
            continue
        for attr in list(vars(mod)):
            val = getattr(mod, attr)
            if isinstance(val, Path):
                try:
                    rel = val.resolve().relative_to(real_r)
                except ValueError:
                    continue
                target = new / rel
                if val != target:
                    setattr(mod, attr, target)
                    changes.append({"module": p.name, "attr": attr, "old": str(val), "new": str(target)})


CHAIN_OUTPUT_PREFIXES = ("cc_a1_fixed_sequence_", "cc_s8_fs_levels_", "cc_a2_real_task_gain_", "cc_s6_early_deferral_",
                         "cc_s11_fine_fixed_", "cc_s7_cost_diagnostics_", "cc_s18_equal_coverage_shots_",
                         "cc_s14_classwise_", "cc_s13_common_target_", "cc_s24_", "log_a1_fixed_sequence")
HOOK_OUTPUT_PREFIXES = ("cc_s20_", "cc_s21_", "cc_s23_")


def results_snapshot() -> dict:
    """(size, mtime_ns) of every file under results/ (dry-mode safety check)."""
    out = {}
    for p in RESULTS.rglob("*"):
        if p.is_file():
            st = p.stat()
            out[str(p.relative_to(RESULTS)).replace("\\", "/")] = (st.st_size, st.st_mtime_ns)
    return out


def snapshot_diff(snap0: dict, snap1: dict, tags, hooks_ran: bool) -> dict:
    """Violations: a pre-existing file the chain could touch (name with one of `tags`, a chain output prefix, or the A1
    log) changed or vanished, or a file with a chain (or, if hooks ran, hook) output prefix and one of `tags` appeared.
    Other differences come from other processes writing to results/ and are only reported."""
    pats = [re.compile(rf"(^|_){re.escape(t)}(_|\.|$)") for t in tags]

    def has_tag(rel):
        return any(pt.search(Path(rel).name) for pt in pats)

    def chain_like(rel, prefixes):
        return Path(rel).name.startswith(prefixes)

    prefixes = CHAIN_OUTPUT_PREFIXES + (HOOK_OUTPUT_PREFIXES if hooks_ran else ())
    changed = sorted(k for k in snap0 if snap1.get(k) != snap0[k])
    new = sorted(set(snap1) - set(snap0))
    viol_changed = [k for k in changed if has_tag(k) or chain_like(k, CHAIN_OUTPUT_PREFIXES)]
    viol_new = [k for k in new if has_tag(k) and chain_like(k, prefixes)]
    return {"violations_changed_or_deleted": viol_changed, "violations_new": viol_new,
            "other_changed_files": [k for k in changed if k not in viol_changed],
            "other_new_files": [k for k in new if k not in viol_new],
            "ok": not viol_changed and not viol_new}


def deep_compare(a, b, path="", out=None):
    """Exact comparison of two JSON trees; returns {n_leaves, n_mismatch, max_abs_diff, first}."""
    if out is None:
        out = {"n_leaves": 0, "n_mismatch": 0, "max_abs_diff": 0.0, "first": []}
    if isinstance(b, dict) and isinstance(a, dict):
        for k in sorted(set(a) | set(b)):
            if k in IGNORED_KEYS:
                continue
            if k not in a or k not in b:
                out["n_mismatch"] += 1
                if len(out["first"]) < 8:
                    out["first"].append(f"{path}/{k}: present only in {'dry' if k in a else 'stored'}")
                continue
            deep_compare(a[k], b[k], f"{path}/{k}", out)
    elif isinstance(b, list) and isinstance(a, list):
        if len(a) != len(b):
            out["n_mismatch"] += 1
            out["first"].append(f"{path}: length {len(a)} vs {len(b)}")
            return out
        for i, (x, y) in enumerate(zip(a, b)):
            deep_compare(x, y, f"{path}[{i}]", out)
    else:
        out["n_leaves"] += 1
        num = (isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool)
               and not isinstance(b, bool))
        if num and a is not None and b is not None:
            out["max_abs_diff"] = max(out["max_abs_diff"], abs(float(a) - float(b)))
        if a != b:
            out["n_mismatch"] += 1
            if len(out["first"]) < 8:
                out["first"].append(f"{path}: dry {a!r} vs stored {b!r}")
    return out


def compare_with_stored(out_root: Path, main: str, ctl: str) -> dict:
    res = {}
    for spec in steps(main, ctl):
        name = spec["outputs"][0]
        dry_p, st_p = out_root / name, RESULTS / name
        if not dry_p.exists() or not st_p.exists():
            res[spec["name"]] = {"file": name, "compared": False,
                                 "reason": f"dry output exists {dry_p.exists()}, stored exists {st_p.exists()}"}
            continue
        a = json.loads(dry_p.read_text(encoding="utf-8"))
        b = json.loads(st_p.read_text(encoding="utf-8"))
        blocks = {}
        for k in COMPARE_KEYS[spec["name"]]:
            if k not in a or k not in b:
                blocks[k] = {"present_dry": k in a, "present_stored": k in b}
                continue
            blocks[k] = deep_compare(a[k], b[k])
        res[spec["name"]] = {"file": name, "compared": True, "blocks": blocks,
                             "identical": all(isinstance(v, dict) and v.get("n_mismatch") == 0 for v in blocks.values()),
                             "keys_only_in_stored": sorted(set(b) - set(a)), "keys_only_in_dry": sorted(set(a) - set(b))}
    return res


# ------------------------------------------------------------------------------------- S18 decision and subset
def s11_uncertified(out_dir: Path, main: str) -> list:
    s11 = json.loads((out_dir / f"cc_s11_fine_fixed_{main}.json").read_text(encoding="utf-8"))
    return [int(r["seed"]) for r in s11["per_seed"] if not r["ladder"]["certified"]]


def s18_certified_subset(main: str, rd: Path, od: Path, workers: int = 4, seeds=None) -> dict:
    """S18's definition on the seeds whose ladder IS certified (S18.scan_task18, c_lad and B from S7.analyse_seed).

    Used only when S11 has an uncertified ladder (S18 itself stops then). `seeds` restricts the seeds (tests only).
    """
    import cc_s17_frontier_gap as S17
    import cc_s18_equal_coverage_shots as S18
    name = f"cc_s24_s18_certified_subset_{main}" + ("_partial" if seeds is not None else "") + ".json"
    out_path = od / name
    if out_path.exists():
        raise SystemExit(f"REFUSED: output {out_path} already exists")
    s11_path = rd / f"cc_s11_fine_fixed_{main}.json"
    s11 = json.loads(s11_path.read_text(encoding="utf-8"))
    lad = {int(r["seed"]): r["ladder"] for r in s11["per_seed"]}
    cert = [s for s in sorted(lad) if lad[s]["certified"]]
    use = cert if seeds is None else [s for s in seeds if s in cert]
    dumps = S17.seed_files(rd / "instances", main)
    tasks = [{"tag": main, "h": S18.KEY, "seed": s, "dump": str(dumps[s]), "lambda": float(lad[s]["lambda"]),
              "dshot": float(lad[s]["dshot"]), "stored": None, "stored_fixed_cov_exact": None,
              "one_draw": {"test_cov": float(lad[s]["test_cov"]), "test_shots": float(lad[s]["test_shots"])},
              "m_cap": S18.M_CAP, "progress_file": None} for s in use]
    t0 = time.time()
    ph = S17.run_tasks(S18.scan_task18, tasks, workers, "S18 certified subset", lambda m: print(m, flush=True))
    rows = [ph[(S18.KEY, s)] for s in use]
    out = {"config": {"tag": main, "plan": PLAN + "; plan 3.4 P3 reported item when a ladder is not certified",
                      "definition": "cc_s18_equal_coverage_shots.scan_task18 with stored=None: (lambda, dshot) from "
                                    f"{s11_path.name} per_seed[].ladder, c_lad and B from cc_s7_cost_diagnostics."
                                    "analyse_seed, M_eq scanned M = 1..4096; summary cc_s18.summarise_tag",
                      "uncertified_seeds": [s for s in sorted(lad) if not lad[s]["certified"]],
                      "seeds_used": use, "m_cap": S18.M_CAP, "workers": workers},
           "provenance": {"script": f"scripts/20_analysis/{Path(__file__).name}", "created": now(),
                          "s11_sha256": sha256_file(s11_path),
                          "dumps_sha256": {Path(t["dump"]).name: sha256_file(t["dump"]) for t in tasks},
                          "elapsed_sec": round(time.time() - t0, 1)},
           "summary": S18.summarise_tag(rows) if rows else None, "per_seed": rows}
    od.mkdir(parents=True, exist_ok=True)
    with open(out_path, "x", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(out, indent=1, allow_nan=False))
    print(f"wrote {out_path}", flush=True)
    return out


# ------------------------------------------------------------------------------------- hooks
def run_hook(hname: str, modname: str, main: str, info: dict, out_dir: Path, dry: bool, pins: dict,
             real_results: Path, changes: list, redirects: list) -> dict:
    path = HERE / f"{modname}.py"
    rec = {"hook": hname, "file": path.name}
    if not path.exists():
        rec.update({"status": "absent, not run"})
        return rec
    h = sha256_file(path)
    rec["sha256"] = h
    pin = pins.get(hname) or HOOK_SHA256.get(hname)
    if pin is not None and h != pin:
        rec.update({"status": "FAILED", "error": f"SHA-256 {h} differs from the pinned {pin}"})
        return rec
    if pin is None and not dry:
        rec.update({"status": "present but hash not pinned (HOOK_SHA256 or --hook-sha256): not run"})
        return rec
    rec["pinned"] = pin is not None
    rec["imported"] = True
    try:
        mod = import_checked(modname)
        if dry:
            redirect_results(real_results, out_dir, redirects)
        seeds = list(range(N_SEEDS))
        # registration only: TAG_SEEDS and DATASET. TAGS / MAIN_TAGS of a hook are never changed (in S23, MAIN_TAGS
        # defines the two-task reading rule, which the third tag must not enter).
        if not isinstance(getattr(mod, "TAG_SEEDS", None), dict):
            raise SystemExit(f"{modname} has no TAG_SEEDS dict; the runner does not know how to register the tag")
        apply_registry(mod, "TAG_SEEDS", "dict_set", main, seeds, changes)
        if isinstance(getattr(mod, "DATASET", None), dict):
            apply_registry(mod, "DATASET", "dict_set", main, info["key"], changes)
        rec["not_changed"] = [r for r in ("TAGS", "MAIN_TAGS") if hasattr(mod, r)]
    except BaseException:
        rec.update({"status": "FAILED", "error": "import or registry change: " + traceback.format_exc(limit=6)})
        return rec
    before = {p.name for p in out_dir.iterdir() if p.is_file()}
    t0, rec["started"] = time.time(), now()
    try:
        mod.main(["--tag", main])
    except SystemExit as e:
        if e.code not in (None, 0):
            rec.update({"status": "FAILED", "error": str(e.code)})
    except Exception:
        rec.update({"status": "FAILED", "error": traceback.format_exc(limit=6)})
    rec["finished"], rec["elapsed_sec"] = now(), round(time.time() - t0, 1)
    new = sorted({p.name for p in out_dir.iterdir() if p.is_file()} - before)
    rec["new_outputs"] = [file_record(out_dir / n) for n in new]
    rec.setdefault("status", "ok")
    return rec


# ------------------------------------------------------------------------------------- driver
def build_parser():
    ap = argparse.ArgumentParser(description="S24 analysis chain runner")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--tag", choices=sorted(THIRD), help="third-dataset main tag (control tag is implied)")
    g.add_argument("--dry-tag", choices=sorted(DRY), help="test mode on an existing tag; needs --out-root")
    ap.add_argument("--out-root", default=None, help="dry mode only: empty folder outside results/")
    ap.add_argument("--from-step", choices=STEP_NAMES, default=None,
                    help="resume after a failure: earlier steps must have their outputs, later ones must not")
    ap.add_argument("--hook-sha256", action="append", default=[], metavar="NAME=HEX",
                    help="pin a hook script (S20, S21, S23) to this SHA-256 so that it runs")
    ap.add_argument("--no-hooks", action="store_true", help="dry mode only: skip the S20/S21/S23 hooks")
    return ap


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    dry = a.dry_tag is not None
    main_tag = a.dry_tag if dry else a.tag
    info = (DRY if dry else THIRD)[main_tag]
    ctl = info["control"]
    if dry:
        if not a.out_root:
            raise SystemExit("REFUSED: --dry-tag needs --out-root")
        if a.from_step:
            raise SystemExit("REFUSED: --from-step is for the third-dataset mode only (a dry run starts empty)")
        out_dir = Path(a.out_root).resolve()
        try:
            out_dir.relative_to(RESULTS.resolve())
            raise SystemExit(f"REFUSED: --out-root {out_dir} is inside results/")
        except ValueError:
            pass
        if out_dir.exists() and any(out_dir.iterdir()):
            raise SystemExit(f"REFUSED: --out-root {out_dir} is not empty")
    else:
        if a.out_root or a.no_hooks:
            raise SystemExit("REFUSED: --out-root and --no-hooks are for the dry mode only")
        out_dir = RESULTS
    pins = {}
    for item in a.hook_sha256:
        k, _, v = item.partition("=")
        if k not in HOOK_SHA256 or not re.fullmatch(r"[0-9a-f]{64}", v):
            raise SystemExit(f"REFUSED: --hook-sha256 {item!r} must be NAME=<64 hex> with NAME in {sorted(HOOK_SHA256)}")
        pins[k] = v

    plan_steps = steps(main_tag, ctl)
    names = [s["name"] for s in plan_steps]
    start = names.index(a.from_step) if a.from_step else 0
    rec_name = f"cc_s24_chain_{main_tag}" + (f"_from_{a.from_step}" if a.from_step else "") + ".json"
    rec_path = out_dir / rec_name

    # ---- guards before any import of the analysis modules
    hashes_before = check_module_hashes()
    if rec_path.exists():
        raise SystemExit(f"REFUSED: chain record {rec_path} already exists")
    if not dry:
        for s in plan_steps[:start]:
            miss = [o for o in s["outputs"] if not (out_dir / o).exists()]
            if miss:
                raise SystemExit(f"REFUSED: --from-step {a.from_step}: earlier step {s['name']} has no output {miss}")
        exist = [o for s in plan_steps[start:] for o in s["outputs"] if (out_dir / o).exists()]
        if exist:
            raise SystemExit("REFUSED: outputs of steps to run already exist (each script runs once per tag):\n  "
                             + "\n  ".join(exist))
        for tag in (main_tag, ctl):
            n = len(list((RESULTS / "instances").glob(f"cc_{tag}_seed*.npz")))
            if n != N_SEEDS:
                raise SystemExit(f"REFUSED: {n} dumps of {tag} in results/instances, expected {N_SEEDS}")

    record = {"runner": f"scripts/20_analysis/{Path(__file__).name}", "runner_sha256": sha256_file(Path(__file__)),
              "plan": PLAN, "mode": "dry (existing tag, outputs in a temporary folder)" if dry else "third dataset",
              "main_tag": main_tag, "control_tag": ctl, "dataset_key": info["key"], "out_dir": str(out_dir),
              "from_step": a.from_step, "started": now(), "python": platform.python_version(),
              "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
              "module_sha256_before": hashes_before, "registry_changes": [], "dry_redirects": [],
              "steps": [], "hooks": [], "status": "running"}
    snap0 = None
    if dry:
        snap0 = results_snapshot()
        (out_dir / "instances").mkdir(parents=True, exist_ok=True)
        copied = []
        pat = {t: re.compile(rf"^cc_{re.escape(t)}_seed(\d+)\.npz$") for t in (main_tag, ctl)}
        for t in (main_tag, ctl):
            for p in sorted((RESULTS / "instances").glob(f"cc_{t}_seed*.npz")):
                if pat[t].match(p.name):
                    shutil.copy2(p, out_dir / "instances" / p.name)
                    copied.append(p.name)
        merged = RESULTS / f"cc_{main_tag}.json"
        if merged.exists():
            shutil.copy2(merged, out_dir / merged.name)
            copied.append(merged.name)
        record["dry_copied_inputs"] = copied
        print(f"dry mode: copied {len(copied)} input files into {out_dir}", flush=True)

    def finish(status: str) -> int:
        record["status"] = status
        record["finished"] = now()
        record["module_sha256_after"] = {k: sha256_file(module_path(*k.split("/", 1)))
                                         for k in hashes_before}
        record["module_hashes_unchanged"] = record["module_sha256_after"] == hashes_before
        imported = project_modules()
        allowed = {f"{f}/{n}" for f, n in MODULE_SHA256} | {f"20_analysis/{THIS_FILE.name}"}
        extra = sorted(set(imported) - allowed)
        record["imported_project_modules"] = {k: sha256_file(p) for k, p in sorted(imported.items())}
        record["imported_outside_table"] = extra
        hooks_imported = any("imported" in h for h in record["hooks"])
        # without hooks every imported project module must be in the table; a hook may import further modules
        # (their SHA-256 are recorded above)
        unexpected = [] if hooks_imported else extra
        if not record["module_hashes_unchanged"]:
            record["status"] = status = "FAILED: a module file changed during the run"
        if unexpected:
            record["status"] = status = f"FAILED: project modules outside the table were imported: {unexpected}"
        if dry:
            diff = snapshot_diff(snap0, results_snapshot(), (main_tag, ctl), hooks_imported)
            record["real_results_check"] = diff
            record["real_results_unchanged"] = diff["ok"]
            if not diff["ok"]:
                record["status"] = status = "FAILED: the dry run changed or created chain files in results/"
            record["comparison_with_stored"] = compare_with_stored(out_dir, main_tag, ctl)
        out_dir.mkdir(parents=True, exist_ok=True)
        with open(rec_path, "x", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(record, indent=1, ensure_ascii=False, default=str))
        print(f"chain record: {rec_path}  status: {record['status']}", flush=True)
        return 0 if record["status"] == "ok" else 1

    # ---- imports and registry changes
    mods = {}
    for s in plan_steps:
        if s["module"] not in mods:
            mods[s["module"]] = import_checked(s["module"])
    if dry:
        redirect_results(RESULTS, out_dir, record["dry_redirects"])
        for r in record["dry_redirects"]:
            print(f"  dry redirect: {r['module']}.{r['attr']} {r['old']} -> {r['new']}", flush=True)
    print(f"=== S24 chain {record['mode']}: main {main_tag}, control {ctl}, outputs in {out_dir} ===", flush=True)
    for modname, items in registry_plan(main_tag, info).items():
        for reg, op, key, value in items:
            apply_registry(mods[modname], reg, op, key, value, record["registry_changes"])

    # ---- steps
    for i, s in enumerate(plan_steps):
        srec = {"step": s["name"], "module": s["module"], "argv": s["argv"]}
        if i < start:
            srec.update({"status": "skipped (--from-step): output of an earlier run",
                         "outputs": [file_record(out_dir / o) for o in s["outputs"]]})
            record["steps"].append(srec)
            continue
        if s["name"] == "S18":
            unc = s11_uncertified(out_dir, main_tag)
            if unc:
                srec.update({"status": "skipped: ladder not certified in seeds " + str(unc)
                             + " (S18 stops on such seeds; P3 does not hold by plan 3.4)"})
                print(f"[S18] {srec['status']}", flush=True)
                t0, srec["started"] = time.time(), now()
                try:
                    s18_certified_subset(main_tag, out_dir, out_dir)
                    srec["subset_output"] = file_record(out_dir / f"cc_s24_s18_certified_subset_{main_tag}.json")
                except BaseException:
                    srec["subset_error"] = traceback.format_exc(limit=6)
                    record["steps"].append(srec)
                    return finish("FAILED at S18 certified subset")
                srec["finished"], srec["elapsed_sec"] = now(), round(time.time() - t0, 1)
                record["steps"].append(srec)
                continue
        print(f"\n[{s['name']}] {s['module']} {' '.join(s['argv'])}  ({now()})", flush=True)
        if dry:                                           # modules imported lazily by an earlier step (e.g. cc_core)
            redirect_results(RESULTS, out_dir, record["dry_redirects"])
        t0, srec["started"] = time.time(), now()
        err = None
        try:
            call_main(mods[s["module"]], s)
        except SystemExit as e:
            if e.code not in (None, 0):
                err = str(e.code)
        except Exception:
            err = traceback.format_exc(limit=8)
        srec["finished"], srec["elapsed_sec"] = now(), round(time.time() - t0, 1)
        miss = [o for o in s["outputs"] if not (out_dir / o).exists()]
        if err is None and miss:
            err = f"expected output missing: {miss}"
        if err is not None:
            srec.update({"status": "FAILED", "error": err})
            record["steps"].append(srec)
            print(f"[{s['name']}] FAILED: {err}", flush=True)
            return finish(f"FAILED at {s['name']}")
        srec.update({"status": "ok", "outputs": [file_record(out_dir / o) for o in s["outputs"]]})
        record["steps"].append(srec)
        print(f"[{s['name']}] ok ({srec['elapsed_sec']}s): " + ", ".join(
            f"{o['file']} {o['sha256'][:16]}" for o in srec["outputs"]), flush=True)

    # ---- hooks
    if not (dry and a.no_hooks):
        for hname, modname in HOOKS:
            print(f"\n[hook {hname}] {modname}", flush=True)
            h = run_hook(hname, modname, main_tag, info, out_dir, dry, pins, RESULTS,
                         record["registry_changes"], record["dry_redirects"])
            record["hooks"].append(h)
            print(f"[hook {hname}] {h['status']}", flush=True)
            if h["status"] == "FAILED":
                return finish(f"FAILED at hook {hname}")
    return finish("ok")


if __name__ == "__main__":
    sys.exit(main())
