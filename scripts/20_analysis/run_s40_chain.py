# -*- coding: utf-8 -*-
"""S40 analysis chain runner (plan docs/03_protocols/06_audit_response_plan_v18c.md, section 2: "분석", "실행 순서와 등록",
"그림 5의 계산", "보조 목표의 주입", "판독 규칙").

Stages
  --stage regression   sb_ts with its own stored alpha injected (plan "회귀"): copies of the sb_ts dumps in
                       <aux-root>/regression_sb_ts/instances (SHA-256 checked), A1.alpha_from_dev replaced at run time by a
                       function (d, scale=None) returning the stored alpha of cc_a1_fixed_sequence_sb_ts.json, A1 (--log in
                       the folder), S8 and S32 (--workers 1) with --results-dir/--out-dir = the folder. Gate: the S8 output
                       equals the stored cc_s8_fs_levels_sb_ts.json (alpha, n_certified, chain_prefix_len and by_budget of
                       every procedure, every seed and budget, exact); the A1 and S32 outputs are also compared with the
                       stored files. Record: <results-dir>/cc_s40_regression_sb_ts.json (exclusive).
  --stage chain        one tag T. Requires a passing regression record written by this very runner file (same SHA-256)
                       with the same module hashes. Main target (alpha = 0.8 x dev error of the new dump, the modules'
                       own rule): A1 -> S8 -> A2 -> S11 -> S7 -> S18 -> S20 -> S32 with the default output names in
                       <results-dir>. Auxiliary target (the manuscript's alpha = stored alpha of the base tag, same seed):
                       A1, S8, S32 (--workers 1) in <aux-root>/<T>/ on SHA-checked copies of the dumps. Then the summary
                       <results-dir>/cc_s40_device_noise_<T>.json with the quantities of the reading rules N1 to N4.

Registry injection (run time only, every change recorded with old and new value, as run_third_chain.apply_registry):
  S8.TAG_SEEDS[T], A2.TAG_INFO[T] = {"ref": None, "dataset": key, "n_qubits": 8}, S11.TAG_SEEDS[T], S11.DATASET[T],
  S7.TAGS += (T,), S18.TAG_SEEDS[T], S18.MAIN_TAGS += (T,), S20.TAG_SEEDS[T], S32.TAG_SEEDS[T], S32.DATASET[T].
  S32.MAIN_TAGS is not changed (plan step 8).
Module hash table: run_third_chain.py's table + S20, S21 (run_s39_chain.py) + S32; checked before any import and after
the run; a project module imported from outside the table fails the run.

S18 (plan step 6): if S11 has a seed whose ladder is not certified, S18 itself stops; the runner then skips S18 and
applies S18.scan_task18 / S18.summarise_tag to the certified seeds only (stored=None: c_lad and B from S7.analyse_seed,
cross-checked against the chain's S7 output), written to cc_s40_s18_certified_subset_<T>.json.

Development mode (never the official tags): --dev-tag NAME --dev-base sb_ts|mg_ts with --results-dir outside the
project. The base dumps are copied under the made-up tag name into <results-dir>/instances (SHA-256 checked) and the same
chain runs; the outputs must then equal the stored base-tag outputs.

Usage (official, aimlab environment):
  python -B scripts/20_analysis/run_s40_chain.py --stage regression --workers 2
  python -B scripts/20_analysis/run_s40_chain.py --stage chain --tag sb_ts_dn1 --workers 2 --low-margin-threshold 0.2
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
import math                                               # noqa: E402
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

THIS_FILE = Path(__file__).resolve()
PLAN = "docs/03_protocols/06_audit_response_plan_v18c.md section 2 (S40 analysis)"
PLAN_REL = "docs/03_protocols/06_audit_response_plan_v18c.md"
PLAN_SHA256 = "8244c70a33f938eae0642c513a27ba9766dc91f7dc75998de3590236a1e8fefb"
N_SEEDS = 20
SEEDS = list(range(N_SEEDS))
ALLOWED_REGISTRIES = ("TAG_SEEDS", "TAG_INFO", "DATASET", "TAGS", "MAIN_TAGS")
REG_TAG = "sb_ts"
BASES = {"sb_ts": {"key": "sb", "display": "Spambase"}, "mg_ts": {"key": "mg", "display": "MAGIC Gamma Telescope"}}
OFFICIAL = {"sb_ts_dn1": ("sb_ts", 1), "sb_ts_dn3": ("sb_ts", 3), "mg_ts_dn1": ("mg_ts", 1), "mg_ts_dn3": ("mg_ts", 3)}
DEV_TAG_RE = re.compile(r"^[a-z][a-z0-9]*(?:_[a-z0-9]+)*$")
NOISE_MODEL = {
    "name": "보정 값 기반 게이트 수준 잡음 모형",
    "components": ["탈분극 게이트 오류", "대기 구간의 열완화", "판독 뒤집힘"],
    "not_included": ["누화", "누설", "결맞은 오류", "비마르코프 잡음", "초기화 오류", "드리프트"],
    "schedule_assumption": "ASAP",
    "source": PLAN_REL + " section 2 \"잡음 모형(변환한 회로 위)\"",
}

# (folder, file) -> SHA-256: run_third_chain.py MODULE_SHA256 (17 entries) + S20, S21 (run_s39_chain.py) + S32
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
    ("20_analysis", "cc_s20_cal_selected_comparator.py"): "2e192673ef58c0d94fbc48b6b929de2d270650abb319b40d51bd14d9bf6a628d",
    ("20_analysis", "cc_s21_fixed_only_grid.py"): "1a6869d157979a7a849ea1749aed8a1548ea0859b28077b6cf8c970275ce5068",
    ("20_analysis", "cc_s32_budget_certificate.py"): "c146e8d9e41cc46a791ed4eb960932c33831768f05071aef2e89a2fcce68d21b",
}
CHAIN_MODULES = ("cc_a1_fixed_sequence", "cc_s8_fs_levels", "cc_a2_real_task_gain", "cc_s11_fine_fixed",
                 "cc_s7_cost_diagnostics", "cc_s18_equal_coverage_shots", "cc_s20_cal_selected_comparator",
                 "cc_s32_budget_certificate", "cc_s17_frontier_gap")
MAIN_STEPS = ("A1", "S8", "A2", "S11", "S7", "S18", "S20", "S32")
ALL_STEPS = MAIN_STEPS + ("AUX", "SUMMARY")
IGNORED_KEYS = {"elapsed_sec"}
MIN_COMMIT_GB = 6.0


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


def check_module_hashes(table=None) -> dict:
    """SHA-256 of every table module; SystemExit on a difference (called before the modules are imported)."""
    table = MODULE_SHA256 if table is None else table
    got, bad = {}, []
    for (folder, name), exp in table.items():
        h = sha256_file(module_path(folder, name))
        got[f"{folder}/{name}"] = h
        if h != exp:
            bad.append(f"{folder}/{name}: {h} != table {exp}")
    if bad:
        raise SystemExit("REFUSED: module hash differs from the runner table:\n  " + "\n  ".join(bad))
    return got


def check_plan() -> str:
    got = sha256_file(ROOT / PLAN_REL)
    if got != PLAN_SHA256:
        raise SystemExit(f"REFUSED: plan file SHA-256 {got} differs from the frozen {PLAN_SHA256}")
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
    """Change one registry value of `mod` (dict set or sequence add) and record it (run_third_chain.apply_registry)."""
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


def registry_plan(tag: str, key: str) -> dict:
    seeds = list(SEEDS)
    return {
        "cc_s8_fs_levels": [("TAG_SEEDS", "dict_set", tag, seeds)],
        "cc_a2_real_task_gain": [("TAG_INFO", "dict_set", tag, {"ref": None, "dataset": key, "n_qubits": 8})],
        "cc_s11_fine_fixed": [("TAG_SEEDS", "dict_set", tag, seeds), ("DATASET", "dict_set", tag, key)],
        "cc_s7_cost_diagnostics": [("TAGS", "seq_add", None, tag)],
        "cc_s18_equal_coverage_shots": [("TAG_SEEDS", "dict_set", tag, seeds), ("MAIN_TAGS", "seq_add", None, tag)],
        "cc_s20_cal_selected_comparator": [("TAG_SEEDS", "dict_set", tag, seeds)],
        "cc_s32_budget_certificate": [("TAG_SEEDS", "dict_set", tag, seeds), ("DATASET", "dict_set", tag, key)],
    }


def call_main(mod, argv: list, sys_argv: bool) -> None:
    if sys_argv:                                          # A1 and A2 main() read sys.argv (audit 41b item 6)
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


def read_json(p: Path):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def _finite(v):
    if isinstance(v, float) and not math.isfinite(v):
        return None
    if isinstance(v, dict):
        return {k: _finite(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_finite(x) for x in v]
    return v


def write_exclusive(path: Path, obj) -> None:
    text = json.dumps(obj, indent=1, ensure_ascii=False, allow_nan=False, default=str)   # serialise first
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with open(path, "x", encoding="utf-8", newline="\n") as f:
            f.write(text)
    except FileExistsError:
        raise SystemExit(f"REFUSED: output {path} already exists")


def commit_headroom_gb():
    """CommitLimit - CommittedBytes (GlobalMemoryStatusEx.ullAvailPageFile) in GiB on Windows, None elsewhere."""
    if os.name != "nt":
        return None
    import ctypes

    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
    st = MEMORYSTATUSEX()
    st.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
        return None
    return round(st.ullAvailPageFile / 2 ** 30, 2)


def require_headroom(min_gb: float, what: str, log: list) -> None:
    g = commit_headroom_gb()
    log.append({"before": what, "commit_headroom_gb": g, "min_gb": min_gb, "time": now()})
    if g is not None and g < min_gb:
        raise SystemExit(f"REFUSED: commit headroom {g} GB < {min_gb} GB before {what}")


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
                    out["first"].append(f"{path}/{k}: present only in {'new' if k in a else 'stored'}")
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
        if num:
            out["max_abs_diff"] = max(out["max_abs_diff"], abs(float(a) - float(b)))
        if a != b:
            out["n_mismatch"] += 1
            if len(out["first"]) < 8:
                out["first"].append(f"{path}: new {a!r} vs stored {b!r}")
    return out


# ------------------------------------------------------------------------------------- tags and dumps
def tag_dumps(inst: Path, tag: str):
    """{seed: path} of cc_<tag>_seed<int>.npz and the names A1's glob cc_<tag>_seed*.npz matches that are not of that form."""
    pat = re.compile(rf"^cc_{re.escape(tag)}_seed(\d+)\.npz$")
    files, bad = {}, []
    for p in inst.glob(f"cc_{tag}_seed*.npz") if inst.exists() else []:
        m = pat.match(p.name)
        if m:
            files[int(m.group(1))] = p
        else:
            bad.append(p.name)
    return files, bad


def require_dumps(inst: Path, tag: str) -> dict:
    files, bad = tag_dumps(inst, tag)
    if bad:
        raise SystemExit(f"REFUSED: the glob cc_{tag}_seed*.npz also matches {bad} (audit 41b item 13)")
    if sorted(files) != SEEDS:
        raise SystemExit(f"REFUSED: dumps of {tag} in {inst}: seeds {sorted(files)}, expected {SEEDS}")
    return files


def copy_dumps(src: dict, dst_inst: Path, new_tag: str) -> list:
    """Copy {seed: path} to dst_inst/cc_<new_tag>_seed<s>.npz (exclusive) and check the SHA-256 of every copy."""
    dst_inst.mkdir(parents=True, exist_ok=True)
    out = []
    for s in SEEDS:
        p = src[s]
        q = dst_inst / f"cc_{new_tag}_seed{s}.npz"
        if q.exists():
            raise SystemExit(f"REFUSED: {q} already exists")
        h0 = sha256_file(p)
        with open(p, "rb") as fi, open(q, "xb") as fo:
            shutil.copyfileobj(fi, fo)
        h1 = sha256_file(q)
        if h1 != h0:
            raise SystemExit(f"STOP: copy {q.name} SHA-256 {h1} differs from the original {p.name} {h0}")
        out.append({"source": str(p), "copy": q.name, "sha256": h1, "equal": True})
    return out


def check_new_tag_name(tag: str, mods: dict) -> None:
    if "seed" in tag:
        raise SystemExit(f"REFUSED: tag {tag!r} contains 'seed' (audit 41b item 13)")
    known = set()
    for m in mods.values():
        for reg in ALLOWED_REGISTRIES:
            v = getattr(m, reg, None)
            if isinstance(v, dict):
                known |= set(v)
            elif isinstance(v, (tuple, list)):
                known |= {x for x in v if isinstance(x, str)}
    if tag in known:
        raise SystemExit(f"REFUSED: tag {tag!r} is already registered in an analysis module")


# ------------------------------------------------------------------------------------- alpha injection
def stored_alpha(base_rd: Path, base: str, A1) -> dict:
    """Stored alpha of every seed of the base tag (cc_a1_fixed_sequence_<base>.json per_seed[].alpha, the field A1 line
    298 writes), checked against the original A1.alpha_from_dev applied to the base dumps (exact)."""
    path = base_rd / f"cc_a1_fixed_sequence_{base}.json"
    if not path.exists():
        raise SystemExit(f"REFUSED: stored A1 result {path} is missing")
    rows = {int(r["seed"]): float(r["alpha"]) for r in read_json(path)["per_seed"]}
    if sorted(rows) != SEEDS:
        raise SystemExit(f"REFUSED: seeds of {path.name} are {sorted(rows)}")
    import numpy as np
    dumps = require_dumps(base_rd / "instances", base)
    diffs = {}
    for s in SEEDS:
        with np.load(dumps[s]) as d:
            if int(d["seed"]) != s:
                raise SystemExit(f"seed field of {dumps[s].name} is {int(d['seed'])}")
            a = A1.alpha_from_dev(d)
        diffs[s] = abs(a - rows[s])
        if a != rows[s]:
            raise SystemExit(f"STOP: stored alpha of {base} seed {s} {rows[s]!r} differs from alpha_from_dev on the dump {a!r}")
    return {"file": path.name, "path": str(path), "sha256": sha256_file(path), "alpha_by_seed": rows,
            "check": {"against": f"A1.alpha_from_dev (original) on {base} dumps", "n_seeds": len(rows), "exact": True,
                      "max_abs_diff": max(diffs.values())},
            "dumps_sha256": {dumps[s].name: sha256_file(dumps[s]) for s in SEEDS}}


def make_injected(alpha_by_seed: dict, scale_default: float, counter: dict):
    """The run-time replacement of A1.alpha_from_dev: (d, scale=None) -> stored alpha of the seed of d."""
    table = {int(k): float(v) for k, v in alpha_by_seed.items()}

    def alpha_stored(d, scale=None):
        if scale is not None and float(scale) != float(scale_default):
            raise SystemExit(f"STOP: injected alpha function called with scale {scale!r} (only {scale_default} expected)")
        counter["calls"] = counter.get("calls", 0) + 1
        return table[int(d["seed"])]
    alpha_stored.s40_injected = True
    return alpha_stored


def _direct_importers(fn) -> list:
    """(module, attribute) of loaded project modules other than A1 that hold `fn` under some name."""
    out = []
    for mod in list(sys.modules.values()):
        f = getattr(mod, "__file__", None)
        if not f or Path(f).resolve().parent not in (HERE, EXP) or Path(f).resolve() == THIS_FILE:
            continue
        if Path(f).name == "cc_a1_fixed_sequence.py":
            continue
        for k, v in list(vars(mod).items()):
            if v is fn:
                out.append((mod, k))
    return out


def run_alpha_target(name: str, tag: str, folder: Path, src_dumps: dict, alpha_src: dict, mods: dict,
                     steps=("A1", "S8", "S32"), record: dict | None = None) -> dict:
    """A1 -> S8 -> S32 (--workers 1) of `tag` in `folder` with A1.alpha_from_dev replaced by the stored alpha.

    folder must not exist; the dumps are copied into folder/instances (SHA-256 checked). A1.RESULTS, A1.LOG_PATH and
    A1.alpha_from_dev (and any project module holding the function under its own name) are restored in `finally`.
    """
    A1, S8, S32 = mods["cc_a1_fixed_sequence"], mods["cc_s8_fs_levels"], mods["cc_s32_budget_certificate"]
    if folder.exists():
        raise SystemExit(f"REFUSED: folder {folder} already exists (each target runs once per tag)")
    res = {"name": name, "tag": tag, "folder": str(folder), "started": now(), "steps": []}
    res["copied_dumps"] = copy_dumps(src_dumps, folder / "instances", tag)
    alpha_rec = {"schema": "s40-injected-alpha-v1", "tag": tag, "plan": PLAN + " \"보조 목표의 주입\"",
                 "note": ("The A1, S8 and S32 outputs in this folder state alpha_scale 0.8 and describe alpha as "
                          "'0.8 x dev error'. The alpha actually used is the injected stored alpha listed here "
                          "(the manuscript's alpha of the base tag, same seed); A1.alpha_from_dev was replaced at run "
                          "time by a function (d, scale=None) returning it."),
                 "source_file": alpha_src["file"], "source_sha256": alpha_src["sha256"],
                 "source_check": alpha_src["check"], "alpha_by_seed": {str(k): v for k, v in alpha_src["alpha_by_seed"].items()},
                 "created": now(), "runner": f"scripts/20_analysis/{THIS_FILE.name}", "runner_sha256": sha256_file(THIS_FILE)}
    write_exclusive(folder / f"cc_s40_injected_alpha_{tag}.json", alpha_rec)
    counter = {}
    original = A1.alpha_from_dev
    injected = make_injected(alpha_src["alpha_by_seed"], A1.ALPHA_SCALE, counter)
    others = _direct_importers(original)
    old_paths = (A1.RESULTS, A1.LOG_PATH)
    res["direct_importers_patched"] = [f"{Path(m.__file__).name}.{k}" for m, k in others]
    res["redirects"] = {"A1.RESULTS": [str(old_paths[0]), str(folder)],
                        "A1.LOG_PATH": [str(old_paths[1]), str(folder / "log_a1_fixed_sequence.txt")]}
    specs = {"A1": (A1, ["--mode", "main", "--tag", tag, "--log", str(folder / "log_a1_fixed_sequence.txt")], True,
                    f"cc_a1_fixed_sequence_{tag}.json"),
             "S8": (S8, ["--tag", tag, "--results-dir", str(folder), "--out-dir", str(folder)], False,
                    f"cc_s8_fs_levels_{tag}.json"),
             "S32": (S32, ["--tag", tag, "--results-dir", str(folder), "--out-dir", str(folder), "--workers", "1"], False,
                     f"cc_s32_budget_certificate_{tag}.json")}
    err = None
    try:
        A1.alpha_from_dev = injected
        for m, k in others:
            setattr(m, k, injected)
        A1.RESULTS, A1.LOG_PATH = folder, folder / "log_a1_fixed_sequence.txt"
        for st in steps:
            mod, argv, sysv, out = specs[st]
            counter["calls"] = 0
            print(f"\n[{name} {st}] {Path(mod.__file__).name} {' '.join(argv)}  ({now()})", flush=True)
            t0 = time.time()
            srec = {"step": st, "argv": argv, "started": now()}
            try:
                call_main(mod, argv, sysv)
            except SystemExit as e:
                if e.code not in (None, 0):
                    err = f"{st}: {e.code}"
            except Exception:
                err = f"{st}: " + traceback.format_exc(limit=8)
            srec.update({"finished": now(), "elapsed_sec": round(time.time() - t0, 1),
                         "injected_alpha_calls": counter.get("calls", 0)})
            if err is None and not (folder / out).exists():
                err = f"{st}: expected output {out} missing"
            if err is not None:
                srec.update({"status": "FAILED", "error": err})
                res["steps"].append(srec)
                break
            srec.update({"status": "ok", "output": file_record(folder / out)})
            res["steps"].append(srec)
    finally:
        A1.alpha_from_dev = original
        for m, k in others:
            setattr(m, k, original)
        A1.RESULTS, A1.LOG_PATH = old_paths
    res["restored"] = bool(A1.alpha_from_dev is original and (A1.RESULTS, A1.LOG_PATH) == old_paths
                           and all(getattr(m, k) is original for m, k in others))
    if err is not None:
        res.update({"status": "FAILED", "error": err, "finished": now()})
        return res
    # the outputs must carry the injected alpha (audit 41b item 4)
    want = {int(k): float(v) for k, v in alpha_src["alpha_by_seed"].items()}
    chk = {}
    for st in steps:
        blob = read_json(folder / specs[st][3])
        got = {int(r["seed"]): float(r["alpha"]) for r in blob["per_seed"]}
        chk[st] = {"n_seeds": len(got), "equal_injected": got == want,
                   "calls_expected": N_SEEDS, "calls": next(x["injected_alpha_calls"] for x in res["steps"] if x["step"] == st)}
    res["alpha_checks"] = chk
    ok = all(v["equal_injected"] and v["calls"] == v["calls_expected"] for v in chk.values()) and res["restored"]
    res.update({"status": "ok" if ok else "FAILED: injected alpha not found in every output or call count differs",
                "finished": now()})
    return res


# ------------------------------------------------------------------------------------- regression gate
def s8_deployments_equal(new: dict, stored: dict) -> dict:
    """alpha, n_cal and, per procedure, n_certified, chain_prefix_len and by_budget (every key) for every seed, exact."""
    nr = {int(r["seed"]): r for r in new["per_seed"]}
    sr = {int(r["seed"]): r for r in stored["per_seed"]}
    bad, n_cells = [], 0
    if sorted(nr) != sorted(sr):
        bad.append(f"seeds {sorted(nr)} vs {sorted(sr)}")
    for s in sorted(set(nr) & set(sr)):
        a, b = nr[s], sr[s]
        if a["alpha"] != b["alpha"] or a["n_cal"] != b["n_cal"]:
            bad.append(f"seed {s}: alpha/n_cal {a['alpha']!r}/{a['n_cal']} vs {b['alpha']!r}/{b['n_cal']}")
        if set(a["procedures"]) != set(b["procedures"]):
            bad.append(f"seed {s}: procedures {sorted(a['procedures'])} vs {sorted(b['procedures'])}")
            continue
        for proc in sorted(b["procedures"]):
            x, y = a["procedures"][proc], b["procedures"][proc]
            if x.get("n_certified") != y.get("n_certified") or x.get("chain_prefix_len") != y.get("chain_prefix_len"):
                bad.append(f"seed {s} {proc}: n_certified or chain_prefix_len differs")
            for B, xb in y["by_budget"].items():
                n_cells += 1
                if x["by_budget"].get(B) != xb:
                    bad.append(f"seed {s} {proc} B={B}: {x['by_budget'].get(B)!r} vs stored {xb!r}")
    return {"n_seeds": len(nr), "n_procedure_budget_cells": n_cells, "n_mismatch": len(bad), "first": bad[:8],
            "pass": not bad}


def stage_regression(a, ctx: dict) -> int:
    rd, base_rd, aux_root = ctx["rd"], ctx["base_rd"], ctx["aux_root"]
    rec_path = rd / f"cc_s40_regression_{REG_TAG}.json"
    if rec_path.exists():
        raise SystemExit(f"REFUSED: regression record {rec_path} already exists")
    folder = aux_root / f"regression_{REG_TAG}"
    record = dict(ctx["record"], stage="regression", tag=REG_TAG, folder=str(folder))
    mods = import_all(record)
    A1 = mods["cc_a1_fixed_sequence"]
    status = "running"
    try:
        alpha_src = stored_alpha(base_rd, REG_TAG, A1)
        record["stored_alpha"] = {k: v for k, v in alpha_src.items() if k != "alpha_by_seed"}
        src = require_dumps(base_rd / "instances", REG_TAG)
        run = run_alpha_target("regression", REG_TAG, folder, src, alpha_src, mods)
        record["run"] = run
        if run["status"] != "ok":
            status = "FAILED: " + str(run.get("error") or run["status"])
        else:
            comp = {}
            s8n = read_json(folder / f"cc_s8_fs_levels_{REG_TAG}.json")
            s8s = read_json(base_rd / f"cc_s8_fs_levels_{REG_TAG}.json")
            comp["S8_deployments"] = s8_deployments_equal(s8n, s8s)
            comp["S8_blocks"] = {k: deep_compare(s8n[k], s8s[k]) for k in ("per_seed", "summary")}
            for stem in ("cc_a1_fixed_sequence", "cc_s32_budget_certificate"):
                n_ = read_json(folder / f"{stem}_{REG_TAG}.json")
                s_ = read_json(base_rd / f"{stem}_{REG_TAG}.json")
                comp[stem] = {k: deep_compare(n_[k], s_[k]) for k in ("per_seed", "summary")}
            comp["stored_files_sha256"] = {f"{st}_{REG_TAG}.json": sha256_file(base_rd / f"{st}_{REG_TAG}.json") for st in
                                           ("cc_s8_fs_levels", "cc_a1_fixed_sequence", "cc_s32_budget_certificate")}
            record["comparison_with_stored"] = comp
            ok = (comp["S8_deployments"]["pass"]
                  and all(v["n_mismatch"] == 0 for v in comp["S8_blocks"].values())
                  and all(v["n_mismatch"] == 0 for st in ("cc_a1_fixed_sequence", "cc_s32_budget_certificate")
                          for v in comp[st].values()))
            status = "ok" if ok else "FAILED: outputs differ from the stored sb_ts files"
            print(f"\nregression: S8 deployments {comp['S8_deployments']['n_procedure_budget_cells']} cells, mismatches "
                  f"{comp['S8_deployments']['n_mismatch']}; A1 per_seed/summary mismatches "
                  f"{[v['n_mismatch'] for v in comp['cc_a1_fixed_sequence'].values()]}; S32 "
                  f"{[v['n_mismatch'] for v in comp['cc_s32_budget_certificate'].values()]}", flush=True)
    except SystemExit as e:
        status = f"FAILED: {e.code}"
    except Exception:
        status = "FAILED: " + traceback.format_exc(limit=8)
    record["gate_pass"] = status == "ok"
    return finish(record, rec_path, status)


# ------------------------------------------------------------------------------------- shared driver parts
def import_all(record: dict) -> dict:
    mods = {}
    for name in CHAIN_MODULES:
        mods[name] = import_checked(name)
    record["imported_at"] = now()
    return mods


def finish(record: dict, rec_path: Path, status: str) -> int:
    record["status"] = status
    record["finished"] = now()
    hb = record["module_sha256_before"]
    record["module_sha256_after"] = {k: sha256_file(module_path(*k.split("/", 1))) for k in hb}
    record["module_hashes_unchanged"] = record["module_sha256_after"] == hb
    record["plan_sha256_after"] = sha256_file(ROOT / PLAN_REL)
    imported = project_modules()
    allowed = {f"{f}/{n}" for f, n in MODULE_SHA256} | {f"20_analysis/{THIS_FILE.name}"}
    extra = sorted(set(imported) - allowed)
    record["imported_project_modules"] = {k: sha256_file(p) for k, p in sorted(imported.items())}
    record["imported_outside_table"] = extra
    if not record["module_hashes_unchanged"]:
        record["status"] = "FAILED: a module file changed during the run"
    if record["plan_sha256_after"] != PLAN_SHA256:
        record["status"] = "FAILED: the plan file changed during the run"
    if extra:
        record["status"] = f"FAILED: project modules outside the table were imported: {extra}"
    if record.get("stage") == "regression":
        record["gate_pass"] = record["status"] == "ok"
    write_exclusive(rec_path, _finite(record))
    print(f"record: {rec_path}  status: {record['status']}", flush=True)
    return 0 if record["status"] == "ok" else 1


def check_regression_record(path: Path) -> dict:
    if not path.exists():
        raise SystemExit(f"REFUSED: the sb_ts regression has not passed yet ({path} is missing); run --stage regression")
    r = read_json(path)
    if not (r.get("status") == "ok" and r.get("gate_pass") is True):
        raise SystemExit(f"REFUSED: regression record {path} has status {r.get('status')!r}")
    if r.get("runner_sha256") != sha256_file(THIS_FILE):
        raise SystemExit("REFUSED: the regression record was written by another version of this runner")
    if r.get("module_sha256_before") != {f"{f}/{n}": h for (f, n), h in MODULE_SHA256.items()}:
        raise SystemExit("REFUSED: the regression record was made with other module hashes")
    return {"file": path.name, "path": str(path), "sha256": sha256_file(path), "status": r["status"],
            "finished": r.get("finished")}


# ------------------------------------------------------------------------------------- S18 subset (plan step 6)
def s11_uncertified(rd: Path, tag: str) -> list:
    s11 = read_json(rd / f"cc_s11_fine_fixed_{tag}.json")
    return [int(r["seed"]) for r in s11["per_seed"] if not r["ladder"]["certified"]]


def s18_certified_subset(tag: str, rd: Path, od: Path, mods: dict, workers: int, seeds=None) -> dict:
    """S18's definition on the seeds whose ladder IS certified (run_third_chain.s18_certified_subset, renamed output).

    stored=None: c_lad and B are computed by S7.analyse_seed inside scan_task18 and cross-checked against the chain's
    S7 output (exact). `seeds` restricts the seeds (tests only; the output name then ends with _partial).
    """
    S17, S18 = mods["cc_s17_frontier_gap"], mods["cc_s18_equal_coverage_shots"]
    name = f"cc_s40_s18_certified_subset_{tag}" + ("_partial" if seeds is not None else "") + ".json"
    out_path = od / name
    if out_path.exists():
        raise SystemExit(f"REFUSED: output {out_path} already exists")
    s11_path = rd / f"cc_s11_fine_fixed_{tag}.json"
    s7_path = rd / f"cc_s7_cost_diagnostics_{tag}.json"
    s11, s7 = read_json(s11_path), read_json(s7_path)
    lad = {int(r["seed"]): r["ladder"] for r in s11["per_seed"]}
    cert = [s for s in sorted(lad) if lad[s]["certified"]]
    skipped = sorted(int(x) for x in s7["config"]["skipped_seeds_ladder_not_certified"])
    if skipped != [s for s in sorted(lad) if not lad[s]["certified"]]:
        raise SystemExit(f"STOP: S7 skipped seeds {skipped} differ from the S11 uncertified seeds")
    s7rows = {int(r["seed"]): r for r in s7["per_seed"]}
    use = cert if seeds is None else [s for s in seeds if s in cert]
    dumps = S17.seed_files(rd / "instances", tag)
    tasks = [{"tag": tag, "h": S18.KEY, "seed": s, "dump": str(dumps[s]), "lambda": float(lad[s]["lambda"]),
              "dshot": float(lad[s]["dshot"]), "stored": None, "stored_fixed_cov_exact": None,
              "one_draw": {"test_cov": float(lad[s]["test_cov"]), "test_shots": float(lad[s]["test_shots"])},
              "m_cap": S18.M_CAP, "progress_file": None} for s in use]
    t0 = time.time()
    ph = S17.run_tasks(S18.scan_task18, tasks, workers, "S18 certified subset", lambda m: print(m, flush=True))
    rows = [ph[(S18.KEY, s)] for s in use]
    bad, mx = [], 0.0
    for r in rows:
        x = s7rows.get(int(r["seed"]))
        if x is None:
            bad.append(f"seed {r['seed']} missing in S7")
            continue
        for key, val in (("lambda", float(x["lambda"])), ("dshot", float(x["dshot"])),
                         ("c_lad", float(x["b_U"]["ladder_E"]["cov_exact"])),
                         ("B", float(x["d_shots"]["B_expected_shots"]))):
            mx = max(mx, abs(float(r[key]) - val))
            if float(r[key]) != val:
                bad.append(f"seed {r['seed']} {key}: {r[key]!r} vs S7 {val!r}")
    if bad:
        raise SystemExit("STOP (no output written): subset inputs differ from the chain's S7 output: " + " | ".join(bad[:6]))
    out = {"config": {"tag": tag, "plan": PLAN + " step 6 (S18 when a ladder is not certified)",
                      "definition": "cc_s18_equal_coverage_shots.scan_task18 with stored=None: (lambda, dshot) from "
                                    f"{s11_path.name} per_seed[].ladder, c_lad and B from cc_s7_cost_diagnostics."
                                    "analyse_seed, M_eq scanned M = 1..4096; summary cc_s18.summarise_tag",
                      "uncertified_seeds": [s for s in sorted(lad) if not lad[s]["certified"]],
                      "seeds_used": use, "m_cap": S18.M_CAP, "workers": workers},
           "provenance": {"script": f"scripts/20_analysis/{THIS_FILE.name}", "created": now(),
                          "runner_sha256": sha256_file(THIS_FILE),
                          "s11_sha256": sha256_file(s11_path), "s7_sha256": sha256_file(s7_path),
                          "dumps_sha256": {Path(t["dump"]).name: sha256_file(t["dump"]) for t in tasks},
                          "elapsed_sec": round(time.time() - t0, 1)},
           "check_against_s7": {"compared": "lambda, dshot, c_lad (b_U.ladder_E.cov_exact), B (d_shots.B_expected_shots)",
                                "n_seeds": len(rows), "max_abs_diff": mx, "exact": True},
           "summary": S18.summarise_tag(rows) if rows else None, "per_seed": rows}
    write_exclusive(out_path, _finite(out))
    print(f"wrote {out_path}", flush=True)
    return out


# ------------------------------------------------------------------------------------- summary (reading rules N1 to N4)
def _t_summ(S17, x) -> dict:
    import numpy as np
    x = [float(v) for v in x]
    out = S17.summ(x)
    if x:
        out.update({"median": float(np.median(x)), "min": float(min(x)), "max": float(max(x))})
    return out


def first_node_rows(A1, dump: Path, alpha: float, level: float) -> list:
    """First node (largest lambda, the primary order) of each of the 18 chains: calibration acceptance count, errors,
    p-value at `alpha`, stopped = not (p <= level)."""
    import numpy as np
    with np.load(dump) as z:
        pc = np.asarray(z["p_exact_cal"])
        yc = np.asarray(z["y_cal"]).astype(int)
        seed = int(z["seed"])
    acc, err, _ = A1.config_decisions(pc, yc, A1.SEED_CAL, seed)
    m, k = acc.sum(-1), err.sum(-1)
    del acc, err
    p = A1.binom_pvalues(k, m, alpha)
    first = A1.primary_order(A1.LAMBDA_GRID)[:, 0]
    rows = []
    for c in range(A1.N_CHAINS):
        h = int(first[c])
        pp = float(p[c, h])
        rows.append({"chain": A1.CHAIN_LABELS[c], "lambda": float(A1.LAMBDA_GRID[h]), "accepted": int(m[c, h]),
                     "errors": int(k[c, h]), "p": pp, "stopped": not (pp <= level)})
    return rows


def n1_block(A1, s8: dict, dumps: dict, procedures=("fs_d54", "bonf_d360")) -> dict:
    """Deployed seeds, test risk above alpha and the undeployed seeds with reasons, per procedure and budget."""
    rows = s8["per_seed"]
    n = len(rows)
    out = {"n_seeds": n}
    fn_cache = {}
    for proc in procedures:
        level = None
        blk = {"by_budget": {}, "certified_seeds": int(sum(r["procedures"][proc]["n_certified"] > 0 for r in rows)),
               "uncertified_seeds": [int(r["seed"]) for r in rows if r["procedures"][proc]["n_certified"] == 0]}
        st_sum = s8["summary"]["procedures"][proc]
        for B in A1.BUDGETS:
            dep, over, undef, und = [], [], [], []
            for r in rows:
                pr = r["procedures"][proc]
                level = pr["level"]
                x = pr["by_budget"].get(str(B))
                s = int(r["seed"])
                if x is not None:
                    dep.append(s)
                    if x["test_risk"] is None:
                        undef.append(s)
                    elif x["test_risk"] > r["alpha"]:
                        over.append(s)
                    continue
                u = {"seed": s, "n_certified": int(pr["n_certified"]),
                     "reason": ("no_certified_configuration" if pr["n_certified"] == 0
                                else "no_certified_configuration_within_budget")}
                if "chain_prefix_len" in pr:
                    stopped = sorted(c for c, v in pr["chain_prefix_len"].items() if int(v) == 0)
                    key = (s, float(r["alpha"]), float(level))
                    if key not in fn_cache:
                        fn_cache[key] = first_node_rows(A1, dumps[s], float(r["alpha"]), float(level))
                    fr = fn_cache[key]
                    recomputed = sorted(x_["chain"] for x_ in fr if x_["stopped"])
                    u.update({"n_chains": len(pr["chain_prefix_len"]), "chains_stopped_at_first_node": len(stopped),
                              "stopped_accept_count_zero": int(sum(1 for x_ in fr if x_["stopped"] and x_["accepted"] == 0)),
                              "stopped_p_above_level": int(sum(1 for x_ in fr if x_["stopped"] and x_["accepted"] > 0)),
                              "first_node_recomputed_equals_chain_prefix_len": recomputed == stopped,
                              "first_node": fr})
                    if recomputed != stopped:
                        raise SystemExit(f"STOP: seed {s} {proc}: recomputed first-node stops differ from chain_prefix_len")
                und.append(u)
            ss = st_sum["by_budget"][str(B)]
            chk = (ss["deployed_seeds"] == len(dep) and ss["test_risk_above_alpha"] == len(over)
                   and sorted(ss["seeds_test_risk_above_alpha"]) == sorted(over)
                   and sorted(ss["undeployed_seeds"]) == sorted(x["seed"] for x in und))
            if not chk:
                raise SystemExit(f"STOP: {proc} B={B}: recount differs from the S8 summary")
            blk["by_budget"][str(B)] = {"n_seeds": n, "deployed": len(dep), "deployed_seeds": dep,
                                        "test_risk_above_alpha": len(over), "seeds_test_risk_above_alpha": over,
                                        "deployed_test_risk_undefined": undef, "undeployed": und,
                                        "mean_test_cov": ss["mean_test_cov"], "mean_test_cost": ss["mean_test_cost"],
                                        "selection_counts": ss["selection_counts"], "recount_equals_s8_summary": True}
        blk["level"] = level
        out[proc] = blk
    return out


def n2_block(S17, s18: dict | None, s11: dict, a2: dict) -> dict:
    """Pairs: ladder certified in A2 and S11 and `reached` in S18; summ of r over the pairs (S17.summ)."""
    import numpy as np
    c_a2 = {int(r["seed"]): bool(r["ladder"]["certified"]) for r in a2["per_seed"]}
    c_11 = {int(r["seed"]): bool(r["ladder"]["certified"]) for r in s11["per_seed"]}
    rows = {int(r["seed"]): r for r in (s18["per_seed"] if s18 else [])}
    seeds = sorted(c_11)
    excl = {"ladder_not_certified": [], "not_reached_at_m_cap": []}
    inc = []
    for s in seeds:
        if not (c_a2.get(s) and c_11.get(s)):
            excl["ladder_not_certified"].append(s)
            if s in rows:
                raise SystemExit(f"STOP: seed {s} has no certified ladder but an S18 row")
            continue
        if s not in rows:
            raise SystemExit(f"STOP: seed {s} has a certified ladder but no S18 row")
        if not rows[s]["reached"]:
            excl["not_reached_at_m_cap"].append(s)
            continue
        inc.append(s)
    r = [float(rows[s]["r"]) for s in inc]
    st = _t_summ(S17, r)
    ci = st.get("ci95_t")
    n = len(inc)
    if n < 10:
        side = "n_below_10_value_only"
    elif ci is None:
        side = "no_interval"
    elif ci[1] < 1:
        side = "upper_below_1"
    elif ci[0] > 1:
        side = "lower_above_1"
    else:
        side = "contains_1"
    B = [float(rows[s]["B"]) for s in inc]
    M = [float(rows[s]["M_eq"]) for s in inc]
    return {"n_seeds": len(seeds), "n_pairs": n, "pair_seeds": inc, "excluded": excl,
            "excluded_counts": {k: len(v) for k, v in excl.items()},
            "r": st, "interval_side_vs_1": side,
            "ratio_of_means_descriptive": ({"mean_B": float(np.mean(B)), "mean_M_eq": float(np.mean(M)),
                                            "mean_B_over_mean_M_eq": float(np.mean(B) / np.mean(M))} if inc else None),
            "s18_summary_as_written": (s18 or {}).get("summary"),
            "definition": "r = B / M_eq per seed (S18); pairs: ladder certified (A2 and S11) and reached at M <= 4096; "
                          "mean and 95% t interval by cc_s17_frontier_gap.summ over the pairs"}


def n3_block(s20: dict) -> dict:
    blk = s20["summary"]["g_match"]
    per = s20["per_seed"]
    undefined = [int(r["seed"]) for r in per if r["g_match"]["g_test_selected"] is None]
    conv = [int(r["seed"]) for r in per if not r["ladder_certified"]]
    ts = blk["test_selected"]
    ci = ts.get("ci95_t")
    return {"n_seeds": len(per), "denominator": len(per),
            "undefined_seeds": undefined, "undefined_reason": "g_match.g_test_selected is None" if undefined else None,
            "ladder_not_certified_seeds_value_by_definition": conv,
            "test_selected": ts, "cal_selected": blk["cal_selected"],
            "interval_side_vs_0": (None if ci is None else ("above_0" if ci[0] > 0 else
                                                            ("below_0" if ci[1] < 0 else "contains_0"))),
            "n_positive_test_selected": ts["n_positive"],
            "per_seed_test_selected": {str(r["seed"]): r["g_match"]["g_test_selected"] for r in per},
            "per_seed_cal_selected": {str(r["seed"]): r["g_match"]["g_cal_selected"] for r in per},
            "source": "cc_s20_cal_selected_<tag>.json summary.g_match (test_selected: reading value; cal_selected: table)"}


def dump_stats(dumps: dict, thr: float) -> dict:
    """Per seed and split: error rate of the full-coverage argmax decision and the fraction of inputs with
    |2 p1 - 1| < thr (low margin); the signed margins are not kept."""
    import numpy as np
    out = {}
    for s in SEEDS:
        with np.load(dumps[s]) as z:
            rec = {}
            for sp in ("dev", "cal", "test"):
                p = np.asarray(z[f"p_exact_{sp}"])
                y = np.asarray(z[f"y_{sp}"]).astype(int)
                rec[sp] = {"n": int(len(y)), "full_coverage_error": float((p.argmax(1) != y).mean()),
                           "low_margin_fraction": float((np.abs(2.0 * p[:, 1] - 1.0) < thr).mean())}
        out[s] = rec
    return out


def paired(S17, new: dict, base: dict) -> dict:
    """new[s] - base[s] over the seeds present (value not None) in both."""
    seeds = sorted(s for s in set(new) & set(base) if new[s] is not None and base[s] is not None)
    d = [float(new[s]) - float(base[s]) for s in seeds]
    return {"n_pairs": len(seeds), "seeds": seeds,
            "excluded_new_missing": sorted(s for s in base if new.get(s) is None),
            "excluded_base_missing": sorted(s for s in new if base.get(s) is None),
            "new": _t_summ(S17, [new[s] for s in seeds]), "base": _t_summ(S17, [base[s] for s in seeds]),
            "difference_new_minus_base": _t_summ(S17, d)}


def n4_block(S17, A1, new: dict, base: dict, thr: float) -> dict:
    """Same-seed paired differences from the noise-free base tag (descriptive)."""
    out = {"low_margin_threshold": thr, "fs_d54_by_budget": {}, "fs_d54_by_budget_aux": {}}
    for B in A1.BUDGETS:
        for target, s8n in (("main", new["s8"]), ("aux", new.get("s8_aux"))):
            if s8n is None:
                continue

            def vals(s8, key):
                return {int(r["seed"]): (r["procedures"]["fs_d54"]["by_budget"].get(str(B)) or {}).get(key) for r in
                        s8["per_seed"]}
            blk = {k: paired(S17, vals(s8n, k), vals(base["s8"], k)) for k in ("test_cov", "test_cost", "test_risk")}
            out["fs_d54_by_budget" if target == "main" else "fs_d54_by_budget_aux"][str(B)] = blk

    def lad(a2, key):
        return {int(r["seed"]): (r["ladder"].get(key) if r["ladder"]["certified"] else None) for r in a2["per_seed"]}
    out["ladder_a2"] = {k: paired(S17, lad(new["a2"], k), lad(base["a2"], k)) for k in ("test_cov", "test_shots")}

    def s7v(s7, f):
        return {int(r["seed"]): f(r) for r in s7["per_seed"]}
    out["ladder_exact_s7"] = {
        "c_lad": paired(S17, s7v(new["s7"], lambda r: r["b_U"]["ladder_E"]["cov_exact"]),
                        s7v(base["s7"], lambda r: r["b_U"]["ladder_E"]["cov_exact"])),
        "B_expected_shots": paired(S17, s7v(new["s7"], lambda r: r["d_shots"]["B_expected_shots"]),
                                   s7v(base["s7"], lambda r: r["d_shots"]["B_expected_shots"]))}
    out["full_coverage_error"], out["low_margin_fraction"] = {}, {}
    for sp in ("dev", "cal", "test"):
        for q in ("full_coverage_error", "low_margin_fraction"):
            out[q][sp] = paired(S17, {s: new["dstats"][s][sp][q] for s in SEEDS},
                                {s: base["dstats"][s][sp][q] for s in SEEDS})
    out["margin_shape_test_pooled_a2"] = {"new": new["a2"].get("margin_shape_test_pooled"),
                                          "base": base["a2"].get("margin_shape_test_pooled")}
    out["definitions"] = {
        "coverage_and_mean_shots": "three labelled sources, none selected: S8 fs_d54 deployment per budget (test_cov, "
                                   "test_cost), the A2/S11 ladder at its certified configuration (test_cov, test_shots), "
                                   "the S7 exact ladder (c_lad, B) that S18 uses",
        "full_coverage_error": "mean over inputs of [argmax p_exact != y] per split (every input accepted)",
        "low_margin_fraction": f"mean over inputs of [|2 p1 - 1| < {thr}] per split",
        "pairs": "same seed in the new tag and the base tag, both values defined; difference = new - base; "
                 "mean and 95% t interval by cc_s17_frontier_gap.summ"}
    return out


def s32_block(s32: dict | None) -> dict | None:
    if s32 is None:
        return None
    return {"summary": s32["summary"], "config_role_as_written": s32["config"].get("role"),
            "n_seeds": len(s32["per_seed"])}


def build_summary(tag: str, base: str, k, rd: Path, aux_dir: Path, base_rd: Path, mods: dict, thr: float,
                  chain_files: dict) -> dict:
    A1, S17 = mods["cc_a1_fixed_sequence"], mods["cc_s17_frontier_gap"]
    inputs = {}

    def load(p: Path, role: str):
        inputs[role] = {"path": str(p), "sha256": sha256_file(p)}
        return read_json(p)
    new = {"s8": load(rd / f"cc_s8_fs_levels_{tag}.json", "main/S8"),
           "a2": load(rd / f"cc_a2_real_task_gain_{tag}.json", "main/A2"),
           "s11": load(rd / f"cc_s11_fine_fixed_{tag}.json", "main/S11"),
           "s7": load(rd / f"cc_s7_cost_diagnostics_{tag}.json", "main/S7"),
           "s20": load(rd / f"cc_s20_cal_selected_{tag}.json", "main/S20"),
           "s32": load(rd / f"cc_s32_budget_certificate_{tag}.json", "main/S32"),
           "a1": load(rd / f"cc_a1_fixed_sequence_{tag}.json", "main/A1")}
    s18p, subp = rd / f"cc_s18_equal_coverage_shots_{tag}.json", rd / f"cc_s40_s18_certified_subset_{tag}.json"
    if s18p.exists() == subp.exists():
        raise SystemExit(f"STOP: exactly one of {s18p.name} and {subp.name} must exist")
    new["s18"] = load(s18p if s18p.exists() else subp, "main/S18")
    new["s18_source"] = (s18p if s18p.exists() else subp).name
    new["s8_aux"] = load(aux_dir / f"cc_s8_fs_levels_{tag}.json", "aux/S8")
    new["s32_aux"] = load(aux_dir / f"cc_s32_budget_certificate_{tag}.json", "aux/S32")
    new["a1_aux"] = load(aux_dir / f"cc_a1_fixed_sequence_{tag}.json", "aux/A1")
    alpha_rec = load(aux_dir / f"cc_s40_injected_alpha_{tag}.json", "aux/injected_alpha")
    bs = {"s8": load(base_rd / f"cc_s8_fs_levels_{base}.json", "base/S8"),
          "a2": load(base_rd / f"cc_a2_real_task_gain_{base}.json", "base/A2"),
          "s11": load(base_rd / f"cc_s11_fine_fixed_{base}.json", "base/S11"),
          "s7": load(base_rd / f"cc_s7_cost_diagnostics_{base}.json", "base/S7"),
          "s18": load(base_rd / f"cc_s18_equal_coverage_shots_{base}.json", "base/S18"),
          "s20": load(base_rd / f"cc_s20_cal_selected_{base}.json", "base/S20"),
          "s32": load(base_rd / f"cc_s32_budget_certificate_{base}.json", "base/S32")}
    dumps_new = require_dumps(rd / "instances", tag)
    dumps_base = require_dumps(base_rd / "instances", base)
    for s in SEEDS:
        inputs[f"dump/{dumps_new[s].name}"] = {"path": str(dumps_new[s]), "sha256": sha256_file(dumps_new[s])}
        inputs[f"dump/{dumps_base[s].name}"] = {"path": str(dumps_base[s]), "sha256": sha256_file(dumps_base[s])}
    aux_dumps = require_dumps(aux_dir / "instances", tag)
    aux_copy_equal = all(sha256_file(aux_dumps[s]) == inputs[f"dump/{dumps_new[s].name}"]["sha256"] for s in SEEDS)
    if not aux_copy_equal:
        raise SystemExit("STOP: the auxiliary dump copies differ from the main dumps")
    print("  summary: N1 (first-node recomputation for undeployed seeds)", flush=True)
    n1 = {"main": n1_block(A1, new["s8"], dumps_new), "aux": n1_block(A1, new["s8_aux"], dumps_new),
          "base": n1_block(A1, bs["s8"], dumps_base)}
    print("  summary: N2, N3, N4", flush=True)
    n2 = {"main": n2_block(S17, new["s18"], new["s11"], new["a2"]), "base": n2_block(S17, bs["s18"], bs["s11"], bs["a2"]),
          "s18_source_file": new["s18_source"]}
    n3 = {"main": n3_block(new["s20"]), "base": n3_block(bs["s20"])}
    new["dstats"] = dump_stats(dumps_new, thr)
    bs["dstats"] = dump_stats(dumps_base, thr)
    n4 = n4_block(S17, A1, new, bs, thr)
    alpha_main = {int(r["seed"]): float(r["alpha"]) for r in new["s8"]["per_seed"]}
    alpha_aux = {int(r["seed"]): float(r["alpha"]) for r in new["s8_aux"]["per_seed"]}
    alpha_base = {int(r["seed"]): float(r["alpha"]) for r in bs["s8"]["per_seed"]}
    if alpha_aux != {int(k_): float(v) for k_, v in alpha_rec["alpha_by_seed"].items()} or alpha_aux != alpha_base:
        raise SystemExit("STOP: auxiliary alpha differs from the injected record or from the base tag's stored alpha")
    return {
        "schema": "s40-device-noise-summary-v1",
        "config": {"tag": tag, "base_tag": base, "task": BASES[base]["display"], "dataset_key": BASES[base]["key"],
                   "noise_scale_k": k, "plan": PLAN, "plan_sha256": PLAN_SHA256, "noise_model": NOISE_MODEL,
                   "targets": {"main": "alpha = 0.8 x dev error rate of the new dump (A1.alpha_from_dev, the modules' rule)",
                               "aux": "alpha = stored alpha of the base tag, same seed (the manuscript's alpha); only A1, "
                                      "S8, S32 (plan \"보조 목표의 주입\")"},
                   "low_margin_threshold": thr, "seeds": SEEDS,
                   "aux_folder": str(aux_dir), "results_dir": str(rd), "base_results_dir": str(base_rd)},
        "alpha": {"main": {str(s): v for s, v in alpha_main.items()}, "aux": {str(s): v for s, v in alpha_aux.items()},
                  "base_noise_free": {str(s): v for s, v in alpha_base.items()}},
        "N1": n1, "N2": n2, "N3": n3, "N4": n4,
        "S32": {"main": s32_block(new["s32"]), "aux": s32_block(new["s32_aux"]), "base": s32_block(bs["s32"])},
        "provenance": {"runner": f"scripts/20_analysis/{THIS_FILE.name}", "runner_sha256": sha256_file(THIS_FILE),
                       "created": now(), "inputs": inputs, "chain_files": chain_files,
                       "aux_dump_copies_equal_main_dumps": aux_copy_equal},
    }


# ------------------------------------------------------------------------------------- chain stage
def step_outputs(tag: str, name: str, rd: Path) -> list:
    return {"A1": [rd / f"cc_a1_fixed_sequence_{tag}.json"], "S8": [rd / f"cc_s8_fs_levels_{tag}.json"],
            "A2": [rd / f"cc_a2_real_task_gain_{tag}.json"], "S11": [rd / f"cc_s11_fine_fixed_{tag}.json"],
            "S7": [rd / f"cc_s7_cost_diagnostics_{tag}.json"],
            "S18": [rd / f"cc_s18_equal_coverage_shots_{tag}.json", rd / f"cc_s40_s18_certified_subset_{tag}.json"],
            "S20": [rd / f"cc_s20_cal_selected_{tag}.json"], "S32": [rd / f"cc_s32_budget_certificate_{tag}.json"]}[name]


def stage_chain(a, ctx: dict) -> int:
    rd, base_rd, aux_root = ctx["rd"], ctx["base_rd"], ctx["aux_root"]
    tag, base, k = ctx["tag"], ctx["base"], ctx["k"]
    key = BASES[base]["key"]
    aux_dir = aux_root / tag
    start = ALL_STEPS.index(a.from_step) if a.from_step else 0
    rec_path = rd / (f"cc_s40_chain_{tag}" + (f"_from_{a.from_step}" if a.from_step else "") + ".json")
    sum_path = rd / f"cc_s40_device_noise_{tag}.json"
    if rec_path.exists():
        raise SystemExit(f"REFUSED: chain record {rec_path} already exists")
    if sum_path.exists():
        raise SystemExit(f"REFUSED: summary {sum_path} already exists")
    reg = check_regression_record(Path(a.regression_record) if a.regression_record else
                                  rd / f"cc_s40_regression_{REG_TAG}.json")
    record = dict(ctx["record"], stage="chain", tag=tag, base_tag=base, noise_scale_k=k, aux_folder=str(aux_dir),
                  regression_record=reg, from_step=a.from_step, steps=[], registry_changes=[], redirects=[],
                  headroom_checks=[])
    # outputs of earlier steps must exist, outputs of later steps must not
    for i, name in enumerate(MAIN_STEPS):
        outs = step_outputs(tag, name, rd)
        have = [p for p in outs if p.exists()]
        if i < start and not have:
            raise SystemExit(f"REFUSED: --from-step {a.from_step}: earlier step {name} has no output")
        if i >= start and have:
            raise SystemExit(f"REFUSED: output of step {name} already exists: {[p.name for p in have]}")
    if start <= ALL_STEPS.index("AUX") and aux_dir.exists():
        raise SystemExit(f"REFUSED: auxiliary folder {aux_dir} already exists")
    if start > ALL_STEPS.index("AUX") and not aux_dir.exists():
        raise SystemExit(f"REFUSED: --from-step {a.from_step}: auxiliary folder {aux_dir} is missing")
    a1_log = rd / f"log_s40_a1_{tag}.txt"
    if start == 0 and a1_log.exists():
        raise SystemExit(f"REFUSED: {a1_log} already exists")

    mods = import_all(record)
    if ctx["dev"]:
        check_new_tag_name(tag, mods)
        if not tag_dumps(rd / "instances", tag)[0]:
            record["dev_copied_dumps"] = copy_dumps(require_dumps(base_rd / "instances", base), rd / "instances", tag)
    dumps = require_dumps(rd / "instances", tag)
    record["dumps_sha256"] = {dumps[s].name: sha256_file(dumps[s]) for s in SEEDS}
    print(f"=== S40 chain: tag {tag} (base {base}, k {k}), outputs in {rd}, auxiliary in {aux_dir} ===", flush=True)
    for modname, items in registry_plan(tag, key).items():
        for reg_, op, kk, value in items:
            apply_registry(mods[modname], reg_, op, kk, value, record["registry_changes"])
    A1, A2 = mods["cc_a1_fixed_sequence"], mods["cc_a2_real_task_gain"]
    W = str(a.workers)
    rds = str(rd)
    specs = {
        "A1": (A1, ["--mode", "main", "--tag", tag, "--log", str(a1_log)], True),
        "S8": (mods["cc_s8_fs_levels"], ["--tag", tag, "--results-dir", rds, "--out-dir", rds], False),
        "A2": (A2, ["--tag", tag], True),
        "S11": (mods["cc_s11_fine_fixed"], ["--tag", tag, "--results-dir", rds, "--out-dir", rds], False),
        "S7": (mods["cc_s7_cost_diagnostics"], ["--tag", tag, "--results-dir", rds, "--out-dir", rds], False),
        "S18": (mods["cc_s18_equal_coverage_shots"], ["--tag", tag, "--results-dir", rds, "--out-dir", rds,
                                                       "--workers", W], False),
        "S20": (mods["cc_s20_cal_selected_comparator"], ["--tag", tag, "--results-dir", rds, "--out-dir", rds], False),
        "S32": (mods["cc_s32_budget_certificate"], ["--tag", tag, "--results-dir", rds, "--out-dir", rds,
                                                     "--workers", W], False),
    }
    old = {"A1.RESULTS": A1.RESULTS, "A1.LOG_PATH": A1.LOG_PATH, "A2.RESULTS": A2.RESULTS}
    status = "ok"
    try:
        if rd.resolve() != Path(A1.RESULTS).resolve():
            A1.RESULTS, A1.LOG_PATH, A2.RESULTS = rd, rd / "log_a1_fixed_sequence.txt", rd
            record["redirects"].append({k_: [str(v), str({"A1.RESULTS": rd, "A1.LOG_PATH": rd / "log_a1_fixed_sequence.txt",
                                                           "A2.RESULTS": rd}[k_])] for k_, v in old.items()})
        for i, name in enumerate(MAIN_STEPS):
            srec = {"step": name}
            if i < start:
                srec.update({"status": "skipped (--from-step): output of an earlier run",
                             "outputs": [file_record(p) for p in step_outputs(tag, name, rd) if p.exists()]})
                record["steps"].append(srec)
                continue
            if name == "A2" or (name in ("S18", "S32") and a.workers > 1):
                require_headroom(a.min_commit_gb, name, record["headroom_checks"])
            mod, argv, sysv = specs[name]
            srec["argv"] = argv
            t0, srec["started"] = time.time(), now()
            err = None
            if name == "S18":
                unc = s11_uncertified(rd, tag)
                srec["s11_uncertified_seeds"] = unc
                if unc:
                    srec["mode"] = ("S18 skipped (it stops on uncertified ladders); S18 functions applied to the "
                                    "certified seeds only (plan step 6)")
                    print(f"\n[S18] ladder not certified in seeds {unc}: certified subset", flush=True)
                    try:
                        s18_certified_subset(tag, rd, rd, mods, a.workers)
                    except SystemExit as e:
                        err = str(e.code)
                    except Exception:
                        err = traceback.format_exc(limit=8)
            if not srec.get("mode"):
                print(f"\n[{name}] {Path(mod.__file__).name} {' '.join(argv)}  ({now()})", flush=True)
                try:
                    call_main(mod, argv, sysv)
                except SystemExit as e:
                    if e.code not in (None, 0):
                        err = str(e.code)
                except Exception:
                    err = traceback.format_exc(limit=8)
            srec["finished"], srec["elapsed_sec"] = now(), round(time.time() - t0, 1)
            have = [p for p in step_outputs(tag, name, rd) if p.exists()]
            if err is None and len(have) != 1:
                err = f"expected exactly one output, found {[p.name for p in have]}"
            if err is not None:
                srec.update({"status": "FAILED", "error": err})
                record["steps"].append(srec)
                print(f"[{name}] FAILED: {err}", flush=True)
                status = f"FAILED at {name}"
                break
            srec.update({"status": "ok", "outputs": [file_record(p) for p in have]})
            record["steps"].append(srec)
            print(f"[{name}] ok ({srec['elapsed_sec']}s): " + ", ".join(f"{o['file']} {o['sha256'][:16]}"
                                                                        for o in srec["outputs"]), flush=True)
    finally:
        A1.RESULTS, A1.LOG_PATH, A2.RESULTS = old["A1.RESULTS"], old["A1.LOG_PATH"], old["A2.RESULTS"]
    record["main_redirects_restored"] = (A1.RESULTS, A1.LOG_PATH, A2.RESULTS) == tuple(old.values())
    if status != "ok":
        return finish(record, rec_path, status)

    # ---- auxiliary target
    if start <= ALL_STEPS.index("AUX"):
        try:
            alpha_src = stored_alpha(base_rd, base, A1)
            run = run_alpha_target("aux", tag, aux_dir, dumps, alpha_src, mods)
        except SystemExit as e:
            run = {"status": f"FAILED: {e.code}"}
        except Exception:
            run = {"status": "FAILED: " + traceback.format_exc(limit=8)}
        record["aux"] = run
        if run["status"] != "ok":
            return finish(record, rec_path, "FAILED at AUX: " + str(run.get("error") or run["status"]))
    else:
        record["aux"] = {"status": "skipped (--from-step): folder of an earlier run",
                         "files": [file_record(p) for p in sorted(aux_dir.glob("*.json"))]}

    # ---- summary
    chain_files = {s["step"]: s.get("outputs") for s in record["steps"]}
    try:
        print("\n[SUMMARY] reading rules N1 to N4", flush=True)
        summ = build_summary(tag, base, k, rd, aux_dir, base_rd, mods, float(a.low_margin_threshold), chain_files)
        summ["provenance"]["regression_record"] = reg
        summ["provenance"]["registry_changes"] = record["registry_changes"]
        write_exclusive(sum_path, _finite(summ))
        record["summary_output"] = file_record(sum_path)
        print(f"wrote {sum_path}", flush=True)
    except SystemExit as e:
        return finish(record, rec_path, f"FAILED at SUMMARY: {e.code}")
    except Exception:
        return finish(record, rec_path, "FAILED at SUMMARY: " + traceback.format_exc(limit=8))
    return finish(record, rec_path, "ok")


# ------------------------------------------------------------------------------------- driver
def build_parser():
    ap = argparse.ArgumentParser(description="S40 analysis chain runner (plan v18c section 2)")
    ap.add_argument("--stage", required=True, choices=("regression", "chain"))
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--tag", choices=sorted(OFFICIAL), help="official S40 tag (stage chain)")
    g.add_argument("--dev-tag", default=None, help="development only: made-up tag name for copies of the base dumps")
    ap.add_argument("--dev-base", choices=sorted(BASES), default=None, help="development only: base tag of --dev-tag")
    ap.add_argument("--workers", type=int, required=True, choices=(1, 2),
                    help="processes for S18 and the main-target S32 (the auxiliary S32 always uses 1)")
    ap.add_argument("--low-margin-threshold", type=float, default=None,
                    help="stage chain: N4 low-margin input = |2 p1 - 1| < this value (required for the chain stage)")
    ap.add_argument("--results-dir", default=os.environ.get("QS_RESULTS_DIR") or str(RESULTS),
                    help="new-tag dumps (instances/) are read and main-target outputs written here")
    ap.add_argument("--base-results-dir", default=str(RESULTS),
                    help="stored outputs, dumps and alpha of the base tags (sb_ts, mg_ts) are read here (read only)")
    ap.add_argument("--aux-root", default=None, help="auxiliary folders <aux-root>/<tag>/ (default <results-dir>/s40_aux)")
    ap.add_argument("--regression-record", default=None,
                    help="stage chain: regression record (default <results-dir>/cc_s40_regression_sb_ts.json)")
    ap.add_argument("--from-step", choices=ALL_STEPS, default=None,
                    help="stage chain, resume: earlier steps must have their outputs, later ones must not")
    ap.add_argument("--min-commit-gb", type=float, default=MIN_COMMIT_GB,
                    help="refuse A2, S18 and S32 (more than one worker) below this commit headroom")
    return ap


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    rd = Path(a.results_dir).resolve()
    base_rd = Path(a.base_results_dir).resolve()
    aux_root = Path(a.aux_root).resolve() if a.aux_root else rd / "s40_aux"
    dev = a.dev_tag is not None
    if a.stage == "chain":
        if a.low_margin_threshold is None:
            raise SystemExit("REFUSED: --low-margin-threshold is required for the chain stage (it changes N4 values)")
        if not (0.0 < a.low_margin_threshold < 1.0):
            raise SystemExit("REFUSED: --low-margin-threshold must lie in (0, 1)")
        if dev:
            if a.dev_base is None:
                raise SystemExit("REFUSED: --dev-tag needs --dev-base")
            if not DEV_TAG_RE.match(a.dev_tag) or a.dev_tag in OFFICIAL or a.dev_tag in BASES or "seed" in a.dev_tag:
                raise SystemExit(f"REFUSED: --dev-tag {a.dev_tag!r} must be a new lower-case name without 'seed'")
            try:
                rd.relative_to(ROOT.resolve())
                raise SystemExit(f"REFUSED: development outputs must be outside the project ({rd})")
            except ValueError:
                pass
            tag, base, k = a.dev_tag, a.dev_base, None
        else:
            if a.tag is None:
                raise SystemExit("REFUSED: --stage chain needs --tag (or --dev-tag)")
            if a.dev_base is not None:
                raise SystemExit("REFUSED: --dev-base is for --dev-tag only")
            tag, (base, k) = a.tag, OFFICIAL[a.tag]
    else:
        if a.tag or dev or a.from_step or a.low_margin_threshold is not None:
            raise SystemExit("REFUSED: the regression stage takes no tag, --from-step or --low-margin-threshold")
        tag, base, k = REG_TAG, REG_TAG, None
    if rd != RESULTS.resolve():
        try:
            rd.relative_to(RESULTS.resolve())
            raise SystemExit(f"REFUSED: --results-dir {rd} is a sub-folder of results/; use results/ itself or a folder "
                             "outside it")
        except ValueError:
            pass

    plan_sha = check_plan()
    hashes_before = check_module_hashes()                 # before any analysis module is imported
    record = {"runner": f"scripts/20_analysis/{THIS_FILE.name}", "runner_sha256": sha256_file(THIS_FILE),
              "plan": PLAN, "plan_sha256": plan_sha, "started": now(), "python": platform.python_version(),
              "executable": Path(sys.executable).name, "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
              "development_mode": dev, "results_dir": str(rd), "base_results_dir": str(base_rd),
              "aux_root": str(aux_root), "workers": a.workers, "low_margin_threshold": a.low_margin_threshold,
              "module_sha256_before": hashes_before, "commit_headroom_gb_at_start": commit_headroom_gb()}
    ctx = {"rd": rd, "base_rd": base_rd, "aux_root": aux_root, "tag": tag, "base": base, "k": k, "dev": dev,
           "record": record}
    if a.stage == "regression":
        return stage_regression(a, ctx)
    return stage_chain(a, ctx)


if __name__ == "__main__":
    sys.exit(main())
