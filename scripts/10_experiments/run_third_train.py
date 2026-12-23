# -*- coding: utf-8 -*-
"""S24 training runner for the third dataset (plan docs/03_protocols/06_audit_response_plan_v14.md, sections 3.3 and 3.5).

Tags (the tag fixes the dataset and whether the input scales train; nothing else can be chosen on the command line):
  mg_ts   MAGIC, main model, trainable input scales        mg_ctl  MAGIC, control, scales fixed at 1
  ht_ts   HTRU2, main model (only if MAGIC fails the pilot) ht_ctl  HTRU2, control
Seeds 0..19 only. Frozen configuration (plan 3.3, the configuration of sb_ts): 8 qubits, 3 layers, 440 steps, Adam lr 0.08,
batch 1024, readout wire0, no class weights, dev-NLL checkpoint (cc_tscale.train_vqc_tscale), 1 thread.

Modes mirror run_tscale.py (same dump, piece, lock and merged layout, so the analysis chain reads the dumps unchanged):
  train (default)  per seed: dump results/instances/cc_<tag>_seed<s>.npz and piece results/_pieces/cc_<tag>_seed<s>.json
  --merge          results/cc_<tag>.json (runs sorted by seed)
  --verify         per seed: dump keys and dtypes equal the reference dump layout, split sizes and meta dataset name,
                   labels, source file SHA-256, recomputed p_exact_dev (1e-12) and dev NLL (1e-10) from the dumped weights
                   and scales, scales all 1 for a control tag and not all 1 for a main tag, checkpoint = dev-NLL argmin of
                   the stored history (ties: earlier), history schedule, thread count 1. Prints PASS or FAIL. Writes nothing.

What differs from run_tscale.py and why (plan 3.3, audit 24 section 6):
  * run_tscale.build_split is run_readout.build, which sends every key other than "sb" to Credit Card; this runner uses
    cc_third_dataset.build_split and checks sizes and meta["dataset"] at train and verify time.
  * run_tscale.run_seed fixes train_scales=True and reads DATASET_NAME after the dump; here train_scales comes from the tag,
    DATASET_NAME holds the new keys and is checked before training.
  * the qubit count is fixed to 8 (C.N_QUBITS = 8 before any split or circuit is built), BLAS thread variables are set
    to 1 before numpy and torch are imported, torch.set_num_threads(1) is called.
  * the piece and the merged file record the source data file path and SHA-256.
Reused from run_tscale (imported, not copied): path helpers, guards' building blocks (_claim, _release, _write_json_new,
_sha256, _stray_seeds, _rel), expected_eval_steps, SELECT, TAG_RE.

The log shows dev quantities only (selected step, dev NLL, dev balanced accuracy, scale summary). Calibration and test
numbers go to the piece and the dump, which are not opened before training ends (plan 3.5).

Usage:
  python scripts/10_experiments/run_third_train.py --tag mg_ts --seeds 0 1 2 3 4
  python scripts/10_experiments/run_third_train.py --verify --tag mg_ts --seeds 0 1 ... 19
  python scripts/10_experiments/run_third_train.py --merge  --tag mg_ts --seeds 0 1 ... 19
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"                                  # before numpy and torch are imported

import argparse                                           # noqa: E402
import json                                               # noqa: E402
import sys                                                # noqa: E402
import time                                               # noqa: E402
from pathlib import Path                                  # noqa: E402

import numpy as np                                        # noqa: E402
import torch                                              # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cc_core as C                                       # noqa: E402
import cc_readout as R                                    # noqa: E402
import cc_tscale as T                                     # noqa: E402
import cc_third_dataset as TD                             # noqa: E402
import run_tscale as RT                                   # noqa: E402  (helpers only; RT.build_split is never used)

PLAN = "docs/03_protocols/06_audit_response_plan_v14.md sections 3.3 and 3.5 (S24 training)"
TAGS = {"mg_ts": ("mg", True), "mg_ctl": ("mg", False), "ht_ts": ("ht", True), "ht_ctl": ("ht", False)}
SEEDS = range(0, 20)
N_QUBITS, N_LAYERS, STEPS, LR, BATCH, READOUT, THREADS = 8, 3, 440, 0.08, 1024, "wire0", 1
SELECT = RT.SELECT
DATASET_NAME = dict(RT.DATASET_NAME)
DATASET_NAME.update({k: v["name"] for k, v in TD.DATASETS.items()})
# keys and dtypes of the reference dump results/instances/cc_sb_ts_seed0.npz (inspected 2026-11-20)
DUMP_DTYPES = {"p_exact_cal": "float64", "y_cal": "int8", "p_exact_test": "float64", "y_test": "int8",
               "p_exact_dev": "float64", "y_dev": "int8", "p_logreg_cal": "float64", "p_logreg_test": "float64",
               "p_svm_cal": "float64", "p_svm_test": "float64", "weights": "float64", "scales": "float64",
               "seed": "int64", "n_layers": "int64", "readout": "<U", "select": "<U", "schema_version": "<U"}


# ----------------------------------------------------------------------------------
# configuration, guards and split
# ----------------------------------------------------------------------------------
def config() -> dict:
    return {"n_qubits": N_QUBITS, "n_layers": N_LAYERS, "steps": STEPS, "lr": LR, "batch": BATCH,
            "readout": READOUT, "threads": THREADS, "select": SELECT, "class_weight": None}


def tag_info(tag: str):
    if tag not in TAGS or not RT.TAG_RE.match(tag):
        raise SystemExit(f"refusing: tag {tag!r} is not one of {sorted(TAGS)}")
    key, train_scales = TAGS[tag]
    if key not in DATASET_NAME or key not in TD.DATASETS:
        raise SystemExit(f"refusing: dataset key {key!r} of tag {tag!r} is not registered")
    return key, train_scales


def seed_guard(tag: str, seeds) -> list[int]:
    tag_info(tag)
    seeds = [int(s) for s in seeds]
    if not seeds:
        raise SystemExit("refusing: empty --seeds")
    dup = sorted({s for s in seeds if seeds.count(s) > 1})
    if dup:
        raise SystemExit(f"refusing: duplicate seeds {dup}")
    bad = [s for s in seeds if s not in SEEDS]
    if bad:
        raise SystemExit(f"refusing: seeds {bad} are outside 0..19 (pilot seeds use run_third_pilot.py)")
    return seeds


def build_split(key: str, seed: int):
    """Read at call time so a test can replace it."""
    return TD.build_split(key, seed, n_components=N_QUBITS)


def check_split(key: str, sp, seed: int) -> None:
    exp_sizes = TD.DATASETS[key]["sizes"]
    m = sp.meta
    bad = []
    if m.get("sizes") != exp_sizes:
        bad.append(f"sizes {m.get('sizes')} != {exp_sizes}")
    if m.get("dataset") != DATASET_NAME[key]:
        bad.append(f"meta dataset {m.get('dataset')!r} != {DATASET_NAME[key]!r}")
    if m.get("seed") != seed or m.get("n_components") != N_QUBITS:
        bad.append(f"meta seed/n_components {m.get('seed')}/{m.get('n_components')}")
    for part, n in (("tr", "train"), ("dev", "dev"), ("cal", "cal"), ("test", "test")):
        x, y = getattr(sp, f"x_{part}"), getattr(sp, f"y_{part}")
        if x.shape != (exp_sizes[n], N_QUBITS) or len(y) != exp_sizes[n]:
            bad.append(f"{n} arrays {x.shape} {len(y)}")
    if bad:
        raise SystemExit(f"STOP: split of {key} seed {seed} differs from the plan: " + "; ".join(bad))


def source_record(key: str) -> dict:
    return TD.source_info(key)


def provenance(key: str) -> dict:
    p = C.provenance()
    src = source_record(key)
    p["data_csv"] = src["path"]
    p["data_sha256"] = src["sha256"]
    return p


# ----------------------------------------------------------------------------------
# train
# ----------------------------------------------------------------------------------
def run_seed(tag: str, seed: int) -> dict:
    key, train_scales = tag_info(tag)
    t0 = time.time()
    sp = build_split(key, seed)
    check_split(key, sp, seed)
    src = source_record(key)
    if sp.meta.get("source_sha256") != src["sha256"]:
        raise SystemExit("STOP: split meta source SHA-256 differs from the file")
    print(f"  split: {sp.meta['sizes']}  pos_rate(train)={sp.meta['pos_rate']['train']:.3f} "
          f"EVR={sp.meta['evr']:.3f}", flush=True)

    w, s, info = T.train_vqc_tscale(sp, seed, n_layers=N_LAYERS, steps=STEPS, lr=LR, batch=BATCH, readout=READOUT,
                                    train_scales=train_scales, verbose=False)
    if not train_scales and not torch.equal(s, torch.ones_like(s)):
        raise SystemExit("STOP: control scales moved away from 1")
    t_train = time.time() - t0

    p_cal = T.exact_probs_tscale(sp.x_cal, w, s, N_LAYERS, READOUT)
    p_test = T.exact_probs_tscale(sp.x_test, w, s, N_LAYERS, READOUT)
    p_dev = T.exact_probs_tscale(sp.x_dev, w, s, N_LAYERS, READOUT)
    t_fwd = time.time() - t0 - t_train
    cls = C.classical_baselines(sp, seed, class_weight=False)

    pred_t = p_test.argmax(1)
    pred_c = p_cal.argmax(1)
    res = {"seed": seed, "tag": tag, "readout": READOUT, "select": SELECT, "n_layers": N_LAYERS,
           "class_weight": False, "split_meta": sp.meta,
           "elapsed": round(time.time() - t0, 1),
           "timing_sec": {"train": round(t_train, 1), "forward": round(t_fwd, 1)},
           "train_info": {k: v for k, v in info.items() if k != "history"},
           "history": info["history"],
           "vqc": {"test_acc": float((pred_t == sp.y_test).mean()),
                   "test_bacc": C.balanced_accuracy(pred_t, sp.y_test),
                   "cal_acc": float((pred_c == sp.y_cal).mean()),
                   "cal_bacc": C.balanced_accuracy(pred_c, sp.y_cal)},
           "classical": {}}
    for name, dd in cls.items():
        pt = dd["p_test"].argmax(1)
        res["classical"][name] = {"test_acc": float((pt == sp.y_test).mean()),
                                  "test_bacc": C.balanced_accuracy(pt, sp.y_test),
                                  "n_params": dd["n_params"]}

    out = RT.dump_path(tag, seed)
    part = RT.partial_path(tag, seed)
    out.parent.mkdir(parents=True, exist_ok=True)
    part.parent.mkdir(parents=True, exist_ok=True)
    with open(part, "xb") as f:
        np.savez_compressed(
            f,
            p_exact_cal=p_cal.astype(np.float64), y_cal=sp.y_cal.astype(np.int8),
            p_exact_test=p_test.astype(np.float64), y_test=sp.y_test.astype(np.int8),
            p_exact_dev=p_dev.astype(np.float64), y_dev=sp.y_dev.astype(np.int8),
            p_logreg_cal=cls["logreg"]["p_cal"], p_logreg_test=cls["logreg"]["p_test"],
            p_svm_cal=cls["svm_rbf"]["p_cal"], p_svm_test=cls["svm_rbf"]["p_test"],
            weights=w.numpy(), scales=s.numpy(), seed=seed, n_layers=N_LAYERS,
            readout=READOUT, select=SELECT, schema_version=T.SCHEMA_VERSION,
        )
    os.rename(part, out)                                  # fails if `out` appeared meanwhile (never overwrites)
    res["dump"] = RT._rel(out)
    res.update({"dataset": DATASET_NAME[key], "dataset_key": key, "steps": STEPS, "n_qubits": C.N_QUBITS,
                "train_scales": bool(train_scales), "schema_version": T.SCHEMA_VERSION, "plan": PLAN,
                "config": config(), "source_data": src, "provenance": provenance(key)})
    RT._write_json_new(RT.piece_path(tag, seed), res)
    sm = info["scale_summary"]
    print(f"  [{READOUT}] selected step {info['selected_step']}/{STEPS}  "
          f"dev NLL {info['selected_dev_nll']:.4f}  dev bacc {info['selected_dev_bacc']:.4f}  "
          f"scales mean {sm['mean']:.3f} max|s-1| {sm['max_abs_change_from_1']:.3f}  "
          f"({res['elapsed']:.0f}s)", flush=True)
    return res


def do_train(a) -> int:
    seeds = seed_guard(a.tag, a.seeds)
    key, train_scales = tag_info(a.tag)
    existing = [p for sd in seeds for p in (RT.dump_path(a.tag, sd), RT.piece_path(a.tag, sd),
                                            RT.lock_path(a.tag, sd), RT.partial_path(a.tag, sd)) if p.exists()]
    if RT.merged_path(a.tag).exists():
        existing.append(RT.merged_path(a.tag))
    if existing:
        raise SystemExit("refusing to run, output already exists:\n  " + "\n  ".join(map(str, existing)))
    source_record(key)                                    # STOP before any claim if the data file is not the frozen one

    claimed = []
    try:
        for sd in seeds:
            RT._claim(RT.lock_path(a.tag, sd))
            claimed.append(sd)
    except FileExistsError:
        for sd in claimed:
            RT._release(RT.lock_path(a.tag, sd))
        raise SystemExit(f"refusing: another process claimed a seed of {seeds} for tag {a.tag!r}")

    C.N_QUBITS = N_QUBITS
    torch.set_num_threads(THREADS)
    if torch.get_num_threads() != THREADS:
        for sd in claimed:
            RT._release(RT.lock_path(a.tag, sd))
        raise SystemExit(f"STOP: torch uses {torch.get_num_threads()} threads, expected {THREADS}")
    print(f"=== S24 train tag={a.tag} dataset={key} ({DATASET_NAME[key]}) train_scales={train_scales} seeds={seeds} "
          f"layers={N_LAYERS} steps={STEPS} lr={LR} batch={BATCH} readout={READOUT} select={SELECT} "
          f"qubits={C.N_QUBITS} threads={torch.get_num_threads()} "
          f"OMP={os.environ.get('OMP_NUM_THREADS')} schema={T.SCHEMA_VERSION} ===", flush=True)
    pending = list(seeds)
    try:
        for sd in seeds:
            print(f"[seed {sd}]", flush=True)
            run_seed(a.tag, sd)
            RT._release(RT.lock_path(a.tag, sd))
            pending.remove(sd)
    finally:
        for sd in pending:
            RT._release(RT.lock_path(a.tag, sd))
    print(f"done: {len(seeds)} seed(s); verify and merge with --verify / --merge --tag {a.tag} --seeds <all 20 seeds>",
          flush=True)
    return 0


# ----------------------------------------------------------------------------------
# merge
# ----------------------------------------------------------------------------------
_CONSISTENT = RT._CONSISTENT + ("config", "source_data", "plan")


def do_merge(a) -> int:
    seeds = sorted(seed_guard(a.tag, a.seeds))
    key, _ = tag_info(a.tag)
    out = RT.merged_path(a.tag)
    if out.exists():
        raise SystemExit(f"refusing to overwrite {out}")
    missing = [str(p) for sd in seeds for p in (RT.piece_path(a.tag, sd), RT.dump_path(a.tag, sd)) if not p.exists()]
    if missing:
        raise SystemExit("refusing to merge, missing:\n  " + "\n  ".join(missing))
    locks = [str(RT.lock_path(a.tag, sd)) for sd in seeds if RT.lock_path(a.tag, sd).exists()]
    if locks:
        raise SystemExit("refusing to merge, seeds still claimed (running or killed):\n  " + "\n  ".join(locks))
    stray = RT._stray_seeds(a.tag, seeds)
    if stray:
        raise SystemExit(f"refusing to merge: files of tag {a.tag!r} exist for seeds {stray} "
                         f"outside --seeds (analysis globs would pick them up)")
    runs, sha = [], {}
    for sd in seeds:
        pp, dp = RT.piece_path(a.tag, sd), RT.dump_path(a.tag, sd)
        piece = json.loads(pp.read_text(encoding="utf-8"))
        if piece.get("seed") != sd or piece.get("tag") != a.tag or piece.get("dataset_key") != key:
            raise SystemExit(f"refusing: {pp} records seed {piece.get('seed')} tag {piece.get('tag')!r} "
                             f"dataset {piece.get('dataset_key')!r}")
        with np.load(dp) as z:
            if int(z["seed"]) != sd or str(z["schema_version"]) != T.SCHEMA_VERSION:
                raise SystemExit(f"refusing: {dp} records seed {int(z['seed'])} schema {str(z['schema_version'])!r}")
        if piece.get("dump") != RT._rel(dp):
            raise SystemExit(f"refusing: {pp} points to {piece.get('dump')!r}, expected {RT._rel(dp)!r}")
        runs.append(piece)
        sha[str(sd)] = {"piece": RT._sha256(pp), "dump": RT._sha256(dp)}
    for k in _CONSISTENT:
        vals = {json.dumps(r.get(k), sort_keys=True) for r in runs}
        if len(vals) > 1:
            raise SystemExit(f"refusing: pieces disagree on {k!r}: {sorted(vals)}")
    r0 = runs[0]
    threads = {str(r["seed"]): r["train_info"]["torch_threads"] for r in runs}
    merged = {"provenance": provenance(key), "n_qubits": r0["n_qubits"], "dataset": r0["dataset"],
              "dataset_key": key, "readout": r0["readout"], "select": r0["select"],
              "schema_version": T.SCHEMA_VERSION, "complete": True, "seeds": seeds, "n_layers": r0["n_layers"],
              "steps": r0["steps"], "train_scales": r0["train_scales"], "config": r0["config"],
              "source_data": r0["source_data"], "plan": PLAN,
              "torch_threads": sorted(set(threads.values())), "torch_threads_by_seed": threads,
              "sha256": sha, "runs": runs}
    RT._write_json_new(out, merged)
    print(f"wrote {out} ({len(runs)} runs)", flush=True)
    return 0


# ----------------------------------------------------------------------------------
# verify
# ----------------------------------------------------------------------------------
def _dtype_ok(arr, want: str) -> bool:
    return arr.dtype.str.lstrip("<>|=").startswith(want.lstrip("<")) if want.startswith("<") else arr.dtype.name == want


def verify_seed(tag: str, seed: int, tol_p: float = 1e-12, tol_nll: float = 1e-10) -> tuple[bool, str]:
    key, train_scales = tag_info(tag)
    dp, pp = RT.dump_path(tag, seed), RT.piece_path(tag, seed)
    if not dp.exists() or not pp.exists():
        return False, f"seed {seed}: missing {'dump' if not dp.exists() else 'piece'}"
    piece = json.loads(pp.read_text(encoding="utf-8"))
    fails = []
    with np.load(dp) as z:
        d = {k: z[k] for k in z.files}
    if set(d) != set(DUMP_DTYPES):
        fails.append(f"dump keys differ from the reference layout: {sorted(set(d) ^ set(DUMP_DTYPES))}")
    for k, want in DUMP_DTYPES.items():
        if k in d and not _dtype_ok(d[k], want):
            fails.append(f"dtype {k} {d[k].dtype}")
    if fails:
        return False, f"seed {seed:3d}  FAIL: " + "; ".join(fails)
    w, s = d["weights"], d["scales"]
    L, readout = int(d["n_layers"]), str(d["readout"])
    nq = int(w.shape[1])
    if str(d["schema_version"]) != T.SCHEMA_VERSION:
        fails.append("schema")
    if L != N_LAYERS or nq != N_QUBITS or w.shape != (L, nq, 3) or s.shape != (L, nq):
        fails.append(f"shapes {w.shape} {s.shape}")
    if readout != READOUT or str(d["select"]) != SELECT or int(d["seed"]) != seed:
        fails.append("readout/select/seed fields")
    if (piece.get("tag") != tag or piece.get("seed") != seed or piece.get("dataset_key") != key
            or piece.get("dataset") != DATASET_NAME[key]):
        fails.append("piece tag/seed/dataset fields")
    if piece.get("train_scales") is not bool(train_scales) or piece["train_info"].get("train_scales") is not bool(train_scales):
        fails.append("train_scales flag")
    if (piece.get("steps") != STEPS or piece.get("n_qubits") != N_QUBITS or piece.get("n_layers") != N_LAYERS
            or piece.get("readout") != READOUT or piece.get("class_weight") is not False
            or piece["train_info"].get("lr") != LR or piece["train_info"].get("batch") != BATCH
            or piece["train_info"].get("class_weight") is not None):
        fails.append("frozen configuration fields")
    thr = piece["train_info"].get("torch_threads")
    if thr != THREADS:
        fails.append(f"torch_threads {thr}")
    try:
        src = source_record(key)
    except SystemExit as e:
        src = None
        fails.append(str(e))
    if src is not None and piece.get("source_data") != src:
        fails.append("source data path or SHA-256 differs from the piece")

    prev = C.N_QUBITS
    C.N_QUBITS = N_QUBITS
    try:
        sp = build_split(key, seed)
        check_split(key, sp, seed)
        for part in ("dev", "cal", "test"):
            if not np.array_equal(getattr(sp, f"y_{part}").astype(np.int8), d[f"y_{part}"]):
                fails.append(f"y_{part} differs from rebuilt split")
        if abs(sp.meta["evr"] - piece["split_meta"]["evr"]) > 1e-12 or sp.meta["sizes"] != piece["split_meta"]["sizes"]:
            fails.append("split meta differs")
        p_re = T.exact_probs_tscale(sp.x_dev, w, s, L, readout)
    except SystemExit as e:
        C.N_QUBITS = prev
        return False, f"seed {seed:3d}  FAIL: {e}"
    finally:
        C.N_QUBITS = prev
    dpmax = float(np.abs(p_re - d["p_exact_dev"]).max())
    if not dpmax <= tol_p:
        fails.append(f"p_exact_dev diff {dpmax:.2e}")
    nll_re = T.dev_nll(p_re, d["y_dev"])
    dnll = abs(nll_re - piece["train_info"]["selected_dev_nll"])
    if not dnll <= tol_nll:
        fails.append(f"dev NLL diff {dnll:.2e}")
    all_one = bool(np.all(s == 1.0))
    if train_scales and all_one:
        fails.append("scales all 1 for a main-model tag")
    if not train_scales and not all_one:
        fails.append("scales not all 1 for a control tag")
    hist = piece["history"]
    if [h["step"] for h in hist] != RT.expected_eval_steps(piece["steps"]):
        fails.append("history schedule")
    if not all(set(h) >= {"step", "loss", "dev_bacc", "dev_nll"} and np.isfinite(h["dev_bacc"])
               and np.isfinite(h["dev_nll"]) for h in hist):
        fails.append("history fields")
    argmin_step = R.select_from_history(hist, SELECT)["step"]
    sel = piece["train_info"]["selected_step"]
    if sel != argmin_step:
        fails.append(f"selected_step {sel} != argmin {argmin_step}")
    line = (f"seed {seed:3d}  {'control' if not train_scales else 'main'}  threads {thr}  max|dp_dev| {dpmax:.1e}  "
            f"|dNLL| {dnll:.1e}  scales mean {float(s.mean()):.3f} max|s-1| {float(np.abs(s - 1).max()):.3f}  "
            f"selected {sel} argmin {argmin_step}  {'OK' if not fails else 'FAIL: ' + '; '.join(fails)}")
    return not fails, line


def do_verify(a) -> int:
    seeds = sorted(seed_guard(a.tag, a.seeds))
    ok_all = True
    for sd in seeds:
        ok, line = verify_seed(a.tag, sd)
        ok_all &= ok
        print(line, flush=True)
    print("PASS" if ok_all else "FAIL", flush=True)
    return 0 if ok_all else 1


# ----------------------------------------------------------------------------------
def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="S24 third-dataset training (main model and scale control)")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--merge", action="store_true")
    g.add_argument("--verify", action="store_true")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    a = parse_args(argv)
    if a.merge:
        return do_merge(a)
    if a.verify:
        return do_verify(a)
    return do_train(a)


if __name__ == "__main__":
    sys.exit(main())
