# -*- coding: utf-8 -*-
"""S28 training runner: equal-parameter control classifier on Credit Card (tag q12_ctl4).

Plan: docs/03_protocols/06_audit_response_plan_v14c.md section 4 (S28, "learning" item);
audit docs/05_review/26_fable_audit_plan_v14c.md section 3, traps 15 to 21.

What is trained (frozen here, nothing of this can be chosen on the command line):
  tag q12_ctl4, seeds 0..19, 12 qubits, 4 layers, input scale fixed at 1 (train_scales=False), so 4 x 12 x 3 = 144 weights
  (the parameter count of the main model q12_ts: 3 layers x 12 x 3 weights + 36 trainable scales), readout wire0,
  Adam lr 0.08, batch 1024, 220 steps, no class weights, checkpoint = smallest dev NLL (ties: earlier evaluation step),
  4 torch threads (run_tscale.py --threads 4, the setting of q12_ts).
  Split: cc_core.build_split(seed, n_components=12, subsample=None), the call of the main model (its default n_components
  is 8 and cannot be relied on, trap 15). Training: cc_tscale.train_vqc_tscale(sp, seed, n_layers=4, steps=220, lr=0.08,
  batch=1024, readout="wire0", train_scales=False), all arguments explicit (its defaults are 3 layers and 440 steps, trap 16).

Modes (same dump, piece, lock and merged layout and keys as run_tscale.py, so the analysis chain reads them unchanged):
  train (default; --seeds required)
        per seed: dump results/instances/cc_q12_ctl4_seed<s>.npz and piece results/_pieces/cc_q12_ctl4_seed<s>.json.
        After the locks are claimed and before any training starts, the split of every requested seed is rebuilt and checked: sizes
        6000/2000/10000/12000, meta n_components 12, dev, calibration and test labels equal to the q12_ts dump of the same
        seed, evr equal (1e-12) to results/cc_q12_ts.json. Any mismatch stops the run.
  --verify  per seed (default all 20): dump keys, dtypes and array shapes equal the q12_ts dump of the same seed (weights
        and scales excepted), weights (4, 12, 3), scales shape (4, 12) and all exactly 1, stored torch_threads 4, frozen
        configuration fields of the piece, history schedule 20, 40, ..., 220, selected step = dev-NLL argmin of the stored
        history (ties: earlier step), split rebuilt and compared (sizes, meta, labels, evr), p_exact_dev (1e-12) and dev NLL
        (1e-10) recomputed from the dumped weights and scales. Prints one line per seed and PASS or FAIL. Writes nothing.
  --merge   all 20 seeds only; refuses unless --verify would PASS for every seed, then delegates to run_tscale.do_merge,
        which writes results/cc_q12_ctl4.json in the top-level layout of cc_q12_ts.json.

Guards (the building blocks are imported from run_tscale, not copied): output guard (train refuses if any dump, piece,
lock or partial file of its seeds, or the merged JSON, exists; every file is created exclusively), seed guard (0..19,
unique), seed claim by lock files results/_pieces/cc_q12_ctl4_seed<s>.lock (processes with disjoint --seeds run side by
side; a lock left by a killed process must be deleted by hand after checking that no process still runs that seed).

Threads: OMP_NUM_THREADS, MKL_NUM_THREADS and OPENBLAS_NUM_THREADS are set to 4 before numpy and torch are imported and
torch.set_num_threads(4) is called and checked. Weights are reproducible bit for bit only at the same thread count
(cc_tscale), so a seed interrupted and rerun uses this same runner.

The log shows development quantities only (selected step, dev NLL, dev balanced accuracy). Calibration and test numbers go
to the piece and the dump, which are not opened before the analysis (plan v14c section 1).

Not imported on purpose: run_third_train.py (it pins one thread and 8 qubits and checks MAGIC-only metadata keys).

Usage (4 processes of 4 threads, 5 seeds each):
  python scripts/10_experiments/run_cc_ctl4.py --seeds 0 1 2 3 4
  python scripts/10_experiments/run_cc_ctl4.py --verify
  python scripts/10_experiments/run_cc_ctl4.py --merge
"""
from __future__ import annotations

import os
import sys

_PRELOADED = sorted(m for m in ("numpy", "torch") if m in sys.modules)
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "4"                                  # before numpy and torch are imported

import argparse                                           # noqa: E402
import json                                               # noqa: E402
import time                                               # noqa: E402
from pathlib import Path                                  # noqa: E402

import numpy as np                                        # noqa: E402
import torch                                              # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cc_core as C                                       # noqa: E402
import cc_tscale as T                                     # noqa: E402
import run_tscale as RT                                   # noqa: E402  (helpers only; RT.build_split is never used)

PLAN = "docs/03_protocols/06_audit_response_plan_v14c.md section 4 (S28)"
TAG = "q12_ctl4"
REF_TAG = "q12_ts"                                        # the main model: labels, evr and dump layout reference
DATASET_KEY = "cc"
DATASET = RT.DATASET_NAME[DATASET_KEY]
SEEDS = range(0, 20)
ALL_SEEDS = list(SEEDS)
N_QUBITS, N_COMPONENTS, N_LAYERS, STEPS, LR, BATCH, READOUT, THREADS = 12, 12, 4, 220, 0.08, 1024, "wire0", 4
N_PARAMS = N_LAYERS * N_QUBITS * 3                        # 144, the parameter count of q12_ts (108 weights + 36 scales)
SELECT = RT.SELECT
SPLIT_SIZES = {"train": 6000, "dev": 2000, "cal": 10000, "test": 12000}
# results folder of the reference tag; read-only, and independent of C.RESULTS, which a test may redirect
REF_RESULTS = Path(__file__).resolve().parents[2] / "results"


def config() -> dict:
    return {"tag": TAG, "n_qubits": N_QUBITS, "n_components": N_COMPONENTS, "n_layers": N_LAYERS, "steps": STEPS,
            "lr": LR, "batch": BATCH, "readout": READOUT, "threads": THREADS, "select": SELECT,
            "train_scales": False, "class_weight": None, "n_params": N_PARAMS}


# ----------------------------------------------------------------------------------
# guards, threads, reference
# ----------------------------------------------------------------------------------
def seed_guard(seeds) -> list[int]:
    """Seeds as ints; raises SystemExit unless they are non-empty, unique and in 0..19."""
    seeds = [int(s) for s in seeds]
    if not seeds:
        raise SystemExit("refusing: empty --seeds")
    dup = sorted({s for s in seeds if seeds.count(s) > 1})
    if dup:
        raise SystemExit(f"refusing: duplicate seeds {dup}")
    bad = [s for s in seeds if s not in SEEDS]
    if bad:
        raise SystemExit(f"refusing: seeds {bad} are outside 0..19 (tag {TAG} takes the main seeds only; "
                         f"confirmation seeds 20..39 and pilot seeds >= 100 are refused)")
    return seeds


def set_threads() -> None:
    """torch.set_num_threads(4), checked. In script mode also checks the BLAS and OpenMP pools were pinned in time."""
    if __name__ == "__main__":
        if _PRELOADED:
            raise SystemExit(f"STOP: {_PRELOADED} were imported before the thread variables were set")
        bad = {v: os.environ.get(v) for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
               if os.environ.get(v) != str(THREADS)}
        if bad:
            raise SystemExit(f"STOP: thread variables {bad} differ from {THREADS}")
    torch.set_num_threads(THREADS)
    if torch.get_num_threads() != THREADS:
        raise SystemExit(f"STOP: torch uses {torch.get_num_threads()} threads, expected {THREADS}")


def reference_dump_path(seed: int) -> Path:
    return REF_RESULTS / "instances" / f"cc_{REF_TAG}_seed{seed}.npz"


def reference_labels(seed: int) -> dict:
    """y_dev, y_cal, y_test of the q12_ts dump of the same seed (labels only; no probabilities are read)."""
    p = reference_dump_path(seed)
    if not p.exists():
        raise SystemExit(f"STOP: reference dump {p} is missing")
    with np.load(p) as z:
        return {k: np.asarray(z[k]) for k in ("y_dev", "y_cal", "y_test")}


def reference_layout(seed: int) -> dict:
    """{key: (dtype, shape)} of the q12_ts dump of the same seed."""
    p = reference_dump_path(seed)
    if not p.exists():
        raise SystemExit(f"STOP: reference dump {p} is missing")
    with np.load(p) as z:
        return {k: (z[k].dtype, z[k].shape) for k in z.files}


def reference_evr(seed: int) -> float:
    """Explained variance ratio of the q12_ts split of the same seed, from results/cc_q12_ts.json."""
    p = REF_RESULTS / f"cc_{REF_TAG}.json"
    if not p.exists():
        raise SystemExit(f"STOP: reference result {p} is missing")
    for r in json.loads(p.read_text(encoding="utf-8"))["runs"]:
        if int(r["seed"]) == seed:
            return float(r["split_meta"]["evr"])
    raise SystemExit(f"STOP: seed {seed} is not in {p}")


def build_split(seed: int):
    """The split of the main model. n_components is explicit because its default is 8 (trap 15). Read at call time."""
    return C.build_split(seed, n_components=N_COMPONENTS, subsample=None)


def check_split(sp, seed: int) -> None:
    """STOP unless the split is the planned one and agrees with the q12_ts split of the same seed."""
    m = sp.meta
    bad = []
    if m.get("sizes") != SPLIT_SIZES:
        bad.append(f"sizes {m.get('sizes')} != {SPLIT_SIZES}")
    if m.get("seed") != seed or m.get("n_components") != N_COMPONENTS:
        bad.append(f"meta seed/n_components {m.get('seed')}/{m.get('n_components')}")
    for part, n in (("tr", "train"), ("dev", "dev"), ("cal", "cal"), ("test", "test")):
        x, y = getattr(sp, f"x_{part}"), getattr(sp, f"y_{part}")
        if x.shape != (SPLIT_SIZES[n], N_QUBITS) or len(y) != SPLIT_SIZES[n]:
            bad.append(f"{n} arrays {x.shape} {len(y)}")
    ref = reference_labels(seed)
    for part in ("dev", "cal", "test"):
        if not np.array_equal(np.asarray(getattr(sp, f"y_{part}")).astype(np.int8), ref[f"y_{part}"]):
            bad.append(f"y_{part} differs from the {REF_TAG} dump")
    evr_ref = reference_evr(seed)
    if not abs(float(m.get("evr", np.nan)) - evr_ref) <= 1e-12:
        bad.append(f"evr {m.get('evr')} vs {REF_TAG} {evr_ref}")
    if bad:
        raise SystemExit(f"STOP: split of {TAG} seed {seed} differs from the plan: " + "; ".join(bad))


# ----------------------------------------------------------------------------------
# train
# ----------------------------------------------------------------------------------
def run_seed(seed: int) -> dict:
    t0 = time.time()
    sp = build_split(seed)
    check_split(sp, seed)
    print(f"  split: {sp.meta['sizes']}  pos_rate(train)={sp.meta['pos_rate']['train']:.3f} "
          f"EVR={sp.meta['evr']:.3f}  (labels and EVR equal to {REF_TAG})", flush=True)

    w, s, info = T.train_vqc_tscale(sp, seed, n_layers=N_LAYERS, steps=STEPS, lr=LR, batch=BATCH,
                                    readout=READOUT, train_scales=False, verbose=False)
    if tuple(w.shape) != (N_LAYERS, N_QUBITS, 3) or tuple(s.shape) != (N_LAYERS, N_QUBITS):
        raise SystemExit(f"STOP: trained shapes {tuple(w.shape)} {tuple(s.shape)}")
    if not torch.equal(s, torch.ones_like(s)):
        raise SystemExit("STOP: control scales moved away from 1")
    if info["torch_threads"] != THREADS or info["n_params"] != N_PARAMS or info["train_scales"] is not False:
        raise SystemExit(f"STOP: train_info threads/params/train_scales {info['torch_threads']}/"
                         f"{info['n_params']}/{info['train_scales']}")
    t_train = time.time() - t0

    p_cal = T.exact_probs_tscale(sp.x_cal, w, s, N_LAYERS, READOUT)
    p_test = T.exact_probs_tscale(sp.x_test, w, s, N_LAYERS, READOUT)
    p_dev = T.exact_probs_tscale(sp.x_dev, w, s, N_LAYERS, READOUT)
    t_fwd = time.time() - t0 - t_train
    cls = C.classical_baselines(sp, seed, class_weight=False)

    pred_t = p_test.argmax(1)
    pred_c = p_cal.argmax(1)
    res = {"seed": seed, "tag": TAG, "readout": READOUT, "select": SELECT, "n_layers": N_LAYERS,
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

    out = RT.dump_path(TAG, seed)
    part = RT.partial_path(TAG, seed)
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
    res.update({"dataset": DATASET, "dataset_key": DATASET_KEY, "steps": STEPS, "n_qubits": C.N_QUBITS,
                "train_scales": False, "schema_version": T.SCHEMA_VERSION, "provenance": C.provenance()})
    RT._write_json_new(RT.piece_path(TAG, seed), res)
    print(f"  [{READOUT}] selected step {info['selected_step']}/{STEPS}  "
          f"dev NLL {info['selected_dev_nll']:.4f}  dev bacc {info['selected_dev_bacc']:.4f}  "
          f"scales fixed at 1  ({res['elapsed']:.0f}s)", flush=True)
    return res


def do_train(a) -> int:
    if a.seeds is None:
        raise SystemExit("refusing: training needs an explicit --seeds list")
    seeds = seed_guard(a.seeds)
    existing = [p for sd in seeds for p in (RT.dump_path(TAG, sd), RT.piece_path(TAG, sd),
                                            RT.lock_path(TAG, sd), RT.partial_path(TAG, sd)) if p.exists()]
    if RT.merged_path(TAG).exists():
        existing.append(RT.merged_path(TAG))
    if existing:
        raise SystemExit("refusing to run, output already exists:\n  " + "\n  ".join(map(str, existing)))

    claimed = []
    try:
        for sd in seeds:
            RT._claim(RT.lock_path(TAG, sd))
            claimed.append(sd)
    except FileExistsError:
        for sd in claimed:
            RT._release(RT.lock_path(TAG, sd))
        raise SystemExit(f"refusing: another process claimed a seed of {seeds} for tag {TAG!r}")

    pending = list(seeds)
    try:
        C.N_QUBITS = N_QUBITS                             # before any split or circuit is built
        set_threads()
        print(f"=== S28 train tag={TAG} seeds={seeds} layers={N_LAYERS} steps={STEPS} lr={LR} batch={BATCH} "
              f"readout={READOUT} select={SELECT} qubits={C.N_QUBITS} n_components={N_COMPONENTS} "
              f"train_scales=False params={N_PARAMS} threads={torch.get_num_threads()} "
              f"OMP={os.environ.get('OMP_NUM_THREADS')} MKL={os.environ.get('MKL_NUM_THREADS')} "
              f"OPENBLAS={os.environ.get('OPENBLAS_NUM_THREADS')} schema={T.SCHEMA_VERSION} "
              f"runner_sha256={RT._sha256(Path(__file__).resolve())[:16]} ===", flush=True)
        for sd in seeds:                                  # pre-flight: every split checked before any training starts
            check_split(build_split(sd), sd)
        print(f"pre-flight PASS: {len(seeds)} split(s) equal the planned sizes, n_components, {REF_TAG} labels and EVR",
              flush=True)
        for sd in seeds:
            print(f"[seed {sd}]", flush=True)
            run_seed(sd)
            RT._release(RT.lock_path(TAG, sd))
            pending.remove(sd)
    finally:
        for sd in pending:
            RT._release(RT.lock_path(TAG, sd))
    print(f"done: {len(seeds)} seed(s); verify and merge with --verify / --merge (all 20 seeds)", flush=True)
    return 0


# ----------------------------------------------------------------------------------
# verify
# ----------------------------------------------------------------------------------
def verify_seed(seed: int, tol_p: float = 1e-12, tol_nll: float = 1e-10) -> tuple[bool, str]:
    dp, pp = RT.dump_path(TAG, seed), RT.piece_path(TAG, seed)
    if not dp.exists() or not pp.exists():
        return False, f"seed {seed:3d}  FAIL: missing {'dump' if not dp.exists() else 'piece'}"
    piece = json.loads(pp.read_text(encoding="utf-8"))
    with np.load(dp) as z:
        d = {k: z[k] for k in z.files}
    try:
        ref = reference_layout(seed)
    except SystemExit as e:
        return False, f"seed {seed:3d}  FAIL: {e}"

    fails = []
    if set(d) != set(ref):
        fails.append(f"dump keys differ from the {REF_TAG} layout: {sorted(set(d) ^ set(ref))}")
    for k, (dt, shape) in ref.items():
        if k not in d:
            continue
        same_dtype = d[k].dtype.kind == "U" if dt.kind == "U" else d[k].dtype == dt
        if not same_dtype:
            fails.append(f"dtype {k} {d[k].dtype} vs {dt}")
        if k not in ("weights", "scales") and d[k].shape != shape:
            fails.append(f"shape {k} {d[k].shape} vs {shape}")
    if not fails and (d["weights"].shape != (N_LAYERS, N_QUBITS, 3) or d["scales"].shape != (N_LAYERS, N_QUBITS)):
        fails.append(f"shapes weights {d['weights'].shape} (expected {(N_LAYERS, N_QUBITS, 3)}) "
                     f"scales {d['scales'].shape} (expected {(N_LAYERS, N_QUBITS)})")
    if fails:                                             # structure first: nothing below may run on a wrong layout
        return False, f"seed {seed:3d}  FAIL: " + "; ".join(fails)

    w, s = d["weights"], d["scales"]
    L, readout = int(d["n_layers"]), str(d["readout"])
    if str(d["schema_version"]) != T.SCHEMA_VERSION:
        fails.append("schema")
    if L != N_LAYERS or readout != READOUT or str(d["select"]) != SELECT or int(d["seed"]) != seed:
        fails.append(f"dump fields n_layers/readout/select/seed {L}/{readout}/{str(d['select'])}/{int(d['seed'])}")
    ti = piece.get("train_info", {})
    if (piece.get("tag") != TAG or piece.get("seed") != seed or piece.get("dataset_key") != DATASET_KEY
            or piece.get("dataset") != DATASET):
        fails.append("piece tag/seed/dataset fields")
    if piece.get("train_scales") is not False or ti.get("train_scales") is not False:
        fails.append("train_scales flag")
    if (piece.get("steps") != STEPS or piece.get("n_qubits") != N_QUBITS or piece.get("n_layers") != N_LAYERS
            or piece.get("readout") != READOUT or piece.get("select") != SELECT or piece.get("class_weight") is not False
            or ti.get("lr") != LR or ti.get("batch") != BATCH or ti.get("steps") != STEPS
            or ti.get("n_layers") != N_LAYERS or ti.get("readout") != READOUT or ti.get("class_weight") is not None
            or ti.get("n_params") != N_PARAMS or ti.get("n_params_scales") != 0):
        fails.append("frozen configuration fields")
    if piece.get("dump") != RT._rel(dp):
        fails.append("piece dump path")
    thr = ti.get("torch_threads")
    if thr != THREADS:
        fails.append(f"torch_threads {thr} != {THREADS}")
    if not bool(np.all(s == 1.0)):
        fails.append("scales not all 1")

    prev = C.N_QUBITS
    C.N_QUBITS = N_QUBITS
    try:
        sp = build_split(seed)
        check_split(sp, seed)
        for part in ("dev", "cal", "test"):
            if not np.array_equal(np.asarray(getattr(sp, f"y_{part}")).astype(np.int8), d[f"y_{part}"]):
                fails.append(f"y_{part} differs from the rebuilt split")
        sm = piece.get("split_meta", {})
        if (not abs(sp.meta["evr"] - sm.get("evr", np.nan)) <= 1e-12 or sp.meta["sizes"] != sm.get("sizes")
                or sm.get("n_components") != N_COMPONENTS):
            fails.append("piece split_meta differs from the rebuilt split")
        p_re = T.exact_probs_tscale(sp.x_dev, w, s, L, readout)
    except SystemExit as e:
        return False, f"seed {seed:3d}  FAIL: {e}"
    finally:
        C.N_QUBITS = prev
    dpmax = float(np.abs(p_re - d["p_exact_dev"]).max())
    if not dpmax <= tol_p:
        fails.append(f"p_exact_dev diff {dpmax:.2e}")
    nll_re = T.dev_nll(p_re, d["y_dev"])
    dnll = abs(nll_re - ti.get("selected_dev_nll", np.nan))
    if not dnll <= tol_nll:
        fails.append(f"dev NLL diff {dnll:.2e}")

    hist = piece.get("history", [])
    if [h.get("step") for h in hist] != RT.expected_eval_steps(STEPS):
        fails.append(f"history schedule {[h.get('step') for h in hist]}")
    finite = bool(hist) and all(set(h) >= {"step", "loss", "dev_bacc", "dev_nll"} and np.isfinite(h["dev_bacc"])
                                and np.isfinite(h["dev_nll"]) and np.isfinite(h["loss"]) for h in hist)
    sel = ti.get("selected_step")
    argmin_step = None
    if not finite:
        fails.append("history fields")
    else:
        best = min(hist, key=lambda h: (h["dev_nll"], h["step"]))         # smallest dev NLL, ties: earlier step
        argmin_step = best["step"]
        if sel != argmin_step:
            fails.append(f"selected_step {sel} != argmin {argmin_step}")
        if not (abs(ti.get("selected_dev_nll", np.nan) - best["dev_nll"]) <= 1e-12
                and abs(ti.get("selected_dev_bacc", np.nan) - best["dev_bacc"]) <= 1e-12):
            fails.append("selected dev NLL/bacc differ from the history record of the argmin step")
    line = (f"seed {seed:3d}  threads {thr}  max|dp_dev| {dpmax:.1e}  |dNLL| {dnll:.1e}  "
            f"scales {'all 1' if bool(np.all(s == 1.0)) else 'NOT all 1'}  weights {tuple(w.shape)}  "
            f"selected {sel} argmin {argmin_step}  {'OK' if not fails else 'FAIL: ' + '; '.join(fails)}")
    return not fails, line


def do_verify(a) -> int:
    seeds = sorted(seed_guard(a.seeds if a.seeds is not None else ALL_SEEDS))
    ok_all = True
    for sd in seeds:
        ok, line = verify_seed(sd)
        ok_all &= ok
        print(line, flush=True)
    print("PASS" if ok_all else "FAIL", flush=True)
    return 0 if ok_all else 1


# ----------------------------------------------------------------------------------
# merge
# ----------------------------------------------------------------------------------
def do_merge(a) -> int:
    seeds = sorted(seed_guard(a.seeds if a.seeds is not None else ALL_SEEDS))
    if seeds != ALL_SEEDS:
        raise SystemExit(f"refusing to merge: the merged file is marked complete and needs all {len(ALL_SEEDS)} "
                         f"seeds {ALL_SEEDS[0]}..{ALL_SEEDS[-1]}, got {seeds}")
    out = RT.merged_path(TAG)
    if out.exists():
        raise SystemExit(f"refusing to overwrite {out}")
    locks = [str(RT.lock_path(TAG, sd)) for sd in seeds if RT.lock_path(TAG, sd).exists()]
    if locks:
        raise SystemExit("refusing to merge, seeds still claimed (running or killed):\n  " + "\n  ".join(locks))
    missing = [str(p) for sd in seeds for p in (RT.piece_path(TAG, sd), RT.dump_path(TAG, sd)) if not p.exists()]
    if missing:
        raise SystemExit("refusing to merge, missing:\n  " + "\n  ".join(missing))
    bad = []
    for sd in seeds:
        ok, line = verify_seed(sd)
        print(line, flush=True)
        if not ok:
            bad.append(sd)
    if bad:
        raise SystemExit(f"refusing to merge: verification failed for seeds {bad}")
    print("verification PASS for every seed; merging", flush=True)
    return RT.do_merge(argparse.Namespace(tag=TAG, seeds=seeds))


# ----------------------------------------------------------------------------------
def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=f"S28 training runner, tag {TAG}: equal-parameter control on Credit Card "
                                             f"(everything but the seeds is fixed by the plan)")
    ap.add_argument("--seeds", type=int, nargs="+", default=None,
                    help="seeds in 0..19; required for training, default all 20 for --verify and --merge")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--merge", action="store_true", help="verify all 20 seeds, then write results/cc_q12_ctl4.json")
    g.add_argument("--verify", action="store_true", help="check every dump and piece; writes nothing")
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
