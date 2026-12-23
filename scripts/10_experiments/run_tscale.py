# -*- coding: utf-8 -*-
"""Trainable input scale runner (audit response plan v08, section 3.4, S4).

Three modes, all keyed by --tag and an explicit --seeds list:

  train  (default)  per seed: build the split exactly as run_readout.py does (its `build`), train with
                    cc_tscale.train_vqc_tscale (scales trainable, dev NLL checkpoint), dump
                    results/instances/cc_<tag>_seed<s>.npz and the per-seed piece
                    results/_pieces/cc_<tag>_seed<s>.json.
  --merge           check that every piece and dump exists and write results/cc_<tag>.json in the
                    top-level layout of run_readout.py (runs sorted by seed, independent of the order
                    in which the pieces were produced).
  --verify          per seed: recompute p_exact_dev from the dumped weights and scales, check that the
                    scales are not all 1, that selected_step is the dev NLL argmin of the stored
                    history (ties: earlier), and the history schedule; prints one line per seed and a
                    final PASS or FAIL (exit code 0 or 1). Writes nothing.

Guards.
  * Output guard: train refuses to start if any dump, piece or lock of its seeds, or the merged JSON
    of the tag, already exists. Merge refuses to overwrite the merged JSON. Files are written with
    exclusive-create semantics, so a race cannot overwrite either.
  * Seed guard: seeds must be unique and belong to one class, and the class must match the tag:
    tags ending in "_cf" take confirmation seeds 20..39, all other tags take main seeds 0..19.
    Pilot seeds (>= 100) are refused because the runner dumps calibration and test probabilities,
    while pilot seeds may use the train and dev rows only (plan v08, section 1).
  * Seed claim: each training process claims its seeds with lock files
    results/_pieces/cc_<tag>_seed<s>.lock (exclusive create) before training, so several processes
    with disjoint --seeds run side by side and an overlapping second process is refused. Locks are
    removed when a seed finishes or fails; a lock left by a killed process must be deleted by hand
    after checking that no process still runs that seed.
  * Interim viewing: the per-seed log line shows dev quantities only (selected step, dev NLL, dev
    balanced accuracy, scale summary). Calibration and test metrics go to the piece, not the log.

Reproducibility: weights are reproducible bit for bit only at the same --threads value (Adam amplifies
the ~1e-16 thread-dependent rounding of the forward pass; see cc_tscale). The torch thread count is
stored per seed in the piece (train_info.torch_threads), in the merged JSON (torch_threads,
torch_threads_by_seed) and printed by --verify. Rerun an interrupted seed with the same --threads.

Usage (examples):
  python scripts/10_experiments/run_tscale.py --dataset sb --readout wire0 --tag sb_ts --seeds 0 1 2 --threads 1
  python scripts/10_experiments/run_tscale.py --merge  --tag sb_ts --seeds 0 1 2 ... 19
  python scripts/10_experiments/run_tscale.py --verify --tag sb_ts --seeds 0 1 2 ... 19
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path


def _early_threads(argv) -> None:
    """Pin BLAS/OpenMP pools to --threads before numpy/torch load (script use only)."""
    n = "1"
    if "--threads" in argv:
        try:
            n = str(max(1, int(argv[argv.index("--threads") + 1])))
        except (IndexError, ValueError):
            pass
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[v] = n


if __name__ == "__main__":
    _early_threads(sys.argv)

import numpy as np                                    # noqa: E402
import torch                                          # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))

import cc_core as C                                   # noqa: E402
import cc_readout as R                                # noqa: E402
import cc_tscale as T                                 # noqa: E402
from run_readout import build as build_split          # noqa: E402  (same split functions)

SELECT = "nll"
MAIN_SEEDS = range(0, 20)
CONFIRM_SEEDS = range(20, 40)
TAG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_]*$")
DATASET_NAME = {"sb": "spambase", "cc": "credit_card_uci350"}
EVAL_EVERY = 20


# ----------------------------------------------------------------------------------
# paths (C.RESULTS is read at call time so a test can redirect it)
# ----------------------------------------------------------------------------------
def dump_path(tag: str, seed: int) -> Path:
    return C.RESULTS / "instances" / f"cc_{tag}_seed{seed}.npz"


def piece_path(tag: str, seed: int) -> Path:
    return C.RESULTS / "_pieces" / f"cc_{tag}_seed{seed}.json"


def lock_path(tag: str, seed: int) -> Path:
    return C.RESULTS / "_pieces" / f"cc_{tag}_seed{seed}.lock"


def partial_path(tag: str, seed: int) -> Path:
    return C.RESULTS / "_pieces" / f"cc_{tag}_seed{seed}.npz.part"


def merged_path(tag: str) -> Path:
    return C.RESULTS / f"cc_{tag}.json"


def _rel(p: Path) -> str:
    return str(p.relative_to(C.RESULTS.parent))


# ----------------------------------------------------------------------------------
# guards
# ----------------------------------------------------------------------------------
def seed_class(seed: int):
    if seed in MAIN_SEEDS:
        return "main"
    if seed in CONFIRM_SEEDS:
        return "confirm"
    return None


def seed_guard(tag: str, seeds) -> list[int]:
    """Validate tag and seeds; return the seeds as ints. Raises SystemExit with the reason."""
    if not TAG_RE.match(tag or ""):
        raise SystemExit(f"refusing: tag {tag!r} must match {TAG_RE.pattern}")
    seeds = [int(s) for s in seeds]
    if not seeds:
        raise SystemExit("refusing: empty --seeds")
    dup = sorted({s for s in seeds if seeds.count(s) > 1})
    if dup:
        raise SystemExit(f"refusing: duplicate seeds {dup}")
    bad = [s for s in seeds if seed_class(s) is None]
    if bad:
        raise SystemExit(f"refusing: seeds {bad} are neither main (0..19) nor confirmation (20..39); "
                         "pilot seeds (>= 100) use train and dev rows only and do not go through this runner")
    classes = {seed_class(s) for s in seeds}
    if len(classes) > 1:
        raise SystemExit(f"refusing: one call mixes main and confirmation seeds {seeds}")
    want = "confirm" if tag.endswith("_cf") else "main"
    if classes != {want}:
        raise SystemExit(f"refusing: tag {tag!r} takes {want} seeds "
                         f"({'20..39' if want == 'confirm' else '0..19'}), got {seeds}")
    return seeds


def _claim(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(f"pid {os.getpid()} started {time.strftime('%Y-%m-%d %H:%M:%S')}\n")


def _release(path: Path) -> None:
    try:
        path.unlink()
    except FileNotFoundError:
        pass


def _write_json_new(path: Path, obj) -> None:
    """Exclusive create: never overwrites."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(obj, indent=2, ensure_ascii=False, default=float)
    with open(path, "x", encoding="utf-8", newline="\n") as f:
        f.write(text)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ----------------------------------------------------------------------------------
# train
# ----------------------------------------------------------------------------------
def expected_eval_steps(steps: int) -> list[int]:
    return [s + 1 for s in range(steps) if (s + 1) % EVAL_EVERY == 0 or s == steps - 1]


def run_seed(a, seed: int) -> dict:
    t0 = time.time()
    sp = build_split(a.dataset, seed)
    print(f"  split: {sp.meta['sizes']}  pos_rate(train)={sp.meta['pos_rate']['train']:.3f} "
          f"EVR={sp.meta['evr']:.3f}", flush=True)

    w, s, info = T.train_vqc_tscale(sp, seed, n_layers=a.layers, steps=a.steps, readout=a.readout,
                                    train_scales=True, verbose=False)
    t_train = time.time() - t0

    p_cal = T.exact_probs_tscale(sp.x_cal, w, s, a.layers, a.readout)
    p_test = T.exact_probs_tscale(sp.x_test, w, s, a.layers, a.readout)
    p_dev = T.exact_probs_tscale(sp.x_dev, w, s, a.layers, a.readout)
    t_fwd = time.time() - t0 - t_train
    extra = {}
    if a.readout == "parity":
        extra = {f"p_hw_{part}": T.hamming_weight_probs_tscale(getattr(sp, f"x_{part}"), w, s, a.layers)
                 for part in ("dev", "cal", "test")}
    cls = C.classical_baselines(sp, seed, class_weight=False)

    pred_t = p_test.argmax(1)
    pred_c = p_cal.argmax(1)
    res = {"seed": seed, "tag": a.tag, "readout": a.readout, "select": SELECT, "n_layers": a.layers,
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

    out = dump_path(a.tag, seed)
    part = partial_path(a.tag, seed)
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
            **extra,
            weights=w.numpy(), scales=s.numpy(), seed=seed, n_layers=a.layers,
            readout=a.readout, select=SELECT, schema_version=T.SCHEMA_VERSION,
        )
    os.rename(part, out)                       # fails if `out` appeared meanwhile (never overwrites)
    res["dump"] = _rel(out)
    res.update({"dataset": DATASET_NAME[a.dataset], "dataset_key": a.dataset, "steps": a.steps,
                "n_qubits": C.N_QUBITS, "train_scales": True, "schema_version": T.SCHEMA_VERSION,
                "provenance": C.provenance()})
    _write_json_new(piece_path(a.tag, seed), res)
    sm = info["scale_summary"]
    print(f"  [{a.readout}] selected step {info['selected_step']}/{a.steps}  "
          f"dev NLL {info['selected_dev_nll']:.4f}  dev bacc {info['selected_dev_bacc']:.4f}  "
          f"scales mean {sm['mean']:.3f} max|s-1| {sm['max_abs_change_from_1']:.3f}  "
          f"({res['elapsed']:.0f}s)", flush=True)
    return res


def do_train(a) -> int:
    if a.dataset is None or a.readout is None:
        raise SystemExit("refusing: training needs --dataset and --readout")
    seeds = seed_guard(a.tag, a.seeds)
    existing = [p for sd in seeds for p in (dump_path(a.tag, sd), piece_path(a.tag, sd),
                                            lock_path(a.tag, sd), partial_path(a.tag, sd)) if p.exists()]
    if merged_path(a.tag).exists():
        existing.append(merged_path(a.tag))
    if existing:
        raise SystemExit("refusing to run, output already exists:\n  " + "\n  ".join(map(str, existing)))

    claimed = []
    try:
        for sd in seeds:
            _claim(lock_path(a.tag, sd))
            claimed.append(sd)
    except FileExistsError:
        for sd in claimed:
            _release(lock_path(a.tag, sd))
        raise SystemExit(f"refusing: another process claimed a seed of {seeds} for tag {a.tag!r}")

    C.N_QUBITS = a.qubits if a.qubits else (8 if a.dataset == "sb" else 12)
    torch.set_num_threads(max(1, int(a.threads)))
    print(f"=== tscale run dataset={a.dataset} readout={a.readout} tag={a.tag} seeds={seeds} "
          f"layers={a.layers} steps={a.steps} select={SELECT} qubits={C.N_QUBITS} "
          f"threads={torch.get_num_threads()} schema={T.SCHEMA_VERSION} ===", flush=True)
    pending = list(seeds)
    try:
        for sd in seeds:
            print(f"[seed {sd}]", flush=True)
            run_seed(a, sd)
            _release(lock_path(a.tag, sd))
            pending.remove(sd)
    finally:
        for sd in pending:
            _release(lock_path(a.tag, sd))
    print(f"done: {len(seeds)} seed(s); merge with --merge --tag {a.tag} --seeds <all seeds>", flush=True)
    return 0


# ----------------------------------------------------------------------------------
# merge
# ----------------------------------------------------------------------------------
_CONSISTENT = ("dataset", "dataset_key", "readout", "select", "n_layers", "steps", "n_qubits",
               "schema_version", "train_scales", "class_weight")


def _stray_seeds(tag: str, seeds) -> list[int]:
    pat = re.compile(rf"^cc_{re.escape(tag)}_seed(\d+)\.(npz|json|lock)$")
    found = set()
    for d in (C.RESULTS / "instances", C.RESULTS / "_pieces"):
        if d.exists():
            for p in d.iterdir():
                m = pat.match(p.name)
                if m:
                    found.add(int(m.group(1)))
    return sorted(found - set(seeds))


def do_merge(a) -> int:
    seeds = sorted(seed_guard(a.tag, a.seeds))
    out = merged_path(a.tag)
    if out.exists():
        raise SystemExit(f"refusing to overwrite {out}")
    missing = [str(p) for sd in seeds for p in (piece_path(a.tag, sd), dump_path(a.tag, sd)) if not p.exists()]
    if missing:
        raise SystemExit("refusing to merge, missing:\n  " + "\n  ".join(missing))
    locks = [str(lock_path(a.tag, sd)) for sd in seeds if lock_path(a.tag, sd).exists()]
    if locks:
        raise SystemExit("refusing to merge, seeds still claimed (running or killed):\n  " + "\n  ".join(locks))
    stray = _stray_seeds(a.tag, seeds)
    if stray:
        raise SystemExit(f"refusing to merge: files of tag {a.tag!r} exist for seeds {stray} "
                         f"outside --seeds (analysis globs would pick them up)")

    runs, sha = [], {}
    for sd in seeds:
        pp, dp = piece_path(a.tag, sd), dump_path(a.tag, sd)
        piece = json.loads(pp.read_text(encoding="utf-8"))
        if piece.get("seed") != sd or piece.get("tag") != a.tag:
            raise SystemExit(f"refusing: {pp} records seed {piece.get('seed')} tag {piece.get('tag')!r}")
        with np.load(dp) as z:
            if int(z["seed"]) != sd or str(z["schema_version"]) != T.SCHEMA_VERSION:
                raise SystemExit(f"refusing: {dp} records seed {int(z['seed'])} "
                                 f"schema {str(z['schema_version'])!r}")
        if piece.get("dump") != _rel(dp):
            raise SystemExit(f"refusing: {pp} points to {piece.get('dump')!r}, expected {_rel(dp)!r}")
        runs.append(piece)
        sha[str(sd)] = {"piece": _sha256(pp), "dump": _sha256(dp)}
    for k in _CONSISTENT:
        vals = {json.dumps(r.get(k)) for r in runs}
        if len(vals) > 1:
            raise SystemExit(f"refusing: pieces disagree on {k!r}: {sorted(vals)}")

    r0 = runs[0]
    threads = {str(r["seed"]): r["train_info"]["torch_threads"] for r in runs}
    merged = {"provenance": C.provenance(), "n_qubits": r0["n_qubits"], "dataset": r0["dataset"],
              "readout": r0["readout"], "select": r0["select"], "schema_version": T.SCHEMA_VERSION,
              "complete": True, "seeds": seeds, "n_layers": r0["n_layers"], "steps": r0["steps"],
              "train_scales": r0["train_scales"],
              "torch_threads": sorted(set(threads.values())), "torch_threads_by_seed": threads,
              "sha256": sha, "runs": runs}
    _write_json_new(out, merged)
    print(f"wrote {out} ({len(runs)} runs)", flush=True)
    return 0


# ----------------------------------------------------------------------------------
# verify
# ----------------------------------------------------------------------------------
def verify_seed(tag: str, seed: int, tol_p: float = 1e-12, tol_nll: float = 1e-10) -> tuple[bool, str]:
    dp, pp = dump_path(tag, seed), piece_path(tag, seed)
    if not dp.exists() or not pp.exists():
        return False, f"seed {seed}: missing {'dump' if not dp.exists() else 'piece'}"
    piece = json.loads(pp.read_text(encoding="utf-8"))
    fails = []
    with np.load(dp) as z:
        d = {k: z[k] for k in z.files}
    w, s = d["weights"], d["scales"]
    L, readout = int(d["n_layers"]), str(d["readout"])
    nq = int(w.shape[1])
    if str(d["schema_version"]) != T.SCHEMA_VERSION:
        fails.append("schema")
    if w.shape != (L, nq, 3) or s.shape != (L, nq):
        fails.append(f"shapes {w.shape} {s.shape}")
    if readout != piece["readout"] or str(d["select"]) != SELECT or int(d["seed"]) != seed:
        fails.append("readout/select/seed fields")
    if nq != piece["n_qubits"]:
        fails.append("n_qubits")

    prev = C.N_QUBITS
    C.N_QUBITS = nq
    try:
        sp = build_split(piece["dataset_key"], seed)
        if not np.array_equal(sp.y_dev.astype(np.int8), d["y_dev"]):
            fails.append("y_dev differs from rebuilt split")
        if abs(sp.meta["evr"] - piece["split_meta"]["evr"]) > 1e-12:
            fails.append("explained variance differs")
        p_re = T.exact_probs_tscale(sp.x_dev, w, s, L, readout)
    finally:
        C.N_QUBITS = prev
    dpmax = float(np.abs(p_re - d["p_exact_dev"]).max())
    if not dpmax <= tol_p:
        fails.append(f"p_exact_dev diff {dpmax:.2e}")
    nll_re = T.dev_nll(p_re, d["y_dev"])
    dnll = abs(nll_re - piece["train_info"]["selected_dev_nll"])
    if not dnll <= tol_nll:
        fails.append(f"dev NLL diff {dnll:.2e}")
    if bool(np.all(s == 1.0)):
        fails.append("scales all 1")
    hist = piece["history"]
    if [h["step"] for h in hist] != expected_eval_steps(piece["steps"]):
        fails.append("history schedule")
    if not all(set(h) >= {"step", "loss", "dev_bacc", "dev_nll"} and np.isfinite(h["dev_bacc"])
               and np.isfinite(h["dev_nll"]) for h in hist):
        fails.append("history fields")
    argmin_step = R.select_from_history(hist, SELECT)["step"]
    sel = piece["train_info"]["selected_step"]
    if sel != argmin_step:
        fails.append(f"selected_step {sel} != argmin {argmin_step}")
    if readout == "parity":
        hw = d["p_hw_dev"]
        dhw = float(np.abs(hw[:, 1::2].sum(1) - d["p_exact_dev"][:, 1]).max())
        if not dhw <= tol_p:
            fails.append(f"p_hw odd mass diff {dhw:.2e}")
    thr = piece["train_info"].get("torch_threads")
    if not isinstance(thr, int) or thr < 1:
        fails.append("torch_threads missing")
    line = (f"seed {seed:3d}  threads {thr}  max|dp_dev| {dpmax:.1e}  |dNLL| {dnll:.1e}  "
            f"scales mean {float(s.mean()):.3f} max|s-1| {float(np.abs(s - 1).max()):.3f}  "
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
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["sb", "cc"], default=None)
    ap.add_argument("--readout", choices=list(T.READOUTS), default=None)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--steps", type=int, default=440)
    ap.add_argument("--qubits", type=int, default=None, help="default 8 for sb, 12 for cc")
    ap.add_argument("--threads", type=int, default=1, help="torch threads (and BLAS pools when run as a script)")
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
