# -*- coding: utf-8 -*-
"""S39 training runner: class-weighted retraining of the three main models (plan
docs/03_protocols/06_audit_response_plan_v18b.md, section 1; audit docs/05_review/39_fable_audit_plan_v18b.md, changes R6
to R8, recommendations 1 and 2, traps 1 to 10 and 16).

Tags (the tag fixes the task, qubits, steps and threads; nothing else can be chosen on the command line):
  q12_tsw  Credit Card, 12 qubits, 220 steps, 4 threads. Split run_tscale.build_split("cc", seed) with C.N_QUBITS = 12,
           i.e. run_readout.build -> cc_core.build_split(seed, n_components=12, subsample=None), the split of q12_ts
           (log_q12_ts_p1.txt line 2: run_tscale.py --dataset cc --readout wire0 --tag q12_ts --steps 220 --threads 4).
  sb_tsw   Spambase, 8 qubits, 440 steps, 1 thread. Split run_tscale.build_split("sb", seed) with C.N_QUBITS = 8,
           i.e. run_spambase.build_split_sb(seed, 8), the split of sb_ts.
  mg_tsw   MAGIC, 8 qubits, 440 steps, 1 thread. Split cc_third_dataset.build_split("mg", seed, n_components=8), the
           split of mg_ts (run_third_train.build_split).
Common to the three: 3 layers, Adam lr 0.08, batch 1024, readout wire0, trainable input scales, class-weighted NLL and
dev class-weighted NLL checkpoint (cc_tscale_cw.train_vqc_tscale_cw). Seeds 0..19 (main seeds only).

Start-up check (every mode, before any lock or file): the frozen configuration of the tag equals the configuration
stored in the reference merged file results/cc_<ref>.json (q12_ts, sb_ts, mg_ts): top-level n_qubits, n_layers, steps,
readout, train_scales, torch_threads, seeds, and for every run dataset_key, train_info lr, batch, steps, n_layers,
readout, torch_threads, split_meta n_components. Only these configuration fields are read from the file.

Modes (same dump, piece, lock and merged layout as run_tscale.py / run_third_train.py, so the analysis chain reads the
dumps unchanged; the path helpers and write guards are imported from run_tscale):
  train (default; --seeds required)
        per seed: dump results/instances/cc_<tag>_seed<s>.npz, side file results/_pieces/cc_<tag>_seed<s>_altckpt.npz
        (weights and scales of the dev_nll checkpoint, audit recommendation 1; not opened by the S39 analysis) and piece
        results/_pieces/cc_<tag>_seed<s>.json (records the side file's step and SHA-256). After the locks are claimed and
        before any training starts, the split of every requested seed is rebuilt and checked: planned sizes, meta seed and
        n_components, dev, calibration and test labels equal to the reference dump of the same seed
        (results/instances/cc_<ref>_seed<s>.npz; labels only), evr equal (1e-12) to the reference merged file.
  --verify  per seed (default all 20): dump keys, dtypes and shapes equal to the reference dump of the same seed (string
        scalars compared by kind, because `select` is "wnll" here and "nll" there); y_dev, y_cal, y_test, p_logreg_cal,
        p_logreg_test exactly equal to the main dump of the same seed and split_meta sizes and evr equal to the main
        model's run record (1e-12) (audit R6); frozen fields of dump and piece, thread count of the tag, weights.shape[1]
        equal to the qubit count, scales not all 1, split rebuilt and compared (sizes, meta, labels, evr), class weights
        equal to cc_tscale_cw.class_weights of the rebuilt train labels (exact, per seed) and their class-1 share,
        p_exact_dev (1e-12) and dev NLL (1e-10) recomputed from the dumped weights and scales, dev class-weighted NLL from
        the dumped p_exact_dev and from the recomputed probabilities (1e-10, audit R7), history schedule and finite
        fields, selected step = dev_wnll argmin and selected_step_by_dev_nll = dev_nll argmin of the stored history (ties:
        earlier step), side file present with the recorded SHA-256. Prints one line per seed and PASS or FAIL. Writes
        nothing.
  --merge   all 20 seeds only; refuses unless --verify passes for every seed, then writes results/cc_<tag>.json
        (exclusive create; runs sorted by seed, independent of the order in which the pieces were produced).
  --smoke   pre-flight on the PILOT seed 100 only: the split is built and its calibration and test rows are dropped at
        once; 20 training steps on the train rows with one dev evaluation; prints the time per step, the dev class-weighted
        NLL and dev NLL at step 20 and the peak commit and working set of this process. Writes no file and claims no lock.

Guards (building blocks imported from run_tscale, not copied): output guard (train refuses if any dump, piece, lock or
partial file of its seeds, or the merged JSON, exists; every file is created exclusively), seed guard (0..19, unique),
seed claim by lock files results/_pieces/cc_<tag>_seed<s>.lock (processes with disjoint --seeds run side by side; a lock
left by a killed process must be deleted by hand after checking that no process still runs that seed).

Threads: in script mode OMP_NUM_THREADS, MKL_NUM_THREADS and OPENBLAS_NUM_THREADS are set to the thread count of the tag
given by --tag before numpy and torch are imported; torch.set_num_threads is called and checked. Weights are reproducible
bit for bit only at the same thread count (cc_tscale), so an interrupted seed is rerun with this same runner.

Interim viewing: the log shows development quantities only (selected step, dev class-weighted NLL, dev NLL, dev balanced
accuracy, class weights, scale summary). Calibration and test numbers go to the piece and the dump, which are not opened
before the tag has finished and passed --verify (plan section 1, viewing rule).

The dump stores select = "wnll" (dtype <U4; the reference dumps store "nll", <U3) and schema_version "tscale-v1" (the
dump layout of cc_tscale). The classical baselines in the dump are computed exactly as in the reference runners
(cc_core.classical_baselines(split, seed, class_weight=False)).

Usage:
  python scripts/10_experiments/run_cw_train.py --tag q12_tsw --seeds 0 1 2 3 4 5 6 7 8 9
  python scripts/10_experiments/run_cw_train.py --smoke --tag q12_tsw
  python scripts/10_experiments/run_cw_train.py --verify --tag q12_tsw
  python scripts/10_experiments/run_cw_train.py --merge  --tag q12_tsw
"""
from __future__ import annotations

import os
import sys

# The tag fixes everything below; it is defined before numpy and torch are imported so the thread pools can be pinned.
TAGS = {
    "q12_tsw": {"key": "cc", "ref": "q12_ts", "n_qubits": 12, "steps": 220, "threads": 4},
    "sb_tsw": {"key": "sb", "ref": "sb_ts", "n_qubits": 8, "steps": 440, "threads": 1},
    "mg_tsw": {"key": "mg", "ref": "mg_ts", "n_qubits": 8, "steps": 440, "threads": 1},
}
_THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
_PRELOADED = sorted(m for m in ("numpy", "torch") if m in sys.modules)


def _early_threads(argv) -> None:
    """Pin BLAS/OpenMP pools to the thread count of --tag before numpy/torch load (script use only)."""
    n = 1
    if "--tag" in argv:
        i = argv.index("--tag") + 1
        if i < len(argv) and argv[i] in TAGS:
            n = TAGS[argv[i]]["threads"]
    for v in _THREAD_VARS:
        os.environ[v] = str(n)


if __name__ == "__main__":
    _early_threads(sys.argv)

import argparse                                           # noqa: E402
import json                                               # noqa: E402
import time                                               # noqa: E402
from functools import lru_cache                           # noqa: E402
from pathlib import Path                                  # noqa: E402

import numpy as np                                        # noqa: E402
import torch                                              # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cc_core as C                                       # noqa: E402
import cc_tscale as T                                     # noqa: E402
import cc_tscale_cw as CW                                 # noqa: E402
import cc_third_dataset as TD                             # noqa: E402
import run_spambase                                       # noqa: E402
import run_tscale as RT                                   # noqa: E402  (helpers and RT.build_split for cc and sb)

PLAN = "docs/03_protocols/06_audit_response_plan_v18b.md section 1 (S39 class-weighted retraining)"
SEEDS = range(0, 20)
ALL_SEEDS = list(SEEDS)
N_LAYERS, LR, BATCH, READOUT = 3, 0.08, 1024, "wire0"
SELECT = CW.SELECT
SMOKE_SEED, SMOKE_STEPS = 100, 20
DATASET_NAME = {"cc": RT.DATASET_NAME["cc"], "sb": RT.DATASET_NAME["sb"], "mg": TD.DATASETS["mg"]["name"]}
META_DATASET = {"cc": None, "sb": "spambase_uci94", "mg": TD.DATASETS["mg"]["name"]}   # split.meta["dataset"]
SPLIT_SIZES = {"cc": {"train": C.N_TRAIN, "dev": C.N_DEV, "cal": C.N_CAL, "test": C.N_TEST},
               "sb": {"train": run_spambase.N_TRAIN, "dev": run_spambase.N_DEV, "cal": run_spambase.N_CAL,
                      "test": run_spambase.N_TEST},
               "mg": dict(TD.DATASETS["mg"]["sizes"])}
PARTS = (("tr", "train"), ("dev", "dev"), ("cal", "cal"), ("test", "test"))
# results folder of the reference tags; read-only, and independent of C.RESULTS, which a test may redirect
REF_RESULTS = Path(__file__).resolve().parents[2] / "results"
CODE_FILES = {"run_cw_train": Path(__file__).resolve(), "cc_tscale_cw": Path(CW.__file__).resolve(),
              "cc_tscale": Path(T.__file__).resolve()}


def config(tag: str) -> dict:
    cfg = TAGS[tag]
    return {"tag": tag, "dataset_key": cfg["key"], "ref_tag": cfg["ref"], "n_qubits": cfg["n_qubits"],
            "n_components": cfg["n_qubits"], "n_layers": N_LAYERS, "steps": cfg["steps"], "lr": LR, "batch": BATCH,
            "readout": READOUT, "threads": cfg["threads"], "select": SELECT, "train_scales": True,
            "class_weight": "train class-1 share pi: [1/(1-pi), 1/pi] normalised to sum 2"}


def code_sha256() -> dict:
    return {k: RT._sha256(p) for k, p in CODE_FILES.items()}


# ----------------------------------------------------------------------------------
# guards, threads, reference
# ----------------------------------------------------------------------------------
def tag_config(tag: str) -> dict:
    if tag not in TAGS or not RT.TAG_RE.match(tag or ""):
        raise SystemExit(f"refusing: tag {tag!r} is not one of {sorted(TAGS)}")
    return TAGS[tag]


def seed_guard(tag: str, seeds) -> list[int]:
    """Seeds as ints; raises SystemExit unless the tag is known and the seeds are non-empty, unique and in 0..19."""
    tag_config(tag)
    seeds = [int(s) for s in seeds]
    if not seeds:
        raise SystemExit("refusing: empty --seeds")
    dup = sorted({s for s in seeds if seeds.count(s) > 1})
    if dup:
        raise SystemExit(f"refusing: duplicate seeds {dup}")
    bad = [s for s in seeds if s not in SEEDS]
    if bad:
        raise SystemExit(f"refusing: seeds {bad} are outside 0..19 (tag {tag} takes the main seeds only; "
                         f"the pilot seed {SMOKE_SEED} is used by --smoke, which reads train and dev rows only)")
    return seeds


def set_threads(threads: int) -> None:
    """torch.set_num_threads(threads), checked. In script mode also checks the BLAS and OpenMP pools were pinned in time."""
    if __name__ == "__main__":
        if _PRELOADED:
            raise SystemExit(f"STOP: {_PRELOADED} were imported before the thread variables were set")
        bad = {v: os.environ.get(v) for v in _THREAD_VARS if os.environ.get(v) != str(threads)}
        if bad:
            raise SystemExit(f"STOP: thread variables {bad} differ from {threads}")
    torch.set_num_threads(threads)
    if torch.get_num_threads() != threads:
        raise SystemExit(f"STOP: torch uses {torch.get_num_threads()} threads, expected {threads}")


@lru_cache(maxsize=None)
def _reference_json(ref: str) -> dict:
    p = REF_RESULTS / f"cc_{ref}.json"
    if not p.exists():
        raise SystemExit(f"STOP: reference result {p} is missing")
    return json.loads(p.read_text(encoding="utf-8"))


def reference_config(tag: str) -> dict:
    """Configuration fields of the reference merged file (no calibration, test or development metric is read)."""
    d = _reference_json(tag_config(tag)["ref"])
    runs = d["runs"]
    return {"n_qubits": d["n_qubits"], "n_layers": d["n_layers"], "steps": d["steps"], "readout": d["readout"],
            "train_scales": d["train_scales"], "torch_threads": d["torch_threads"], "seeds": d["seeds"],
            "dataset_key": sorted({r["dataset_key"] for r in runs}),
            "lr": sorted({r["train_info"]["lr"] for r in runs}),
            "batch": sorted({r["train_info"]["batch"] for r in runs}),
            "run_steps": sorted({r["train_info"]["steps"] for r in runs}),
            "run_layers": sorted({r["train_info"]["n_layers"] for r in runs}),
            "run_readout": sorted({r["train_info"]["readout"] for r in runs}),
            "run_threads": sorted({r["train_info"]["torch_threads"] for r in runs}),
            "n_components": sorted({r["split_meta"]["n_components"] for r in runs})}


def expected_reference_config(tag: str) -> dict:
    cfg = tag_config(tag)
    return {"n_qubits": cfg["n_qubits"], "n_layers": N_LAYERS, "steps": cfg["steps"], "readout": READOUT,
            "train_scales": True, "torch_threads": [cfg["threads"]], "seeds": ALL_SEEDS,
            "dataset_key": [cfg["key"]], "lr": [LR], "batch": [BATCH], "run_steps": [cfg["steps"]],
            "run_layers": [N_LAYERS], "run_readout": [READOUT], "run_threads": [cfg["threads"]],
            "n_components": [cfg["n_qubits"]]}


def check_reference_config(tag: str) -> None:
    """STOP unless the frozen configuration of the tag equals the stored configuration of its reference tag."""
    got, want = reference_config(tag), expected_reference_config(tag)
    bad = {k: (want[k], got.get(k)) for k in want if got.get(k) != want[k]}
    if bad:
        raise SystemExit(f"STOP: configuration of {tag} differs from results/cc_{TAGS[tag]['ref']}.json "
                         f"(field: (frozen, stored)): {bad}")


def reference_dump_path(tag: str, seed: int) -> Path:
    return REF_RESULTS / "instances" / f"cc_{tag_config(tag)['ref']}_seed{seed}.npz"


LABEL_KEYS = ("y_dev", "y_cal", "y_test")
SPLIT_KEYS = LABEL_KEYS + ("p_logreg_cal", "p_logreg_test")   # audit R6: equal to the main dump of the same seed


def reference_arrays(tag: str, seed: int, keys=LABEL_KEYS) -> dict:
    """The named arrays of the reference dump of the same seed (labels, and in --verify the logistic baseline)."""
    p = reference_dump_path(tag, seed)
    if not p.exists():
        raise SystemExit(f"STOP: reference dump {p} is missing")
    with np.load(p) as z:
        return {k: np.asarray(z[k]) for k in keys}


def reference_labels(tag: str, seed: int) -> dict:
    """y_dev, y_cal, y_test of the reference dump of the same seed (labels only; no probabilities are read)."""
    return reference_arrays(tag, seed, LABEL_KEYS)


def reference_layout(tag: str, seed: int) -> dict:
    """{key: (dtype, shape)} of the reference dump of the same seed."""
    p = reference_dump_path(tag, seed)
    if not p.exists():
        raise SystemExit(f"STOP: reference dump {p} is missing")
    with np.load(p) as z:
        return {k: (z[k].dtype, z[k].shape) for k in z.files}


def reference_split_meta(tag: str, seed: int) -> dict:
    """sizes and evr of the main model's piece of the same seed (its run record in the reference merged file)."""
    for r in _reference_json(tag_config(tag)["ref"])["runs"]:
        if int(r["seed"]) == seed:
            return {"sizes": dict(r["split_meta"]["sizes"]), "evr": float(r["split_meta"]["evr"])}
    raise SystemExit(f"STOP: seed {seed} is not in results/cc_{TAGS[tag]['ref']}.json")


def reference_evr(tag: str, seed: int) -> float:
    """Explained variance ratio of the reference split of the same seed, from the reference merged file."""
    return reference_split_meta(tag, seed)["evr"]


def altckpt_path(tag: str, seed: int) -> Path:
    """Side file with the dev_nll checkpoint (audit recommendation 1); not opened by the S39 analysis."""
    return C.RESULTS / "_pieces" / f"cc_{tag}_seed{seed}_altckpt.npz"


def source_record(tag: str) -> dict | None:
    """Path and SHA-256 of the MAGIC source file (STOP if the hash differs); None for cc and sb (no recorded hash)."""
    return TD.source_info("mg") if tag_config(tag)["key"] == "mg" else None


def provenance(tag: str) -> dict:
    p = C.provenance()
    key = tag_config(tag)["key"]
    if key == "sb":
        p["data_csv"] = str(run_spambase.SB_CSV)
    elif key == "mg":
        src = source_record(tag)
        p["data_csv"] = src["path"]
        p["data_sha256"] = src["sha256"]
    return p


# ----------------------------------------------------------------------------------
# split
# ----------------------------------------------------------------------------------
def build_split(tag: str, seed: int):
    """The split of the reference tag. C.N_QUBITS must already hold the qubit count of the tag. Read at call time."""
    cfg = tag_config(tag)
    if C.N_QUBITS != cfg["n_qubits"]:
        raise SystemExit(f"STOP: C.N_QUBITS is {C.N_QUBITS}, tag {tag} needs {cfg['n_qubits']} before the split")
    if cfg["key"] == "mg":
        return TD.build_split("mg", seed, n_components=cfg["n_qubits"])
    return RT.build_split(cfg["key"], seed)               # run_readout.build: n_components = C.N_QUBITS


def check_split(tag: str, sp, seed: int, parts=PARTS, against_reference: bool = True) -> None:
    """STOP unless the split is the planned one (and, for main seeds, agrees with the reference split of the same seed)."""
    cfg = tag_config(tag)
    key = cfg["key"]
    sizes = SPLIT_SIZES[key]
    m = sp.meta
    bad = []
    got_sizes = {n: m.get("sizes", {}).get(n) for _, n in parts}
    if got_sizes != {n: sizes[n] for _, n in parts}:
        bad.append(f"sizes {m.get('sizes')} != {sizes}")
    if m.get("seed") != seed or m.get("n_components") != cfg["n_qubits"]:
        bad.append(f"meta seed/n_components {m.get('seed')}/{m.get('n_components')}")
    if m.get("dataset") != META_DATASET[key]:
        bad.append(f"meta dataset {m.get('dataset')!r} != {META_DATASET[key]!r}")
    for part, n in parts:
        x, y = getattr(sp, f"x_{part}"), getattr(sp, f"y_{part}")
        if x is None or y is None or x.shape != (sizes[n], cfg["n_qubits"]) or len(y) != sizes[n]:
            bad.append(f"{n} arrays")
    if against_reference and not bad:
        ref = reference_labels(tag, seed)
        for part in ("dev", "cal", "test"):
            if not np.array_equal(np.asarray(getattr(sp, f"y_{part}")).astype(np.int8), ref[f"y_{part}"]):
                bad.append(f"y_{part} differs from the {cfg['ref']} dump")
        evr_ref = reference_evr(tag, seed)
        if not abs(float(m.get("evr", np.nan)) - evr_ref) <= 1e-12:
            bad.append(f"evr differs from {cfg['ref']}")
    if bad:
        raise SystemExit(f"STOP: split of {tag} seed {seed} differs from the plan: " + "; ".join(bad))


def train_dev_only(sp):
    """Copy of the split with calibration and test rows dropped and the meta reduced to train and dev entries."""
    meta = {k: v for k, v in sp.meta.items() if k not in ("sizes", "pos_rate")}
    meta["sizes"] = {k: sp.meta["sizes"][k] for k in ("train", "dev")}
    meta["pos_rate"] = {k: sp.meta["pos_rate"][k] for k in ("train", "dev")}
    return C.Split(x_tr=sp.x_tr, y_tr=sp.y_tr, x_dev=sp.x_dev, y_dev=sp.y_dev,
                   x_cal=None, y_cal=None, x_test=None, y_test=None, meta=meta)


# ----------------------------------------------------------------------------------
# train
# ----------------------------------------------------------------------------------
def run_seed(tag: str, seed: int) -> dict:
    cfg = tag_config(tag)
    t0 = time.time()
    sp = build_split(tag, seed)
    check_split(tag, sp, seed)
    print(f"  split: {sp.meta['sizes']}  pos_rate(train)={sp.meta['pos_rate']['train']:.3f} "
          f"EVR={sp.meta['evr']:.3f}  (labels and EVR equal to {cfg['ref']})", flush=True)

    w, s, info = CW.train_vqc_tscale_cw(sp, seed, n_layers=N_LAYERS, steps=cfg["steps"], lr=LR, batch=BATCH,
                                        readout=READOUT, verbose=False)
    alt = info.pop("alt_checkpoint")
    if tuple(w.shape) != (N_LAYERS, cfg["n_qubits"], 3) or tuple(s.shape) != (N_LAYERS, cfg["n_qubits"]):
        raise SystemExit(f"STOP: trained shapes {tuple(w.shape)} {tuple(s.shape)}")
    cw_rebuilt = [float(c) for c in CW.class_weights(sp.y_tr)]
    if info["class_weight"] != cw_rebuilt or info["torch_threads"] != cfg["threads"] or info["select"] != SELECT:
        raise SystemExit(f"STOP: train_info class_weight/threads/select {info['class_weight']}/"
                         f"{info['torch_threads']}/{info['select']}")
    t_train = time.time() - t0

    # side file: the dev_nll checkpoint (audit recommendation 1); written first, exclusive, never read by this runner
    ap = altckpt_path(tag, seed)
    ap.parent.mkdir(parents=True, exist_ok=True)
    with open(ap, "xb") as f:
        np.savez_compressed(f, weights=alt["weights"].numpy(), scales=alt["scales"].numpy(), step=int(alt["step"]),
                            select=alt["select"], seed=seed, n_layers=N_LAYERS, readout=READOUT,
                            schema_version=T.SCHEMA_VERSION)
    alt_rec = {"path": RT._rel(ap), "sha256": RT._sha256(ap), "select": alt["select"], "step": int(alt["step"])}

    p_cal = T.exact_probs_tscale(sp.x_cal, w, s, N_LAYERS, READOUT)
    p_test = T.exact_probs_tscale(sp.x_test, w, s, N_LAYERS, READOUT)
    p_dev = T.exact_probs_tscale(sp.x_dev, w, s, N_LAYERS, READOUT)
    t_fwd = time.time() - t0 - t_train
    cls = C.classical_baselines(sp, seed, class_weight=False)

    pred_t = p_test.argmax(1)
    pred_c = p_cal.argmax(1)
    res = {"seed": seed, "tag": tag, "readout": READOUT, "select": SELECT, "n_layers": N_LAYERS,
           "class_weight": True, "split_meta": sp.meta,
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
    res.update({"dataset": DATASET_NAME[cfg["key"]], "dataset_key": cfg["key"], "steps": cfg["steps"],
                "n_qubits": C.N_QUBITS, "train_scales": True, "schema_version": T.SCHEMA_VERSION, "plan": PLAN,
                "ref_tag": cfg["ref"], "config": config(tag), "code_sha256": code_sha256(),
                "source_data": source_record(tag), "alt_checkpoint": alt_rec, "provenance": provenance(tag)})
    RT._write_json_new(RT.piece_path(tag, seed), res)
    sm = info["scale_summary"]
    cw = info["class_weight"]
    print(f"  [{READOUT}] selected step {info['selected_step']}/{cfg['steps']} (by dev NLL "
          f"{info['selected_step_by_dev_nll']})  dev wNLL {info['selected_dev_wnll']:.4f}  "
          f"dev NLL {info['selected_dev_nll']:.4f}  dev bacc {info['selected_dev_bacc']:.4f}  "
          f"class weights [{cw[0]:.4f}, {cw[1]:.4f}]  scales mean {sm['mean']:.3f} "
          f"max|s-1| {sm['max_abs_change_from_1']:.3f}  ({res['elapsed']:.0f}s)", flush=True)
    return res


def do_train(a) -> int:
    if a.seeds is None:
        raise SystemExit("refusing: training needs an explicit --seeds list")
    tag = a.tag
    seeds = seed_guard(tag, a.seeds)
    cfg = tag_config(tag)
    check_reference_config(tag)                           # STOP before any claim
    source_record(tag)                                    # STOP before any claim if the MAGIC file is not the frozen one
    existing = [p for sd in seeds for p in (RT.dump_path(tag, sd), RT.piece_path(tag, sd), RT.lock_path(tag, sd),
                                            RT.partial_path(tag, sd), altckpt_path(tag, sd)) if p.exists()]
    if RT.merged_path(tag).exists():
        existing.append(RT.merged_path(tag))
    if existing:
        raise SystemExit("refusing to run, output already exists:\n  " + "\n  ".join(map(str, existing)))

    claimed = []
    try:
        for sd in seeds:
            RT._claim(RT.lock_path(tag, sd))
            claimed.append(sd)
    except FileExistsError:
        for sd in claimed:
            RT._release(RT.lock_path(tag, sd))
        raise SystemExit(f"refusing: another process claimed a seed of {seeds} for tag {tag!r}")

    pending = list(seeds)
    try:
        C.N_QUBITS = cfg["n_qubits"]                      # before any split or circuit is built
        set_threads(cfg["threads"])
        print(f"=== S39 train tag={tag} dataset={cfg['key']} ({DATASET_NAME[cfg['key']]}) ref={cfg['ref']} "
              f"seeds={seeds} layers={N_LAYERS} steps={cfg['steps']} lr={LR} batch={BATCH} readout={READOUT} "
              f"select={SELECT} class_weight=train-share qubits={C.N_QUBITS} threads={torch.get_num_threads()} "
              f"OMP={os.environ.get('OMP_NUM_THREADS')} MKL={os.environ.get('MKL_NUM_THREADS')} "
              f"OPENBLAS={os.environ.get('OPENBLAS_NUM_THREADS')} pid={os.getpid()} schema={T.SCHEMA_VERSION} "
              f"runner_sha256={code_sha256()['run_cw_train'][:16]} ===", flush=True)
        print(f"configuration check PASS: equal to results/cc_{cfg['ref']}.json", flush=True)
        for sd in seeds:                                  # pre-flight: every split checked before any training starts
            check_split(tag, build_split(tag, sd), sd)
        print(f"pre-flight PASS: {len(seeds)} split(s) equal the planned sizes, n_components, {cfg['ref']} labels "
              f"and EVR", flush=True)
        for sd in seeds:
            print(f"[seed {sd}] start {time.strftime('%Y-%m-%d %H:%M:%S')}", flush=True)
            run_seed(tag, sd)
            RT._release(RT.lock_path(tag, sd))
            pending.remove(sd)
    finally:
        for sd in pending:
            RT._release(RT.lock_path(tag, sd))
    print(f"done: {len(seeds)} seed(s) {time.strftime('%Y-%m-%d %H:%M:%S')}; verify and merge with "
          f"--verify / --merge --tag {tag} (all 20 seeds)", flush=True)
    return 0


# ----------------------------------------------------------------------------------
# verify
# ----------------------------------------------------------------------------------
HISTORY_FIELDS = {"step", "loss", "dev_wnll", "dev_nll", "dev_bacc"}


def verify_seed(tag: str, seed: int, tol_p: float = 1e-12, tol_nll: float = 1e-10) -> tuple[bool, str]:
    cfg = tag_config(tag)
    nq, steps = cfg["n_qubits"], cfg["steps"]
    dp, pp = RT.dump_path(tag, seed), RT.piece_path(tag, seed)
    if not dp.exists() or not pp.exists():
        return False, f"seed {seed:3d}  FAIL: missing {'dump' if not dp.exists() else 'piece'}"
    piece = json.loads(pp.read_text(encoding="utf-8"))
    with np.load(dp) as z:
        d = {k: z[k] for k in z.files}
    try:
        ref = reference_layout(tag, seed)
    except SystemExit as e:
        return False, f"seed {seed:3d}  FAIL: {e}"

    fails = []
    if set(d) != set(ref):
        fails.append(f"dump keys differ from the {cfg['ref']} layout: {sorted(set(d) ^ set(ref))}")
    for k, (dt, shape) in ref.items():
        if k not in d:
            continue
        same_dtype = d[k].dtype.kind == "U" if dt.kind == "U" else d[k].dtype == dt
        if not same_dtype:
            fails.append(f"dtype {k} {d[k].dtype} vs {dt}")
        if d[k].shape != shape:
            fails.append(f"shape {k} {d[k].shape} vs {shape}")
    if not fails and (d["weights"].shape != (N_LAYERS, nq, 3) or d["weights"].shape[1] != nq
                      or d["scales"].shape != (N_LAYERS, nq)):
        fails.append(f"shapes weights {d['weights'].shape} scales {d['scales'].shape} (qubits {nq})")
    if fails:                                             # structure first: nothing below may run on a wrong layout
        return False, f"seed {seed:3d}  FAIL: " + "; ".join(fails)

    # audit R6: the split equals the main model's: labels and logistic baseline equal the main dump, meta its piece
    try:
        ref_arr = reference_arrays(tag, seed, SPLIT_KEYS)
        ref_meta = reference_split_meta(tag, seed)
    except SystemExit as e:
        return False, f"seed {seed:3d}  FAIL: {e}"
    for k in SPLIT_KEYS:
        if d[k].dtype != ref_arr[k].dtype or not np.array_equal(d[k], ref_arr[k]):
            fails.append(f"{k} differs from the {cfg['ref']} dump")
    sm0 = piece.get("split_meta", {})
    if sm0.get("sizes") != ref_meta["sizes"] or not abs(sm0.get("evr", np.nan) - ref_meta["evr"]) <= 1e-12:
        fails.append(f"split_meta sizes/evr differ from the {cfg['ref']} piece")

    w, s = d["weights"], d["scales"]
    L, readout = int(d["n_layers"]), str(d["readout"])
    if str(d["schema_version"]) != T.SCHEMA_VERSION:
        fails.append("schema")
    if L != N_LAYERS or readout != READOUT or str(d["select"]) != SELECT or int(d["seed"]) != seed:
        fails.append(f"dump fields n_layers/readout/select/seed {L}/{readout}/{str(d['select'])}/{int(d['seed'])}")
    ti = piece.get("train_info", {})
    if (piece.get("tag") != tag or piece.get("seed") != seed or piece.get("dataset_key") != cfg["key"]
            or piece.get("dataset") != DATASET_NAME[cfg["key"]] or piece.get("ref_tag") != cfg["ref"]):
        fails.append("piece tag/seed/dataset/ref fields")
    if piece.get("train_scales") is not True or ti.get("train_scales") is not True:
        fails.append("train_scales flag")
    if (piece.get("steps") != steps or piece.get("n_qubits") != nq or piece.get("n_layers") != N_LAYERS
            or piece.get("readout") != READOUT or piece.get("select") != SELECT or piece.get("class_weight") is not True
            or piece.get("config") != config(tag) or piece.get("plan") != PLAN
            or ti.get("lr") != LR or ti.get("batch") != BATCH or ti.get("steps") != steps
            or ti.get("n_layers") != N_LAYERS or ti.get("readout") != READOUT or ti.get("select") != SELECT
            or ti.get("n_params_weights") != N_LAYERS * nq * 3 or ti.get("n_params_scales") != N_LAYERS * nq):
        fails.append("frozen configuration fields")
    if piece.get("dump") != RT._rel(dp):
        fails.append("piece dump path")
    thr = ti.get("torch_threads")
    if thr != cfg["threads"]:
        fails.append(f"torch_threads {thr} != {cfg['threads']}")
    if bool(np.all(s == 1.0)):
        fails.append("scales all 1")
    try:
        src = source_record(tag)
    except SystemExit as e:
        src = None
        fails.append(str(e))
    if piece.get("source_data") != src:
        fails.append("source data path or SHA-256 differs from the piece")

    prev = C.N_QUBITS
    C.N_QUBITS = nq
    try:
        sp = build_split(tag, seed)
        check_split(tag, sp, seed)
        for part in ("dev", "cal", "test"):
            if not np.array_equal(np.asarray(getattr(sp, f"y_{part}")).astype(np.int8), d[f"y_{part}"]):
                fails.append(f"y_{part} differs from the rebuilt split")
        sm = piece.get("split_meta", {})
        if (not abs(sp.meta["evr"] - sm.get("evr", np.nan)) <= 1e-12 or sp.meta["sizes"] != sm.get("sizes")
                or sm.get("n_components") != nq):
            fails.append("piece split_meta differs from the rebuilt split")
        cw_re = [float(c) for c in CW.class_weights(sp.y_tr)]
        pos_re = float(np.asarray(sp.y_tr).mean())
        p_re = T.exact_probs_tscale(sp.x_dev, w, s, L, readout)
    except SystemExit as e:
        return False, f"seed {seed:3d}  FAIL: {e}"
    finally:
        C.N_QUBITS = prev
    cw = ti.get("class_weight")
    if cw != cw_re:
        fails.append(f"class weights {cw} != weights from the train share {cw_re}")
    if ti.get("class_weight_pos_rate") != pos_re or sm.get("pos_rate", {}).get("train") != pos_re:
        fails.append("class-1 train share differs")
    dpmax = float(np.abs(p_re - d["p_exact_dev"]).max())
    if not dpmax <= tol_p:
        fails.append(f"p_exact_dev diff {dpmax:.2e}")
    dnll = abs(T.dev_nll(p_re, d["y_dev"]) - ti.get("selected_dev_nll", np.nan))
    if not dnll <= tol_nll:
        fails.append(f"dev NLL diff {dnll:.2e}")
    # dev wNLL from the dumped p_exact_dev (audit R7) and from the recomputed probabilities
    dwnll = max(abs(CW.weighted_nll_np(d["p_exact_dev"], d["y_dev"], cw_re) - ti.get("selected_dev_wnll", np.nan)),
                abs(CW.weighted_nll_np(p_re, d["y_dev"], cw_re) - ti.get("selected_dev_wnll", np.nan)))
    if not dwnll <= tol_nll:
        fails.append(f"dev wNLL diff {dwnll:.2e}")

    # side file of the dev_nll checkpoint: present and unchanged (its content is not read)
    alt = piece.get("alt_checkpoint") or {}
    ap = altckpt_path(tag, seed)
    if not ap.exists():
        fails.append("alt checkpoint file missing")
    elif (alt.get("path") != RT._rel(ap) or alt.get("sha256") != RT._sha256(ap) or alt.get("select") != CW.ALT_SELECT
          or alt.get("step") != ti.get("selected_step_by_dev_nll")):
        fails.append("alt checkpoint record differs from the file or from selected_step_by_dev_nll")

    hist = piece.get("history", [])
    if [h.get("step") for h in hist] != RT.expected_eval_steps(steps):
        fails.append(f"history schedule {[h.get('step') for h in hist]}")
    finite = bool(hist) and all(set(h) >= HISTORY_FIELDS and all(np.isfinite(h[k]) for k in HISTORY_FIELDS)
                                for h in hist)
    sel = ti.get("selected_step")
    argmin_step = None
    if not finite:
        fails.append("history fields")
    else:
        best = min(hist, key=lambda h: (h["dev_wnll"], h["step"]))      # smallest dev wNLL, ties: earlier step
        argmin_step = best["step"]
        if sel != argmin_step or CW.select_from_history(hist)["step"] != argmin_step:
            fails.append(f"selected_step {sel} != argmin {argmin_step}")
        if not (ti.get("selected_dev_wnll") == best["dev_wnll"] and ti.get("selected_dev_nll") == best["dev_nll"]
                and ti.get("selected_dev_bacc") == best["dev_bacc"]):
            fails.append("selected dev values differ from the history record of the argmin step")
        best_nll = min(hist, key=lambda h: (h["dev_nll"], h["step"]))   # unweighted criterion, ties: earlier step
        if (ti.get("selected_step_by_dev_nll") != best_nll["step"]
                or CW.select_from_history(hist, "dev_nll")["step"] != best_nll["step"]):
            fails.append(f"selected_step_by_dev_nll {ti.get('selected_step_by_dev_nll')} != argmin {best_nll['step']}")
    cw_txt = f"[{cw[0]:.4f}, {cw[1]:.4f}]" if isinstance(cw, list) and len(cw) == 2 else str(cw)
    line = (f"seed {seed:3d}  threads {thr}  class weights {cw_txt}  max|dp_dev| {dpmax:.1e}  |dNLL| {dnll:.1e}  "
            f"|dwNLL| {dwnll:.1e}  scales mean {float(s.mean()):.3f} max|s-1| {float(np.abs(s - 1).max()):.3f}  "
            f"selected {sel} argmin {argmin_step} (by dev NLL {ti.get('selected_step_by_dev_nll')})  "
            f"split checked against {cfg['ref']}  {'OK' if not fails else 'FAIL: ' + '; '.join(fails)}")
    return not fails, line


def do_verify(a) -> int:
    seeds = sorted(seed_guard(a.tag, a.seeds if a.seeds is not None else ALL_SEEDS))
    check_reference_config(a.tag)
    ok_all = True
    for sd in seeds:
        ok, line = verify_seed(a.tag, sd)
        ok_all &= ok
        print(line, flush=True)
    print("PASS" if ok_all else "FAIL", flush=True)
    return 0 if ok_all else 1


# ----------------------------------------------------------------------------------
# merge
# ----------------------------------------------------------------------------------
_CONSISTENT = RT._CONSISTENT + ("config", "plan", "ref_tag", "source_data", "code_sha256")


def do_merge(a) -> int:
    tag = a.tag
    seeds = sorted(seed_guard(tag, a.seeds if a.seeds is not None else ALL_SEEDS))
    cfg = tag_config(tag)
    if seeds != ALL_SEEDS:
        raise SystemExit(f"refusing to merge: the merged file is marked complete and needs all {len(ALL_SEEDS)} "
                         f"seeds {ALL_SEEDS[0]}..{ALL_SEEDS[-1]}, got {seeds}")
    check_reference_config(tag)
    out = RT.merged_path(tag)
    if out.exists():
        raise SystemExit(f"refusing to overwrite {out}")
    locks = [str(RT.lock_path(tag, sd)) for sd in seeds if RT.lock_path(tag, sd).exists()]
    if locks:
        raise SystemExit("refusing to merge, seeds still claimed (running or killed):\n  " + "\n  ".join(locks))
    missing = [str(p) for sd in seeds for p in (RT.piece_path(tag, sd), RT.dump_path(tag, sd), altckpt_path(tag, sd))
               if not p.exists()]
    if missing:
        raise SystemExit("refusing to merge, missing:\n  " + "\n  ".join(missing))
    stray = RT._stray_seeds(tag, seeds)
    if stray:
        raise SystemExit(f"refusing to merge: files of tag {tag!r} exist for seeds {stray} "
                         f"outside --seeds (analysis globs would pick them up)")
    bad = []
    for sd in seeds:
        ok, line = verify_seed(tag, sd)
        print(line, flush=True)
        if not ok:
            bad.append(sd)
    if bad:
        raise SystemExit(f"refusing to merge: verification failed for seeds {bad}")
    print("verification PASS for every seed; merging", flush=True)

    runs, sha = [], {}
    for sd in seeds:
        pp, dp = RT.piece_path(tag, sd), RT.dump_path(tag, sd)
        runs.append(json.loads(pp.read_text(encoding="utf-8")))
        sha[str(sd)] = {"piece": RT._sha256(pp), "dump": RT._sha256(dp)}
    for k in _CONSISTENT:
        vals = {json.dumps(r.get(k), sort_keys=True) for r in runs}
        if len(vals) > 1:
            raise SystemExit(f"refusing: pieces disagree on {k!r}: {sorted(vals)}")
    r0 = runs[0]
    threads = {str(r["seed"]): r["train_info"]["torch_threads"] for r in runs}
    same = [r["seed"] for r in runs if r["train_info"]["selected_step"] == r["train_info"]["selected_step_by_dev_nll"]]
    merged = {"provenance": provenance(tag), "n_qubits": r0["n_qubits"], "dataset": r0["dataset"],
              "dataset_key": cfg["key"], "readout": r0["readout"], "select": r0["select"],
              "schema_version": T.SCHEMA_VERSION, "complete": True, "seeds": seeds, "n_layers": r0["n_layers"],
              "steps": r0["steps"], "train_scales": r0["train_scales"], "class_weight": True,
              "class_weight_by_seed": {str(r["seed"]): r["train_info"]["class_weight"] for r in runs},
              "selected_step_by_seed": {str(r["seed"]): r["train_info"]["selected_step"] for r in runs},
              "selected_step_by_dev_nll_by_seed": {str(r["seed"]): r["train_info"]["selected_step_by_dev_nll"]
                                                   for r in runs},
              "n_seeds_same_step_both_criteria": len(same),
              "config": r0["config"], "plan": PLAN, "ref_tag": cfg["ref"], "source_data": r0["source_data"],
              "code_sha256": r0["code_sha256"],
              "alt_checkpoint_sha256": {str(r["seed"]): r["alt_checkpoint"]["sha256"] for r in runs},
              "torch_threads": sorted(set(threads.values())), "torch_threads_by_seed": threads,
              "sha256": sha, "runs": runs}
    RT._write_json_new(out, merged)
    print(f"wrote {out} ({len(runs)} runs); dev wNLL and dev NLL criteria select the same step in "
          f"{len(same)}/{len(runs)} seeds", flush=True)
    return 0


# ----------------------------------------------------------------------------------
# smoke (pilot seed 100, train and dev rows only, writes nothing)
# ----------------------------------------------------------------------------------
def _peak_memory() -> str:
    try:
        import psutil
        mi = psutil.Process().memory_info()
        return (f"peak commit {getattr(mi, 'peak_pagefile', float('nan')) / 2**30:.2f} GiB  "
                f"peak working set {getattr(mi, 'peak_wset', float('nan')) / 2**30:.2f} GiB  "
                f"(now commit {getattr(mi, 'pagefile', float('nan')) / 2**30:.2f} GiB)")
    except Exception as e:                                # psutil missing or not on Windows
        return f"peak memory unavailable ({type(e).__name__})"


def do_smoke(a) -> int:
    if a.seeds is not None:
        raise SystemExit(f"refusing: --smoke uses the pilot seed {SMOKE_SEED} only; --seeds is not accepted")
    tag = a.tag
    cfg = tag_config(tag)
    check_reference_config(tag)
    source_record(tag)
    C.N_QUBITS = cfg["n_qubits"]
    set_threads(cfg["threads"])
    print(f"=== S39 smoke tag={tag} dataset={cfg['key']} seed={SMOKE_SEED} (pilot; train and dev rows only) "
          f"steps={SMOKE_STEPS} (main run {cfg['steps']}) layers={N_LAYERS} lr={LR} batch={BATCH} "
          f"qubits={C.N_QUBITS} threads={torch.get_num_threads()} OMP={os.environ.get('OMP_NUM_THREADS')} "
          f"pid={os.getpid()} ===", flush=True)
    full = build_split(tag, SMOKE_SEED)
    sizes_all = dict(full.meta["sizes"])
    sp = train_dev_only(full)
    del full                                              # calibration and test rows are dropped here
    check_split(tag, sp, SMOKE_SEED, parts=(("tr", "train"), ("dev", "dev")), against_reference=False)
    print(f"  split: train {len(sp.y_tr)}, dev {len(sp.y_dev)}  pos_rate(train)={sp.meta['pos_rate']['train']:.3f}",
          flush=True)

    t0 = time.perf_counter()
    w, s, info = CW.train_vqc_tscale_cw(sp, SMOKE_SEED, n_layers=N_LAYERS, steps=SMOKE_STEPS, lr=LR, batch=BATCH,
                                        readout=READOUT, verbose=False)
    t_train = time.perf_counter() - t0
    t1 = time.perf_counter()
    T.exact_probs_tscale(sp.x_dev, w, s, N_LAYERS, READOUT)
    t_dev = time.perf_counter() - t1
    rec = info["history"][-1]
    finite = all(np.isfinite(rec[k]) for k in ("loss", "dev_wnll", "dev_nll"))
    per_step = max(t_train - t_dev, 0.0) / SMOKE_STEPS
    n_eval = len(RT.expected_eval_steps(cfg["steps"]))
    fwd_rows = sizes_all["dev"] + sizes_all["cal"] + sizes_all["test"]
    est_seed = cfg["steps"] * per_step + n_eval * t_dev + t_dev * fwd_rows / sizes_all["dev"]
    cw = info["class_weight"]
    print(f"  class weights [{cw[0]:.4f}, {cw[1]:.4f}]  threads {info['torch_threads']}", flush=True)
    print(f"  step {rec['step']}: loss {rec['loss']:.4f}  dev wNLL {rec['dev_wnll']:.4f}  dev NLL {rec['dev_nll']:.4f}  "
          f"finite {finite}", flush=True)
    print(f"  time: {SMOKE_STEPS} steps incl. one dev evaluation {t_train:.1f}s, dev forward {t_dev:.1f}s, "
          f"per training step {per_step:.2f}s", flush=True)
    print(f"  estimate per main seed ({cfg['steps']} steps, {n_eval} dev evaluations, forward on {fwd_rows} rows): "
          f"{est_seed:.0f}s = {est_seed / 60:.1f} min (classical baselines not included)", flush=True)
    print(f"  memory: {_peak_memory()}", flush=True)
    print("SMOKE PASS (no file written)" if finite else "SMOKE FAIL: non-finite loss", flush=True)
    return 0 if finite else 1


# ----------------------------------------------------------------------------------
def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="S39 class-weighted retraining runner (tags q12_tsw, sb_tsw, mg_tsw; "
                                             "everything but the seeds is fixed by the tag)")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=None,
                    help="seeds in 0..19; required for training, default all 20 for --verify and --merge")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--merge", action="store_true", help="verify all 20 seeds, then write results/cc_<tag>.json")
    g.add_argument("--verify", action="store_true", help="check every dump and piece; writes nothing")
    g.add_argument("--smoke", action="store_true",
                   help=f"pilot seed {SMOKE_SEED}, train and dev rows, {SMOKE_STEPS} steps; writes nothing")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    a = parse_args(argv)
    tag_config(a.tag)
    if a.merge:
        return do_merge(a)
    if a.verify:
        return do_verify(a)
    if a.smoke:
        return do_smoke(a)
    return do_train(a)


if __name__ == "__main__":
    sys.exit(main())
