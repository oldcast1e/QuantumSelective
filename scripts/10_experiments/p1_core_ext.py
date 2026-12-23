"""Additive extensions for the P1 reinforcement experiments (E0 common base).

Design source: docs/03_protocols/02_P1P2_보강실험_설계_v02.md sections 2.2-2.7 and 3 (E0).

Why this is a separate module instead of new functions inside `sqa_core.py`
---------------------------------------------------------------------------
Every number already stored in `results/*.json` was produced by `sqa_core.py` as it stands, and
`_three_way_indices` / `build_split` / `build_split_rawpixel` are the split contract of the whole
study (v02 section 12.6: touching them invalidates every stored result).  The E0 work is therefore
implemented as a strictly additive module that *imports* `sqa_core` read-only and never rebinds
anything in it.  Signatures match the names the design document asked for, so the functions can be
folded into `sqa_core.py` later without changing call sites:

    dump_instances, export_split_indices, export_preprocessor, export_model_state,
    risk_coverage_full, aurc, e_aurc, auroc_ci_paired

New split loaders live here too, as separate functions (`_four_way_indices`,
`build_split_four_way`, `build_split_external`), never as a modification of the three-way rule.

Random-number convention of this module (v02 section 2.5)
---------------------------------------------------------
Two streams with different jobs, both recorded in `provenance_ext()["rng_convention"]`:
  * measurement / signal stream -- `default_rng(10_000 + seed)`, drawn dev then val, and shared
    with `process_signals` exactly as `run_core.py:124-130` does.  This is deliberately the legacy
    convention: the E0 dump has to reproduce the stored `core_*.json` numbers bit-for-bit, and
    `boot_stability` depends on the stream position.
  * statistical bootstrap stream -- dedicated `default_rng(70_000 + seed)`, used only by
    `auroc_ci_paired` and other resampling in the analysis stage, so that inference never depends
    on how many shots were drawn first.

Nothing here writes to any pre-existing results file.  Every output path is new
(`results/instances/`, `results/splits/`, `results/preproc/`, `results/models/`, `release/`).
"""
from __future__ import annotations

import hashlib
import json
import math
import platform
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sqa_core as S  # noqa: E402  (read-only reuse; nothing in it is modified)

ROOT = S.ROOT
RESULTS = S.RESULTS
INSTANCES_DIR = RESULTS / "instances"
SPLITS_DIR = RESULTS / "splits"
PREPROC_DIR = RESULTS / "preproc"
MODELS_DIR = RESULTS / "models"
RELEASE_DIR = ROOT / "release"
LEDGER_PATH = RESULTS / "test_eval_ledger.jsonl"
PREREG_PATH = ROOT / "docs" / "04_사전등록_P1_v01.md"

INSTANCE_SCHEMA_VERSION = "p1_instances_v1"
SPLIT_PROTOCOLS = ("3way_50_25_25", "4way_40_20_20_20", "3way_plus_external")

# the 13 abstention signals of the study, in the one canonical order (docs/00_handoff/00_재현성_공개_v01.md 8)
SIGNAL_ORDER = (
    "margin", "confidence", "neg_entropy", "neg_var_Z", "boot_stability",
    "repeat_consensus",
    "aux_input", "aux_input_probs", "aux_sorted", "meta_vqc",
    "ood_centroid_min_dist", "ood_knn_mean_dist",
    "llm_review",
)
# frozen operating points of E1 (v02 section 4, procedure 1); c_star_dev is filled per seed
OP_POINT_NAMES = ("0.3", "0.5", "c_star_dev")
DELTA_REFERENCE_AUROC = 0.02          # v02 section 2.3: a reading scale, not a decision threshold
BOOTSTRAP_STREAM_OFFSET = 70_000      # v02 section 2.5, dedicated statistical-bootstrap stream
MEASUREMENT_STREAM_OFFSET = 10_000    # legacy convention of run_core.py, kept for bit-identity

RNG_CONVENTION_LEGACY = (
    "shots=default_rng(10000+seed) shared with process_signals, draw order dev->val "
    "(legacy run_core.py:124-130, kept for bit-identical reproduction); "
    "statistical bootstrap=dedicated default_rng(70000+seed)"
)
RNG_CONVENTION_P1 = (
    "shots=default_rng(10000+seed) re-seeded per split, draw order train->dev->val->test; "
    "statistical bootstrap=dedicated default_rng(70000+seed)"
)


# --------------------------------------------------------------------------------------
# hashing / provenance (additive: section 2.4)
# --------------------------------------------------------------------------------------
def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sha256_array(a: np.ndarray) -> str:
    """Hash of the raw bytes together with dtype and shape, so a reshape is not invisible."""
    a = np.ascontiguousarray(a)
    h = hashlib.sha256()
    h.update(str(a.dtype).encode())
    h.update(str(a.shape).encode())
    h.update(a.tobytes())
    return h.hexdigest()


def code_hashes(paths=None) -> dict:
    """Per-file sha256 of the sources that actually produced a run.

    `sqa_core.provenance()["scripts_sha256"]` hashes every `.py` under `scripts/` as one bundle, so
    adding a file changes it; that is correct behaviour but it cannot tell *which* file moved
    (v02 section 2.4 and 12.2).  This gives the per-file view.
    """
    if paths is None:
        paths = sorted((ROOT / "scripts").rglob("*.py"))
    out = {}
    for p in paths:
        p = Path(p)
        if p.exists():
            out[p.relative_to(ROOT).as_posix()] = sha256_file(p)
    return out


def rel(path) -> str:
    """Project-relative POSIX path when the file lives under the project, else the raw string."""
    p = Path(path)
    try:
        return p.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(p)


def file_ref(path) -> dict | None:
    p = Path(path)
    if not p.exists():
        return None
    return {"path": rel(p), "sha256": sha256_file(p), "bytes": p.stat().st_size}


def dataset_fingerprint(source_name: str, x: np.ndarray, y: np.ndarray | None = None) -> dict:
    """(source string, n, d, label distribution, sha256 of the data array) -- section 2.4."""
    fp = {"source_name": source_name, "n": int(x.shape[0]),
          "d": int(x.shape[1]) if x.ndim > 1 else 1,
          "dtype": str(x.dtype), "sha256_of_data_array": sha256_array(x)}
    if y is not None:
        vals, cnt = np.unique(np.asarray(y), return_counts=True)
        fp["label_distribution"] = {str(int(v)): int(c) for v, c in zip(vals, cnt)}
        fp["sha256_of_label_array"] = sha256_array(np.asarray(y))
    return fp


def prereg_sha256(path=PREREG_PATH) -> str | None:
    p = Path(path)
    return sha256_file(p) if p.exists() else None


def provenance_ext(split_protocol: str,
                   rng_convention: str = RNG_CONVENTION_LEGACY,
                   code_files=None,
                   model_state: dict | None = None,
                   dataset_fingerprints: dict | None = None,
                   release_bundle: dict | None = None,
                   rerun_count: int = 1,
                   prereg_path=PREREG_PATH) -> dict:
    """`sqa_core.provenance()` plus the nine additive keys of v02 section 2.4.

    The twelve original keys keep their meaning and order; nothing is removed or renamed, so a
    reader of the old results files can read these too.
    """
    if split_protocol not in SPLIT_PROTOCOLS:
        raise ValueError(f"split_protocol must be one of {SPLIT_PROTOCOLS}, got {split_protocol!r}")
    prov = S.provenance()
    prov["code_hashes"] = code_hashes(code_files)
    prov["sqa_core_sha256"] = sha256_file(Path(__file__).resolve().parent / "sqa_core.py")
    prov["p1_core_ext_sha256"] = sha256_file(Path(__file__).resolve())
    prov["prereg_sha256"] = prereg_sha256(prereg_path)
    prov["release_bundle"] = release_bundle
    prov["model_state"] = model_state
    prov["dataset_fingerprint"] = dataset_fingerprints
    prov["rng_convention"] = rng_convention
    prov["split_protocol"] = split_protocol
    prov["rerun_count"] = int(rerun_count)
    return prov


# --------------------------------------------------------------------------------------
# one-shot evaluation discipline (section 2.2)
# --------------------------------------------------------------------------------------
def guard_output(path, force: bool = False, reason: str = "") -> dict:
    """Refuse to silently overwrite an evaluation artifact.

    Without `--force` an existing output stops the run.  With `--force` the existing file is kept
    as `<name>.run<k><suffix>` and a new file is written, so no evaluation record is ever lost.
    Returns the bookkeeping to put into the ledger and into `provenance.rerun_count`.
    """
    p = Path(path)
    if not p.exists():
        return {"rerun_count": 1, "preserved_as": None, "previous_sha256": None,
                "reason": reason or None}
    if not force:
        raise SystemExit(
            f"output already exists: {p}\n"
            "This is a one-shot evaluation artifact (v02 section 2.2). Re-run with --force and a "
            "--reason; the existing file will be preserved as <name>.run<k> and logged.")
    prev_sha = sha256_file(p)
    k = 1
    while (p.with_suffix(f".run{k}{p.suffix}")).exists():
        k += 1
    keep = p.with_suffix(f".run{k}{p.suffix}")
    p.replace(keep)
    return {"rerun_count": k + 1, "preserved_as": keep.name, "previous_sha256": prev_sha,
            "reason": reason or None}


def ledger_append(record: dict, path=LEDGER_PATH) -> Path:
    """Append-only execution ledger for test-split evaluations (section 2.2 item 3)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    row = {"timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **record}
    with open(p, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False, default=_json_default) + "\n")
    return p


def _json_default(o):
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


# --------------------------------------------------------------------------------------
# instance-level artifacts (section 2.6)
# --------------------------------------------------------------------------------------
# name -> (dtype, rank description).  `None` dtype means "store as given".
_INSTANCE_REQUIRED = {
    "source_name": ("U", "()"),
    "orig_index": (np.int32, "(n,)"),
    "instance_id": ("U", "(n,)"),
    "y_true": (np.int8, "(n,)"),
    "y_pred": (np.int8, "(n,)"),
    "correct": (bool, "(n,)"),
    "correct_basis": ("U", "()"),
    "p_exact": (np.float64, "(n, K)"),
    "signal_names": ("U", "(m,)"),
    "signal_scores": (np.float64, "(n, m)"),
    "accept_mask": (bool, "(n, m, g)"),
    "thresholds": (np.float64, "(m, g)"),
    "achieved_coverage": (np.float64, "(m, g)"),
    "op_point_names": ("U", "(p,)"),
    "op_point_targets": (np.float64, "(p,)"),
}
_INSTANCE_OPTIONAL = {
    "counts": (np.int32, "(n, K)"),
    "chunks": (np.int16, "(n, R, K)"),
    "shots": (np.int64, "()"),
    "op_point_thresholds": (np.float64, "(m, p)"),
    "op_point_achieved_coverage": (np.float64, "(m, p)"),
}
CORRECT_BASIS_VALUES = ("p_exact", "counts@")


def dump_instances(path, *, coverage_grid=S.COVERAGE_GRID, compress: bool = True,
                   **arrays) -> dict:
    """Write one evaluation split's instance-level record as npz (schema of v02 section 2.6).

    Enforces the schema instead of trusting the caller: a missing required array, a shape that does
    not line up with (n, m, g), or an unknown extra array is an error here rather than a silent
    hole discovered during the E2/E4 re-analysis.

    Returns {"path", "sha256", "bytes", "n", "m", "arrays"}.
    """
    missing = [k for k in _INSTANCE_REQUIRED if k not in arrays]
    if missing:
        raise ValueError(f"dump_instances is missing required arrays: {missing}")
    unknown = [k for k in arrays if k not in _INSTANCE_REQUIRED and k not in _INSTANCE_OPTIONAL]
    if unknown:
        raise ValueError(f"dump_instances got unknown arrays (extend the schema first): {unknown}")

    out = {}
    for k, v in arrays.items():
        dt = (_INSTANCE_REQUIRED.get(k) or _INSTANCE_OPTIONAL[k])[0]
        if v is None:
            continue
        out[k] = np.asarray(v) if dt == "U" else np.asarray(v, dtype=dt)

    n = int(out["y_true"].shape[0])
    m = int(out["signal_names"].shape[0])
    g = len(coverage_grid)
    checks = {
        "orig_index": (n,), "instance_id": (n,), "y_true": (n,), "y_pred": (n,), "correct": (n,),
        "signal_scores": (n, m), "accept_mask": (n, m, g), "thresholds": (m, g),
        "achieved_coverage": (m, g),
    }
    for k, shape in checks.items():
        if tuple(out[k].shape) != shape:
            raise ValueError(f"{k}: expected shape {shape}, got {tuple(out[k].shape)}")
    if out["p_exact"].shape[0] != n:
        raise ValueError(f"p_exact: expected {n} rows, got {out['p_exact'].shape[0]}")
    if out["op_point_names"].shape != out["op_point_targets"].shape:
        raise ValueError("op_point_names and op_point_targets must have the same length")
    basis = str(out["correct_basis"])
    if not (basis == "p_exact" or basis.startswith("counts@")):
        raise ValueError(f"correct_basis must be 'p_exact' or 'counts@...', got {basis!r}")
    if len(np.unique(out["instance_id"])) != n:
        raise ValueError("instance_id must be unique within a split (it is the primary key)")

    out["schema_version"] = np.asarray(INSTANCE_SCHEMA_VERSION)
    out["coverage_grid"] = np.asarray(coverage_grid, dtype=np.float64)

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    (np.savez_compressed if compress else np.savez)(p, **out)
    return {"path": rel(p), "sha256": sha256_file(p), "bytes": p.stat().st_size,
            "n": n, "m": m, "arrays": sorted(out)}


def load_instances(path) -> dict:
    with np.load(Path(path), allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    v = str(d.get("schema_version", ""))
    if v != INSTANCE_SCHEMA_VERSION:
        raise ValueError(f"unexpected instance schema version {v!r}")
    return d


def gate_table(dev_scores: np.ndarray, eval_scores: np.ndarray,
               grid=S.COVERAGE_GRID) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-coverage dev threshold, acceptance mask on the evaluation split, achieved coverage.

    Same rules as `sqa_core.risk_coverage`: threshold from dev only
    (`np.quantile(..., method="lower")`), ties accepted (`scores >= t`), target coverage 1.0 means
    accept everything.  Target and achieved coverage are always stored side by side (section 2.6).
    """
    g = len(grid)
    thr = np.empty(g, dtype=np.float64)
    acc = np.empty((len(eval_scores), g), dtype=bool)
    ach = np.empty(g, dtype=np.float64)
    for j, c in enumerate(grid):
        t = S.threshold_for_coverage(dev_scores, c)
        thr[j] = t
        acc[:, j] = eval_scores >= t
        ach[j] = float(acc[:, j].mean())
    return thr, acc, ach


def stack_signal_arrays(sig_dev: dict, sig_eval: dict, names=None,
                        grid=S.COVERAGE_GRID) -> dict:
    """Pack a {name: scores} pair of dicts into the (n, m) / (n, m, g) / (m, g) schema arrays."""
    if names is None:
        # canonical order first, then anything else present, so an unregistered signal name is
        # appended rather than silently dropped
        known = [n for n in SIGNAL_ORDER if n in sig_eval and n in sig_dev]
        extra = sorted(set(sig_eval) & set(sig_dev) - set(SIGNAL_ORDER))
        names = known + extra
    names = list(names)
    missing = [n for n in names if n not in sig_eval or n not in sig_dev]
    if missing:
        raise ValueError(f"signals missing on one side: {missing}")
    n = len(next(iter(sig_eval.values())))
    scores = np.empty((n, len(names)), dtype=np.float64)
    accept = np.empty((n, len(names), len(grid)), dtype=bool)
    thr = np.empty((len(names), len(grid)), dtype=np.float64)
    ach = np.empty((len(names), len(grid)), dtype=np.float64)
    for i, nm in enumerate(names):
        scores[:, i] = np.asarray(sig_eval[nm], dtype=np.float64)
        t, a, c = gate_table(np.asarray(sig_dev[nm], dtype=np.float64), scores[:, i], grid)
        thr[i], accept[:, i, :], ach[i] = t, a, c
    return {"signal_names": np.asarray(names), "signal_scores": scores,
            "accept_mask": accept, "thresholds": thr, "achieved_coverage": ach}


def merge_signal_into_instances(src_path, out_path, name: str,
                                dev_ids: np.ndarray, dev_scores: np.ndarray,
                                eval_ids: np.ndarray, eval_scores: np.ndarray,
                                grid=S.COVERAGE_GRID) -> dict:
    """Add one more signal column to an existing instance file, keyed by `instance_id`.

    Used for the LM-review arm, which is produced by a separate run (section 3 item 3): the arm's
    scores are joined on the combined identifier rather than on row order, so a different draw
    order cannot silently mis-align the columns.  Writes a new file; the source is left untouched.
    """
    d = load_instances(src_path)
    if name in set(d["signal_names"].tolist()):
        raise ValueError(f"signal {name!r} is already present in {src_path}")
    idx = {sid: i for i, sid in enumerate(eval_ids.tolist())}
    order = [idx.get(sid) for sid in d["instance_id"].tolist()]
    if any(o is None for o in order):
        raise ValueError("the new signal does not cover every instance of the target split")
    new_eval = np.asarray(eval_scores, dtype=np.float64)[np.asarray(order, dtype=int)]
    thr, acc, ach = gate_table(np.asarray(dev_scores, dtype=np.float64), new_eval, grid)

    names = np.asarray(d["signal_names"].tolist() + [name])
    scores = np.concatenate([d["signal_scores"], new_eval[:, None]], axis=1)
    accept = np.concatenate([d["accept_mask"], acc[:, None, :]], axis=1)
    thrs = np.concatenate([d["thresholds"], thr[None, :]], axis=0)
    achs = np.concatenate([d["achieved_coverage"], ach[None, :]], axis=0)

    keep = {k: d[k] for k in d
            if k in _INSTANCE_REQUIRED or k in _INSTANCE_OPTIONAL}
    keep.update(signal_names=names, signal_scores=scores, accept_mask=accept,
                thresholds=thrs, achieved_coverage=achs)
    keep["source_name"] = d["source_name"]
    # the dev side only sets the thresholds, which depend on the score multiset and not on its
    # order, so dev scores are consumed as given; the identifiers are still checked for sanity
    if len(dev_ids) != len(dev_scores) or len(set(np.asarray(dev_ids).tolist())) != len(dev_ids):
        raise ValueError("dev_ids must be unique and aligned with dev_scores")
    return dump_instances(out_path, coverage_grid=grid, **keep)


# --------------------------------------------------------------------------------------
# split loaders: NEW functions only (section 4 "주의", section 12.6)
# --------------------------------------------------------------------------------------
@dataclass
class SplitExt(S.Split):
    """`sqa_core.Split` plus an optional fourth split and the original row identifiers.

    Inherits the three-way fields so that `classical_baselines`, `train_vqc` and every other
    existing helper accept it unchanged.
    """
    x_test: np.ndarray | None = None
    y_test: np.ndarray | None = None
    ids: dict = field(default_factory=dict)          # split -> (n,) instance_id strings
    orig_index: dict = field(default_factory=dict)   # split -> (n,) row numbers in the source array
    source_per_split: dict = field(default_factory=dict)
    preproc: dict = field(default_factory=dict)


def _digits_pool() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The 719 instances of classes {3,5,8,9} with their row numbers in `load_digits().data`."""
    from sklearn.datasets import load_digits
    data = load_digits()
    keep = np.isin(data.target, S.CLASS_LABELS)
    x = data.data[keep].astype(np.float64)
    y = np.searchsorted(np.asarray(S.CLASS_LABELS), data.target[keep])
    return x, y, np.flatnonzero(keep).astype(np.int32)


def _three_way_indices_idx(seed: int):
    """Row-number-carrying twin of `sqa_core._three_way_indices`.

    `train_test_split` draws its partition once from (n_samples, stratify, random_state) and then
    indexes every array it was handed, so passing the row numbers alongside cannot change the
    partition.  `verify_three_way_identity` asserts that at run time rather than trusting the
    argument.  `sqa_core._three_way_indices` itself is never called with different arguments and
    never modified.
    """
    x, y, orig = _digits_pool()
    x_tr, x_rest, y_tr, y_rest, i_tr, i_rest = train_test_split(
        x, y, orig, test_size=0.5, random_state=seed, stratify=y)
    x_dev, x_val, y_dev, y_val, i_dev, i_val = train_test_split(
        x_rest, y_rest, i_rest, test_size=0.5, random_state=seed, stratify=y_rest)
    return (x_tr, y_tr, i_tr), (x_dev, y_dev, i_dev), (x_val, y_val, i_val)


def verify_three_way_identity(seed: int) -> dict:
    """Prove the row-number twin lands on exactly the same instances as the frozen split rule."""
    (xa, ya, _), (xb, yb, _), (xc, yc, _) = _three_way_indices_idx(seed)
    (ra, sa), (rb, sb), (rc, sc) = S._three_way_indices(seed)
    err = max(float(np.abs(xa - ra).max()), float(np.abs(xb - rb).max()),
              float(np.abs(xc - rc).max()))
    same_y = bool((ya == sa).all() and (yb == sb).all() and (yc == sc).all())
    if err != 0.0 or not same_y:
        raise AssertionError(f"_three_way_indices_idx diverged from _three_way_indices "
                             f"(max_abs_err={err}, labels_equal={same_y})")
    return {"seed": seed, "max_abs_err_features": err, "labels_equal": same_y}


def _four_way_indices(seed: int):
    """Option 1 of v02 section 4: 40/20/20/20 train/dev/val/test over the same 719 instances.

    A SEPARATE function on purpose.  Inserting a third `train_test_split` into
    `sqa_core._three_way_indices` would change dev/val for `build_split` and
    `build_split_rawpixel` alike and invalidate every stored number (v02 section 12.6).

    Status of the resulting test split: INTERNAL SENSITIVITY ANALYSIS, not an independent
    evaluation (v02 section 4 recommendation 1).  The same 719 instances have already informed the
    design choices of this study; re-partitioning them does not undo that.
    """
    x, y, orig = _digits_pool()
    x_tr, x_rest, y_tr, y_rest, i_tr, i_rest = train_test_split(
        x, y, orig, test_size=0.6, random_state=seed, stratify=y)
    x_dev, x_rest2, y_dev, y_rest2, i_dev, i_rest2 = train_test_split(
        x_rest, y_rest, i_rest, test_size=2.0 / 3.0, random_state=seed, stratify=y_rest)
    x_val, x_te, y_val, y_te, i_val, i_te = train_test_split(
        x_rest2, y_rest2, i_rest2, test_size=0.5, random_state=seed, stratify=y_rest2)
    return ((x_tr, y_tr, i_tr), (x_dev, y_dev, i_dev), (x_val, y_val, i_val), (x_te, y_te, i_te))


def fit_preprocessor(x_tr: np.ndarray, seed: int, n_components: int = S.N_QUBITS) -> dict:
    """Re-fit the `build_split` preprocessing chain on a training half and expose its parameters.

    `sqa_core.build_split` keeps the fitted scaler and PCA local, so an external split cannot be
    pushed through the same transform.  This re-fits with the identical settings
    (`StandardScaler()` then `PCA(n_components, random_state=seed)` on the scaled train half, then
    per-component min-max to [0, pi] with clipping) and returns the objects plus every parameter
    the reproducibility checklist asks for.  `build_split_external` checks that applying this chain
    to the stored train/dev/val reproduces `build_split` with max abs error 0.
    """
    scaler = StandardScaler().fit(x_tr)
    pca = PCA(n_components=n_components, random_state=seed).fit(scaler.transform(x_tr))
    f_tr = pca.transform(scaler.transform(x_tr))
    lo, hi = f_tr.min(axis=0), f_tr.max(axis=0)
    span = np.where(hi - lo < 1e-9, 1.0, hi - lo)

    def transform(a):
        f = pca.transform(scaler.transform(a))
        return np.clip((f - lo) / span, 0.0, 1.0) * np.pi

    return {"scaler": scaler, "pca": pca, "lo": lo, "hi": hi, "span": span,
            "transform": transform, "n_components": int(n_components), "seed": int(seed),
            "clip_rule": "np.clip((f - lo) / span, 0.0, 1.0) * pi, lo/hi from train only",
            "encoding_range_rad": [0.0, math.pi]}


def build_split_four_way(seed: int, n_components: int = S.N_QUBITS) -> SplitExt:
    """Option 1 split, angle-encoded exactly like `build_split` (fit on its own train half only)."""
    (x_tr, y_tr, i_tr), (x_dev, y_dev, i_dev), (x_val, y_val, i_val), (x_te, y_te, i_te) = \
        _four_way_indices(seed)
    prep = fit_preprocessor(x_tr, seed, n_components)
    tf = prep["transform"]
    src = "sklearn.load_digits"
    ids = {k: np.asarray([f"{src}#{int(j)}" for j in idx])
           for k, idx in (("train", i_tr), ("dev", i_dev), ("val", i_val), ("test", i_te))}
    return SplitExt(
        tf(x_tr), y_tr, tf(x_dev), y_dev, tf(x_val), y_val,
        meta={
            "dataset": src, "classes": list(S.CLASS_LABELS),
            "split_protocol": "4way_40_20_20_20",
            "status": "internal sensitivity analysis, NOT an independent evaluation "
                      "(v02 section 4 recommendation 1)",
            "n_train": int(len(y_tr)), "n_dev": int(len(y_dev)), "n_val": int(len(y_val)),
            "n_test": int(len(y_te)), "n_components": int(n_components),
            "pca_explained_variance_ratio_sum": float(prep["pca"].explained_variance_ratio_.sum()),
            "encoding_range_rad": [0.0, math.pi],
            "split_fractions": {"train": 0.4, "dev": 0.2, "val": 0.2, "test": 0.2},
        },
        x_test=tf(x_te), y_test=y_te, ids=ids,
        orig_index={"train": i_tr, "dev": i_dev, "val": i_val, "test": i_te},
        source_per_split={k: src for k in ("train", "dev", "val", "test")},
        preproc=prep,
    )


def build_split_external(seed: int, external_x: np.ndarray, external_y: np.ndarray,
                         source_name: str, external_index: np.ndarray | None = None,
                         n_components: int = S.N_QUBITS,
                         strict: bool = True) -> SplitExt:
    """Option 3 of v02 section 4: train/dev/val untouched, a fixed external split added as test.

    The existing three-way split is taken from `sqa_core.build_split(seed)` itself, so the stored
    numbers cannot move.  The external features are pushed through a re-fit of the same chain, and
    `strict=True` requires that re-fit to reproduce `build_split`'s own train/dev/val arrays with
    max absolute error 0 before the external split is accepted (v02 section 2.5: a mismatch stops
    the run instead of being explained away).
    """
    base = S.build_split(seed, n_components=n_components)
    (x_tr, y_tr, i_tr), (_, _, i_dev), (_, _, i_val) = _three_way_indices_idx(seed)
    prep = fit_preprocessor(x_tr, seed, n_components)
    tf = prep["transform"]
    (rx_tr, _), (rx_dev, _), (rx_val, _) = S._three_way_indices(seed)
    err = max(float(np.abs(tf(rx_tr) - base.x_tr).max()),
              float(np.abs(tf(rx_dev) - base.x_dev).max()),
              float(np.abs(tf(rx_val) - base.x_val).max()))
    if strict and err != 0.0:
        raise AssertionError(
            f"re-fitted preprocessor does not reproduce build_split (max abs err {err!r}); "
            "resolve the cause before evaluating the external split (v02 section 2.5)")

    ex = np.asarray(external_x, dtype=np.float64)
    ey = np.asarray(external_y)
    ei = (np.arange(len(ex), dtype=np.int32) if external_index is None
          else np.asarray(external_index, dtype=np.int32))
    src = "sklearn.load_digits"
    ids = {"train": np.asarray([f"{src}#{int(j)}" for j in i_tr]),
           "dev": np.asarray([f"{src}#{int(j)}" for j in i_dev]),
           "val": np.asarray([f"{src}#{int(j)}" for j in i_val]),
           "test": np.asarray([f"{source_name}#{int(j)}" for j in ei])}
    meta = dict(base.meta)
    meta.update({
        "split_protocol": "3way_plus_external",
        "n_test": int(len(ey)), "test_source": source_name,
        "preproc_consistency_max_abs_err_vs_build_split": err,
        "distribution_note": "the test split comes from a different source; identical "
                             "distribution is not assumed and shift is reported only after "
                             "measurement (v02 section 4)",
    })
    return SplitExt(
        base.x_tr, base.y_tr, base.x_dev, base.y_dev, base.x_val, base.y_val, meta=meta,
        x_test=tf(ex), y_test=ey, ids=ids,
        orig_index={"train": i_tr, "dev": i_dev, "val": i_val, "test": ei},
        source_per_split={"train": src, "dev": src, "val": src, "test": source_name},
        preproc=prep,
    )


def build_split_three_way_ids(seed: int, n_components: int = S.N_QUBITS) -> SplitExt:
    """The frozen three-way split, unchanged, with instance identifiers attached.

    Calls `sqa_core.build_split` for the feature arrays, so the E0 dump is bit-identical to every
    stored run; only the row numbers are new.
    """
    base = S.build_split(seed, n_components=n_components)
    (x_tr, _, i_tr), (_, _, i_dev), (_, _, i_val) = _three_way_indices_idx(seed)
    verify_three_way_identity(seed)
    prep = fit_preprocessor(x_tr, seed, n_components)
    src = "sklearn.load_digits"
    ids = {k: np.asarray([f"{src}#{int(j)}" for j in idx])
           for k, idx in (("train", i_tr), ("dev", i_dev), ("val", i_val))}
    meta = dict(base.meta)
    meta["split_protocol"] = "3way_50_25_25"
    return SplitExt(base.x_tr, base.y_tr, base.x_dev, base.y_dev, base.x_val, base.y_val,
                    meta=meta, ids=ids,
                    orig_index={"train": i_tr, "dev": i_dev, "val": i_val},
                    source_per_split={k: src for k in ("train", "dev", "val")},
                    preproc=prep)


# --------------------------------------------------------------------------------------
# split / preprocessor / model-state export contracts (sections 2.6, 2.7)
# --------------------------------------------------------------------------------------
def export_split_indices(split: SplitExt, seed: int, protocol: str, path=None) -> dict:
    """`results/splits/<protocol>_seed<k>.json` -- combined identifiers per split."""
    if protocol not in SPLIT_PROTOCOLS:
        raise ValueError(f"unknown protocol {protocol!r}")
    import sklearn
    p = Path(path) if path else SPLITS_DIR / f"{protocol}_seed{seed}.json"
    x, y, _ = _digits_pool()
    body = {
        "protocol": protocol, "seed": int(seed), "classes": list(S.CLASS_LABELS),
        "class_mapping": {str(c): i for i, c in enumerate(S.CLASS_LABELS)},
        "sklearn_version": sklearn.__version__,
        "sha256_of_data_array": sha256_array(x),
        "sha256_of_label_array": sha256_array(y),
        "source_per_split": split.source_per_split,
        "n_per_split": {k: int(len(v)) for k, v in split.ids.items()},
    }
    for k in ("train", "dev", "val", "test"):
        if k in split.ids:
            body[k] = split.ids[k].tolist()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(body, indent=2, ensure_ascii=False), encoding="utf-8")
    return {"path": rel(p), "sha256": sha256_file(p)}


def export_preprocessor(split: SplitExt, seed: int, protocol: str, path=None) -> dict:
    """`results/preproc/<protocol>_seed<k>.npz` -- scaler, PCA, angle map, clip rule."""
    import sklearn
    prep = split.preproc
    if not prep:
        raise ValueError("split carries no fitted preprocessor")
    p = Path(path) if path else PREPROC_DIR / f"{protocol}_seed{seed}.npz"
    p.parent.mkdir(parents=True, exist_ok=True)
    sc, pca = prep["scaler"], prep["pca"]
    np.savez_compressed(
        p,
        protocol=np.asarray(protocol), seed=np.asarray(seed, dtype=np.int64),
        scaler_mean=sc.mean_, scaler_scale=sc.scale_, scaler_var=sc.var_,
        scaler_n_samples_seen=np.asarray(sc.n_samples_seen_, dtype=np.int64),
        pca_components=pca.components_, pca_mean=pca.mean_,
        pca_explained_variance=pca.explained_variance_,
        pca_explained_variance_ratio=pca.explained_variance_ratio_,
        pca_singular_values=pca.singular_values_,
        pca_n_components=np.asarray(prep["n_components"], dtype=np.int64),
        angle_lo=prep["lo"], angle_hi=prep["hi"], angle_span=prep["span"],
        clip_rule=np.asarray(prep["clip_rule"]),
        encoding_range_rad=np.asarray(prep["encoding_range_rad"], dtype=np.float64),
        fit_split=np.asarray("train only"),
        sklearn_version=np.asarray(sklearn.__version__),
    )
    return {"path": rel(p), "sha256": sha256_file(p), "bytes": p.stat().st_size}


def export_model_state(tag: str, seed: int, vqc_weights, train_info: dict,
                       classical_models: dict | None = None,
                       family: str = "F0_angleY_reupload_SEL1",
                       n_layers: int | None = None, depol: float = 0.0,
                       out_dir=None) -> dict:
    """`results/models/<tag>_seed<k>_vqc.npz` and `..._classical.joblib` (section 2.6).

    Without this the external-test evaluation of E1 would need a re-training run, and the
    "conditional on the five trained models" scope of every interval estimate (section 2.3) would
    be an assertion in prose instead of a file on disk.
    """
    d = Path(out_dir) if out_dir else MODELS_DIR
    d.mkdir(parents=True, exist_ok=True)
    w = vqc_weights.detach().cpu().numpy() if hasattr(vqc_weights, "detach") else np.asarray(vqc_weights)
    nl = int(n_layers if n_layers is not None else train_info.get("n_layers", w.shape[0]))
    pv = d / f"{tag}_seed{seed}_vqc.npz"
    np.savez_compressed(
        pv,
        weights=np.asarray(w, dtype=np.float64),
        n_layers=np.asarray(nl, dtype=np.int64),
        family=np.asarray(family),
        readout_wires=np.asarray(S.READOUT_WIRES, dtype=np.int64),
        n_qubits=np.asarray(S.N_QUBITS, dtype=np.int64),
        depolarizing_at_eval=np.asarray(depol, dtype=np.float64),
        init_seed=np.asarray(seed, dtype=np.int64),
        init_rule=np.asarray("torch.manual_seed(seed); 0.1 * torch.randn(weight_shape)"),
        checkpoint_rule=np.asarray("argmax dev accuracy over the logged steps; on a tie the "
                                   "earlier step wins (strict > comparison in train_vqc)"),
        train_info_json=np.asarray(json.dumps(train_info, default=_json_default)),
        torch_version=np.asarray(__import__("torch").__version__),
    )
    out = {"vqc": {"path": rel(pv), "sha256": sha256_file(pv), "bytes": pv.stat().st_size}}
    if classical_models:
        import joblib
        pc = d / f"{tag}_seed{seed}_classical.joblib"
        joblib.dump({"models": classical_models,
                     "joblib_version": joblib.__version__,
                     "sklearn_version": __import__("sklearn").__version__,
                     "torch_version": __import__("torch").__version__,
                     "note": "fitted objects of the logreg / mlp_matched / centroid / "
                             "logreg_raw64 arms; verified against sqa_core.classical_baselines"},
                    pc)
        out["classical"] = {"path": rel(pc), "sha256": sha256_file(pc),
                            "bytes": pc.stat().st_size}
    return out


def fit_classical_states(split: S.Split, seed: int, vqc_params: int,
                         raw_split: S.Split | None = None) -> dict:
    """Fitted objects of the classical arms, verified against `sqa_core.classical_baselines`.

    `classical_baselines` returns probability arrays only, so the estimators themselves are not
    recoverable from it.  This refits them with the identical settings and the identical RNG order
    (`torch.manual_seed(seed)` immediately before the MLP, exactly as in `sqa_core.py:375`), then
    compares the resulting probabilities against `classical_baselines` on dev and val.  The
    comparison error is returned and the caller records it; a non-zero error means the saved state
    is not the state that produced the published numbers.
    """
    import torch
    x_tr, y_tr = split.x_tr, split.y_tr
    cents = np.stack([x_tr[y_tr == c].mean(axis=0) for c in range(S.N_CLASSES)])
    lr = S.fit_logreg(x_tr, y_tr, seed)
    hidden = max(1, round((vqc_params - S.N_CLASSES) / (split.x_tr.shape[1] + 1 + S.N_CLASSES)))
    torch.manual_seed(seed)
    net = S.MLP(x_tr.shape[1], hidden, S.N_CLASSES).double()
    opt = torch.optim.Adam(net.parameters(), lr=0.08)
    xt = torch.tensor(x_tr); yt = torch.tensor(y_tr, dtype=torch.long)
    xd = torch.tensor(split.x_dev); yd = torch.tensor(split.y_dev, dtype=torch.long)
    best = (-1.0, None)
    for s in range(220):
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(net(xt), yt)
        loss.backward(); opt.step()
        if (s + 1) % 20 == 0:
            with torch.no_grad():
                a = float((net(xd).argmax(1) == yd).double().mean())
            if a > best[0]:
                best = (a, {k: v.detach().clone() for k, v in net.state_dict().items()})
    if best[1] is not None:
        net.load_state_dict(best[1])

    models = {"centroid": {"centroids": cents, "softmax_rule":
                           "z = -d2 / max(d2.std(), 1e-9); softmax over classes"},
              "logreg": lr,
              "mlp_matched": {"state_dict": {k: v.numpy() for k, v in net.state_dict().items()},
                              "hidden": int(hidden), "activation": "tanh",
                              "selected_dev_acc": float(best[0])}}
    if raw_split is not None:
        models["logreg_raw64"] = S.fit_logreg(raw_split.x_tr, raw_split.y_tr, seed)

    ref = S.classical_baselines(split, seed, vqc_params)
    with torch.no_grad():
        mine = {
            "logreg": {"dev": lr.predict_proba(split.x_dev), "val": lr.predict_proba(split.x_val)},
            "mlp_matched": {"dev": torch.softmax(net(xd), 1).numpy(),
                            "val": torch.softmax(net(torch.tensor(split.x_val)), 1).numpy()},
        }
    err = {}
    for name in ("logreg", "mlp_matched"):
        err[name] = max(float(np.abs(mine[name]["dev"] - ref[name]["dev"]).max()),
                        float(np.abs(mine[name]["val"] - ref[name]["val"]).max()))
    # the centroid arm has no fitted object beyond the means; compare its probabilities too
    d2 = ((split.x_val[:, None, :] - cents[None]) ** 2).sum(axis=2)
    z = -d2 / max(d2.std(), 1e-9)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    err["centroid"] = float(np.abs(e / e.sum(axis=1, keepdims=True) - ref["centroid"]["val"]).max())
    return {"models": models, "reference_probs": ref,
            "max_abs_err_vs_classical_baselines": err,
            "all_bit_identical": all(v == 0.0 for v in err.values())}


# --------------------------------------------------------------------------------------
# full-resolution risk-coverage, AURC, paired bootstrap (section 3 items 1, 2.3)
# --------------------------------------------------------------------------------------
def risk_coverage_full(dev_scores: np.ndarray, val_scores: np.ndarray, val_correct: np.ndarray,
                       include_zero_coverage: bool = False) -> dict:
    """Risk-coverage at 1/n_dev resolution, thresholds still chosen on dev only.

    `sqa_core.risk_coverage` walks a 10-point target grid; AURC needs the whole curve.  The grid
    here is every target coverage k/n_dev, k = 1..n_dev, with the same threshold rule
    (`np.quantile(..., method="lower")`) and the same tie rule (`>= t`).  Operating points whose
    acceptance set is empty are kept with `risk = nan` and `n_selected = 0` rather than dropped,
    so a reader can see where the curve stops being defined (section 10.4: undefined, with the
    selected count printed).
    """
    dev_scores = np.asarray(dev_scores, dtype=np.float64)
    val_scores = np.asarray(val_scores, dtype=np.float64)
    val_correct = np.asarray(val_correct, dtype=bool)
    n_dev = len(dev_scores)
    targets = np.arange(1, n_dev + 1, dtype=np.float64) / n_dev
    if include_zero_coverage:
        targets = np.concatenate([[0.0], targets])
    cov, risk, nsel, thr = [], [], [], []
    for c in targets:
        t = S.threshold_for_coverage(dev_scores, float(c))
        m = val_scores >= t
        n = int(m.sum())
        cov.append(n / len(val_scores))
        nsel.append(n)
        thr.append(None if math.isinf(t) else float(t))
        risk.append(float(1.0 - val_correct[m].mean()) if n else float("nan"))
    return {"target_coverage": targets.tolist(), "coverage": cov, "risk": risk,
            "n_selected": nsel, "threshold": thr, "n_dev": int(n_dev),
            "n_eval": int(len(val_scores)),
            "grid_rule": "target coverage k/n_dev, k=1..n_dev; threshold on dev only "
                         "(np.quantile method='lower'); ties accepted (scores >= t)"}


def aurc(coverages, risks) -> float:
    """Area under the risk-coverage curve by trapezoid, over the defined part of the curve.

    Points with undefined risk (empty acceptance set) are dropped; the remaining coverage range is
    reported by `aurc_with_range` so that two curves are never compared over different ranges.
    """
    c = np.asarray(coverages, dtype=np.float64)
    r = np.asarray(risks, dtype=np.float64)
    ok = np.isfinite(c) & np.isfinite(r)
    c, r = c[ok], r[ok]
    if len(c) < 2:
        return float("nan")
    o = np.argsort(c, kind="mergesort")
    c, r = c[o], r[o]
    return float(np.trapezoid(r, c) / (c[-1] - c[0])) if c[-1] > c[0] else float("nan")


def aurc_with_range(coverages, risks) -> dict:
    c = np.asarray(coverages, dtype=np.float64)
    r = np.asarray(risks, dtype=np.float64)
    ok = np.isfinite(c) & np.isfinite(r)
    cc = np.sort(c[ok])
    return {"aurc": aurc(coverages, risks),
            "coverage_min": float(cc[0]) if len(cc) else float("nan"),
            "coverage_max": float(cc[-1]) if len(cc) else float("nan"),
            "n_points": int(ok.sum()),
            "normalisation": "trapezoid integral divided by the covered coverage range"}


def e_aurc(coverages, risks, correct) -> dict:
    """Excess AURC: the curve minus the optimal-ranking curve on the same correctness vector.

    The optimal ranking puts every correct decision ahead of every incorrect one, which gives
    risk(c) = max(0, 1 - floor(c*n_correct_available)/...) evaluated on the same coverage grid.
    Both curves are integrated over the same coverage points, so the difference is not an artefact
    of different supports.
    """
    correct = np.asarray(correct, dtype=bool)
    n, k = len(correct), int(correct.sum())
    c = np.asarray(coverages, dtype=np.float64)
    r = np.asarray(risks, dtype=np.float64)
    ok = np.isfinite(c) & np.isfinite(r)
    c, r = c[ok], r[ok]
    nsel = np.rint(c * n).astype(int)
    opt_risk = np.where(nsel <= k, 0.0, (nsel - k) / np.maximum(nsel, 1))
    return {"aurc": aurc(c, r), "aurc_optimal": aurc(c, opt_risk),
            "e_aurc": aurc(c, r) - aurc(c, opt_risk),
            "n": int(n), "n_correct": int(k),
            "optimal_rule": "all correct decisions ranked ahead of all incorrect ones; "
                            "risk(c) = max(0, (n_sel - n_correct) / n_sel)"}


def auroc_ci_paired(scores_a: np.ndarray, scores_b: np.ndarray, correct: np.ndarray,
                    rng: np.random.Generator, n_boot: int = 10_000,
                    alpha: float = 0.05) -> dict:
    """Paired instance bootstrap of AUROC(a) - AUROC(b) (section 2.3 `bootstrap_over_instances`).

    Both signals are scored on the SAME resampled instances, so the comparison keeps their
    correlation.  Resamples in which every decision is correct (or every one is incorrect) leave
    AUROC undefined; those draws are kept as NaN and the number of usable draws is reported rather
    than silently re-drawn (section 10.4 recommendation).

    Inference target: the sampling uncertainty of this comparison conditional on the trained model.
    It does NOT propagate variation from re-training.
    """
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    c = np.asarray(correct, dtype=bool)
    n = len(c)
    point = {"auroc_a": S.auroc(a, c), "auroc_b": S.auroc(b, c)}
    point["delta"] = point["auroc_a"] - point["auroc_b"]
    da = np.full(n_boot, np.nan)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        cc = c[idx]
        if cc.all() or not cc.any():
            continue
        da[i] = S.auroc(a[idx], cc) - S.auroc(b[idx], cc)
    ok = np.isfinite(da)
    q = (np.quantile(da[ok], [alpha / 2, 1 - alpha / 2]) if ok.sum() > 1
         else np.array([np.nan, np.nan]))
    two_sided_p = (float(2 * min((da[ok] <= 0).mean(), (da[ok] >= 0).mean()))
                   if ok.sum() > 1 else float("nan"))
    return {
        **point,
        "ci_low": float(q[0]), "ci_high": float(q[1]),
        "ci_excludes_zero": bool(np.isfinite(q).all() and (q[0] > 0 or q[1] < 0)),
        "direction": ("a>b" if point["delta"] > 0 else "a<b" if point["delta"] < 0 else "tie"),
        "bootstrap_p_two_sided": two_sided_p,
        "exceeds_reference_width": bool(abs(point["delta"]) > DELTA_REFERENCE_AUROC),
        "reference_width_delta": DELTA_REFERENCE_AUROC,
        "n_boot": int(n_boot), "n_boot_valid": int(ok.sum()), "n_instances": int(n),
        "kind": "bootstrap_over_instances (paired)",
        "inference_target": "sampling uncertainty conditional on the trained model; "
                            "re-training variation is not propagated",
    }


def agg(vals) -> dict:
    """The one aggregation helper (section 12.8: four near-duplicates exist; they stay untouched).

    NaN values are excluded and counted, so a silently shrinking denominator is visible.
    """
    v = np.asarray(list(vals), dtype=float)
    ok = np.isfinite(v)
    w = v[ok]
    if len(w) == 0:
        return {"mean": None, "std": None, "min": None, "max": None, "n": 0,
                "n_nan": int((~ok).sum())}
    return {"mean": float(w.mean()), "std": float(w.std(ddof=1)) if len(w) > 1 else 0.0,
            "min": float(w.min()), "max": float(w.max()), "n": int(len(w)),
            "n_nan": int((~ok).sum())}


# --------------------------------------------------------------------------------------
# environment capture for the fixed release bundle (section 2.4.1)
# --------------------------------------------------------------------------------------
def environment_snapshot() -> dict:
    try:
        freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True,
                                text=True, timeout=180).stdout
    except Exception as exc:                                  # noqa: BLE001
        freeze = f"unavailable: {exc}"
    import sklearn
    import scipy
    import pennylane as qml
    import torch
    return {
        "pip_freeze": freeze,
        "python": platform.python_version(),
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "versions": {"pennylane": qml.__version__, "torch": torch.__version__,
                     "numpy": np.__version__, "sklearn": sklearn.__version__,
                     "scipy": scipy.__version__},
    }


def frozen_config() -> dict:
    """The constants a reader needs to re-derive every gate and every judgement rule."""
    return {
        "coverage_grid": list(S.COVERAGE_GRID),
        "threshold_rule": "np.quantile(dev_scores, 1 - target, method='lower'); "
                          "target 1.0 means accept everything",
        "tie_rule_gate": "accept every instance with score >= t",
        "tie_rule_auroc": "average ranks within ties (sqa_core.auroc)",
        "tie_rule_equal_count_regime": "instance_id lexicographic order; labels are never used",
        "operating_points": list(OP_POINT_NAMES),
        "reference_width_delta_auroc": DELTA_REFERENCE_AUROC,
        "primary_setting": "noiseless, n_layers=3, shots=1024",
        "primary_metric": "paired AUROC difference margin - confidence",
        "equivalence_testing": "not used (v02 section 2.3)",
        "signal_order": list(SIGNAL_ORDER),
        "split_protocols": list(SPLIT_PROTOCOLS),
        "classes": list(S.CLASS_LABELS),
        "class_mapping_rule": "np.searchsorted(CLASS_LABELS, raw_label)",
        "clip_rule": "np.clip((f - lo) / span, 0, 1) * pi with lo/hi from train only",
        "rng_convention_legacy": RNG_CONVENTION_LEGACY,
        "rng_convention_p1": RNG_CONVENTION_P1,
        "empty_acceptance_rule": "selective accuracy and risk are left undefined (nan) and the "
                                 "selected count 0 is printed (v02 section 10.4)",
        "degenerate_bootstrap_rule": "resamples with no correct or no incorrect decision are kept "
                                     "as nan and the valid draw count is reported",
        "reproduction_criterion": "max absolute error 0.0; items limited by the stored display "
                                  "precision are reported separately with that fact stated",
        "undecided": ["task cell list of E5", "external data source checksums (E1/E5)"],
    }
