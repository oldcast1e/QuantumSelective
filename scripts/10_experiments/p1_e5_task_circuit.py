"""E5 building blocks: additional circuit families and additional 4-class tasks.

Design source: docs/03_protocols/02_P1P2_보강실험_설계_v02.md section 8 (E5 / M7 / P1-5).

Scope of this module
--------------------
E5 asks one question only: do the *signs and directions* of three conclusions survive when the
task or the circuit family changes?  It is not a search for better numbers.  So this module adds,
strictly additively:

  * a circuit-family registry (`FAMILIES`) with the current family F0 plus F1 and F2;
  * a task-pool abstraction so a 4-class task can come from a different label set or a different
    dataset without touching `sqa_core`'s frozen split rule;
  * the external `pendigits` loader (pen-trajectory sensor data, 16 dimensions, 10 classes), which
    v02 section 8 marks as the *preferred* additional task because a different class subset of the
    same `load_digits` image pool does not give data independence.

Nothing in `sqa_core.py` or in the E0/E1/E2/E3/E4 scripts is modified or rebound.  `family="F0_sel"`
reproduces `sqa_core` bit-for-bit; `p1_e5_compat.py` checks that against the stored
`core_main_L3_s1024_noiseless.json` before any E5 cell is allowed to run (v02 section 8,
procedure 1, under the single criterion of section 2.5: max absolute error 0.0).

Selection / evaluation separation (v02 section 8, "과제 선택")
------------------------------------------------------------
The v01 rule "pick the class combination using seed 0's train split" is deleted: a different seed
puts those same instances into dev or test, so the choice would leak into evaluation data.  The
primary rule here is a **fixed pre-specified** combination -- no data of any kind is inspected to
choose it, so there is nothing to leak.  `common_selection_holdout` implements the fallback (a
holdout common to every seed, carved out before any per-seed split) for the case where a difficulty
axis is genuinely needed; `selection_provenance()` records which rule was used and that the holdout
was not consumed.

Paths (CLAUDE.md: externally downloaded source data is mirrored to the D drive)
------------------------------------------------------------------------------
Injected, never hard-coded: environment variable `AIMLAB_DATA_ROOT`, default `D:/AIMLAB`.  The same
variable `p1_e1_data.py` already uses, so one setting moves both.
"""
from __future__ import annotations

import math
import os
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pennylane as qml
import torch
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sqa_core as S          # noqa: E402  (read-only reuse; nothing in it is modified)
import p1_core_ext as X       # noqa: E402

# --------------------------------------------------------------------------------------
# external data location (shared with p1_e1_data.py -- one variable, one default)
# --------------------------------------------------------------------------------------
DATA_ROOT_ENV = "AIMLAB_DATA_ROOT"
DATA_ROOT_DEFAULT = "D:/AIMLAB"
PENDIGITS_SUBDIR = "archive/data/pendigits"

UCI_PENDIGITS_BASE = ("https://archive.ics.uci.edu/ml/machine-learning-databases/pendigits")
UCI_PENDIGITS_FILES = ("pendigits.tra", "pendigits.tes", "pendigits.names")

SOURCE_PEN_TRA = "uci.pendigits.tra"
SOURCE_PEN_TES = "uci.pendigits.tes"

# UCI pendigits description, quoted verbatim so the writer-separation claim is read off the primary
# description rather than paraphrased (the device p1_e1_data.py already uses for optdigits).  The
# consequence matters for E5: pendigits.tes is written by people who wrote none of pendigits.tra, so
# the fixed evaluation split of the pendigits cell is writer-independent by construction.
PEN_WRITER_SENTENCE = ("The samples written by 30 writers are used for training, cross-validation "
                       "and writer dependent testing, and the digits written by the other 14 are "
                       "used for writer independent testing.")

# --------------------------------------------------------------------------------------
# tasks: fixed, pre-specified 4-class combinations (v02 section 8, primary rule)
# --------------------------------------------------------------------------------------
# Four classes throughout: the two readout qubits emit exactly four outcomes, so changing the class
# count would also change the readout structure and `N_CLASSES` (v02 section 8).
TASKS = {
    "T0": {"classes": (3, 5, 8, 9), "pool": "digits",
           "note": "the study's original task; unchanged reference"},
    "T1": {"classes": (0, 1, 2, 4), "pool": "digits",
           "note": "fixed pre-specified combination; NOT chosen by difficulty"},
    "T2": {"classes": (1, 4, 7, 9), "pool": "digits",
           "note": "fixed pre-specified combination; NOT chosen by difficulty"},
    "P1": {"classes": (3, 5, 8, 9), "pool": "pendigits",
           "note": "same four digit identities as T0 so only the data source and the modality "
                   "change; the label set is held fixed and was not chosen by difficulty"},
}
SELECTION_RULE = (
    "fixed pre-specification (v02 section 8, primary rule): the class combinations were written "
    "down without inspecting any feature, label distribution or accuracy, so no instance of any "
    "split was consumed to choose them. The v01 rule 'choose on seed 0's train split' is not used, "
    "because a different seed places those instances in dev or test."
)
DIFFICULTY_RULE = (
    "any difficulty figure reported for a task is measured after the fact and is never a selection "
    "basis (v02 section 8); the combinations were not chosen to be easy or hard."
)


# --------------------------------------------------------------------------------------
# circuit families (v02 section 8, "회로 계열 선택")
# --------------------------------------------------------------------------------------
def _body_F0_sel(x, weights, n_layers, depol):
    """F0: the current family. AngleEmbedding(Y) re-upload + StronglyEntanglingLayers, 24L params.

    Byte-for-byte the same sequence of PennyLane calls as `sqa_core._vqc_body`, so a run with
    family="F0_sel" is the published circuit and not a look-alike.
    """
    for l in range(n_layers):
        qml.AngleEmbedding(x, wires=range(S.N_QUBITS), rotation="Y")
        qml.StronglyEntanglingLayers(weights[l: l + 1], wires=range(S.N_QUBITS))
        if depol > 0.0:
            for w in range(S.N_QUBITS):
                qml.DepolarizingChannel(depol, wires=w)


def _body_F1_basic(x, weights, n_layers, depol):
    """F1: entangler block and rotation set changed. AngleEmbedding(Y) re-upload kept,
    `BasicEntanglerLayers` (one RX per qubit, ring of CNOTs) instead of StronglyEntanglingLayers.
    8L parameters."""
    for l in range(n_layers):
        qml.AngleEmbedding(x, wires=range(S.N_QUBITS), rotation="Y")
        qml.BasicEntanglerLayers(weights[l: l + 1], wires=range(S.N_QUBITS))
        if depol > 0.0:
            for w in range(S.N_QUBITS):
                qml.DepolarizingChannel(depol, wires=w)


def _body_F2_iqp(x, weights, n_layers, depol):
    """F2: encoding changed. `IQPEmbedding` (second-order ZZ feature map) re-upload +
    StronglyEntanglingLayers kept. 24L parameters, 28 ZZ gates per layer on 8 qubits."""
    for l in range(n_layers):
        qml.IQPEmbedding(x, wires=range(S.N_QUBITS), n_repeats=1)
        qml.StronglyEntanglingLayers(weights[l: l + 1], wires=range(S.N_QUBITS))
        if depol > 0.0:
            for w in range(S.N_QUBITS):
                qml.DepolarizingChannel(depol, wires=w)


FAMILIES = {
    "F0_sel": {
        "body": _body_F0_sel,
        "weight_shape": lambda L: (L, S.N_QUBITS, 3),
        "params_per_layer": 3 * S.N_QUBITS,
        "encoding": "AngleEmbedding(rotation='Y'), re-uploaded once per layer",
        "entangler": "StronglyEntanglingLayers: Rot(phi, theta, omega) per qubit + ring of CNOTs",
        "rotation_order": "RZ-RY-RZ per qubit (qml.Rot), ring CNOT with range 1",
        "init_rule": "torch.manual_seed(seed); 0.1 * torch.randn(weight_shape)",
        "changed_vs_F0": "-- (this is F0)",
        "status": "published family",
    },
    "F1_basic": {
        "body": _body_F1_basic,
        "weight_shape": lambda L: (L, S.N_QUBITS),
        "params_per_layer": S.N_QUBITS,
        "encoding": "AngleEmbedding(rotation='Y'), re-uploaded once per layer (unchanged)",
        "entangler": "BasicEntanglerLayers: one RX per qubit + ring of CNOTs",
        "rotation_order": "RX per qubit, ring CNOT with range 1",
        "init_rule": "torch.manual_seed(seed); 0.1 * torch.randn(weight_shape)",
        "changed_vs_F0": "entangler block and rotation set",
        "status": "run in E5",
    },
    "F2_iqp": {
        "body": _body_F2_iqp,
        "weight_shape": lambda L: (L, S.N_QUBITS, 3),
        "params_per_layer": 3 * S.N_QUBITS,
        "encoding": "IQPEmbedding (Hadamards, RZ(x_i), RZZ(x_i x_j)), re-uploaded once per layer",
        "entangler": "StronglyEntanglingLayers (unchanged)",
        "rotation_order": "RZ-RY-RZ per qubit (qml.Rot), ring CNOT with range 1",
        "init_rule": "torch.manual_seed(seed); 0.1 * torch.randn(weight_shape)",
        "changed_vs_F0": "encoding only (the one cell where 'change a single element' holds "
                         "strictly); circuit depth still grows because IQPEmbedding adds 28 ZZ "
                         "gates per layer on 8 qubits",
        "status": "registered and shape/forward-checked; not run in the minimum E5 configuration",
    },
}

# Capacity-matching rule, pre-specified (v02 section 8).  Neither axis can be matched together with
# the other in this design, so the cell records which axis it matched and which it broke.
CAPACITY_CELLS = {
    ("F1_basic", 9): {"matched_axis": "parameter count", "broken_axis": "depth",
                      "n_params": 72, "reference": "F0_sel @ L=3 has 72 parameters"},
    ("F1_basic", 3): {"matched_axis": "depth", "broken_axis": "parameter count",
                      "n_params": 24, "reference": "F0_sel @ L=3 has depth 3 but 72 parameters"},
    ("F2_iqp", 3): {"matched_axis": "parameter count and layer count",
                    "broken_axis": "circuit depth (28 ZZ gates per layer)",
                    "n_params": 72, "reference": "F0_sel @ L=3"},
}
INTERPRETATION_RULE = (
    "A cell that changes more than one element at once is read as a COMPARISON BETWEEN CIRCUIT "
    "CONFIGURATIONS, never as the causal effect of a single element (v02 section 8, 감사 지적 6 "
    "후단). F1 @ L=9 changes the entangler block, the rotation set and the depth together, so the "
    "difference against F0 @ L=3 is not attributable to the entangler replacement."
)


def weight_shape_family(n_layers: int, family: str = "F0_sel") -> tuple:
    return tuple(FAMILIES[family]["weight_shape"](n_layers))


def n_params_family(n_layers: int, family: str = "F0_sel") -> int:
    return int(np.prod(weight_shape_family(n_layers, family)))


def make_qnode_family(n_layers: int, depol: float = 0.0, interface: str = "torch",
                      family: str = "F0_sel"):
    """`sqa_core.make_qnode` with the circuit body selected by family (default = published F0)."""
    body = FAMILIES[family]["body"]
    dev_name = "default.mixed" if depol > 0.0 else "default.qubit"
    dev = qml.device(dev_name, wires=S.N_QUBITS)

    @qml.qnode(dev, interface=interface, diff_method="backprop")
    def circuit(x, weights):
        body(x, weights, n_layers, depol)
        return qml.probs(wires=S.READOUT_WIRES)

    return circuit


def train_vqc_family(split, seed: int, n_layers: int = 3, steps: int = 220, lr: float = 0.08,
                     family: str = "F0_sel", verbose: bool = False):
    """`sqa_core.train_vqc` with a family argument; identical optimisation conditions.

    v02 section 8 fixes the optimiser (Adam), the learning rate (0.08), the step count (220) and the
    dev-checkpoint rule across every family, and asks for the learning curve to be reported per
    family so that a family that did not converge is visible instead of being read as inferior.
    The loop below is the same loop as `sqa_core.train_vqc:219-245`, so family="F0_sel" reproduces
    the published weights exactly.
    """
    torch.manual_seed(seed)
    circuit = make_qnode_family(n_layers, 0.0, family=family)
    w = (0.1 * torch.randn(weight_shape_family(n_layers, family),
                           dtype=torch.float64)).requires_grad_(True)
    xt = torch.tensor(split.x_tr, dtype=torch.float64)
    yt = torch.tensor(split.y_tr, dtype=torch.long)
    xd = torch.tensor(split.x_dev, dtype=torch.float64)
    yd = torch.tensor(split.y_dev, dtype=torch.long)
    opt = torch.optim.Adam([w], lr=lr)
    best = (-1.0, w.detach().clone())
    history = []
    for s in range(steps):
        opt.zero_grad()
        p = circuit(xt, w).clamp_min(1e-12)
        loss = torch.nn.functional.nll_loss(p.log(), yt)
        loss.backward()
        opt.step()
        if (s + 1) % 20 == 0 or s == steps - 1:
            with torch.no_grad():
                acc_dev = float((circuit(xd, w).argmax(1) == yd).double().mean())
            history.append({"step": s + 1, "loss": float(loss), "dev_acc": acc_dev})
            if acc_dev > best[0]:
                best = (acc_dev, w.detach().clone())
            if verbose:
                print(f"    step {s+1:4d} loss {float(loss):.4f} dev_acc {acc_dev:.4f}", flush=True)
    return best[1], {"history": history, "selected_dev_acc": best[0], "steps": steps, "lr": lr,
                     "n_layers": n_layers, "family": family,
                     "n_params": n_params_family(n_layers, family),
                     "convergence_note": "the learning curve is reported so that a family which has "
                                         "not converged under the shared optimisation budget is "
                                         "visible; an under-converged family's deficit is not used "
                                         "as evidence (v02 section 8)"}


def vqc_exact_probs_family(x: np.ndarray, w: torch.Tensor, n_layers: int, depol: float,
                           family: str = "F0_sel", chunk: int = 48) -> np.ndarray:
    """`sqa_core.vqc_exact_probs` with a family argument; same chunking and same renormalisation."""
    circuit = make_qnode_family(n_layers, depol, interface="torch", family=family)
    out = []
    with torch.no_grad():
        for i in range(0, len(x), chunk):
            xb = torch.tensor(x[i: i + chunk], dtype=torch.float64)
            out.append(np.asarray(circuit(xb, w).detach().cpu(), dtype=np.float64))
    p = np.concatenate(out, axis=0)
    p = np.clip(p.real if np.iscomplexobj(p) else p, 0.0, None)
    return p / p.sum(axis=1, keepdims=True)


def circuit_spec_table(cells) -> list:
    """The circuit specification table v02 section 8 lists as an output (review item 10 'circuit')."""
    rows = []
    for family, L in cells:
        f = FAMILIES[family]
        cap = CAPACITY_CELLS.get((family, L))
        rows.append({
            "family": family, "n_layers": L,
            "encoding": f["encoding"], "entangler": f["entangler"],
            "rotation_order": f["rotation_order"], "init_rule": f["init_rule"],
            "n_params": n_params_family(L, family),
            "params_per_layer": f["params_per_layer"],
            "weight_shape": list(weight_shape_family(L, family)),
            "changed_vs_F0": f["changed_vs_F0"],
            "matched_axis": cap["matched_axis"] if cap else None,
            "broken_axis": cap["broken_axis"] if cap else None,
            "status": f["status"],
        })
    return rows


# --------------------------------------------------------------------------------------
# task pools
# --------------------------------------------------------------------------------------
def data_root() -> Path:
    return Path(os.environ.get(DATA_ROOT_ENV, DATA_ROOT_DEFAULT))


def pendigits_dir() -> Path:
    return data_root() / PENDIGITS_SUBDIR / "raw"


def ensure_pendigits(download: bool = True) -> dict:
    """Mirror the UCI pendigits files to the D drive if absent; hash whatever is present."""
    d = pendigits_dir()
    d.mkdir(parents=True, exist_ok=True)
    files, fetched = {}, []
    for name in UCI_PENDIGITS_FILES:
        p = d / name
        url = f"{UCI_PENDIGITS_BASE}/{name}"
        if not p.exists():
            if not download:
                raise SystemExit(f"missing external file {p} and --no-download was given; "
                                 f"fetch it from {url} and re-run")
            with urllib.request.urlopen(url, timeout=180) as r:   # noqa: S310 (fixed UCI host)
                p.write_bytes(r.read())
            fetched.append(name)
        files[name] = {"path": str(p), "sha256": X.sha256_file(p), "bytes": p.stat().st_size,
                       "url": url}
    return {"dir": str(d), "data_root": str(data_root()),
            "data_root_env": DATA_ROOT_ENV, "data_root_default": DATA_ROOT_DEFAULT,
            "files": files, "newly_downloaded": fetched,
            "mirror_rule": "CLAUDE.md: externally downloaded source data is mirrored to the D "
                           "drive regardless of size; the C side keeps provenance only"}


def read_pendigits(part: str = "tra") -> dict:
    """Parse one UCI pendigits csv part: 16 integer coordinates, the 0-9 label, the row index."""
    p = pendigits_dir() / f"pendigits.{part}"
    raw = np.loadtxt(p, delimiter=",", dtype=np.int64)
    return {"x_int": raw[:, :16].copy(), "y_raw": raw[:, 16].copy(),
            "row_index": np.arange(len(raw), dtype=np.int32),
            "source_name": f"uci.pendigits.{part}", "path": str(p), "n": int(len(raw))}


def _row_keys(a: np.ndarray) -> np.ndarray:
    """Exact-match keys for integer feature vectors (byte view, so no float tolerance)."""
    b = np.ascontiguousarray(np.asarray(a, dtype=np.int64))
    return b.view([("", b.dtype)] * b.shape[1]).ravel()


def pendigits_overlap_report(fit_x: np.ndarray, eval_x: np.ndarray) -> dict:
    """Exact duplicate check between the fitting part and the evaluation part, and within each.

    pendigits.tra and pendigits.tes are distinct files, but "distinct file" is not "disjoint
    instances"; v02 section 4 refuses to take that on the literature's word for optdigits, so the
    same integer-equality check is run here.
    """
    fk, ek = _row_keys(fit_x), _row_keys(eval_x)
    hit = np.isin(ek, fk)
    fv, fc = np.unique(fk, return_counts=True)
    ev, ec = np.unique(ek, return_counts=True)
    return {
        "criterion": "exact equality of the 16 integer pen coordinates (byte-level row match)",
        "n_fit_rows": int(len(fk)), "n_eval_rows": int(len(ek)),
        "n_eval_rows_matching_fit": int(hit.sum()),
        "matching_eval_rows": np.flatnonzero(hit).tolist(),
        "within_fit_repeated_vectors": int((fc > 1).sum()),
        "within_eval_repeated_vectors": int((ec > 1).sum()),
        "removal_rule": "every evaluation row matching any fitting row is removed and the count is "
                        "reported",
        "independence_condition_met": bool(hit.sum() == 0),
    }


def prepare_pendigits_pools(classes=(3, 5, 8, 9), download: bool = True) -> dict:
    """Mirror pendigits, restrict both parts to `classes`, check the overlap, return both pools.

    The fitting pool is `pendigits.tra` (writers 1-30) and the evaluation pool is `pendigits.tes`
    (the other 14 writers), so the fixed evaluation split of the pendigits cell is writer-independent
    by the source's own construction -- the sentence is quoted from `pendigits.names` and checked to
    be present there, not paraphrased.  Any evaluation row whose 16 integer coordinates coincide
    exactly with a fitting row is removed and counted, because "different file" is not "disjoint
    instances" (the check `p1_e1_data.duplicate_report` performs for optdigits).
    """
    mirror = ensure_pendigits(download=download)
    names_text = (pendigits_dir() / "pendigits.names").read_text(encoding="utf-8",
                                                                 errors="replace")
    cls = np.asarray(sorted(classes))
    parts = {}
    for part in ("tra", "tes"):
        d = read_pendigits(part)
        keep = np.isin(d["y_raw"], cls)
        parts[part] = {"x_int": d["x_int"][keep], "y_raw": d["y_raw"][keep],
                       "orig_index": d["row_index"][keep], "n_total": d["n"],
                       "n_in_classes": int(keep.sum()), "source_name": d["source_name"]}

    ov = pendigits_overlap_report(parts["tra"]["x_int"], parts["tes"]["x_int"])
    drop = np.zeros(parts["tes"]["n_in_classes"], dtype=bool)
    drop[np.asarray(ov["matching_eval_rows"], dtype=int)] = True
    ex = parts["tes"]["x_int"][~drop]
    ey_raw = parts["tes"]["y_raw"][~drop]
    ei = parts["tes"]["orig_index"][~drop]

    fit_pool = (parts["tra"]["x_int"].astype(np.float64),
                np.searchsorted(cls, parts["tra"]["y_raw"]),
                parts["tra"]["orig_index"], SOURCE_PEN_TRA)
    eval_pool = (ex.astype(np.float64), np.searchsorted(cls, ey_raw), ei, SOURCE_PEN_TES)

    def counts(y_raw):
        v, c = np.unique(y_raw, return_counts=True)
        return {str(int(a)): int(b) for a, b in zip(v, c)}

    return {
        "classes": cls.tolist(),
        "mirror": mirror,
        "uci_description": {
            "writer_separation_sentence": PEN_WRITER_SENTENCE,
            "writer_separation_confirmed_in_primary_description":
                PEN_WRITER_SENTENCE in " ".join(names_text.split()),
            "names_file_sha256": mirror["files"]["pendigits.names"]["sha256"],
            "feature_description": "16 integers in [0, 100]: 8 resampled (x, y) pen positions, "
                                   "i.e. sensor trajectory data rather than image pixels",
        },
        "counts": {
            "n_tra_total": parts["tra"]["n_total"],
            "n_tes_total": parts["tes"]["n_total"],
            "n_fit_in_classes": parts["tra"]["n_in_classes"],
            "n_eval_in_classes": parts["tes"]["n_in_classes"],
            "n_eval_removed_as_duplicate": int(drop.sum()),
            "n_eval_final": int(len(ey_raw)),
            "class_counts_fit": counts(parts["tra"]["y_raw"]),
            "class_counts_eval_final": counts(ey_raw),
        },
        "overlap_check": ov,
        "fit_pool": fit_pool, "eval_pool": eval_pool,
        "fingerprints": {
            SOURCE_PEN_TRA: X.dataset_fingerprint(SOURCE_PEN_TRA, fit_pool[0], fit_pool[1]),
            SOURCE_PEN_TES: X.dataset_fingerprint(SOURCE_PEN_TES, eval_pool[0], eval_pool[1]),
        },
        "usable_as_independent_evaluation": bool(ov["independence_condition_met"]),
    }


def pendigits_report_dict(prep: dict) -> dict:
    """The JSON-serialisable part of `prepare_pendigits_pools` (raw pools dropped)."""
    return {k: v for k, v in prep.items() if k not in ("fit_pool", "eval_pool")}


def digits_pool_classes(classes) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`load_digits` restricted to an arbitrary 4-class label set, with source row numbers.

    `p1_core_ext._digits_pool` hard-codes `sqa_core.CLASS_LABELS`; this is its class-parameterised
    twin.  For `classes == CLASS_LABELS` the two return identical arrays (asserted in
    `p1_e5_compat.py`), so the frozen task is unaffected by the parameterisation.
    """
    from sklearn.datasets import load_digits
    data = load_digits()
    cls = np.asarray(sorted(classes))
    keep = np.isin(data.target, cls)
    x = data.data[keep].astype(np.float64)
    y = np.searchsorted(cls, data.target[keep])
    return x, y, np.flatnonzero(keep).astype(np.int32)


# --------------------------------------------------------------------------------------
# split builders for the task cells
# --------------------------------------------------------------------------------------
def _three_way_of_pool(x, y, orig, seed: int):
    """The study's 50/25/25 rule applied to an arbitrary pool, with row numbers carried along.

    Same two `train_test_split` calls, the same fractions, the same `random_state=seed` and the same
    stratification as `sqa_core._three_way_indices`.  `sqa_core._three_way_indices` itself is never
    called with other arguments and never modified (v02 section 12.6).
    """
    x_tr, x_rest, y_tr, y_rest, i_tr, i_rest = train_test_split(
        x, y, orig, test_size=0.5, random_state=seed, stratify=y)
    x_dev, x_val, y_dev, y_val, i_dev, i_val = train_test_split(
        x_rest, y_rest, i_rest, test_size=0.5, random_state=seed, stratify=y_rest)
    return (x_tr, y_tr, i_tr), (x_dev, y_dev, i_dev), (x_val, y_val, i_val)


def build_task_split(seed: int, task: str, *, fit_pool=None, eval_pool=None,
                     n_components: int = S.N_QUBITS) -> X.SplitExt:
    """train/dev/val from `fit_pool` under the frozen 50/25/25 rule, `eval_pool` as a fixed test.

    The preprocessing chain is `p1_core_ext.fit_preprocessor`, i.e. exactly `build_split`'s chain
    (StandardScaler then PCA then per-component min-max to [0, pi] with clipping), fitted on the
    train half only and applied to dev, val and the fixed test.  The evaluation pool is common to
    every seed, which is the property the fixed-operating-point evaluation needs and which the
    cluster bootstrap then accounts for.
    """
    spec = TASKS[task]
    if fit_pool is None:
        fit_pool = digits_pool_classes(spec["classes"]) + ("sklearn.load_digits",)
    fx, fy, fi, fsrc = fit_pool
    (x_tr, y_tr, i_tr), (x_dev, y_dev, i_dev), (x_val, y_val, i_val) = \
        _three_way_of_pool(fx, fy, fi, seed)
    prep = X.fit_preprocessor(x_tr, seed, n_components)
    tf = prep["transform"]

    ids = {k: np.asarray([f"{fsrc}#{int(j)}" for j in idx])
           for k, idx in (("train", i_tr), ("dev", i_dev), ("val", i_val))}
    src_per = {k: fsrc for k in ("train", "dev", "val")}
    orig = {"train": i_tr, "dev": i_dev, "val": i_val}
    x_test = y_test = None
    meta_test = {}
    if eval_pool is not None:
        ex, ey, ei, esrc = eval_pool
        x_test, y_test = tf(ex), ey
        ids["test"] = np.asarray([f"{esrc}#{int(j)}" for j in ei])
        src_per["test"] = esrc
        orig["test"] = ei
        meta_test = {"n_test": int(len(ey)), "test_source": esrc,
                     "test_is_common_to_every_seed": True}

    return X.SplitExt(
        tf(x_tr), y_tr, tf(x_dev), y_dev, tf(x_val), y_val,
        meta={
            "task": task, "classes": list(spec["classes"]), "task_note": spec["note"],
            "dataset": fsrc,
            "split_protocol": "3way_plus_external" if eval_pool is not None else "3way_50_25_25",
            "n_train": int(len(y_tr)), "n_dev": int(len(y_dev)), "n_val": int(len(y_val)),
            "n_components": int(n_components),
            "pca_explained_variance_ratio_sum": float(prep["pca"].explained_variance_ratio_.sum()),
            "encoding_range_rad": [0.0, math.pi],
            "split_fractions": {"train": 0.5, "dev": 0.25, "val": 0.25},
            "selection_rule": SELECTION_RULE,
            **meta_test,
        },
        x_test=x_test, y_test=y_test, ids=ids, orig_index=orig,
        source_per_split=src_per, preproc=prep)


def build_raw_split(seed: int, *, fit_pool, eval_pool=None) -> dict:
    """The raw-feature reference arm: StandardScaler only, no PCA, no angle encoding.

    `sqa_core.build_split_rawpixel` is the 64-pixel version of this for the frozen digits task; for
    pendigits the raw features are the 16 pen coordinates, so the arm's name is kept
    (`logreg_raw64`, the key `p1_core_ext.fit_classical_states` writes) while
    `raw_feature_description` says what "raw" means in this cell.  The same estimator and the same
    train-only fit as `sqa_core.fit_logreg`.
    """
    from sklearn.preprocessing import StandardScaler
    fx, fy, fi, _ = fit_pool
    (x_tr, y_tr, _), (x_dev, y_dev, _), (x_val, y_val, _) = _three_way_of_pool(fx, fy, fi, seed)
    sc = StandardScaler().fit(x_tr)
    out = {"split": S.Split(sc.transform(x_tr), y_tr, sc.transform(x_dev), y_dev,
                            sc.transform(x_val), y_val,
                            meta={"features": "raw features, StandardScaler only",
                                  "n_features": int(x_tr.shape[1])}),
           "raw_feature_description": f"{int(x_tr.shape[1])} raw input features, StandardScaler "
                                      f"fitted on the train half only",
           "x_test": None}
    if eval_pool is not None:
        out["x_test"] = sc.transform(np.asarray(eval_pool[0], dtype=np.float64))
    return out


# --------------------------------------------------------------------------------------
# selection / evaluation separation bookkeeping (v02 section 8)
# --------------------------------------------------------------------------------------
def common_selection_holdout(x, y, orig, frac: float = 0.2, seed: int = 20_260_000):
    """Carve a selection-only holdout out of a pool BEFORE any per-seed split is drawn.

    This is the fallback rule of v02 section 8 (secondary): if a difficulty axis is genuinely
    needed, the instances used to measure difficulty must be common to every seed and must never
    enter any cell's training, thresholding or evaluation.  One fixed `random_state` is used for
    every seed on purpose -- a per-seed holdout would put selection instances into another seed's
    evaluation split, which is the leak the primary rule exists to avoid.

    Returned as (selection_pool, remaining_pool).  The E5 cells below use the primary rule and do
    not call this; `selection_provenance` records that the holdout was not consumed.
    """
    x_sel, x_rest, y_sel, y_rest, i_sel, i_rest = train_test_split(
        x, y, orig, test_size=1.0 - frac, random_state=seed, stratify=y)
    return (x_sel, y_sel, i_sel), (x_rest, y_rest, i_rest)


def export_task_split_indices(split: X.SplitExt, seed: int, task: str, path) -> dict:
    """Combined per-split instance identifiers for a task cell.

    `p1_core_ext.export_split_indices` hard-codes `sqa_core.CLASS_LABELS` and hashes the digits pool,
    which would mislabel a pendigits cell.  That function is part of the frozen E0 contract and is
    not modified; this is its task-aware twin, with the same JSON keys so a reader of either file
    sees the same schema.
    """
    import json as _json
    import sklearn
    cls = list(TASKS[task]["classes"])
    body = {
        "protocol": split.meta["split_protocol"], "seed": int(seed),
        "task": task, "classes": cls,
        "class_mapping": {str(c): i for i, c in enumerate(sorted(cls))},
        "class_mapping_rule": "np.searchsorted(sorted(classes), raw_label)",
        "sklearn_version": sklearn.__version__,
        "source_per_split": split.source_per_split,
        "n_per_split": {k: int(len(v)) for k, v in split.ids.items()},
    }
    for k in ("train", "dev", "val", "test"):
        if k in split.ids:
            body[k] = split.ids[k].tolist()
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(_json.dumps(body, indent=2, ensure_ascii=False), encoding="utf-8")
    return {"path": X.rel(p), "sha256": X.sha256_file(p)}


def selection_provenance(tasks_used) -> dict:
    """Which rule picked the task combinations, and what it cost in evaluation data (nothing)."""
    return {
        "rule_applied": "primary (fixed pre-specification)",
        "rule_text": SELECTION_RULE,
        "tasks": {t: {"classes": list(TASKS[t]["classes"]), "pool": TASKS[t]["pool"],
                      "note": TASKS[t]["note"]} for t in tasks_used},
        "n_instances_consumed_for_selection": 0,
        "common_selection_holdout_used": False,
        "common_selection_holdout_available": "p1_e5_task_circuit.common_selection_holdout "
                                              "(secondary rule, fixed random_state shared by every "
                                              "seed); not consumed by this run",
        "deleted_v01_rule": "selecting the combination on seed 0's train split is NOT used: a "
                            "different seed places those instances in dev or test, so the choice "
                            "would leak into evaluation data",
        "difficulty_rule": DIFFICULTY_RULE,
    }
