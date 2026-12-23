"""Core library for the Selective Quantum Advantage (SQA) study, ICOIN 2027 QML workshop.

Implements, on top of a variational quantum classifier (VQC):
  * the judgment layer   -- a quantum circuit that emits a probability distribution over classes;
  * the control layer    -- deterministic classical gate policies (thresholds) applied to signals
                            derived from that distribution;
  * fair classical baselines that see exactly the same features and the same splits.

Methodology constraints enforced here (sources: AIMLAB paper_writing_rules.md 5.9 and
publications/ICOIN_2027_(unkwnon)/Report/appendix_A_jev_core_concept.md sections 7.1, 7.4, 8.1-8.5, 10.4, 10.10):
  * train / dev / val three-way split.  Gate thresholds are chosen on dev ONLY and reported on val ONLY.
  * every abstention signal for a given instance is extracted from ONE shot record (one execution),
    so that cross-signal comparisons are not polluted by sampling differences (appendix A 8.2).
  * multi-seed reporting (mean, std, min, max).
  * zero-error regions are reported with a Wilson 95% lower bound / rule-of-three, never as "0% error".
  * every result record carries seed, git commit and library versions.

No proprietary JEV API is called anywhere in this project.  The only external asset reused is the
open re-implementation of the JEV Choice read-out in
C:/AIMLAB/projects/QuantumJevAdapt/quantumjevadapt/jev.py (read-only import, see run_posthoc_llm.py).
"""
from __future__ import annotations

import json
import math
import platform
import subprocess
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path

import numpy as np
import pennylane as qml
import torch
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
N_QUBITS = 8
READOUT_WIRES = [0, 1]
N_CLASSES = 4
CLASS_LABELS = (3, 5, 8, 9)


# --------------------------------------------------------------------------------------
# provenance
# --------------------------------------------------------------------------------------
def provenance() -> dict:
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(ROOT), capture_output=True,
                                text=True, timeout=30).stdout.strip()
    except Exception:
        commit = "unavailable"
    try:
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=str(ROOT), capture_output=True,
                               text=True, timeout=60).stdout.strip()
        dirty_files = len([l for l in dirty.splitlines() if l.strip()])
    except Exception:
        dirty_files = -1
    # the project directory itself is untracked, so the commit hash alone does not describe the run;
    # hash the experiment sources that actually produced the numbers
    import hashlib
    h = hashlib.sha256()
    for f in sorted((ROOT / "scripts").rglob("*.py")):
        h.update(f.relative_to(ROOT).as_posix().encode())
        h.update(f.read_bytes())
    import sklearn
    import scipy
    return {
        "git_commit": commit,
        "git_working_tree_dirty_files": dirty_files,
        "git_commit_describes_run": False,
        "scripts_sha256": h.hexdigest(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "pennylane": qml.__version__,
        "torch": torch.__version__,
        "numpy": np.__version__,
        "sklearn": sklearn.__version__,
        "scipy": scipy.__version__,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


# --------------------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------------------
@dataclass
class Split:
    x_tr: np.ndarray
    y_tr: np.ndarray
    x_dev: np.ndarray
    y_dev: np.ndarray
    x_val: np.ndarray
    y_val: np.ndarray
    meta: dict = field(default_factory=dict)


def _three_way_indices(seed: int):
    """The one and only split rule of this study, factored out so that alternative feature
    pipelines (e.g. the raw-pixel baseline) land on exactly the same train/dev/val instances."""
    data = load_digits()
    keep = np.isin(data.target, CLASS_LABELS)
    x = data.data[keep].astype(np.float64)
    y = np.searchsorted(np.asarray(CLASS_LABELS), data.target[keep])
    x_tr, x_rest, y_tr, y_rest = train_test_split(x, y, test_size=0.5, random_state=seed, stratify=y)
    x_dev, x_val, y_dev, y_val = train_test_split(x_rest, y_rest, test_size=0.5, random_state=seed,
                                                  stratify=y_rest)
    return (x_tr, y_tr), (x_dev, y_dev), (x_val, y_val)


def build_split(seed: int, n_components: int = N_QUBITS) -> Split:
    """load_digits restricted to the four mutually confusable classes 3/5/8/9.

    Offline, deterministic, 8x8 grey-scale images.  Reduced to `n_components` principal
    components so that one component maps onto one qubit rotation angle.  The scaler and the
    PCA are fitted on the training half only; dev and val are transformed, never fitted.
    """
    (x_tr, y_tr), (x_dev, y_dev), (x_val, y_val) = _three_way_indices(seed)

    scaler = StandardScaler().fit(x_tr)
    pca = PCA(n_components=n_components, random_state=seed).fit(scaler.transform(x_tr))

    def feat(a):
        return pca.transform(scaler.transform(a))

    f_tr, f_dev, f_val = feat(x_tr), feat(x_dev), feat(x_val)
    lo, hi = f_tr.min(axis=0), f_tr.max(axis=0)
    span = np.where(hi - lo < 1e-9, 1.0, hi - lo)

    def ang(a):  # angle encoding range [0, pi]
        return np.clip((a - lo) / span, 0.0, 1.0) * np.pi

    return Split(
        ang(f_tr), y_tr, ang(f_dev), y_dev, ang(f_val), y_val,
        meta={
            "dataset": "sklearn.datasets.load_digits",
            "classes": list(CLASS_LABELS),
            "n_train": int(len(y_tr)), "n_dev": int(len(y_dev)), "n_val": int(len(y_val)),
            "n_components": n_components,
            "pca_explained_variance_ratio_sum": float(pca.explained_variance_ratio_.sum()),
            "encoding_range_rad": [0.0, math.pi],
            "split_fractions": {"train": 0.5, "dev": 0.25, "val": 0.25},
        },
    )


def build_split_rawpixel(seed: int) -> Split:
    """Same instances as `build_split(seed)`, but the raw 64 pixels with StandardScaler only.

    Added after an independent review objected that every classical arm was confined to the
    8 principal components the quantum circuit needs (PCA retains ~0.57 of the variance), which
    weakens the classical side rather than merely matching its information.  This split feeds the
    `logreg_raw64` reference arm; no angle encoding is applied because no circuit consumes it.
    The scaler is fitted on train only, exactly as in `build_split`.
    """
    (x_tr, y_tr), (x_dev, y_dev), (x_val, y_val) = _three_way_indices(seed)
    scaler = StandardScaler().fit(x_tr)
    return Split(
        scaler.transform(x_tr), y_tr, scaler.transform(x_dev), y_dev, scaler.transform(x_val), y_val,
        meta={
            "dataset": "sklearn.datasets.load_digits",
            "classes": list(CLASS_LABELS),
            "n_train": int(len(y_tr)), "n_dev": int(len(y_dev)), "n_val": int(len(y_val)),
            "features": "raw 64 pixels, StandardScaler only (no PCA, no angle encoding)",
            "n_features": int(x_tr.shape[1]),
            "split_fractions": {"train": 0.5, "dev": 0.25, "val": 0.25},
        },
    )


def fit_logreg(x_tr: np.ndarray, y_tr: np.ndarray, seed: int) -> LogisticRegression:
    """The multinomial logistic-regression arm, in one place so that every variant of it
    (PCA-8 features in `classical_baselines`, raw 64 pixels in run_rawpixel_baseline.py) is the
    identical estimator with the identical settings."""
    return LogisticRegression(max_iter=4000, random_state=seed).fit(x_tr, y_tr)


# --------------------------------------------------------------------------------------
# VQC
# --------------------------------------------------------------------------------------
def _vqc_body(x, weights, n_layers, depol=0.0):
    """Data re-uploading VQC: (AngleEmbedding -> StronglyEntanglingLayer) x n_layers."""
    for l in range(n_layers):
        qml.AngleEmbedding(x, wires=range(N_QUBITS), rotation="Y")
        qml.StronglyEntanglingLayers(weights[l: l + 1], wires=range(N_QUBITS))
        if depol > 0.0:
            for w in range(N_QUBITS):
                qml.DepolarizingChannel(depol, wires=w)


def make_qnode(n_layers: int, depol: float = 0.0, interface: str = "torch"):
    dev_name = "default.mixed" if depol > 0.0 else "default.qubit"
    dev = qml.device(dev_name, wires=N_QUBITS)

    @qml.qnode(dev, interface=interface, diff_method="backprop")
    def circuit(x, weights):
        _vqc_body(x, weights, n_layers, depol)
        return qml.probs(wires=READOUT_WIRES)

    return circuit


def weight_shape(n_layers: int):
    return (n_layers, N_QUBITS, 3)


def n_vqc_params(n_layers: int) -> int:
    return int(np.prod(weight_shape(n_layers)))


def train_vqc(split: Split, seed: int, n_layers: int = 3, steps: int = 220, lr: float = 0.08,
              verbose: bool = False):
    """Noiseless analytic training (standard practice); noise is applied at evaluation time only."""
    torch.manual_seed(seed)
    circuit = make_qnode(n_layers, 0.0)
    w = (0.1 * torch.randn(weight_shape(n_layers), dtype=torch.float64)).requires_grad_(True)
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
    # model selection on dev (allowed: dev is the tuning split)
    return best[1], {"history": history, "selected_dev_acc": best[0], "steps": steps, "lr": lr,
                     "n_layers": n_layers, "n_params": n_vqc_params(n_layers)}


def vqc_exact_probs(x: np.ndarray, w: torch.Tensor, n_layers: int, depol: float,
                    chunk: int = 48) -> np.ndarray:
    """Exact (infinite-shot) class distribution per sample under the given depolarizing level."""
    circuit = make_qnode(n_layers, depol, interface="torch")
    out = []
    with torch.no_grad():
        for i in range(0, len(x), chunk):
            xb = torch.tensor(x[i: i + chunk], dtype=torch.float64)
            p = circuit(xb, w)
            out.append(np.asarray(p.detach().cpu(), dtype=np.float64))
    p = np.concatenate(out, axis=0)
    p = np.clip(p.real if np.iscomplexobj(p) else p, 0.0, None)
    return p / p.sum(axis=1, keepdims=True)


# --------------------------------------------------------------------------------------
# measurement: one shot record per instance, all signals read off that record
# --------------------------------------------------------------------------------------
def sample_shots(p_exact: np.ndarray, shots: int, rng: np.random.Generator,
                 n_chunks: int = 4) -> dict:
    """Draw `shots` projective measurements per instance, split into n_chunks sub-runs.

    The per-instance total record is the sum of the chunks, so the aggregate distribution and
    the repeated-run consensus signal consume exactly the same shot budget (fairness).
    `shots == 0` means the analytic / infinite-shot limit.
    """
    n, k = p_exact.shape
    if shots == 0:
        return {"p_hat": p_exact.copy(), "chunks": None, "counts": None, "shots": 0}
    per = shots // n_chunks
    assert per * n_chunks == shots, "shots must be divisible by n_chunks"
    chunks = np.empty((n, n_chunks, k), dtype=np.int64)
    for i in range(n):
        chunks[i] = rng.multinomial(per, p_exact[i], size=n_chunks)
    counts = chunks.sum(axis=1)
    return {"p_hat": counts / shots, "chunks": chunks, "counts": counts, "shots": shots}


def _expval_z(p: np.ndarray, bit: int) -> np.ndarray:
    """<Z> on readout qubit `bit` from the 4-outcome distribution over wires [0, 1]."""
    # index order for qml.probs(wires=[0,1]) is |q0 q1> = 00, 01, 10, 11
    if bit == 0:
        return p[:, 0] + p[:, 1] - p[:, 2] - p[:, 3]
    return p[:, 0] - p[:, 1] + p[:, 2] - p[:, 3]


def process_signals(record: dict, rng: np.random.Generator, n_boot: int = 200) -> dict:
    """Signals that are by-products of the judgment itself (appendix A 8.2, 10.4)."""
    p = record["p_hat"]
    srt = np.sort(p, axis=1)[:, ::-1]
    conf = srt[:, 0]
    margin = srt[:, 0] - srt[:, 1]
    with np.errstate(divide="ignore", invalid="ignore"):
        ent = -np.sum(np.where(p > 0, p * np.log(np.maximum(p, 1e-300)), 0.0), axis=1)
    neg_ent = 1.0 - ent / math.log(p.shape[1])
    var_z = (1.0 - _expval_z(p, 0) ** 2) + (1.0 - _expval_z(p, 1) ** 2)
    sig = {"margin": margin, "confidence": conf, "neg_entropy": neg_ent, "neg_var_Z": -var_z}

    if record["counts"] is not None:
        counts, shots = record["counts"], record["shots"]
        argmax0 = p.argmax(axis=1)
        agree = np.zeros(len(p))
        for i in range(len(p)):
            b = rng.multinomial(shots, counts[i] / shots, size=n_boot)
            agree[i] = float(np.mean(b.argmax(axis=1) == argmax0[i]))
        sig["boot_stability"] = agree
    return sig


def posthoc_quantum_signals(record: dict) -> dict:
    """Signals obtained by evaluating the judgment after the fact, using the same shot record."""
    out = {}
    if record["chunks"] is not None:
        ch = record["chunks"]                      # (n, R, K)
        votes = ch.argmax(axis=2)                  # (n, R)
        n, R = votes.shape
        cons = np.zeros(n)
        for i in range(n):
            cnt = np.bincount(votes[i], minlength=ch.shape[2])
            cons[i] = cnt.max() / R
        out["repeat_consensus"] = cons
    return out


# --------------------------------------------------------------------------------------
# classical baselines (same features, same splits, same seeds)
# --------------------------------------------------------------------------------------
class MLP(torch.nn.Module):
    def __init__(self, d_in, hidden, d_out):
        super().__init__()
        self.f = torch.nn.Sequential(torch.nn.Linear(d_in, hidden), torch.nn.Tanh(),
                                     torch.nn.Linear(hidden, d_out))

    def forward(self, x):
        return self.f(x)


def classical_baselines(split: Split, seed: int, vqc_params: int) -> dict:
    """Three classical arms, all on the identical angle-encoded PCA features.

    * `centroid`   : nearest class centroid.  The "no-training" reference that appendix A 7.1
                     insists must never be dropped.
    * `logreg`     : multinomial logistic regression -- the strong, well-calibrated standard arm.
    * `mlp_matched`: capacity-matched MLP, parameter count within 10% of the VQC, trained with the
                     same optimiser family and the same number of steps as the VQC (equal tuning effort).
    """
    res = {}
    x_tr, y_tr = split.x_tr, split.y_tr

    # nearest centroid
    cents = np.stack([x_tr[y_tr == c].mean(axis=0) for c in range(N_CLASSES)])

    def cent_probs(x):
        d = ((x[:, None, :] - cents[None]) ** 2).sum(axis=2)
        z = -d / max(d.std(), 1e-9)
        z = z - z.max(axis=1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True)

    res["centroid"] = {"dev": cent_probs(split.x_dev), "val": cent_probs(split.x_val),
                       "n_params": int(cents.size)}

    lr = fit_logreg(x_tr, y_tr, seed)
    res["logreg"] = {"dev": lr.predict_proba(split.x_dev), "val": lr.predict_proba(split.x_val),
                     "n_params": int(lr.coef_.size + lr.intercept_.size)}

    hidden = max(1, round((vqc_params - N_CLASSES) / (split.x_tr.shape[1] + 1 + N_CLASSES)))
    torch.manual_seed(seed)
    net = MLP(x_tr.shape[1], hidden, N_CLASSES).double()
    npar = sum(p.numel() for p in net.parameters())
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
    with torch.no_grad():
        res["mlp_matched"] = {
            "dev": torch.softmax(net(xd), 1).numpy(),
            "val": torch.softmax(net(torch.tensor(split.x_val)), 1).numpy(),
            "n_params": int(npar), "hidden": int(hidden)}
    return res


# --------------------------------------------------------------------------------------
# metrics
# --------------------------------------------------------------------------------------
def wilson_lower(k: int, n: int, z: float = 1.959963985) -> float:
    """95% Wilson score lower bound on a success proportion."""
    if n == 0:
        return float("nan")
    ph = k / n
    d = 1 + z * z / n
    c = ph + z * z / (2 * n)
    m = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n))
    return max(0.0, (c - m) / d)


def rule_of_three(n: int) -> float:
    return 3.0 / n if n > 0 else float("nan")


def auroc(scores: np.ndarray, correct: np.ndarray) -> float:
    """AUROC of the signal for discriminating correct from incorrect decisions (scale free)."""
    pos, neg = scores[correct], scores[~correct]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order = np.argsort(np.concatenate([pos, neg]), kind="mergesort")
    ranks = np.empty(len(order), dtype=np.float64)
    s = np.concatenate([pos, neg])[order]
    r = np.arange(1, len(s) + 1, dtype=np.float64)
    i = 0
    while i < len(s):                              # average ranks within ties
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        r[i:j + 1] = (i + 1 + j + 1) / 2.0
        i = j + 1
    ranks[order] = r
    rp = ranks[:len(pos)].sum()
    return float((rp - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg)))


def separation(scores: np.ndarray, correct: np.ndarray) -> float:
    """JEV's `separation`: mean(signal | correct) - mean(signal | incorrect) (appendix A 8.2)."""
    if correct.all() or (~correct).all():
        return float("nan")
    return float(scores[correct].mean() - scores[~correct].mean())


def ece(probs: np.ndarray, y: np.ndarray, n_bins: int = 15) -> float:
    conf = probs.max(axis=1)
    corr = probs.argmax(axis=1) == y
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    e = 0.0
    for b in range(n_bins):
        m = (conf > edges[b]) & (conf <= edges[b + 1]) if b else (conf >= edges[0]) & (conf <= edges[1])
        if m.sum() == 0:
            continue
        e += m.mean() * abs(corr[m].mean() - conf[m].mean())
    return float(e)


def brier(probs: np.ndarray, y: np.ndarray) -> float:
    oh = np.zeros_like(probs)
    oh[np.arange(len(y)), y] = 1.0
    return float(((probs - oh) ** 2).sum(axis=1).mean())


def reliability_bins(probs: np.ndarray, y: np.ndarray, n_bins: int = 10) -> list:
    conf = probs.max(axis=1)
    corr = (probs.argmax(axis=1) == y).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    rows = []
    for b in range(n_bins):
        m = (conf > edges[b]) & (conf <= edges[b + 1]) if b else (conf >= edges[0]) & (conf <= edges[1])
        rows.append({"lo": float(edges[b]), "hi": float(edges[b + 1]), "n": int(m.sum()),
                     "mean_conf": float(conf[m].mean()) if m.sum() else None,
                     "acc": float(corr[m].mean()) if m.sum() else None})
    return rows


# --------------------------------------------------------------------------------------
# risk-coverage with dev-chosen thresholds
# --------------------------------------------------------------------------------------
COVERAGE_GRID = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)


def threshold_for_coverage(dev_scores: np.ndarray, target: float) -> float:
    """Largest threshold whose dev coverage is at least `target` (chosen on dev only)."""
    if target >= 1.0:
        return float(-np.inf)
    return float(np.quantile(dev_scores, 1.0 - target, method="lower"))


def risk_coverage(dev_scores: np.ndarray, val_scores: np.ndarray, val_correct: np.ndarray,
                  grid=COVERAGE_GRID) -> list:
    rows = []
    for c in grid:
        t = threshold_for_coverage(dev_scores, c)
        m = val_scores >= t
        n = int(m.sum())
        k = int(val_correct[m].sum())
        rows.append({
            "target_coverage": c,
            "threshold": None if math.isinf(t) else t,
            "val_coverage": n / len(val_scores),
            "n_selected": n, "n_correct": k,
            "selective_accuracy": (k / n) if n else float("nan"),
            "wilson_lower_95": wilson_lower(k, n),
            "rule_of_three_upper_error": rule_of_three(n) if n and k == n else None,
        })
    return rows


def break_even_coverage(rc_rows: list, classical_full_acc: float) -> dict:
    """Largest coverage at which the quantum selective accuracy still reaches the classical
    full-coverage accuracy -- the 'coverage price' of using the quantum classifier."""
    ok = [r for r in rc_rows if r["n_selected"] > 0 and r["selective_accuracy"] >= classical_full_acc]
    if not ok:
        return {"c_star": 0.0, "achieved": False, "monotonicity_violations": 0}
    best = max(ok, key=lambda r: r["val_coverage"])
    # the "coverage price" reading only holds if the criterion is met at every tighter coverage too
    viol = sum(1 for r in rc_rows if r["n_selected"] > 0
               and r["val_coverage"] <= best["val_coverage"]
               and r["selective_accuracy"] < classical_full_acc)
    return {"c_star": best["val_coverage"], "achieved": True,
            "monotonicity_violations": int(viol),
            "selective_accuracy_at_c_star": best["selective_accuracy"],
            "wilson_lower_95_at_c_star": best["wilson_lower_95"],
            "target_coverage": best["target_coverage"]}


def dump(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)

    def enc(o):
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, Path):
            return str(o)
        raise TypeError(type(o))

    path.write_text(json.dumps(obj, indent=2, default=enc), encoding="utf-8")
    return path
