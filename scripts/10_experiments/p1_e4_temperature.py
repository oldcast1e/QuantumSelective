"""E4. temperature scaling 전후 동일 프로토콜 비교.

Design source: docs/03_protocols/02_P1P2_보강실험_설계_v02.md section 7 (E4), with the audit item 5 revisions.

What this script answers
------------------------
The manuscript (`docs/02_evidence/00_결과분석.md` 4.3, 4.5) argued that temperature scaling cannot move the
risk-coverage curve "because a monotone transform preserves the ranking".  That reason is wrong:
what a per-sample monotone transform preserves is the ordering of classes *within* one sample and
its argmax, not the ordering of max-probabilities *across* samples -- and `margin`, a difference of
two order statistics, is even easier to reorder.  E4 therefore does not try to re-establish the
wrong reason; it measures how much the ranking actually moves in this data and what that does to
the gate.

Three calibration stages are kept apart so that the clipping effect and the temperature effect are
never read off the same subtraction (v02 section 7, audit item 5):

    B0  the raw measured histogram, exactly as the stored results use it
    B1  zero-probability clipping + renormalisation only, T = 1
    B2  clipping + renormalisation + T = T* fitted on development by NLL minimisation

    temperature effect = B2 - B1          clipping effect = B1 - B0

Three threshold regimes are kept apart as well:

    (i)   dev_requantile   thresholds re-chosen on the transformed development scores.  The
                           achieved coverage on the evaluation split is NOT guaranteed to stay
                           put -- a dev quantile need not cut the same fraction of the evaluation
                           distribution -- so target and achieved coverage are always printed
                           together and any coverage drift is treated as a confound of the risk
                           comparison, never as "the ranking effect in isolation".
    (ii)  fixed_threshold  the pre-transform numeric threshold is reused.  The score scale moves,
                           so the achieved coverage itself moves; the drift is the reported number.
    (iii) equal_accept_k   exactly k instances are accepted before and after, k taken from B0's
                           regime-(i) acceptance count.  Coverage is identical by construction and
                           the only remaining difference is *which* instances were accepted, so
                           this is the one regime in which a ranking effect is read in isolation.
                           Ties are broken by ascending `instance_id` -- never by the label, which
                           would let the acceptance set be chosen favourably.

Everything on the evaluation split (AURC, E-AURC, c*) is pre-specified technical analysis.  No
operating point, threshold or temperature is selected from it: the operating points stay as E1
froze them on development and T* is fitted on development alone.

Reads E0's instance dumps (`p_exact`, `counts`); runs no quantum circuit.  Writes only new files
(`results/p1_e4_*.json`) and imports `sqa_core` / `p1_core_ext` read-only.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import kendalltau, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sqa_core as S          # noqa: E402  (read-only reuse)
import p1_core_ext as X       # noqa: E402  (read-only reuse)

# --------------------------------------------------------------------------------------
# pre-registered constants.  v02 section 7 procedure 1: these are fixed before the numbers are
# looked at, because epsilon moves NLL directly and the grid edge is a reportable event.
# --------------------------------------------------------------------------------------
EPS_RULE = ("shots>0: eps = 1/(2*shots) (a zero count read as 'below one count'); "
            "shots==0 (analytic): eps = 1e-12, the clamp of the training loss")
EPS_ANALYTIC = 1e-12
T_GRID_LO, T_GRID_HI, T_GRID_N = 0.05, 20.0, 200
GOLDEN_TOL = 1e-7
GOLDEN_MAX_ITER = 200
TIE_BREAK_RULE = "score ties broken by ascending instance_id; the label is never consulted"
RANK_SIGNALS = ("margin", "confidence")           # the two gate scores E4 compares
METRIC_SIGNALS = ("margin", "confidence", "neg_entropy")
PRIMARY_TAG_HINT = "noiseless L=3, 1024 shots (v02 section 2.3 primary setting)"

# Statements that must not appear in any write-up built from this file, whatever the numbers say
# (v02 section 7 "목적" and the failure-mode paragraph).
FORBIDDEN_CLAIMS = [
    "'단조 변환이므로 순위가 보존된다' -- false: a per-sample monotone transform preserves the "
    "within-sample class order and the argmax, not the across-sample order of max-probabilities.",
    "'순위 변화만 분리한다' for regime (i) -- a re-chosen dev quantile does not guarantee the same "
    "achieved coverage on the evaluation split, so the risk difference is confounded by coverage.",
    "'게이트 품질이 실질적으로 같다' / 'the two gates are operationally interchangeable' -- a small "
    "AUROC point change plus a high Jaccard supports only 'the observed change is small'.",
]


# --------------------------------------------------------------------------------------
# calibration primitives (new code: nothing of this kind existed in the repository)
# --------------------------------------------------------------------------------------
def nll(probs: np.ndarray, y: np.ndarray) -> float:
    """Mean negative log-likelihood of the true class, with no hidden clamp.

    A raw histogram can assign exactly zero to the true class, and then the NLL is genuinely
    +inf.  That is the quantity B0 has and the reason B1 exists; it is reported as inf rather
    than quietly clamped.  `nll_eps_clamped` in `stage_metrics` carries the clamped value as a
    diagnostic so the magnitude is still readable.
    """
    p = np.asarray(probs, dtype=np.float64)[np.arange(len(y)), np.asarray(y, dtype=int)]
    if np.any(p <= 0.0):
        return float("inf")
    return float(-np.mean(np.log(p)))


def nll_clamped(probs: np.ndarray, y: np.ndarray, eps: float) -> float:
    p = np.asarray(probs, dtype=np.float64)[np.arange(len(y)), np.asarray(y, dtype=int)]
    return float(-np.mean(np.log(np.maximum(p, eps))))


def clip_renormalise(p_hat: np.ndarray, eps: float) -> np.ndarray:
    """Stage B1: raise every entry to at least `eps`, then renormalise."""
    q = np.maximum(np.asarray(p_hat, dtype=np.float64), eps)
    return q / q.sum(axis=1, keepdims=True)


def pseudo_logits(p_hat: np.ndarray, eps: float) -> np.ndarray:
    """z = log(max(p_hat, eps)).  The measurement gives a histogram, not logits (v02 section 7)."""
    return np.log(np.maximum(np.asarray(p_hat, dtype=np.float64), eps))


def temper(p_hat: np.ndarray, eps: float, T: float) -> np.ndarray:
    """softmax(z / T) with z = log(max(p_hat, eps)); identical to p^(1/T) / sum p^(1/T)."""
    z = pseudo_logits(p_hat, eps) / float(T)
    z -= z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def power_form(p_hat: np.ndarray, eps: float, T: float) -> np.ndarray:
    """The reviewer's power form, kept only to check that the two parameterisations agree."""
    q = np.maximum(np.asarray(p_hat, dtype=np.float64), eps) ** (1.0 / float(T))
    return q / q.sum(axis=1, keepdims=True)


def fit_temperature(p_hat_dev: np.ndarray, y_dev: np.ndarray, eps: float) -> dict:
    """Fit T by NLL minimisation on development only (v02 section 7 procedure 2).

    A log grid of `T_GRID_N` points over [T_GRID_LO, T_GRID_HI] is swept, then the bracket around
    the grid minimum is refined by golden section.  One dimension, so this is deterministic and
    needs no optimiser state; `at_grid_edge` records the event the design asked to be reported.
    """
    grid = np.logspace(math.log10(T_GRID_LO), math.log10(T_GRID_HI), T_GRID_N)

    def obj(T: float) -> float:
        return nll(temper(p_hat_dev, eps, T), y_dev)

    vals = np.array([obj(float(t)) for t in grid])
    i = int(np.argmin(vals))
    at_edge = i in (0, len(grid) - 1)

    lo = float(grid[max(i - 1, 0)])
    hi = float(grid[min(i + 1, len(grid) - 1)])
    a, b = math.log(lo), math.log(hi)
    phi = (math.sqrt(5.0) - 1.0) / 2.0
    c, d = b - phi * (b - a), a + phi * (b - a)
    fc, fd = obj(math.exp(c)), obj(math.exp(d))
    it = 0
    while abs(b - a) > GOLDEN_TOL and it < GOLDEN_MAX_ITER:
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - phi * (b - a)
            fc = obj(math.exp(c))
        else:
            a, c, fc = c, d, fd
            d = a + phi * (b - a)
            fd = obj(math.exp(d))
        it += 1
    t_star = math.exp((a + b) / 2.0)
    # the grid point is kept as the fallback: if refinement somehow landed higher, use the grid
    if obj(t_star) > vals[i]:
        t_star = float(grid[i])

    return {
        "T_star": float(t_star),
        "nll_dev_at_T_star": obj(float(t_star)),
        "nll_dev_at_T_1": obj(1.0),
        "grid": {"lo": T_GRID_LO, "hi": T_GRID_HI, "n_points": T_GRID_N, "spacing": "log"},
        "grid_argmin_T": float(grid[i]),
        "grid_argmin_nll": float(vals[i]),
        "at_grid_edge": bool(at_edge),
        "refinement": {"method": "golden section on log T", "iterations": int(it),
                       "bracket": [lo, hi], "tol_log_T": GOLDEN_TOL},
        "direction_prediction": ("pre-registered: the setting is strongly under-confident, so "
                                 "T* < 1 (a sharper distribution) was predicted"),
        "prediction_held": bool(t_star < 1.0),
        "fitted_on": "development split only; validation/test labels were not used",
    }


# --------------------------------------------------------------------------------------
# signals and per-stage metrics
# --------------------------------------------------------------------------------------
def signals_from_probs(p: np.ndarray) -> dict:
    """`margin`, `confidence`, `neg_entropy` with the formulas of `sqa_core.process_signals`."""
    p = np.asarray(p, dtype=np.float64)
    srt = np.sort(p, axis=1)[:, ::-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        ent = -np.sum(np.where(p > 0, p * np.log(np.maximum(p, 1e-300)), 0.0), axis=1)
    return {"margin": srt[:, 0] - srt[:, 1],
            "confidence": srt[:, 0],
            "neg_entropy": 1.0 - ent / math.log(p.shape[1])}


def stage_metrics(p: np.ndarray, y: np.ndarray, correct: np.ndarray, eps: float) -> dict:
    """Calibration and gate-discrimination metrics of one stage, one split, one protocol."""
    sig = signals_from_probs(p)
    out = {
        "ece_15bin": S.ece(p, y, n_bins=15),
        "brier": S.brier(p, y),
        "nll": nll(p, y),
        "nll_eps_clamped": nll_clamped(p, y, eps),
        "n_zero_prob_on_true_class": int(np.sum(p[np.arange(len(y)), y] <= 0.0)),
        "mean_confidence": float(p.max(axis=1).mean()),
        "accuracy": float((p.argmax(axis=1) == y).mean()),
        "reliability_10bin": S.reliability_bins(p, y, n_bins=10),
        "auroc": {k: S.auroc(sig[k], correct) for k in METRIC_SIGNALS},
    }
    return out


# --------------------------------------------------------------------------------------
# threshold regimes
# --------------------------------------------------------------------------------------
def _risk_row(accept: np.ndarray, correct: np.ndarray) -> dict:
    n = int(accept.sum())
    k = int(correct[accept].sum())
    return {"n_selected": n, "n_correct": k,
            "achieved_coverage": n / len(accept),
            "selective_risk": (1.0 - k / n) if n else float("nan"),
            "selective_accuracy": (k / n) if n else float("nan"),
            "wilson_lower_95": S.wilson_lower(k, n)}


def _top_k_mask(scores: np.ndarray, instance_id: np.ndarray, k: int) -> np.ndarray:
    """Accept exactly the top `k` scores, ties broken by ascending `instance_id`.

    `np.lexsort` applies the last key first, so this sorts by descending score and, within equal
    scores, by ascending identifier rank.  The label is never consulted (v02 section 7 item 3).
    """
    idrank = np.argsort(np.argsort(np.asarray(instance_id).astype(str), kind="mergesort"))
    order = np.lexsort((idrank, -np.asarray(scores, dtype=np.float64)))
    m = np.zeros(len(scores), dtype=bool)
    m[order[:int(k)]] = True
    return m


def jaccard(a: np.ndarray, b: np.ndarray) -> float:
    u = int((a | b).sum())
    return float((a & b).sum() / u) if u else float("nan")


def op_point_rows(stage: str, signal: str, op_name: str, target: float,
                  dev_scores: np.ndarray, eval_scores: np.ndarray, correct: np.ndarray,
                  instance_id: np.ndarray,
                  base_dev_scores: np.ndarray, base_eval_scores: np.ndarray,
                  base_k: int, base_accept_i: np.ndarray) -> list:
    """The three regimes for one (stage, signal, operating point)."""
    rows = []

    # (i) thresholds re-chosen on the transformed development scores
    t_i = S.threshold_for_coverage(dev_scores, target)
    acc_i = eval_scores >= t_i
    base_t_i = S.threshold_for_coverage(base_dev_scores, target)
    base_acc_i = base_eval_scores >= base_t_i
    rows.append({
        "stage": stage, "signal": signal, "op_point": op_name, "regime": "i_dev_requantile",
        "target_coverage": float(target),
        "threshold": None if math.isinf(t_i) else float(t_i),
        **_risk_row(acc_i, correct),
        "coverage_drift_vs_B0": float(acc_i.mean() - base_acc_i.mean()),
        "accept_count_diff_vs_B0": int(acc_i.sum() - base_acc_i.sum()),
        "jaccard_vs_B0": jaccard(acc_i, base_acc_i),
        "reading_note": "achieved coverage is printed next to the target because a re-chosen dev "
                        "quantile need not cut the same fraction of the evaluation split; any "
                        "coverage drift confounds the risk comparison",
    })

    # (ii) the pre-transform numeric threshold reused on the new score scale
    acc_ii = eval_scores >= base_t_i
    rows.append({
        "stage": stage, "signal": signal, "op_point": op_name, "regime": "ii_fixed_threshold",
        "target_coverage": float(target),
        "threshold": None if math.isinf(base_t_i) else float(base_t_i),
        **_risk_row(acc_ii, correct),
        "coverage_drift_vs_B0": float(acc_ii.mean() - base_acc_i.mean()),
        "accept_count_diff_vs_B0": int(acc_ii.sum() - base_acc_i.sum()),
        "jaccard_vs_B0": jaccard(acc_ii, base_acc_i),
        "reading_note": "the score scale moves under the transform, so the achieved coverage "
                        "itself moves; the drift is the number of interest here",
    })

    # (iii) exactly the same number of accepted instances as B0
    acc_iii = _top_k_mask(eval_scores, instance_id, base_k)
    rows.append({
        "stage": stage, "signal": signal, "op_point": op_name, "regime": "iii_equal_accept_k",
        "target_coverage": float(target),
        "threshold": None,
        "k": int(base_k),
        **_risk_row(acc_iii, correct),
        "coverage_drift_vs_B0": 0.0,
        "accept_count_diff_vs_B0": 0,
        "jaccard_vs_B0": jaccard(acc_iii, base_accept_i),
        "n_swapped_vs_B0": int((acc_iii != base_accept_i).sum() // 2),
        "tie_break_rule": TIE_BREAK_RULE,
        "reading_note": "coverage is identical by construction, so this is the only regime in "
                        "which a ranking effect is read in isolation",
    })
    return rows


# --------------------------------------------------------------------------------------
# rank-change diagnostics
# --------------------------------------------------------------------------------------
def rank_diagnostics(a: np.ndarray, b: np.ndarray, max_n_exact: int = 4000) -> dict:
    """Kendall tau / Spearman rho plus an explicit discordant-pair count.

    `a` is the transformed score, `b` the reference score.  The explicit count is what the review's
    counter-example is about -- how many pairs actually swapped -- so it is computed directly
    rather than inferred from tau, up to a size at which the n^2 matrix stops being cheap.
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    tau = kendalltau(a, b)
    rho = spearmanr(a, b)
    out = {"kendall_tau_b": float(tau.statistic), "kendall_p": float(tau.pvalue),
           "spearman_rho": float(rho.statistic), "spearman_p": float(rho.pvalue),
           "n": int(len(a))}
    n = len(a)
    if n <= max_n_exact:
        sa = np.sign(a[:, None] - a[None, :])
        sb = np.sign(b[:, None] - b[None, :])
        iu = np.triu_indices(n, 1)
        pa, pb = sa[iu], sb[iu]
        total = len(pa)
        disc = int(np.sum(pa * pb < 0))
        tied = int(np.sum((pa == 0) | (pb == 0)))
        out.update({"n_pairs": total, "n_discordant": disc,
                    "discordant_ratio": disc / total if total else float("nan"),
                    "n_pairs_with_a_tie": tied,
                    "exact_pair_count": True})
    else:
        out.update({"exact_pair_count": False,
                    "note": f"n > {max_n_exact}: tau-b reported, explicit pair count skipped"})
    return out


# --------------------------------------------------------------------------------------
# one (tag, seed, split) cell
# --------------------------------------------------------------------------------------
def analyse_split(dev_path: Path, eval_path: Path, eval_name: str, tag: str, seed: int,
                  classical_dev_acc: float, n_boot: int) -> dict:
    dev = X.load_instances(dev_path)
    ev = X.load_instances(eval_path)

    shots = int(dev["shots"]) if "shots" in dev else 0
    if int(ev["shots"]) != shots:
        raise ValueError("dev and evaluation split disagree on the shot budget")
    eps = 1.0 / (2.0 * shots) if shots > 0 else EPS_ANALYTIC

    # B0 is the histogram the stored results used; reconstruct it and prove the reconstruction
    def p_hat(d):
        if shots > 0:
            if "counts" not in d:
                raise ValueError("a shot-sampled dump without `counts` cannot be reconstructed")
            return np.asarray(d["counts"], dtype=np.float64) / shots
        return np.asarray(d["p_exact"], dtype=np.float64)

    p0_dev, p0_ev = p_hat(dev), p_hat(ev)
    names = [str(s) for s in ev["signal_names"].tolist()]
    integrity = {"eps": eps, "eps_rule": EPS_RULE, "shots": shots,
                 "correct_basis": str(ev["correct_basis"])}

    # how much room the clipping stage has at all: with K outcomes and a strongly under-confident
    # model at 1024 shots every outcome tends to get a count, and then B1 is bit-identical to B0.
    # That has to be visible as a measured fact, otherwise a zero clipping effect reads as a bug.
    for nm, arr in (("dev", p0_dev), ("eval", p0_ev)):
        integrity[f"n_zero_cells_{nm}"] = int(np.sum(arr <= 0.0))
        integrity[f"n_instances_with_a_zero_{nm}"] = int(np.sum(np.any(arr <= 0.0, axis=1)))
        integrity[f"n_cells_{nm}"] = int(arr.size)
    integrity["b1_vs_b0_max_abs_prob_diff"] = float(
        np.max(np.abs(clip_renormalise(p0_ev, eps) - p0_ev)))
    integrity["b1_identical_to_b0"] = bool(integrity["b1_vs_b0_max_abs_prob_diff"] == 0.0)
    integrity["b1_note"] = (
        "B1 can only differ from B0 where the histogram has a zero entry; if no instance has one, "
        "clipping is a no-op by construction and the clipping effect is exactly zero rather than "
        "merely small")
    for sg in RANK_SIGNALS:
        j = names.index(sg)
        rebuilt = signals_from_probs(p0_ev)[sg]
        err = float(np.max(np.abs(rebuilt - np.asarray(ev["signal_scores"])[:, j])))
        integrity[f"b0_reconstruction_max_abs_err_{sg}"] = err
        if err > 1e-12:
            raise AssertionError(
                f"B0 reconstruction does not match the stored {sg} column (max abs err {err:g}); "
                "E4 must start from exactly the histogram the stored results used")

    y_dev = np.asarray(dev["y_true"], dtype=int)
    y_ev = np.asarray(ev["y_true"], dtype=int)
    corr_ev = np.asarray(ev["correct"], dtype=bool)
    ids_ev = np.asarray(ev["instance_id"]).astype(str)

    fit = fit_temperature(p0_dev, y_dev, eps)
    t_star = fit["T_star"]

    stages_dev = {"B0": p0_dev,
                  "B1": clip_renormalise(p0_dev, eps),
                  "B2": temper(p0_dev, eps, t_star)}
    stages_ev = {"B0": p0_ev,
                 "B1": clip_renormalise(p0_ev, eps),
                 "B2": temper(p0_ev, eps, t_star)}

    # the two parameterisations of the design must agree, and clipping/tempering must not move
    # the argmax -- both are asserted rather than assumed (v02 section 7 item 4)
    integrity["power_form_max_abs_err"] = float(
        np.max(np.abs(stages_ev["B2"] - power_form(p0_ev, eps, t_star))))
    if integrity["power_form_max_abs_err"] > 1e-10:
        raise AssertionError("softmax(z/T) and p^(1/T)/sum disagree beyond 1e-10")
    y_pred_stored = np.asarray(ev["y_pred"], dtype=int)
    for st in ("B1", "B2"):
        moved = int(np.sum(stages_ev[st].argmax(axis=1) != y_pred_stored))
        integrity[f"argmax_changes_{st}_vs_stored"] = moved
        if moved:
            raise AssertionError(
                f"{st} moved the argmax on {moved} instances; clipping and a per-sample monotone "
                "transform must leave the decision (and therefore the accuracy) unchanged")

    sig_dev = {st: signals_from_probs(p) for st, p in stages_dev.items()}
    sig_ev = {st: signals_from_probs(p) for st, p in stages_ev.items()}

    metrics = {st: stage_metrics(stages_ev[st], y_ev, corr_ev, eps) for st in stages_ev}
    metrics_dev = {st: stage_metrics(stages_dev[st], y_dev,
                                     np.asarray(dev["correct"], dtype=bool), eps)
                   for st in stages_dev}

    # operating points as E1 froze them on development (targets travel in the dump)
    op_names = [str(s) for s in ev["op_point_names"].tolist()]
    op_targets = [float(t) for t in ev["op_point_targets"].tolist()]

    rows = []
    for sg in RANK_SIGNALS:
        for op_name, target in zip(op_names, op_targets):
            base_t = S.threshold_for_coverage(sig_dev["B0"][sg], target)
            base_acc = sig_ev["B0"][sg] >= base_t
            base_k = int(base_acc.sum())
            for st in ("B0", "B1", "B2"):
                rows += op_point_rows(st, sg, op_name, target,
                                      sig_dev[st][sg], sig_ev[st][sg], corr_ev, ids_ev,
                                      sig_dev["B0"][sg], sig_ev["B0"][sg], base_k, base_acc)

    # rank-change diagnostics, and the paired bootstrap of the AUROC difference
    rng = np.random.default_rng(X.BOOTSTRAP_STREAM_OFFSET + seed)
    ranks, deltas = {}, {}
    for sg in RANK_SIGNALS:
        ranks[sg] = {
            "B1_vs_B0": rank_diagnostics(sig_ev["B1"][sg], sig_ev["B0"][sg]),
            "B2_vs_B1": rank_diagnostics(sig_ev["B2"][sg], sig_ev["B1"][sg]),
            "B2_vs_B0": rank_diagnostics(sig_ev["B2"][sg], sig_ev["B0"][sg]),
        }
        deltas[sg] = {
            "B1_vs_B0": X.auroc_ci_paired(sig_ev["B1"][sg], sig_ev["B0"][sg], corr_ev,
                                          rng, n_boot=n_boot),
            "B2_vs_B1": X.auroc_ci_paired(sig_ev["B2"][sg], sig_ev["B1"][sg], corr_ev,
                                          rng, n_boot=n_boot),
            "B2_vs_B0": X.auroc_ci_paired(sig_ev["B2"][sg], sig_ev["B0"][sg], corr_ev,
                                          rng, n_boot=n_boot),
        }

    # pre-specified technical analysis on the evaluation split: AURC / E-AURC / c*
    technical = {}
    for sg in RANK_SIGNALS:
        technical[sg] = {}
        for st in ("B0", "B1", "B2"):
            full = X.risk_coverage_full(sig_dev[st][sg], sig_ev[st][sg], corr_ev)
            rc10 = S.risk_coverage(sig_dev[st][sg], sig_ev[st][sg], corr_ev)
            technical[sg][st] = {
                "aurc": X.aurc_with_range(full["coverage"], full["risk"]),
                "e_aurc": X.e_aurc(full["coverage"], full["risk"], corr_ev),
                "c_star_eval": S.break_even_coverage(rc10, classical_dev_acc),
                "usage": "pre-specified technical analysis; not used to choose an operating "
                         "point, a threshold or the temperature",
            }

    return {
        "tag": tag, "seed": seed, "eval_split": eval_name,
        "n_dev": int(len(y_dev)), "n_eval": int(len(y_ev)),
        "source": {"dev": X.rel(dev_path), "eval": X.rel(eval_path),
                   "dev_sha256": X.sha256_file(dev_path),
                   "eval_sha256": X.sha256_file(eval_path)},
        "temperature": fit,
        "integrity": integrity,
        "metrics_eval": metrics,
        "metrics_dev": metrics_dev,
        "op_point_rows": rows,
        "rank_diagnostics": ranks,
        "auroc_delta_paired_bootstrap": deltas,
        "technical_analysis_eval": technical,
        "op_points": {"names": op_names, "targets": op_targets,
                      "source": "frozen on development by E1; reused unchanged"},
    }


# --------------------------------------------------------------------------------------
# tables and the one-paragraph reading
# --------------------------------------------------------------------------------------
def build_tables(cells: list) -> dict:
    """Table 10 (stage x regime comparison) and table 11 (rank-change diagnostics)."""
    t10 = []
    for c in cells:
        prim = c["op_points"]["names"][0]
        for st in ("B0", "B1", "B2"):
            m = c["metrics_eval"][st]
            row = {
                "tag": c["tag"], "seed": c["seed"], "split": c["eval_split"], "stage": st,
                "T": 1.0 if st in ("B0", "B1") else c["temperature"]["T_star"],
                "ece_15bin": m["ece_15bin"], "nll": m["nll"],
                "nll_eps_clamped": m["nll_eps_clamped"], "brier": m["brier"],
                "mean_confidence": m["mean_confidence"], "accuracy": m["accuracy"],
                "margin_auroc": m["auroc"]["margin"],
                "confidence_auroc": m["auroc"]["confidence"],
                "neg_entropy_auroc": m["auroc"]["neg_entropy"],
                "aurc_margin": c["technical_analysis_eval"]["margin"][st]["aurc"]["aurc"],
                "c_star_eval_margin":
                    c["technical_analysis_eval"]["margin"][st]["c_star_eval"]["c_star"],
            }
            for reg in ("i_dev_requantile", "ii_fixed_threshold", "iii_equal_accept_k"):
                r = next((x for x in c["op_point_rows"]
                          if x["stage"] == st and x["signal"] == "margin"
                          and x["op_point"] == prim and x["regime"] == reg), None)
                if r is None:
                    continue
                key = reg.split("_")[0]
                row[f"{key}_achieved_coverage"] = r["achieved_coverage"]
                row[f"{key}_selective_risk"] = r["selective_risk"]
                row[f"{key}_jaccard_vs_B0"] = r["jaccard_vs_B0"]
            t10.append(row)

    t11 = []
    for c in cells:
        prim = c["op_points"]["names"][0]
        for sg in RANK_SIGNALS:
            for pair in ("B1_vs_B0", "B2_vs_B1", "B2_vs_B0"):
                d = c["rank_diagnostics"][sg][pair]
                a = c["auroc_delta_paired_bootstrap"][sg][pair]
                st = pair.split("_")[0]
                r3 = next((x for x in c["op_point_rows"]
                           if x["stage"] == st and x["signal"] == sg and x["op_point"] == prim
                           and x["regime"] == "iii_equal_accept_k"), None)
                t11.append({
                    "tag": c["tag"], "seed": c["seed"], "split": c["eval_split"],
                    "signal": sg, "pair": pair,
                    "kendall_tau_b": d["kendall_tau_b"],
                    "spearman_rho": d["spearman_rho"],
                    "n_discordant": d.get("n_discordant"),
                    "discordant_ratio": d.get("discordant_ratio"),
                    "delta_auroc": a["delta"],
                    "delta_ci": [a["ci_low"], a["ci_high"]],
                    "ci_excludes_zero": a["ci_excludes_zero"],
                    "op_point": prim,
                    "equal_k": (r3 or {}).get("k"),
                    "jaccard_equal_k_vs_B0": (r3 or {}).get("jaccard_vs_B0"),
                    "n_swapped_equal_k_vs_B0": (r3 or {}).get("n_swapped_vs_B0"),
                    "selective_risk_equal_k": (r3 or {}).get("selective_risk"),
                })
    return {"table10_stage_regime_comparison": t10, "table11_rank_change": t11}


def reading(cells: list) -> dict:
    """What the numbers support, phrased as measurement rather than as a monotonicity argument."""
    def pick(sg, pair, field):
        return [c["rank_diagnostics"][sg][pair][field] for c in cells
                if field in c["rank_diagnostics"][sg][pair]]

    d_margin = [c["auroc_delta_paired_bootstrap"]["margin"]["B2_vs_B1"]["delta"] for c in cells]
    d_conf = [c["auroc_delta_paired_bootstrap"]["confidence"]["B2_vs_B1"]["delta"] for c in cells]
    clip_margin = [c["auroc_delta_paired_bootstrap"]["margin"]["B1_vs_B0"]["delta"] for c in cells]
    disc = pick("margin", "B2_vs_B1", "discordant_ratio")
    any_ci = any(c["auroc_delta_paired_bootstrap"][sg][p]["ci_excludes_zero"]
                 for c in cells for sg in RANK_SIGNALS
                 for p in ("B1_vs_B0", "B2_vs_B1", "B2_vs_B0"))
    ranking_moved = any(x > 0 for x in disc) or any(
        (c["rank_diagnostics"][sg]["B2_vs_B1"]["kendall_tau_b"] < 1.0)
        for c in cells for sg in RANK_SIGNALS)
    return {
        "ranking_is_not_preserved": bool(ranking_moved),
        "discordant_ratio_margin_B2_vs_B1": X.agg(disc),
        "delta_margin_auroc_B2_vs_B1": X.agg(d_margin),
        "delta_confidence_auroc_B2_vs_B1": X.agg(d_conf),
        "delta_margin_auroc_B1_vs_B0_clipping_only": X.agg(clip_margin),
        "any_paired_ci_excludes_zero": bool(any_ci),
        "T_star": X.agg([c["temperature"]["T_star"] for c in cells]),
        "T_star_at_grid_edge_cells": [
            {"tag": c["tag"], "seed": c["seed"], "split": c["eval_split"],
             "T_star": c["temperature"]["T_star"]}
            for c in cells if c["temperature"]["at_grid_edge"]],
        "statement_template": (
            "At the development-fitted T* the ECE moves a->b and the margin AUROC c->d, with a "
            "paired 95% interval of [.,.]; relative to the clipping-only stage (B1) the change is "
            ".; under the equal-accept-count regime the Jaccard of the acceptance set is f at the "
            "primary operating point. The ranking is therefore not preserved in this data, and "
            "the observed gate-metric change is of size ."),
        "must_not_claim": FORBIDDEN_CLAIMS,
        "how_to_read": (
            "A small point change in AUROC together with a high Jaccard supports the statement "
            "'the observed change is small' and nothing stronger; it does not license 'the two "
            "gates are operationally interchangeable'. Report the selective-risk change next to "
            "the Jaccard, because a few swapped instances can carry a large share of the risk."),
    }


# --------------------------------------------------------------------------------------
# driver
# --------------------------------------------------------------------------------------
def discover(tag: str) -> dict:
    """Locate E0's dump for `tag`: the aggregate json if present, else the instance files."""
    agg = S.RESULTS / f"p1_dump_{tag}.json"
    out = {"tag": tag, "aggregate": X.rel(agg) if agg.exists() else None, "cells": []}
    if agg.exists():
        d = json.loads(agg.read_text(encoding="utf-8"))
        for r in d["runs"]:
            inst = r["artifacts"]["instances"]
            dev = inst.get("dev")
            if dev is None:
                continue
            evals = {k: v for k, v in inst.items() if k != "dev"}
            out["cells"].append({
                "seed": int(r["seed"]),
                "dev": X.ROOT / dev["path"],
                "evals": {k: X.ROOT / v["path"] for k, v in evals.items()},
                "classical_dev_acc": float(
                    r["dev_operating_point"]["classical_dev_accuracy_logreg"]),
            })
        return out
    # fallback: the aggregate was not kept, so pair up the npz files by seed
    for dev in sorted((S.RESULTS / "instances").glob(f"{tag}_seed*_dev.npz")):
        seed = int(dev.name.split("_seed")[1].split("_")[0])
        evals = {p.name.split("_seed")[1].split("_")[1].replace(".npz", ""): p
                 for p in sorted((S.RESULTS / "instances").glob(f"{tag}_seed{seed}_*.npz"))
                 if not p.name.endswith("_dev.npz")}
        out["cells"].append({"seed": seed, "dev": dev, "evals": evals,
                             "classical_dev_acc": float("nan")})
    return out


def selftest(n: int = 400, shots: int = 32, seed: int = 0) -> dict:
    """Exercise the three stages on synthetic low-shot histograms, where zero counts are common.

    The primary setting (1024 shots, 4 outcomes, an under-confident model) happens to give every
    outcome a non-zero count, so B1 is bit-identical to B0 there and the clipping stage is never
    put to work by the real data.  This check puts it to work on purpose, so a reader can tell
    "clipping had no room here" apart from "the clipping stage is not implemented".
    """
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(n, 4)) * 1.5
    q = np.exp(z - z.max(axis=1, keepdims=True))
    q /= q.sum(axis=1, keepdims=True)
    y = np.array([rng.choice(4, p=row) for row in q])
    counts = np.array([rng.multinomial(shots, row) for row in q])
    p0 = counts / shots
    eps = 1.0 / (2.0 * shots)
    p1 = clip_renormalise(p0, eps)

    checks = {}
    checks["n_instances_with_a_zero"] = int(np.sum(np.any(p0 <= 0.0, axis=1)))
    checks["clipping_is_live"] = bool(float(np.max(np.abs(p1 - p0))) > 0.0)
    checks["b0_nll_is_infinite"] = bool(math.isinf(nll(p0, y)))
    checks["b1_nll_is_finite"] = bool(math.isfinite(nll(p1, y)))
    checks["argmax_preserved_by_clipping"] = bool(
        np.array_equal(p0.argmax(axis=1), p1.argmax(axis=1)))

    fit = fit_temperature(p0, y, eps)
    p2 = temper(p0, eps, fit["T_star"])
    checks["argmax_preserved_by_temperature"] = bool(
        np.array_equal(p0.argmax(axis=1), p2.argmax(axis=1)))
    checks["power_form_agrees"] = bool(
        float(np.max(np.abs(p2 - power_form(p0, eps, fit["T_star"])))) < 1e-10)
    checks["temperature_reduces_dev_nll"] = bool(
        fit["nll_dev_at_T_star"] <= fit["nll_dev_at_T_1"] + 1e-12)

    # equal-accept-count regime: exactly k accepted, ties broken by identifier and not by label
    ids = np.array([f"inst_{i:04d}" for i in range(n)])
    scores = np.round(signals_from_probs(p0)["margin"], 3)      # rounding manufactures ties
    k = 97
    m = _top_k_mask(scores, ids, k)
    checks["equal_k_accepts_exactly_k"] = bool(int(m.sum()) == k)
    # shuffling the row order must not change which identifiers are accepted: the rule reads the
    # score and the identifier and nothing else, so it cannot depend on the draw order or a label
    perm = rng.permutation(n)
    m_perm = _top_k_mask(scores[perm], ids[perm], k)
    checks["equal_k_is_order_invariant"] = bool(
        set(ids[m].tolist()) == set(ids[perm][m_perm].tolist()))
    # ties really were present, otherwise the tie rule was not exercised
    cut = float(np.sort(scores)[::-1][k - 1])
    checks["n_at_the_cut_score"] = int(np.sum(scores == cut))
    checks["tie_rule_exercised"] = bool(checks["n_at_the_cut_score"] > 1)
    if checks["tie_rule_exercised"]:
        at_cut = np.where(scores == cut)[0]
        taken = sorted(ids[at_cut[m[at_cut]]].tolist())
        left = sorted(ids[at_cut[~m[at_cut]]].tolist())
        checks["tie_broken_by_ascending_id"] = bool(
            not left or (taken and taken[-1] < left[0]))

    failed = [k_ for k_, v in checks.items() if isinstance(v, bool) and not v]
    return {"config": {"n": n, "shots": shots, "seed": seed, "eps": eps},
            "temperature": fit, "checks": checks, "failed": failed,
            "all_passed": not failed}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tags", nargs="+", default=["p1_main_L3_s1024_noiseless"],
                    help="E0 dump tags; the first one is treated as the primary setting")
    ap.add_argument("--eval-splits", nargs="+", default=["val", "test"],
                    help="evaluation splits to analyse; absent ones are skipped")
    ap.add_argument("--n-boot", type=int, default=2000,
                    help="paired instance bootstrap draws per AUROC comparison")
    ap.add_argument("--out-tag", type=str, default=None,
                    help="output file stem suffix; defaults to the first --tags entry")
    ap.add_argument("--selftest", action="store_true",
                    help="run the synthetic low-shot check of the three stages and exit")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--reason", type=str, default="")
    a = ap.parse_args()

    if a.selftest:
        st = selftest()
        p = S.dump({"experiment": "p1_e4_selftest",
                    "design_source": "docs/03_protocols/02_P1P2_보강실험_설계_v02.md section 7 (E4)",
                    "purpose": "put the clipping stage to work on histograms that have zero "
                               "counts, which the primary setting does not produce",
                    "provenance": X.provenance_ext(split_protocol="3way_50_25_25"),
                    **st}, S.RESULTS / "p1_e4_selftest.json")
        for k, v in st["checks"].items():
            print(f"  {k} = {v}")
        print(f"\nwrote {X.rel(p)}  all_passed={st['all_passed']} failed={st['failed']}")
        raise SystemExit(0 if st["all_passed"] else 1)

    t0 = time.time()
    out_tag = a.out_tag or a.tags[0]
    out_path = S.RESULTS / f"p1_e4_temperature_{out_tag}.json"
    guard = X.guard_output(out_path, force=a.force, reason=a.reason)

    cells, skipped = [], []
    for tag in a.tags:
        found = discover(tag)
        if not found["cells"]:
            skipped.append({"tag": tag, "why": "no instance dump found"})
            continue
        for c in found["cells"]:
            for name, path in c["evals"].items():
                if name not in a.eval_splits:
                    skipped.append({"tag": tag, "seed": c["seed"], "split": name,
                                    "why": "not in --eval-splits"})
                    continue
                cell = analyse_split(Path(c["dev"]), Path(path), name, tag, c["seed"],
                                     c["classical_dev_acc"], a.n_boot)
                cells.append(cell)
                m0, m1, m2 = (cell["metrics_eval"][s] for s in ("B0", "B1", "B2"))
                print(f"[{tag} seed{c['seed']} {name}] T*={cell['temperature']['T_star']:.4f} "
                      f"ECE {m0['ece_15bin']:.4f}->{m1['ece_15bin']:.4f}->{m2['ece_15bin']:.4f} "
                      f"margin AUROC {m0['auroc']['margin']:.4f}->"
                      f"{m1['auroc']['margin']:.4f}->{m2['auroc']['margin']:.4f} "
                      f"disc(B2|B1)="
                      f"{cell['rank_diagnostics']['margin']['B2_vs_B1'].get('discordant_ratio'):.5f}",
                      flush=True)

    if not cells:
        raise SystemExit("no (tag, seed, split) cell was analysed; check --tags / --eval-splits")

    out = {
        "experiment": "p1_e4_temperature_scaling",
        "design_source": "docs/03_protocols/02_P1P2_보강실험_설계_v02.md section 7 (E4), audit item 5 revision",
        "answers": "M2 / P1-4",
        "config": {"tags": a.tags, "primary_tag": a.tags[0], "primary_tag_meaning":
                   PRIMARY_TAG_HINT, "eval_splits": a.eval_splits, "n_boot": a.n_boot},
        "prespecified_constants": {
            "eps_rule": EPS_RULE, "eps_analytic": EPS_ANALYTIC,
            "T_grid": {"lo": T_GRID_LO, "hi": T_GRID_HI, "n_points": T_GRID_N,
                       "spacing": "log", "refinement": "golden section on log T"},
            "stages": {"B0": "raw measured histogram",
                       "B1": "zero-probability clipping + renormalisation, T = 1",
                       "B2": "clipping + renormalisation + T = T* fitted on development"},
            "effect_decomposition": "temperature effect = B2 - B1; clipping effect = B1 - B0",
            "threshold_regimes": {
                "i_dev_requantile": "thresholds re-chosen on the transformed development scores; "
                                    "achieved coverage is reported alongside the target and any "
                                    "drift is a confound, not an isolated ranking effect",
                "ii_fixed_threshold": "the pre-transform numeric threshold reused; the achieved "
                                      "coverage moves and the drift is reported",
                "iii_equal_accept_k": "exactly k accepted before and after, k from B0's regime-(i) "
                                      "count; the only regime for reading a ranking effect in "
                                      "isolation. " + TIE_BREAK_RULE},
            "temperature_fitting_data": "development split only; no validation or test label is "
                                        "used to fit T",
            "scope": "temperature only (one parameter), because the question is whether the "
                     "ranking moves at all; vector and Dirichlet calibration are out of scope",
            "evaluation_split_outputs": "AURC, E-AURC and c* on the evaluation split are "
                                        "pre-specified technical analysis and are not used to "
                                        "select an operating point, a threshold or T",
        },
        "provenance": X.provenance_ext(
            split_protocol="3way_50_25_25",
            rng_convention=X.RNG_CONVENTION_LEGACY,
            release_bundle=X.file_ref(X.RELEASE_DIR / "manifest.json"),
            rerun_count=guard["rerun_count"]),
        "rerun_bookkeeping": guard,
        "skipped": skipped,
        "eval_splits_analysed": sorted({c["eval_split"] for c in cells}),
        "test_split_status": (
            "a test cell needs a dev dump and a test dump produced by the same trained model: T* "
            "is fitted on dev and applied to the evaluation scores, so pairing dumps from two "
            "training runs would silently mix models. Only dev/val dumps exist under the tags "
            "analysed here. `results/instances/e1_smoke_seed0_test.npz` carries the external test "
            "split and its dev indices match the three-way dev exactly, but E1 recorded no model "
            "state hash, so the model identity cannot be verified and the pairing was not made. "
            "Once E0 emits a `<tag>_seed*_test.npz` next to its dev dump, `--eval-splits test` "
            "picks it up with no code change."
            if "test" not in {c["eval_split"] for c in cells} else
            "test cells were analysed; their AURC and c* are technical analysis only"),
        "cells": cells,
        "tables": build_tables(cells),
        "reading": reading(cells),
        "wall_seconds": round(time.time() - t0, 1),
    }
    p = S.dump(out, out_path)

    if any(c["eval_split"] == "test" for c in cells):
        X.ledger_append({"experiment": "p1_e4_temperature_scaling", "output": X.rel(p),
                         "tags": a.tags, "n_cells": len(cells),
                         "note": "test-split AURC/c* are pre-specified technical analysis; no "
                                 "operating point, threshold or temperature was chosen from them",
                         "rerun_bookkeeping": guard})

    r = out["reading"]
    print(f"\nwrote {X.rel(p)}  ({len(cells)} cells, {out['wall_seconds']}s)")
    print(f"T* = {r['T_star']['mean']} (n={r['T_star']['n']}), "
          f"ranking_is_not_preserved={r['ranking_is_not_preserved']}")
    print(f"delta margin AUROC (B2-B1) mean = {r['delta_margin_auroc_B2_vs_B1']['mean']}, "
          f"clipping-only (B1-B0) mean = "
          f"{r['delta_margin_auroc_B1_vs_B0_clipping_only']['mean']}")
    print(f"discordant pair ratio (margin, B2 vs B1) mean = "
          f"{r['discordant_ratio_margin_B2_vs_B1']['mean']}")


if __name__ == "__main__":
    main()
