"""E2 statistics core: paired AUROC bootstrap, DeLong, Holm, AURC variants, two-axis judgement.

Design source: docs/03_protocols/02_P1P2_보강실험_설계_v02.md section 5 (E2) and section 2.3 (statistical
conventions).  This module holds only the estimators; `p1_e2_paired_signals.py` loads E0's instance
dumps and drives them.

What is deliberately absent
---------------------------
There is **no equivalence test** here.  v02 section 2.3 removed the TOST judgement of v01 ("현
단계에서 'AUROC 0.02 차이가 운영상 무의미하다'고 말할 근거가 이 연구 안에 없기 때문이다"), so the
reference width delta = 0.02 is reported as a reading scale on its own axis and never combined with
the superiority axis into a single verdict.  `judge_two_axis` enforces that separation in the
vocabulary it emits.

Inference-target discipline (audit point 3)
-------------------------------------------
Every interval produced here resamples **instances only**.  The five trained models are held fixed,
so each interval is the sampling uncertainty **conditional on the five trained models** and carries
no re-training variation.  The phrase is attached to every interval as `inference_target` rather
than left to the caller to remember.

Nothing pre-existing is modified: `sqa_core.py`, `p1_core_ext.py`, `aggregate*.py` and every file in
`results/` are read-only for this module.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "10_experiments"))
import sqa_core as S          # noqa: E402
import p1_core_ext as X       # noqa: E402

DELTA_REFERENCE_AUROC = X.DELTA_REFERENCE_AUROC      # 0.02, v02 section 2.3
BOOTSTRAP_STREAM_OFFSET = X.BOOTSTRAP_STREAM_OFFSET  # 70_000, v02 section 2.5
N_BOOT_DEFAULT = 10_000
BOOT_CHUNK = 2_000                                   # resamples per vectorised block

P_CONVENTION = ("two-sided bootstrap p = min(1, 2*(k+1)/(B_valid+1)) with k the smaller tail count; "
                "the (k+1)/(B+1) form is used so that a p below the resolution of B resamples is "
                "reported as a small positive number instead of a literal 0")


def _boot_p_two_sided(draws: np.ndarray) -> float:
    """Two-sided bootstrap p with the (k+1)/(B+1) convention (never exactly zero)."""
    d = draws[np.isfinite(draws)]
    if d.size < 2:
        return float("nan")
    k = min(int((d <= 0).sum()), int((d >= 0).sum()))
    return float(min(1.0, 2.0 * (k + 1) / (d.size + 1)))

CONDITIONAL_TARGET = ("sampling uncertainty conditional on the trained model(s); re-training "
                      "variation is not propagated")
CLUSTER_TARGET = ("sampling uncertainty conditional on the five trained models; instances are "
                  "resampled and the five models are held fixed, so re-training variation is not "
                  "propagated")
SEED_TARGET = ("variation under re-splitting these 719 images; not variation over new datasets "
               "and not conditional-on-model sampling uncertainty")

# five seeds, paired sign test: the attainable p-value floor (v02 section 2.3, audit point 3)
SIGN_TEST_FLOOR_NOTE = ("non-independent seeds (the same 719 images are re-split each time); "
                        "one-sided minimum p = 0.031, two-sided minimum p = 0.0625 at five seeds; "
                        "reported as a direction-consistency cue only, never as inference")


# --------------------------------------------------------------------------------------
# vectorised AUROC over a batch of resamples
# --------------------------------------------------------------------------------------
def auroc_batch(scores: np.ndarray, correct: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """AUROC of `scores` against `correct` on each row of resampling indices `idx` (B, n).

    Ties get averaged ranks, matching `sqa_core.auroc` exactly (the tie average makes the result
    independent of the sort order, so the stable sort used here and the mergesort used there agree).
    Rows whose resample is all-correct or all-incorrect leave AUROC undefined and return NaN; the
    caller counts them rather than re-drawing (v02 section 10.4).
    """
    s = np.asarray(scores, dtype=np.float64)
    c = np.asarray(correct, dtype=bool)
    sv = s[idx]                                               # (B, n)
    cv = c[idx]
    b, n = sv.shape
    order = np.argsort(sv, axis=1, kind="stable")
    ss = np.take_along_axis(sv, order, axis=1)

    plain = np.broadcast_to(np.arange(1, n + 1, dtype=np.float64), (b, n))
    start = np.ones((b, n), dtype=bool)
    start[:, 1:] = ss[:, 1:] != ss[:, :-1]
    gid = np.cumsum(start, axis=1) - 1                        # tie-group index per sorted position
    flat = (np.arange(b, dtype=np.int64)[:, None] * n + gid).ravel()
    sums = np.bincount(flat, weights=np.ascontiguousarray(plain).ravel(),
                       minlength=b * n).reshape(b, n)
    cnts = np.bincount(flat, minlength=b * n).reshape(b, n)
    avg = sums / np.maximum(cnts, 1)
    ranks_sorted = np.take_along_axis(avg, gid, axis=1)
    ranks = np.empty_like(ranks_sorted)
    np.put_along_axis(ranks, order, ranks_sorted, axis=1)

    npos = cv.sum(axis=1).astype(np.float64)
    nneg = n - npos
    rp = (ranks * cv).sum(axis=1)
    out = (rp - npos * (npos + 1.0) / 2.0) / np.maximum(npos * nneg, 1.0)
    return np.where((npos == 0) | (nneg == 0), np.nan, out)


def _draw_unstratified(rng, n, size):
    return rng.integers(0, n, (size, n))


def _draw_stratified(rng, correct, size):
    """Resample within the correct and the incorrect group separately, keeping both counts.

    v02 section 5 procedure 1 asks for this as a sensitivity variant: incorrect decisions number
    only 19-41 per seed, so an unstratified resample can swing the class ratio noticeably.
    """
    pos = np.flatnonzero(correct)
    neg = np.flatnonzero(~correct)
    a = pos[rng.integers(0, len(pos), (size, len(pos)))] if len(pos) else np.empty((size, 0), int)
    b = neg[rng.integers(0, len(neg), (size, len(neg)))] if len(neg) else np.empty((size, 0), int)
    return np.concatenate([a, b], axis=1)


def paired_auroc_bootstrap(scores_a: np.ndarray, scores_b: np.ndarray, correct: np.ndarray,
                           rng: np.random.Generator, n_boot: int = N_BOOT_DEFAULT,
                           alpha: float = 0.05, stratified: bool = False,
                           chunk: int = BOOT_CHUNK) -> dict:
    """Paired instance bootstrap of AUROC(a) - AUROC(b); both signals share every resample.

    Vectorised replacement for `p1_core_ext.auroc_ci_paired` (which loops 10,000 times in Python);
    with `stratified=False` it consumes the random stream in the same order and returns the same
    draws, which `--selfcheck` verifies against the reference implementation.
    """
    a = np.asarray(scores_a, dtype=np.float64)
    bb = np.asarray(scores_b, dtype=np.float64)
    c = np.asarray(correct, dtype=bool)
    n = len(c)
    point_a, point_b = S.auroc(a, c), S.auroc(bb, c)
    delta = point_a - point_b

    draws = np.empty(n_boot, dtype=np.float64)
    done = 0
    while done < n_boot:
        k = min(chunk, n_boot - done)
        idx = (_draw_stratified(rng, c, k) if stratified else _draw_unstratified(rng, n, k))
        draws[done:done + k] = auroc_batch(a, c, idx) - auroc_batch(bb, c, idx)
        done += k

    ok = np.isfinite(draws)
    d = draws[ok]
    if d.size > 1:
        lo, hi = np.quantile(d, [alpha / 2, 1 - alpha / 2])
        p_two = _boot_p_two_sided(d)
    else:
        lo = hi = float("nan")
        p_two = float("nan")
    return {
        "auroc_a": point_a, "auroc_b": point_b, "delta": delta,
        "ci_low": float(lo), "ci_high": float(hi),
        "ci_excludes_zero": bool(np.isfinite([lo, hi]).all() and (lo > 0 or hi < 0)),
        "bootstrap_p_two_sided": p_two, "p_convention": P_CONVENTION,
        "n_boot": int(n_boot), "n_boot_valid": int(ok.sum()), "n_instances": int(n),
        "n_correct": int(c.sum()), "n_incorrect": int((~c).sum()),
        "kind": ("bootstrap_over_instances (paired, stratified by correctness)" if stratified
                 else "bootstrap_over_instances (paired)"),
        "inference_target": CONDITIONAL_TARGET,
        "alpha": alpha, "ci_method": "percentile",
    }


# --------------------------------------------------------------------------------------
# DeLong variance of the difference of two correlated AUROCs (secondary cross-check)
# --------------------------------------------------------------------------------------
def _structural_components(x: np.ndarray, y: np.ndarray):
    """DeLong V10 / V01 placement values: psi(xi, yj) = 1 if yj < xi, 0.5 if equal, 0 otherwise."""
    psi = (y[None, :] < x[:, None]).astype(np.float64) + 0.5 * (y[None, :] == x[:, None])
    return psi.mean(axis=1), psi.mean(axis=0)


def delong_delta(scores_a: np.ndarray, scores_b: np.ndarray, correct: np.ndarray) -> dict:
    """Normal-approximation interval for AUROC(a) - AUROC(b) on the same sample.

    Secondary by design (v02 section 5 procedure 1): margin is quantised to 1/1024 at 1024 shots,
    so ties are abundant and DeLong's normal approximation need not be conservative here.  The
    bootstrap is the primary interval; this is printed next to it as a cross-check.
    """
    from scipy.stats import norm
    c = np.asarray(correct, dtype=bool)
    a, b = np.asarray(scores_a, float), np.asarray(scores_b, float)
    if c.all() or not c.any():
        return {"available": False, "note": "AUROC undefined: one class is empty"}
    m, nn = int(c.sum()), int((~c).sum())
    v10, v01 = [], []
    for s in (a, b):
        p, q = _structural_components(s[c], s[~c])
        v10.append(p)
        v01.append(q)
    v10 = np.vstack(v10)
    v01 = np.vstack(v01)
    s10 = np.cov(v10, ddof=1) if m > 1 else np.zeros((2, 2))
    s01 = np.cov(v01, ddof=1) if nn > 1 else np.zeros((2, 2))
    cov = np.atleast_2d(s10) / m + np.atleast_2d(s01) / nn
    lvec = np.array([1.0, -1.0])
    var = float(lvec @ cov @ lvec)
    delta = S.auroc(a, c) - S.auroc(b, c)
    se = math.sqrt(var) if var > 0 else float("nan")
    z = delta / se if se and np.isfinite(se) and se > 0 else float("nan")
    return {
        "available": True, "delta": delta, "se": se,
        "ci_low": delta - 1.959963985 * se if np.isfinite(se) else float("nan"),
        "ci_high": delta + 1.959963985 * se if np.isfinite(se) else float("nan"),
        "z": float(z) if np.isfinite(z) else None,
        "p_two_sided": float(2 * norm.sf(abs(z))) if np.isfinite(z) else None,
        "role": "secondary cross-check; the paired bootstrap is primary (v02 section 5)",
        "caveat": "many ties (margin is quantised to 1/shots), so the normal approximation is not "
                  "guaranteed to be conservative",
        "inference_target": CONDITIONAL_TARGET,
    }


# --------------------------------------------------------------------------------------
# multiplicity, seed aggregation
# --------------------------------------------------------------------------------------
def holm(pvalues: dict) -> dict:
    """Holm step-down adjusted p-values over the exploratory family (v02 section 2.3)."""
    items = [(k, v) for k, v in pvalues.items() if v is not None and np.isfinite(v)]
    k_tot = len(items)
    items.sort(key=lambda kv: kv[1])
    out, running = {}, 0.0
    for i, (k, p) in enumerate(items):
        adj = min(1.0, (k_tot - i) * p)
        running = max(running, adj)
        out[k] = running
    for k, v in pvalues.items():
        out.setdefault(k, None)
    return {"adjusted": out, "family_size": k_tot,
            "method": "Holm step-down on the paired instance-bootstrap two-sided p-values",
            "scope": "exploratory comparisons only; the pre-specified confirmatory comparison is "
                     "not part of this family"}


def bootstrap_cluster(per_seed_scores: list, rng: np.random.Generator,
                      n_boot: int = N_BOOT_DEFAULT, alpha: float = 0.05,
                      chunk: int = BOOT_CHUNK) -> dict:
    """Interval for the seed-mean paired AUROC difference on a COMMON evaluation split.

    `per_seed_scores` is a list of `(scores_a, scores_b, correct)` triples, one per seed, all
    aligned to the same instance order.  One resample of the instances is drawn and **all five
    seeds are recomputed on it**, which keeps the correlation between the five models' results.

    v02 section 2.3 item 3 and audit point 3: because only instances are resampled while the five
    models stay fixed, the inference target is the sampling uncertainty **conditional on the five
    trained models**; re-training variation is not propagated.  This function refuses to run when
    the seeds do not share one evaluation split -- see `seed_level_summary` for that case.
    """
    n = len(per_seed_scores[0][2])
    for sa, sb, cc in per_seed_scores:
        if not (len(sa) == len(sb) == len(cc) == n):
            raise ValueError("bootstrap_cluster requires every seed aligned to the same instances")
    means = np.empty(n_boot, dtype=np.float64)
    valid = np.zeros(n_boot, dtype=np.int32)
    done = 0
    while done < n_boot:
        k = min(chunk, n_boot - done)
        idx = _draw_unstratified(rng, n, k)
        acc = np.zeros((len(per_seed_scores), k), dtype=np.float64)
        for i, (sa, sb, cc) in enumerate(per_seed_scores):
            acc[i] = auroc_batch(sa, cc, idx) - auroc_batch(sb, cc, idx)
        means[done:done + k] = np.nanmean(acc, axis=0)
        valid[done:done + k] = np.isfinite(acc).sum(axis=0)
        done += k
    ok = np.isfinite(means)
    d = means[ok]
    lo, hi = (np.quantile(d, [alpha / 2, 1 - alpha / 2]) if d.size > 1
              else (float("nan"), float("nan")))
    p_two = _boot_p_two_sided(d)
    point = float(np.mean([S.auroc(sa, cc) - S.auroc(sb, cc) for sa, sb, cc in per_seed_scores]))
    return {
        "delta_seed_mean": point, "ci_low": float(lo), "ci_high": float(hi),
        "ci_excludes_zero": bool(np.isfinite([lo, hi]).all() and (lo > 0 or hi < 0)),
        "bootstrap_p_two_sided": p_two, "p_convention": P_CONVENTION,
        "n_boot": int(n_boot), "n_boot_valid": int(ok.sum()), "n_instances": int(n),
        "n_seeds": len(per_seed_scores),
        "mean_seeds_defined_per_draw": float(valid[ok].mean()) if ok.any() else None,
        "kind": "bootstrap_cluster (instances resampled once, all seeds recomputed)",
        "inference_target": CLUSTER_TARGET, "alpha": alpha, "ci_method": "percentile",
    }


def bootstrap_over_seeds(deltas, rng: np.random.Generator, n_boot: int = N_BOOT_DEFAULT,
                         alpha: float = 0.05) -> dict:
    """Resample the per-seed differences themselves (the pre-existing `aggregate.py` style).

    Used only when the seeds do not share one evaluation split, in which case `bootstrap_cluster`
    is not defined.  Its inference target is different and is spelled out in the output: variation
    under re-splitting the same 719 images.
    """
    d = np.asarray([x for x in deltas if x is not None and np.isfinite(x)], dtype=np.float64)
    if d.size == 0:
        return {"available": False, "note": "no finite per-seed differences"}
    if d.size < 2:
        # a one-point resample returns the point itself and would manufacture a zero-width
        # interval that appears to exclude 0; refuse instead of emitting it
        return {"available": False, "n_seeds": int(d.size),
                "delta_seed_mean": float(d.mean()),
                "note": "a seed-level resample needs at least two seeds; with one seed the only "
                        "defensible interval is the per-seed paired instance bootstrap, whose "
                        "inference target is conditional on that single trained model",
                "kind": "bootstrap_over_seeds", "inference_target": SEED_TARGET}
    draws = d[rng.integers(0, d.size, (n_boot, d.size))].mean(axis=1)
    lo, hi = np.quantile(draws, [alpha / 2, 1 - alpha / 2])
    return {
        "available": True, "delta_seed_mean": float(d.mean()),
        "std_over_seeds": float(d.std(ddof=1)) if d.size > 1 else 0.0,
        "ci_low": float(lo), "ci_high": float(hi),
        "ci_excludes_zero": bool(lo > 0 or hi < 0),
        "bootstrap_p_two_sided": _boot_p_two_sided(draws),
        "p_convention": P_CONVENTION + "; with only a handful of seeds this p is bounded away "
                        "from small values by the seed count itself and is not used for Holm",
        "n_boot": int(n_boot), "n_seeds": int(d.size),
        "kind": "bootstrap_over_seeds", "inference_target": SEED_TARGET,
        "alpha": alpha, "ci_method": "percentile",
        "caveat": "five non-independent seeds; a five-point resample is coarse and this interval "
                  "is reported as a descriptive spread, not as the confirmatory interval",
    }


def seed_sign_test(deltas) -> dict:
    """Direction-consistency cue only.  Carries its own p-value floor and the 'do not infer' flag."""
    import aggregate as AG          # reused unchanged (aggregate.py:78-94)
    out = dict(AG.sign_test(list(deltas)))
    out["p_one_sided_floor_at_5_seeds"] = 0.031
    out["p_two_sided_floor_at_5_seeds"] = 0.0625
    out["seeds_independent"] = False
    out["use_as_inference"] = False
    out["note"] = SIGN_TEST_FLOOR_NOTE
    return out


# --------------------------------------------------------------------------------------
# two-axis judgement (v02 section 2.3 / section 5; no equivalence test anywhere)
# --------------------------------------------------------------------------------------
EQUIVALENCE_STATEMENT = ("equivalence / non-inferiority testing is not performed and no such claim "
                         "is emitted (v02 section 2.3 removed the TOST judgement of v01)")
FORBIDDEN_WORDS = ("equivalent", "non-inferior", "practically the same", "negligible",
                   "best", "superior", "cheapest")


def judge_two_axis(delta: float, ci_low: float, ci_high: float, name_a: str, name_b: str,
                   delta_reference: float = DELTA_REFERENCE_AUROC) -> dict:
    """Report the two axes separately and never combine them into one verdict.

    Axis A -- statistical direction: does the 95% interval exclude zero, and if so which way.
    Axis B -- reference width: do |delta| and each interval end exceed delta_reference = 0.02.

    v02 section 5 is explicit that "(A) passed + (B) exceeded" must not be read as a sufficient
    condition for practical superiority, and that an interval containing zero together with a point
    estimate above the reference width is a legitimate combination whose correct description is
    "the direction is not established and the point estimate is larger than the reference width".
    """
    finite = bool(np.isfinite([delta, ci_low, ci_high]).all())
    excl = bool(finite and (ci_low > 0 or ci_high < 0))
    if not finite:
        axis_a = "undetermined"
        a_text = "the interval could not be computed"
    elif not excl:
        axis_a = "direction_not_established"
        a_text = (f"the 95% interval contains 0, so the direction of the difference between "
                  f"{name_a} and {name_b} is not established in this setting on this sample")
    elif delta > 0:
        axis_a = "a_higher"
        a_text = (f"the 95% interval excludes 0 and lies above it, so {name_a} is higher than "
                  f"{name_b} in this setting on this sample")
    else:
        axis_a = "b_higher"
        a_text = (f"the 95% interval excludes 0 and lies below it, so {name_a} is lower than "
                  f"{name_b} in this setting on this sample")

    pt_ex = bool(finite and abs(delta) > delta_reference)
    lo_ex = bool(np.isfinite(ci_low) and abs(ci_low) > delta_reference)
    hi_ex = bool(np.isfinite(ci_high) and abs(ci_high) > delta_reference)
    b_text = (f"|delta| = {abs(delta):.4f} {'exceeds' if pt_ex else 'does not exceed'} the "
              f"pre-specified reference width {delta_reference}; the interval ends "
              f"({ci_low:.4f}, {ci_high:.4f}) "
              f"{'both exceed' if lo_ex and hi_ex else 'do not both exceed'} it in absolute value")
    return {
        "axis_A_statistical_direction": {
            "verdict": axis_a, "ci_excludes_zero": excl,
            "direction": None if axis_a in ("undetermined", "direction_not_established")
                         else ("a>b" if axis_a == "a_higher" else "a<b"),
            "statement": a_text,
            "vocabulary_rule": "the words 'superior', 'best' and 'cheapest' are not used (v02 "
                               "section 5); only 'higher'/'lower' with the setting named",
        },
        "axis_B_reference_width": {
            "delta_reference": delta_reference,
            "point_exceeds": pt_ex, "ci_low_exceeds": lo_ex, "ci_high_exceeds": hi_ex,
            "statement": b_text,
            "reading_rule": "delta_reference is a scale for reading the size against measurement "
                            "noise; exceeding it is not a sufficient condition for practical "
                            "superiority, and the two axes are not merged into one sentence",
        },
        "equivalence_testing": EQUIVALENCE_STATEMENT,
        "combined_verdict": None,
        "combined_verdict_rule": "deliberately absent: v02 section 5 forbids collapsing the two "
                                 "axes into a single judgement",
    }


# --------------------------------------------------------------------------------------
# abstention-centred metrics (v02 section 5 procedure 3)
# --------------------------------------------------------------------------------------
def selective_risk_at_threshold(eval_scores: np.ndarray, correct: np.ndarray, thr: float) -> dict:
    m = np.asarray(eval_scores, float) >= thr
    n = int(m.sum())
    k = int(np.asarray(correct, bool)[m].sum())
    return {"threshold": None if math.isinf(thr) else float(thr),
            "n_selected": n, "n_correct": k,
            "achieved_coverage": n / len(eval_scores),
            "selective_risk": float(1.0 - k / n) if n else float("nan"),
            "selective_accuracy": float(k / n) if n else float("nan"),
            "wilson_lower_95_accuracy": S.wilson_lower(k, n) if n else float("nan")}


def operating_points(dev_scores, eval_scores: np.ndarray, correct: np.ndarray,
                     names, targets, stored_thresholds=None) -> list:
    """Selective risk at the frozen operating points, with target and achieved coverage together.

    v02 section 5 procedure 3 and the review's Table V point: the achieved coverage is always
    printed next to the target, because thresholds are set on dev and different signals land on
    different achieved coverages, which makes a bare risk comparison between signals misleading.

    Thresholds come from `dev_scores` when a dev dump is available.  For an evaluation-only dump
    (E1's external test) `stored_thresholds` carries the dev-frozen values the evaluation was
    actually run with, and those are used instead of re-deriving them; which source was used is
    recorded on every row.
    """
    rows = []
    for j, (nm, c) in enumerate(zip(names, targets)):
        c = float(c)
        if not np.isfinite(c) or c <= 0.0:
            rows.append({"op_point": str(nm), "target_coverage": c, "defined": False,
                         "note": "target coverage is 0 or undefined (c*_dev was not achieved on "
                                 "dev); the operating point is left undefined rather than "
                                 "silently replaced"})
            continue
        if dev_scores is not None:
            t, how = S.threshold_for_coverage(np.asarray(dev_scores, float), c), "dev_quantile"
        elif stored_thresholds is not None:
            t, how = float(np.asarray(stored_thresholds)[j]), "stored_dev_frozen_threshold"
        else:
            rows.append({"op_point": str(nm), "target_coverage": c, "defined": False,
                         "note": "no dev scores and no stored threshold; the operating point "
                                 "cannot be evaluated"})
            continue
        row = {"op_point": str(nm), "target_coverage": c, "defined": True,
               "threshold_source": how,
               **selective_risk_at_threshold(eval_scores, correct, t)}
        row["coverage_gap_achieved_minus_target"] = row["achieved_coverage"] - c
        rows.append(row)
    return rows


def paired_risk_difference(dev_a, eval_a, dev_b, eval_b, correct, names, targets,
                           rng: np.random.Generator, n_boot: int = N_BOOT_DEFAULT,
                           alpha: float = 0.05, chunk: int = BOOT_CHUNK,
                           stored_a=None, stored_b=None) -> list:
    """Paired interval for the selective-risk difference (a - b) at each operating point.

    The thresholds come from dev and are held fixed across resamples: they are part of the decision
    rule, not a quantity being estimated.  Only the evaluation instances are resampled, and both
    signals are evaluated on the same resample.  Achieved coverage moves with the resample, so the
    coverage difference is reported alongside the risk difference.
    """
    c = np.asarray(correct, bool)
    n = len(c)
    out = []
    for j, (nm, tgt) in enumerate(zip(names, targets)):
        tgt = float(tgt)
        if not np.isfinite(tgt) or tgt <= 0.0:
            out.append({"op_point": str(nm), "target_coverage": tgt, "defined": False})
            continue
        if dev_a is not None and dev_b is not None:
            ta = S.threshold_for_coverage(np.asarray(dev_a, float), tgt)
            tb = S.threshold_for_coverage(np.asarray(dev_b, float), tgt)
            how = "dev_quantile"
        elif stored_a is not None and stored_b is not None:
            ta, tb = float(np.asarray(stored_a)[j]), float(np.asarray(stored_b)[j])
            how = "stored_dev_frozen_threshold"
        else:
            out.append({"op_point": str(nm), "target_coverage": tgt, "defined": False,
                        "note": "no threshold source for one of the two signals"})
            continue
        ma = np.asarray(eval_a, float) >= ta
        mb = np.asarray(eval_b, float) >= tb
        point_a = 1.0 - c[ma].mean() if ma.any() else float("nan")
        point_b = 1.0 - c[mb].mean() if mb.any() else float("nan")
        dr = np.empty(n_boot, dtype=np.float64)
        dc = np.empty(n_boot, dtype=np.float64)
        done = 0
        while done < n_boot:
            k = min(chunk, n_boot - done)
            idx = _draw_unstratified(rng, n, k)
            cc = c[idx]
            sa, sb = ma[idx], mb[idx]
            na, nb = sa.sum(axis=1), sb.sum(axis=1)
            ra = np.where(na > 0, 1.0 - (cc & sa).sum(axis=1) / np.maximum(na, 1), np.nan)
            rb = np.where(nb > 0, 1.0 - (cc & sb).sum(axis=1) / np.maximum(nb, 1), np.nan)
            dr[done:done + k] = ra - rb
            dc[done:done + k] = (na - nb) / n
            done += k
        ok = np.isfinite(dr)
        lo, hi = (np.quantile(dr[ok], [alpha / 2, 1 - alpha / 2]) if ok.sum() > 1
                  else (float("nan"), float("nan")))
        out.append({
            "op_point": str(nm), "target_coverage": tgt, "defined": True,
            "threshold_source": how,
            "risk_a": float(point_a), "risk_b": float(point_b),
            "risk_difference": float(point_a - point_b),
            "ci_low": float(lo), "ci_high": float(hi),
            "ci_excludes_zero": bool(np.isfinite([lo, hi]).all() and (lo > 0 or hi < 0)),
            "achieved_coverage_a": float(ma.mean()), "achieved_coverage_b": float(mb.mean()),
            "coverage_difference_mean_over_draws": float(np.nanmean(dc)),
            "n_boot_valid": int(ok.sum()),
            "kind": "bootstrap_over_instances (paired; dev thresholds held fixed)",
            "inference_target": CONDITIONAL_TARGET,
        })
    return out


def risk_coverage_selfrank(eval_scores: np.ndarray, correct: np.ndarray) -> dict:
    """Full-resolution risk-coverage from the evaluation split's OWN score ranking.

    This is the literature-standard AURC construction (variant (a) of v02 section 5 procedure 3):
    accept the top-k scoring instances for k = 1..n.  It is NOT the operating curve of this study,
    because the deployed gate sets its threshold on dev; `p1_core_ext.risk_coverage_full` is that
    operation-faithful variant (b).  The two are reported side by side under their own names.
    """
    s = np.asarray(eval_scores, float)
    c = np.asarray(correct, bool)
    n = len(s)
    order = np.argsort(-s, kind="stable")
    cum = np.cumsum(c[order].astype(np.float64))
    ks = np.arange(1, n + 1, dtype=np.float64)
    return {"coverage": (ks / n).tolist(), "risk": (1.0 - cum / ks).tolist(),
            "n_selected": ks.astype(int).tolist(), "n_eval": int(n),
            "grid_rule": "accept the top-k instances by the evaluation split's own score "
                         "(k = 1..n); ties broken by a stable sort of the score order"}


def aurc_pair(dev_scores, eval_scores: np.ndarray, correct: np.ndarray) -> dict:
    """AURC and E-AURC in both variants, each named, with the optimal-ranking baseline printed.

    The operation-faithful variant needs the dev score distribution; without a dev dump it is
    reported as unavailable rather than quietly replaced by the literature-standard number.
    """
    self_c = risk_coverage_selfrank(eval_scores, correct)
    lit = X.e_aurc(self_c["coverage"], self_c["risk"], correct)
    if dev_scores is None:
        return {
            "literature_standard": {
                **X.aurc_with_range(self_c["coverage"], self_c["risk"]),
                "e_aurc": lit["e_aurc"], "aurc_optimal_baseline": lit["aurc_optimal"],
                "n_points": len(self_c["coverage"]),
                "definition": "variant (a): the evaluation split's own score ranking, top-k "
                              "acceptance",
            },
            "operation_faithful": {
                "available": False,
                "note": "the dev score distribution is needed to sweep dev quantiles; this dump "
                        "has no dev companion, so variant (b) is not computed and the "
                        "literature-standard value must not be quoted in its place",
            },
            "optimal_rule": lit["optimal_rule"],
        }
    op_c = X.risk_coverage_full(dev_scores, eval_scores, correct)
    ops = X.e_aurc(op_c["coverage"], op_c["risk"], correct)
    return {
        "literature_standard": {
            **X.aurc_with_range(self_c["coverage"], self_c["risk"]),
            "e_aurc": lit["e_aurc"], "aurc_optimal_baseline": lit["aurc_optimal"],
            "n_points": len(self_c["coverage"]),
            "definition": "variant (a): the evaluation split's own score ranking, top-k acceptance",
            "caveat": "not the deployed rule; it uses the evaluation labels' own ranking order and "
                      "therefore reads optimistically relative to a dev-set threshold",
        },
        "operation_faithful": {
            **X.aurc_with_range(op_c["coverage"], op_c["risk"]),
            "e_aurc": ops["e_aurc"], "aurc_optimal_baseline": ops["aurc_optimal"],
            "n_points": op_c["n_eval"] and len([r for r in op_c["risk"] if np.isfinite(r)]),
            "n_dev": op_c["n_dev"],
            "definition": "variant (b): dev quantiles swept at 1/n_dev intervals, thresholds from "
                          "dev only -- the rule the paper actually deploys",
        },
        "optimal_rule": lit["optimal_rule"],
        "both_variants_note": "the two values can differ; each is reported under its own name "
                              "rather than merged (v02 section 5 procedure 3)",
    }
