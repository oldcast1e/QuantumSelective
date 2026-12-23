"""E1 option 3: freeze the operating point on development, evaluate it ONCE on an external test.

Design source: docs/03_protocols/02_P1P2_보강실험_설계_v02.md section 4 ("구체적 절차 (안 3, 1차)"), with the
one-shot enforcement device of section 2.2 and the statistical conventions of section 2.3.

What this script does and, more importantly, what it refuses to do
-----------------------------------------------------------------
The review objection (M1 / P1-1) is that the headline coverage c* = 0.567 was read off the same
split it was selected on.  So here the threshold is chosen on dev and nothing else: val is not
consulted for any threshold, and the external test split is never swept for a maximum.  Each
operating point is applied to the test split exactly once, and the achieved coverage is reported
next to the target it was asked for -- never in place of it.

Three quantities come out of it (section 4 "목적"):
  1. what a dev-frozen operating point actually delivers on evaluation data it never saw;
  2. how far the previously published retrospective summary c*_val sits from the external
     performance of a fixed operating point.  This difference is reported as a difference.  It is
     NOT a selection-bias estimate: it also contains the distribution difference between two
     sources, the gap between a dev-chosen and a val-chosen threshold, and sampling variation, and
     this design cannot decompose them (v02 section 4, procedure 3);
  3. whether the threshold choice can structurally reach the final evaluation labels -- answered by
     the overlap matrix, which for option 3 is zero by construction because the test rows come from
     a different file.

Status note carried into every output: the 719-instance four-way re-partition (option 1) is an
INTERNAL SENSITIVITY ANALYSIS and lives in `p1_e1_four_way.py`.  Only option 3 can complete P1-1.

Random-number convention (v02 section 2.5)
------------------------------------------
Measurement stream `default_rng(10_000 + seed)`, drawn dev -> val -> test, with `process_signals`
continuing on it in the legacy dev-then-val order *before* the test split is drawn.  That ordering
is deliberate: it leaves every dev and val number bit-identical to `core_main_L3_s1024_noiseless`
(checked, not assumed, in `reproduction_check`) and appends the external split at the end of the
stream.  Statistical resampling uses the dedicated stream `default_rng(70_000 + seed)`.

Usage (qja env):
  python scripts/10_experiments/p1_e1_test_eval.py --seeds 0 --tag e1_smoke --n-boot 2000
  python scripts/10_experiments/p1_e1_test_eval.py --seeds 0 1 2 3 4 --tag p1_e1_main --sgr
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sqa_core as S          # noqa: E402  (read-only)
import p1_core_ext as X       # noqa: E402
import p1_e1_data as D1       # noqa: E402

REFERENCE_CORE = "core_main_L3_s1024_noiseless.json"
PRIMARY_BASELINE = "logreg"            # PCA-8 multinomial logistic regression (v02 section 4)
REFERENCE_BASELINE = "logreg_raw64"    # the raw-64-pixel reference line
GATE_SIGNAL = "margin"                 # the gate signal of the frozen operating points


# --------------------------------------------------------------------------------------
# pre-registration gate (v02 section 2.2 item 2)
# --------------------------------------------------------------------------------------
def prereg_gate(expected_sha: str | None, allow_missing: bool) -> dict:
    """Refuse to evaluate the test split if the frozen pre-registration cannot be identified.

    The design makes the test evaluation conditional on a frozen document whose hash goes into
    every output.  The document is a separate deliverable of the execution stage, so this gate
    reports its three possible states honestly rather than inventing one: present and matching,
    present but different from `--prereg-sha256` (refuse), or absent (refuse unless the caller
    states explicitly that it is evaluating ahead of the freeze).
    """
    sha = X.prereg_sha256()
    state = {"prereg_path": X.rel(X.PREREG_PATH), "prereg_sha256": sha,
             "expected_sha256": expected_sha}
    if sha is None:
        if not allow_missing:
            raise SystemExit(
                f"the frozen pre-registration {X.PREREG_PATH} does not exist. v02 section 2.2 "
                "makes the test evaluation conditional on it. Create it, or pass "
                "--allow-missing-prereg to record explicitly that this run preceded the freeze.")
        state.update(prereg_frozen=False, gate="passed_without_prereg",
                     note="no frozen pre-registration existed at run time; this run is recorded "
                          "as preceding the freeze and its status in the manuscript follows that "
                          "fact (v02 section 2.2 item 4)")
        return state
    if expected_sha is not None and sha != expected_sha:
        raise SystemExit(f"pre-registration hash mismatch: expected {expected_sha}, found {sha}. "
                         "v02 section 2.2 item 2 requires the run to be refused.")
    state.update(prereg_frozen=True, gate="passed")
    return state


# --------------------------------------------------------------------------------------
# resampling helpers (v02 section 2.3 `bootstrap_over_instances`, paired)
# --------------------------------------------------------------------------------------
def _boot_indices(rng, n: int, n_boot: int, block: int = 500):
    """Yield resample index blocks, so 10 000 draws over 1500 rows never materialise at once."""
    done = 0
    while done < n_boot:
        b = min(block, n_boot - done)
        yield rng.integers(0, n, size=(b, n))
        done += b


def paired_selective_diff_ci(accept: np.ndarray, correct_q: np.ndarray, correct_cls: np.ndarray,
                             rng, n_boot: int = 10_000, alpha: float = 0.05) -> dict:
    """95% interval for D = selective accuracy of the gated VQC - full accuracy of the baseline.

    Both terms are computed inside the SAME instance resample (v02 section 4, procedure 2-bis), so
    the baseline's own sampling variation enters the interval of the difference.  That is the
    design's replacement for the deleted "use the lower confidence bound of the baseline accuracy
    as the target" variant, which would have loosened the bar instead of tightening it.

    Draws whose acceptance set is empty leave the selective accuracy undefined; they are kept as
    NaN and counted rather than silently re-drawn (section 10.4).

    Inference target: sampling uncertainty conditional on the trained model.  Re-training variation
    is not propagated.
    """
    accept = np.asarray(accept, dtype=bool)
    cq = np.asarray(correct_q, dtype=bool)
    cc = np.asarray(correct_cls, dtype=bool)
    n = len(accept)
    n_sel = int(accept.sum())
    point_sel = float(cq[accept].mean()) if n_sel else float("nan")
    point_cls = float(cc.mean())
    draws = np.empty(n_boot, dtype=np.float64)
    pos = 0
    for idx in _boot_indices(rng, n, n_boot):
        a = accept[idx]
        k = a.sum(axis=1)
        num = (cq[idx] & a).sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            sel = np.where(k > 0, num / np.maximum(k, 1), np.nan)
        draws[pos: pos + len(idx)] = sel - cc[idx].mean(axis=1)
        pos += len(idx)
    ok = np.isfinite(draws)
    q = (np.quantile(draws[ok], [alpha / 2, 1 - alpha / 2]) if ok.sum() > 1
         else np.array([np.nan, np.nan]))
    return {
        "selective_accuracy_vqc": point_sel,
        "baseline_full_accuracy": point_cls,
        "D_point": point_sel - point_cls,
        "D_ci_low": float(q[0]), "D_ci_high": float(q[1]),
        "D_ci_excludes_zero": bool(np.isfinite(q).all() and (q[0] > 0 or q[1] < 0)),
        "D_ci_sign": ("positive" if np.isfinite(q[0]) and q[0] > 0 else
                      "negative" if np.isfinite(q[1]) and q[1] < 0 else "contains_zero"),
        "n_boot": int(n_boot), "n_boot_valid": int(ok.sum()), "n_instances": n,
        "n_selected_point": n_sel,
        "kind": "bootstrap_over_instances (paired: both terms share each resample)",
        "inference_target": "sampling uncertainty conditional on the trained model; re-training "
                            "variation is not propagated",
        "reporting_rule": "report the point estimate and the interval; do not reduce this to a "
                          "binary reached / not-reached verdict (v02 section 4, 2-bis)",
    }


def cluster_bootstrap_seed_mean(per_seed: list, rng, n_boot: int = 10_000,
                                alpha: float = 0.05) -> dict:
    """`bootstrap_cluster`: resample the shared test rows once, then recompute all seeds.

    The external test split is common to every seed, so the five seed results are correlated
    through the test sample.  One resample is drawn and every seed is recomputed on it, which keeps
    that correlation.  Only the instances are resampled; the five trained models are fixed, so this
    interval does NOT carry re-training variation and its inference target is stated as
    "sampling uncertainty conditional on the five trained models" (v02 section 2.3).
    """
    if not per_seed:
        return {"note": "no seeds"}
    n = len(per_seed[0]["accept"])
    acc = np.stack([np.asarray(d["accept"], dtype=bool) for d in per_seed])
    cq = np.stack([np.asarray(d["correct_q"], dtype=bool) for d in per_seed])
    cc = np.stack([np.asarray(d["correct_cls"], dtype=bool) for d in per_seed])
    cov_d, sel_d, dif_d = [], [], []
    for idx in _boot_indices(rng, n, n_boot):
        a = acc[:, idx]                             # (S, b, n)
        k = a.sum(axis=2)
        num = (cq[:, idx] & a).sum(axis=2)
        with np.errstate(invalid="ignore", divide="ignore"):
            sel = np.where(k > 0, num / np.maximum(k, 1), np.nan)
        base = cc[:, idx].mean(axis=2)
        cov_d.append((k / n).mean(axis=0))
        sel_d.append(np.nanmean(sel, axis=0))
        dif_d.append(np.nanmean(sel - base, axis=0))

    def ci(v, label):
        v = np.concatenate(v)
        ok = np.isfinite(v)
        q = (np.quantile(v[ok], [alpha / 2, 1 - alpha / 2]) if ok.sum() > 1
             else np.array([np.nan, np.nan]))
        return {f"{label}_ci_low": float(q[0]), f"{label}_ci_high": float(q[1]),
                f"{label}_boot_mean": float(v[ok].mean()) if ok.sum() else float("nan"),
                f"{label}_n_boot_valid": int(ok.sum())}

    out = {"kind": "bootstrap_cluster", "n_boot": int(n_boot), "n_seeds": len(per_seed),
           "n_test_instances": int(n),
           "inference_target": "sampling uncertainty conditional on the five trained models; "
                               "instances are resampled, the models are not re-trained",
           "footnote": "the five seeds share one external test split, so their results are "
                       "correlated through the test sample (v02 section 4, procedure 6)"}
    out.update(ci(cov_d, "achieved_coverage"))
    out.update(ci(sel_d, "selective_accuracy"))
    out.update(ci(dif_d, "D"))
    return out


# --------------------------------------------------------------------------------------
# classical arms applied to a split they were not fitted on
# --------------------------------------------------------------------------------------
def classical_probs(models: dict, x_pca: np.ndarray, x_raw: np.ndarray | None) -> dict:
    """Probabilities of the four classical arms on an arbitrary feature matrix.

    `sqa_core.classical_baselines` returns dev and val probabilities only, so the external split
    needs the fitted objects themselves -- which is exactly what E0's `fit_classical_states` /
    `results/models/*_classical.joblib` contract exists for (v02 section 2.6).
    """
    out = {}
    cents = models["centroid"]["centroids"]
    d2 = ((x_pca[:, None, :] - cents[None]) ** 2).sum(axis=2)
    z = -d2 / max(d2.std(), 1e-9)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    out["centroid"] = e / e.sum(axis=1, keepdims=True)
    out["logreg"] = models["logreg"].predict_proba(x_pca)
    mm = models["mlp_matched"]
    net = S.MLP(x_pca.shape[1], mm["hidden"], S.N_CLASSES).double()
    net.load_state_dict({k: torch.tensor(v) for k, v in mm["state_dict"].items()})
    with torch.no_grad():
        out["mlp_matched"] = torch.softmax(net(torch.tensor(x_pca, dtype=torch.float64)), 1).numpy()
    if x_raw is not None and "logreg_raw64" in models:
        out["logreg_raw64"] = models["logreg_raw64"].predict_proba(x_raw)
    return out


def margin_of(p: np.ndarray) -> np.ndarray:
    srt = np.sort(p, axis=1)[:, ::-1]
    return srt[:, 0] - srt[:, 1]


def raw_pixel_external(seed: int, ext_x_int: np.ndarray) -> tuple[np.ndarray, float]:
    """External rows under the raw-pixel scaler of `build_split_rawpixel`, bit-identity checked.

    `build_split_rawpixel` keeps its scaler local too.  Refitting it on the same training rows is
    only legitimate if it reproduces the stored transform exactly, so the maximum absolute error
    against `build_split_rawpixel(seed)` is returned and recorded by the caller.
    """
    from sklearn.preprocessing import StandardScaler
    (rx_tr, _), (rx_dev, _), (rx_val, _) = S._three_way_indices(seed)
    sc = StandardScaler().fit(rx_tr)
    ref = S.build_split_rawpixel(seed)
    err = max(float(np.abs(sc.transform(rx_tr) - ref.x_tr).max()),
              float(np.abs(sc.transform(rx_dev) - ref.x_dev).max()),
              float(np.abs(sc.transform(rx_val) - ref.x_val).max()))
    return sc.transform(np.asarray(ext_x_int, dtype=np.float64)), err


# --------------------------------------------------------------------------------------
# SGR (v02 section 4, optional)
# --------------------------------------------------------------------------------------
def sgr_select(dev_scores: np.ndarray, dev_correct: np.ndarray, r_star: float,
               delta: float = 0.05) -> dict:
    """Selection with Guaranteed Risk on the dev split: largest coverage whose risk bound <= r*.

    Walks every dev threshold at 1/n resolution instead of bisecting, so no monotonicity of the
    bound in coverage has to be assumed.  The bound is the Clopper-Pearson upper limit on the dev
    selective risk at level `delta`.

    This is a comparison alternative, not a validated guarantee (v02 section 4): the external test
    comes from a different source, and r* is itself an estimate, so the guarantee's premises are
    weakened twice over.  A guaranteed coverage of 0 is a reportable outcome, not a failure.
    """
    from scipy.stats import beta
    s = np.asarray(dev_scores, dtype=np.float64)
    c = np.asarray(dev_correct, dtype=bool)
    n = len(s)
    rows = []
    for k in range(1, n + 1):
        t = S.threshold_for_coverage(s, k / n)
        m = s >= t
        ns = int(m.sum())
        if ns == 0:
            continue
        err = int((~c[m]).sum())
        # Clopper-Pearson upper bound on the error rate
        ub = 1.0 if err == ns else float(beta.ppf(1.0 - delta, err + 1, ns - err))
        rows.append({"threshold": float(t), "dev_coverage": ns / n, "n_selected": ns,
                     "dev_risk": err / ns, "risk_upper_bound": ub, "feasible": bool(ub <= r_star)})
    ok = [r for r in rows if r["feasible"]]
    best = max(ok, key=lambda r: r["dev_coverage"]) if ok else None
    return {
        "r_star": float(r_star), "delta": float(delta), "n_dev": n,
        "guaranteed_coverage": best["dev_coverage"] if best else 0.0,
        "threshold": best["threshold"] if best else None,
        "feasible_exists": bool(best is not None),
        "bound": "Clopper-Pearson upper limit on the dev selective risk",
        "status": "comparison alternative; NOT a validated guarantee (v02 section 4). A "
                  "guaranteed coverage of 0 is reported as such.",
    }


# --------------------------------------------------------------------------------------
def op_point_eval(name: str, target: float | None, thr: float,
                  scores_test: np.ndarray, corr_q: np.ndarray,
                  cls_correct: dict, rng, n_boot: int) -> dict:
    """One frozen operating point applied to the test split exactly once."""
    if target is None:
        return {"op_point": name, "target_coverage": None,
                "note": "undefined for this seed (c*_dev was not attained on dev); no test "
                        "evaluation was performed for it"}
    m = np.asarray(scores_test) >= thr
    n, ns = len(m), int(m.sum())
    k = int(corr_q[m].sum())
    out = {
        "op_point": name, "target_coverage": float(target), "threshold": float(thr),
        "n_test": n, "n_selected": ns,
        "achieved_coverage": ns / n,
        "n_correct": k,
        "selective_accuracy": (k / ns) if ns else float("nan"),
        "selective_risk": (1.0 - k / ns) if ns else float("nan"),
        "wilson_lower_95": S.wilson_lower(k, ns),
        "rule_of_three_upper_error": S.rule_of_three(ns) if ns and k == ns else None,
        "selection_rule": "threshold taken from dev at this target coverage and applied once; "
                          "the test split was not swept for a maximum",
        "baselines": {},
    }
    for bname, bcorr in cls_correct.items():
        out["baselines"][bname] = paired_selective_diff_ci(m, corr_q, bcorr, rng, n_boot=n_boot)
    # system view (shared with E7): VQC on the accepted part, primary baseline on the delegated part
    bc = cls_correct[PRIMARY_BASELINE]
    out["delegation"] = {
        "n_delegated": int((~m).sum()),
        "baseline_accuracy_on_delegated_subset":
            float(bc[~m].mean()) if (~m).any() else float("nan"),
        "baseline_accuracy_on_accepted_subset": float(bc[m].mean()) if ns else float("nan"),
        "system_accuracy_vqc_then_baseline":
            float((np.where(m, corr_q, bc)).mean()),
        "baseline_full_accuracy": float(bc.mean()),
        "note": "guards against reading a selective accuracy on an accepted subset as a "
                "full-coverage number (review M6)",
    }
    return out


def load_or_train_vqc(seed: int, cfg: dict) -> tuple[torch.Tensor, dict, dict]:
    """Prefer E0's preserved VQC state; fall back to the identical deterministic training run."""
    p = X.MODELS_DIR / f"{cfg['model_tag']}_seed{seed}_vqc.npz"
    if p.exists():
        with np.load(p, allow_pickle=False) as z:
            w = torch.tensor(z["weights"], dtype=torch.float64)
            tinfo = json.loads(str(z["train_info_json"]))
            nl = int(z["n_layers"])
        if nl != cfg["layers"]:
            raise SystemExit(f"{p} holds n_layers={nl}, but this run asks for {cfg['layers']}")
        return w, tinfo, {"model_source": "loaded from E0 model state", "path": X.rel(p),
                          "sha256": X.sha256_file(p)}
    split = X.build_split_three_way_ids(seed)
    w, tinfo = S.train_vqc(split, seed, n_layers=cfg["layers"], steps=cfg["steps"])
    return w, tinfo, {
        "model_source": "re-trained in this script (no E0 model state found)",
        "path": None,
        "equivalence_note": "sqa_core.train_vqc is deterministic given the seed "
                            "(torch.manual_seed(seed) then 0.1*randn), so this reproduces the "
                            "weights E0 would have stored; reproduction_check verifies it against "
                            "the stored aggregates",
        "searched": X.rel(p)}


def reproduction_check(row: dict, seed: int, cfg: dict) -> dict:
    """dev/val must still be bit-identical to the published run (v02 section 2.5, single criterion).

    If the external split had disturbed the measurement stream or the preprocessing, these items
    would move.  A mismatch stops E1 instead of being explained away.
    """
    chk = {"reference_file": REFERENCE_CORE, "criterion": "max absolute error 0.0 (bit-identical)",
           "items": {}, "note": None}
    p = S.RESULTS / REFERENCE_CORE
    if not p.exists() or cfg["shots"] != 1024 or cfg["layers"] != 3 or cfg["depol"] != 0.0:
        chk["note"] = "no stored aggregate matches this configuration; nothing to compare"
        chk["reference_file"] = None
        return chk
    ref = next((r for r in json.loads(p.read_text(encoding="utf-8"))["runs"]
                if r["seed"] == seed), None)
    if ref is None:
        chk["note"] = f"seed {seed} is not in {REFERENCE_CORE}"
        return chk

    def cmp(name, mine, theirs):
        chk["items"][name] = ({"max_abs_err": None, "note": "missing on one side"}
                              if mine is None or theirs is None
                              else {"max_abs_err": float(abs(float(mine) - float(theirs)))})

    for k in ("accuracy_val", "accuracy_dev", "accuracy_val_exact", "ece_val", "brier_val"):
        cmp(f"quantum.{k}", row["quantum_val_dev"].get(k), ref["quantum"].get(k))
    for n, d in ref["signals"].items():
        if n in row["signals_val"]:
            cmp(f"signals_val.{n}.auroc", row["signals_val"][n]["auroc"], d["auroc"])
    for n, d in ref["classical"].items():
        if n in row["classical_val_dev"]:
            for k in ("accuracy_val", "accuracy_dev", "auroc_margin"):
                cmp(f"classical.{n}.{k}", row["classical_val_dev"][n].get(k), d.get(k))
    errs = [v["max_abs_err"] for v in chk["items"].values() if v.get("max_abs_err") is not None]
    chk["max_abs_err_overall"] = float(max(errs)) if errs else None
    chk["n_items"] = len(errs)
    chk["passed"] = bool(errs and max(errs) == 0.0)
    chk["items_above_zero"] = {k: v["max_abs_err"] for k, v in chk["items"].items()
                               if v.get("max_abs_err")}
    if not chk["passed"]:
        chk["note"] = ("mismatch: do NOT attribute this to the random-number convention without "
                       "ruling out library versions, floating-point accumulation order and code "
                       "changes; resolve the cause before using these test numbers "
                       "(v02 section 2.5)")
    return chk


def distribution_comparison(split, ext_raw_int: np.ndarray, seed: int) -> dict:
    """Measure the shift instead of naming it in advance (v02 section 4).

    The design forbids calling the difference between the two sources "mild" or "covariate" before
    measuring it, so this reports label proportions and first and second moments of both the raw
    pixel values and the angle-encoded components, and leaves the interpretation to the result.
    """
    def moments(a):
        a = np.asarray(a, dtype=np.float64)
        return {"mean_over_features": float(a.mean()),
                "std_over_features": float(a.std()),
                "per_feature_mean": a.mean(axis=0).tolist(),
                "per_feature_std": a.std(axis=0).tolist()}

    def labels(y):
        v, c = np.unique(np.asarray(y), return_counts=True)
        n = len(y)
        return {"counts": {str(int(a)): int(b) for a, b in zip(v, c)},
                "proportions": {str(int(a)): float(b / n) for a, b in zip(v, c)}}

    (rx_tr, _), (rx_dev, _), (rx_val, _) = S._three_way_indices(seed)
    return {
        "labels": {"train": labels(split.y_tr), "dev": labels(split.y_dev),
                   "val": labels(split.y_val), "test": labels(split.y_test)},
        "raw_pixels_0_16": {"train": moments(rx_tr), "val": moments(rx_val),
                            "test": moments(ext_raw_int)},
        "angle_encoded_components": {"train": moments(split.x_tr), "val": moments(split.x_val),
                                     "test": moments(split.x_test)},
        "statement_rule": "the test split comes from a different source; identical distribution is "
                          "not assumed, and the type and size of any shift are reported only from "
                          "these measurements (v02 section 4)",
    }


# --------------------------------------------------------------------------------------
def run_one(seed: int, prep: dict, cfg: dict) -> dict:
    t0 = time.time()
    ext_x = np.asarray(prep["x_int"], dtype=np.float64)
    split = X.build_split_external(seed, ext_x, prep["y"], D1.SOURCE_TRA,
                                   external_index=prep["orig_index"])
    x_raw_ext, raw_err = raw_pixel_external(seed, prep["x_int"])
    raw_split = S.build_split_rawpixel(seed)

    split_ref = X.export_split_indices(split, seed, "3way_plus_external")
    preproc_ref = X.export_preprocessor(split, seed, "3way_plus_external")

    w, tinfo, model_ref = load_or_train_vqc(seed, cfg)
    p_dev = S.vqc_exact_probs(split.x_dev, w, cfg["layers"], cfg["depol"])
    p_val = S.vqc_exact_probs(split.x_val, w, cfg["layers"], cfg["depol"])
    p_test = S.vqc_exact_probs(split.x_test, w, cfg["layers"], cfg["depol"])

    # ---- measurement stream: dev and val exactly as published, then the external split ----
    rng = np.random.default_rng(X.MEASUREMENT_STREAM_OFFSET + seed)
    rec_dev = S.sample_shots(p_dev, cfg["shots"], rng, n_chunks=cfg["chunks"])
    rec_val = S.sample_shots(p_val, cfg["shots"], rng, n_chunks=cfg["chunks"])
    sig_dev = S.process_signals(rec_dev, rng)
    sig_val = S.process_signals(rec_val, rng)
    sig_dev.update(S.posthoc_quantum_signals(rec_dev))
    sig_val.update(S.posthoc_quantum_signals(rec_val))
    # the legacy stream position is now past every published draw; the test split is appended
    rec_test = S.sample_shots(p_test, cfg["shots"], rng, n_chunks=cfg["chunks"])
    sig_test = S.process_signals(rec_test, rng)
    sig_test.update(S.posthoc_quantum_signals(rec_test))

    corr_dev = rec_dev["p_hat"].argmax(1) == split.y_dev
    corr_val = rec_val["p_hat"].argmax(1) == split.y_val
    corr_test = rec_test["p_hat"].argmax(1) == split.y_test

    # ---- classical arms: the fitted objects, verified against the published probabilities ----
    states = X.fit_classical_states(split, seed, tinfo["n_params"], raw_split=raw_split)
    models = states["models"]
    pr = {w_: classical_probs(models, getattr(split, f"x_{w_}"),
                              {"dev": raw_split.x_dev, "val": raw_split.x_val}.get(w_))
          for w_ in ("dev", "val")}
    pr["test"] = classical_probs(models, split.x_test, x_raw_ext)

    cls_val_dev, cls_test, cls_correct_test = {}, {}, {}
    for name in pr["test"]:
        c_dev = pr["dev"][name].argmax(1) == split.y_dev if name in pr["dev"] else None
        c_val = pr["val"][name].argmax(1) == split.y_val if name in pr["val"] else None
        c_te = pr["test"][name].argmax(1) == split.y_test
        cls_correct_test[name] = c_te
        cls_val_dev[name] = {
            "accuracy_dev": float(c_dev.mean()) if c_dev is not None else None,
            "accuracy_val": float(c_val.mean()) if c_val is not None else None,
            "auroc_margin": (S.auroc(margin_of(pr["val"][name]), c_val)
                             if c_val is not None else None),
        }
        # same-coverage comparison repeated on test: each arm gated by its OWN margin, dev threshold
        m_dev, m_te = margin_of(pr["dev"][name]), margin_of(pr["test"][name])
        own = []
        for c in S.COVERAGE_GRID:
            t = S.threshold_for_coverage(m_dev, c)
            mm = m_te >= t
            ns, kk = int(mm.sum()), int(c_te[mm].sum())
            own.append({"target_coverage": c, "achieved_coverage": ns / len(mm),
                        "n_selected": ns, "selective_accuracy": (kk / ns) if ns else float("nan"),
                        "wilson_lower_95": S.wilson_lower(kk, ns)})
        cls_test[name] = {"accuracy_test": float(c_te.mean()),
                          "ece_test": S.ece(pr["test"][name], split.y_test),
                          "brier_test": S.brier(pr["test"][name], split.y_test),
                          "auroc_margin_test": S.auroc(m_te, c_te),
                          "own_margin_gate_on_test": own}

    # ---- step 1: the operating point is frozen on dev, and only on dev ---------------------
    s_dev = np.asarray(sig_dev[GATE_SIGNAL], dtype=np.float64)
    s_val = np.asarray(sig_val[GATE_SIGNAL], dtype=np.float64)
    s_test = np.asarray(sig_test[GATE_SIGNAL], dtype=np.float64)
    rc_dev = S.risk_coverage(s_dev, s_dev, corr_dev)
    c_star_dev = S.break_even_coverage(rc_dev, cls_val_dev[PRIMARY_BASELINE]["accuracy_dev"])
    # the raw-64-pixel arm is the reference line, not the primary comparator: its dev break-even
    # coverage is reported but never used to place an operating point (v02 section 4, procedure 1)
    c_star_dev_reference = S.break_even_coverage(
        rc_dev, cls_val_dev[REFERENCE_BASELINE]["accuracy_dev"])
    t_dev_target = c_star_dev.get("target_coverage") if c_star_dev.get("achieved") else None
    targets = {"0.3": 0.3, "0.5": 0.5, "c_star_dev": t_dev_target}
    thresholds = {k: (S.threshold_for_coverage(s_dev, v) if v is not None else float("nan"))
                  for k, v in targets.items()}

    # ---- step 2 / 2-bis: ONE evaluation on the external test ------------------------------
    boot_rng = np.random.default_rng(X.BOOTSTRAP_STREAM_OFFSET + seed)
    base_corr = {k: v for k, v in cls_correct_test.items()
                 if k in (PRIMARY_BASELINE, REFERENCE_BASELINE)}
    op_eval = {k: op_point_eval(k, targets[k], thresholds[k], s_test, corr_test,
                               base_corr, boot_rng, cfg["n_boot"])
               for k in X.OP_POINT_NAMES}

    # ---- step 3: the retrospective summary next to the external performance ---------------
    rc_val = S.risk_coverage(s_dev, s_val, corr_val)
    c_star_val = S.break_even_coverage(rc_val, cls_val_dev[PRIMARY_BASELINE]["accuracy_val"])
    ext = op_eval["c_star_dev"]
    retro = {
        "i_c_star_val_retrospective": c_star_val,
        "ii_c_star_dev": c_star_dev,
        "iii_test_at_c_star_dev": {
            "target_coverage": ext.get("target_coverage"),
            "achieved_coverage": ext.get("achieved_coverage"),
            "selective_accuracy": ext.get("selective_accuracy"),
            "D": (ext.get("baselines", {}).get(PRIMARY_BASELINE, {}) or {}),
        },
        "difference_i_minus_iii": (
            None if (not c_star_val.get("achieved") or ext.get("achieved_coverage") is None)
            else float(c_star_val["c_star"] - ext["achieved_coverage"])),
        "interpretation_rule":
            "(i) minus (iii) is the difference between a retrospective summary and the external "
            "performance of a fixed operating point. It is NOT an estimate of selection bias: it "
            "also contains the distribution difference between the two sources, the gap between a "
            "dev-chosen and a val-chosen threshold, and sampling variation, and this design does "
            "not decompose them. The words 'bias' and 'bias magnitude' are not used for it "
            "(v02 section 4, procedure 3).",
    }

    # ---- step 5 material and the instance-level dump --------------------------------------
    names = [n for n in X.SIGNAL_ORDER if n in sig_test and n in sig_dev]
    inst = X.dump_instances(
        X.INSTANCES_DIR / f"{cfg['tag']}_seed{seed}_test.npz",
        source_name=np.asarray(split.source_per_split["test"]),
        orig_index=np.asarray(split.orig_index["test"], dtype=np.int32),
        instance_id=np.asarray(split.ids["test"]),
        y_true=np.asarray(split.y_test, dtype=np.int8),
        y_pred=rec_test["p_hat"].argmax(1).astype(np.int8),
        correct=np.asarray(corr_test, dtype=bool),
        correct_basis=np.asarray(f"counts@{cfg['shots']}" if cfg["shots"] else "p_exact"),
        p_exact=np.asarray(p_test, dtype=np.float64),
        counts=rec_test["counts"], shots=np.asarray(cfg["shots"], dtype=np.int64),
        op_point_names=np.asarray(list(X.OP_POINT_NAMES)),
        op_point_targets=np.asarray([targets[k] if targets[k] is not None else np.nan
                                     for k in X.OP_POINT_NAMES], dtype=np.float64),
        op_point_thresholds=np.asarray(
            [[thresholds[k] for k in X.OP_POINT_NAMES] for _ in names], dtype=np.float64),
        **X.stack_signal_arrays(sig_dev, sig_test, names))

    row = {
        "seed": seed,
        "config": {"n_layers": cfg["layers"], "shots": cfg["shots"], "depolarizing": cfg["depol"],
                   "shot_chunks": cfg["chunks"], "split_protocol": "3way_plus_external",
                   "gate_signal": GATE_SIGNAL, "primary_baseline": PRIMARY_BASELINE,
                   "n_boot": cfg["n_boot"]},
        "split_meta": split.meta,
        "model": model_ref,
        "preproc_checks": {
            "pca_angle_chain_max_abs_err_vs_build_split":
                split.meta["preproc_consistency_max_abs_err_vs_build_split"],
            "raw_pixel_scaler_max_abs_err_vs_build_split_rawpixel": raw_err,
            "classical_state_max_abs_err_vs_classical_baselines":
                states["max_abs_err_vs_classical_baselines"],
            "classical_state_bit_identical": states["all_bit_identical"],
        },
        "quantum_val_dev": {
            "n_params": tinfo["n_params"],
            "accuracy_dev": float(corr_dev.mean()),
            "accuracy_val": float(corr_val.mean()),
            "accuracy_val_exact": float((p_val.argmax(1) == split.y_val).mean()),
            "ece_val": S.ece(rec_val["p_hat"], split.y_val),
            "brier_val": S.brier(rec_val["p_hat"], split.y_val),
        },
        "quantum_test": {
            "n_test": int(len(split.y_test)),
            "accuracy_test": float(corr_test.mean()),
            "accuracy_test_exact": float((p_test.argmax(1) == split.y_test).mean()),
            "ece_test": S.ece(rec_test["p_hat"], split.y_test),
            "brier_test": S.brier(rec_test["p_hat"], split.y_test),
            "auroc_margin_test": S.auroc(s_test, corr_test),
            "separation_margin_test": S.separation(s_test, corr_test),
        },
        "signals_val": {n: {"auroc": S.auroc(np.asarray(sig_val[n]), corr_val)} for n in names},
        "signals_test": {n: {"auroc": S.auroc(np.asarray(sig_test[n]), corr_test),
                             "separation": S.separation(np.asarray(sig_test[n]), corr_test)}
                         for n in names},
        "signals_obtained": names,
        "signals_not_obtained_on_external_test": [n for n in X.SIGNAL_ORDER if n not in names],
        "classical_val_dev": cls_val_dev,
        "classical_test": cls_test,
        "dev_operating_point": {
            "classical_dev_accuracy_primary": cls_val_dev[PRIMARY_BASELINE]["accuracy_dev"],
            "classical_dev_accuracy_reference": cls_val_dev[REFERENCE_BASELINE]["accuracy_dev"],
            "c_star_dev": c_star_dev,
            "c_star_dev_vs_reference_baseline": c_star_dev_reference,
            "targets": targets, "thresholds": thresholds,
            "note": "val was not consulted for any threshold; the conservative variant that used "
                    "the lower confidence bound of the baseline accuracy as the target is deleted "
                    "(v02 section 4, procedure 1)",
        },
        "test_one_shot_evaluation": op_eval,
        "retrospective_vs_external": retro,
        "accuracy_co_movement": {
            "quantum_val_minus_test": float(corr_val.mean() - corr_test.mean()),
            "classical_primary_val_minus_test":
                float(cls_val_dev[PRIMARY_BASELINE]["accuracy_val"]
                      - cls_test[PRIMARY_BASELINE]["accuracy_test"]),
            "reading_rule": "if both sides drop together the reading of c* survives; if only one "
                            "drops, that asymmetry is reported as a separate observation "
                            "(v02 section 4)",
        },
        "distribution_comparison": distribution_comparison(split, prep["x_int"], seed),
        "artifacts": {"instances_test": inst, "split_index": split_ref,
                      "preprocessor": preproc_ref},
        "wall_seconds": round(time.time() - t0, 1),
    }
    if cfg["sgr"]:
        r_star = 1.0 - cls_val_dev[PRIMARY_BASELINE]["accuracy_dev"]
        sgr = sgr_select(s_dev, corr_dev, r_star, delta=cfg["sgr_delta"])
        if sgr["threshold"] is not None:
            m = s_test >= sgr["threshold"]
            ns, kk = int(m.sum()), int(corr_test[m].sum())
            sgr["test"] = {"achieved_coverage": ns / len(m), "n_selected": ns,
                           "selective_risk": (1.0 - kk / ns) if ns else float("nan"),
                           "holds_on_test": bool(ns and (1.0 - kk / ns) <= r_star)}
        else:
            sgr["test"] = {"note": "no feasible threshold on dev; nothing was applied to test"}
        row["sgr"] = sgr
    row["reproduction_check"] = reproduction_check(row, seed, cfg)
    # material for the cluster bootstrap: the c*_dev gate on the shared test split.  A seed whose
    # c*_dev was never attained on dev contributes an all-reject mask, which the cluster bootstrap
    # then reports as an undefined selective accuracy rather than as a zero.
    accept_cstar = (s_test >= thresholds["c_star_dev"] if targets["c_star_dev"] is not None
                    else np.zeros(len(s_test), dtype=bool))
    row["_cluster"] = {"accept": accept_cstar, "correct_q": corr_test,
                       "correct_cls": cls_correct_test[PRIMARY_BASELINE]}
    return row


def choice_provenance(cfg: dict) -> list:
    """Table 1 of v02 section 4: which quantity was fixed on which split, and when.

    M1's completion criterion asks for this table directly, so it is emitted as data rather than
    written by hand into the manuscript, and `evaluation_split_used` is the column a reviewer reads
    to see that nothing was tuned on the test rows.
    """
    def row(q, split, when, how, used_test):
        return {"quantity": q, "fixed_on_split": split, "fixed_when": when, "rule": how,
                "evaluation_split_used_in_the_choice": used_test}

    return [
        row("preprocessing (StandardScaler, PCA-8, angle map, clip bounds)", "train",
            "before training, per seed",
            "fitted on the train half only; dev, val and the external test are transformed",
            "none"),
        row("VQC weights", "train (selection on dev)", "E0, per seed",
            "noiseless analytic training; checkpoint chosen by dev accuracy, earlier step on a tie",
            "none"),
        row("classical arms (centroid, logreg, mlp_matched, logreg_raw64)",
            "train (selection on dev for the MLP)", "E0, per seed",
            "identical features and splits as the VQC", "none"),
        row("coverage grid", "fixed by the protocol", "before any run",
            f"sqa_core.COVERAGE_GRID = {list(S.COVERAGE_GRID)}, fixed since the first study",
            "none"),
        row("gate threshold t(c) for every operating point", "dev", "this script, before the "
            "test split is touched",
            "np.quantile(dev margin, 1 - target, method='lower'); ties accepted (score >= t)",
            "none"),
        row("operating points {0.3, 0.5, c*_dev}", "dev",
            "this script, before the test split is touched",
            "0.3 and 0.5 are grid constants; c*_dev is the largest grid coverage at which the dev "
            "selective accuracy reaches the dev full accuracy of the primary baseline. val is not "
            "consulted", "none"),
        row("shot budget / resolution R",
            "fixed by the primary setting", "before any run",
            f"shots={cfg['shots']} in {cfg['chunks']} sub-runs; E1 selects no R",
            "none"),
        row("circuit family and depth", "fixed by the primary setting", "before any run",
            f"AngleEmbedding(rotation='Y') re-upload + StronglyEntanglingLayers, "
            f"n_layers={cfg['layers']}, depolarizing={cfg['depol']}", "none"),
        row("temperature scaling", "not applied here", "n/a",
            "temperature belongs to E4; E1 evaluates the untempered operating point", "none"),
        row("achieved coverage, selective accuracy, selective risk, Wilson bound, D",
            "external test", "once, after everything above was frozen",
            "the frozen thresholds applied a single time; no sweep over the grid on test",
            "outcome only -- the test labels enter no choice"),
    ]


def _d_point(run: dict, op_name: str):
    """The point estimate of D for one seed and one operating point, or None if undefined."""
    v = (run["test_one_shot_evaluation"][op_name].get("baselines", {})
         .get(PRIMARY_BASELINE, {}).get("D_point"))
    return None if v is None or not np.isfinite(v) else float(v)


def overlap_matrix(seeds, prep) -> dict:
    """Seed i's dev against seed j's val and test, as instance-identifier intersections.

    For option 3 the dev-to-test intersection is zero by construction, because the test rows carry
    a different source prefix; printing the whole matrix is what makes that checkable rather than
    asserted (v02 section 4, procedure 5).
    """
    ids = {}
    for s in seeds:
        sp = X.build_split_external(s, np.asarray(prep["x_int"], dtype=np.float64), prep["y"],
                                    D1.SOURCE_TRA, external_index=prep["orig_index"])
        ids[s] = {k: set(v.tolist()) for k, v in sp.ids.items()}
    dev_val = {f"dev{i}_vs_val{j}": len(ids[i]["dev"] & ids[j]["val"])
               for i in seeds for j in seeds}
    dev_test = {f"dev{i}_vs_test{j}": len(ids[i]["dev"] & ids[j]["test"])
                for i in seeds for j in seeds}
    val_val = {f"val{i}_vs_val{j}": len(ids[i]["val"] & ids[j]["val"])
               for i in seeds for j in seeds if i < j}
    train_test = {f"train{i}_vs_test{j}": len(ids[i]["train"] & ids[j]["test"])
                  for i in seeds for j in seeds}
    return {
        "protocol": "3way_plus_external", "seeds": list(seeds),
        "n_per_split": {str(s): {k: len(v) for k, v in ids[s].items()} for s in seeds},
        "dev_vs_val": dev_val, "dev_vs_test": dev_test, "train_vs_test": train_test,
        "val_vs_val_across_seeds": val_val,
        "max_dev_vs_test": max(dev_test.values()), "max_train_vs_test": max(train_test.values()),
        "test_is_common_to_every_seed": True,
        "pooled_resolution_choice":
            "E1 does not select a resolution R at all: the shot budget is fixed at the primary "
            "setting, so no R choice enters these numbers. The design's rule -- pooled R selection "
            "is admissible in option 3 only, option 1 uses per-seed selection -- applies to the "
            "experiments that do select R (v02 section 4, procedure 5), and option 3 is the "
            "configuration in which pooling stops leaking across seeds because the test split is "
            "external and common to every seed",
        "note": "the identifiers are the combined keys source#row, so an intersection across "
                "different sources is impossible by construction; the val-to-val figures show how "
                "much the internal evaluation splits overlap between seeds",
    }


# --------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--shots", type=int, default=1024)
    ap.add_argument("--depol", type=float, default=0.0)
    ap.add_argument("--steps", type=int, default=220)
    ap.add_argument("--chunks", type=int, default=4)
    ap.add_argument("--n-boot", type=int, default=10_000)
    ap.add_argument("--model-tag", type=str, default="p1_main_L3_s1024_noiseless",
                    help="tag of the E0 model state to reuse; re-trains if it is not there")
    ap.add_argument("--tag", type=str, default="p1_e1_main")
    ap.add_argument("--sgr", action="store_true", help="also run the SGR comparison (optional)")
    ap.add_argument("--sgr-delta", type=float, default=0.05)
    ap.add_argument("--no-download", action="store_true")
    ap.add_argument("--prereg-sha256", type=str, default=None)
    ap.add_argument("--allow-missing-prereg", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--reason", type=str, default="")
    a = ap.parse_args()

    cfg = {"layers": a.layers, "shots": a.shots, "depol": a.depol, "steps": a.steps,
           "chunks": a.chunks, "n_boot": a.n_boot, "tag": a.tag, "model_tag": a.model_tag,
           "sgr": a.sgr, "sgr_delta": a.sgr_delta}

    gate = prereg_gate(a.prereg_sha256, a.allow_missing_prereg)
    out_path = S.RESULTS / f"p1_e1_test_eval_{a.tag}.json"
    guard = X.guard_output(out_path, force=a.force, reason=a.reason)

    prep = D1.prepare_external_test(download=not a.no_download)
    if not prep["usable_as_independent_evaluation"]:
        raise SystemExit("the external split did not pass the non-use / duplicate conditions of "
                         "v02 section 4 recommendation 3; see results/p1_e1_external_data.json")
    print(f"external test: n={prep['counts']['n_external_test_final']} "
          f"(removed {prep['counts']['n_removed_as_duplicate']} duplicates of "
          f"{prep['counts']['n_tra_classes_3589']} candidate rows)")

    runs, cluster_in = [], []
    for seed in a.seeds:
        r = run_one(seed, prep, cfg)
        cluster_in.append(r.pop("_cluster"))
        runs.append(r)
        e = r["test_one_shot_evaluation"]["c_star_dev"]
        print(f"[seed {seed}] q_test_acc={r['quantum_test']['accuracy_test']:.4f} "
              f"c*_dev target={e.get('target_coverage')} "
              f"test achieved={e.get('achieved_coverage')} "
              f"sel_acc={e.get('selective_accuracy')} "
              f"repro_err={r['reproduction_check'].get('max_abs_err_overall')} "
              f"({r['wall_seconds']}s)", flush=True)

    cluster = cluster_bootstrap_seed_mean(
        cluster_in, np.random.default_rng(X.BOOTSTRAP_STREAM_OFFSET + 999), n_boot=a.n_boot)
    om = overlap_matrix(a.seeds, prep)
    S.dump(om, X.SPLITS_DIR / "overlap_matrix.json")

    def across(path):
        vals = []
        for r in runs:
            o = r
            for k in path:
                o = (o or {}).get(k) if isinstance(o, dict) else None
            vals.append(o)
        return X.agg([v for v in vals if v is not None])

    summary = {
        "n_external_test": prep["counts"]["n_external_test_final"],
        "quantum_accuracy_test": across(["quantum_test", "accuracy_test"]),
        "quantum_accuracy_val": across(["quantum_val_dev", "accuracy_val"]),
        "classical_primary_accuracy_test": across(["classical_test", PRIMARY_BASELINE,
                                                   "accuracy_test"]),
        "classical_primary_accuracy_val": across(["classical_val_dev", PRIMARY_BASELINE,
                                                  "accuracy_val"]),
        "op_points": {},
        "retrospective": {
            "c_star_val_retrospective":
                across(["retrospective_vs_external", "i_c_star_val_retrospective", "c_star"]),
            "c_star_dev": across(["retrospective_vs_external", "ii_c_star_dev", "c_star"]),
            "test_achieved_at_c_star_dev":
                across(["retrospective_vs_external", "iii_test_at_c_star_dev",
                        "achieved_coverage"]),
            "difference_i_minus_iii":
                across(["retrospective_vs_external", "difference_i_minus_iii"]),
            "interpretation_rule": runs[0]["retrospective_vs_external"]["interpretation_rule"],
        },
    }
    for k in X.OP_POINT_NAMES:
        summary["op_points"][k] = {
            "target_coverage": across(["test_one_shot_evaluation", k, "target_coverage"]),
            "achieved_coverage": across(["test_one_shot_evaluation", k, "achieved_coverage"]),
            "n_selected": across(["test_one_shot_evaluation", k, "n_selected"]),
            "selective_accuracy": across(["test_one_shot_evaluation", k, "selective_accuracy"]),
            "selective_risk": across(["test_one_shot_evaluation", k, "selective_risk"]),
            "wilson_lower_95": across(["test_one_shot_evaluation", k, "wilson_lower_95"]),
            "D_vs_primary_point": across(["test_one_shot_evaluation", k, "baselines",
                                          PRIMARY_BASELINE, "D_point"]),
            "D_vs_primary_ci_low": across(["test_one_shot_evaluation", k, "baselines",
                                           PRIMARY_BASELINE, "D_ci_low"]),
            "D_vs_primary_ci_high": across(["test_one_shot_evaluation", k, "baselines",
                                            PRIMARY_BASELINE, "D_ci_high"]),
            "n_seeds_with_D_ci_above_zero": sum(
                1 for r in runs
                if (r["test_one_shot_evaluation"][k].get("baselines", {})
                    .get(PRIMARY_BASELINE, {}).get("D_ci_sign") == "positive")),
            "n_seeds_with_point_D_nonnegative": sum(
                1 for r in runs
                if _d_point(r, k) is not None and _d_point(r, k) >= 0),
        }
    if a.sgr:
        summary["sgr"] = {
            "guaranteed_coverage": across(["sgr", "guaranteed_coverage"]),
            "n_seeds_feasible_on_dev": sum(1 for r in runs if r.get("sgr", {}).get("feasible_exists")),
            "empirical_hold_count_on_test": sum(
                1 for r in runs if r.get("sgr", {}).get("test", {}).get("holds_on_test")),
            "status": "empirical hold count, NOT a validation of the guarantee: the five seeds are "
                      "not five independent datasets, they share one test split, and the guarantee "
                      "is a statement about repeated application (v02 section 4)",
        }

    all_err = [r["reproduction_check"].get("max_abs_err_overall") for r in runs]
    all_err = [e for e in all_err if e is not None]
    out = {
        "experiment": "p1_e1_test_eval_option3_external",
        "tag": a.tag,
        "design_source": "docs/03_protocols/02_P1P2_보강실험_설계_v02.md section 4 (E1, 안 3)",
        "status_statement": (
            "P1-1 is answered by this external evaluation only. The internal four-way "
            "re-partition of the same 719 instances (p1_e1_four_way.py) is an internal "
            "sensitivity analysis and is never described as an independent evaluation, unseen "
            "data, or operational verification (v02 section 4 recommendation 1)."),
        "one_shot_discipline": {
            "rule": "the dev-frozen thresholds were applied to the external test split exactly "
                    "once; the test split was not swept over the coverage grid for a maximum",
            "prereg_gate": gate, "rerun_bookkeeping": guard,
            "ledger": X.rel(X.LEDGER_PATH),
        },
        "config": cfg,
        "choice_provenance_table": choice_provenance(cfg),
        "external_data": D1.report_dict(prep),
        "provenance": X.provenance_ext(
            split_protocol="3way_plus_external",
            rng_convention=(
                "shots=default_rng(10000+seed), draw order dev->val->test with process_signals "
                "continuing in the legacy dev-then-val order before the test draw, so every "
                "published dev/val number stays bit-identical; statistical bootstrap=dedicated "
                "default_rng(70000+seed), cluster bootstrap default_rng(70999)"),
            model_state={r["seed"]: r["model"] for r in runs},
            dataset_fingerprints={
                D1.SOURCE_TRA: prep["fingerprint"],
                "load_digits_classes_3589": X.dataset_fingerprint(
                    "sklearn.load_digits", *X._digits_pool()[:2])},
            release_bundle=X.file_ref(X.RELEASE_DIR / "manifest.json"),
            rerun_count=guard["rerun_count"]),
        "frozen_config": X.frozen_config(),
        "reproduction_summary": {
            "criterion": "max absolute error 0.0 (bit-identical), v02 section 2.5",
            "scope": "dev and val quantities against core_main_L3_s1024_noiseless.json; adding an "
                     "external test split must not move any published number",
            "max_abs_err_over_seeds": float(max(all_err)) if all_err else None,
            "n_seeds_compared": len(all_err),
            "all_passed": (bool(max(all_err) == 0.0) if all_err else None),
        },
        "summary_over_seeds": summary,
        "cluster_bootstrap": cluster,
        "overlap_matrix": {"path": X.rel(X.SPLITS_DIR / "overlap_matrix.json"),
                           "max_dev_vs_test": om["max_dev_vs_test"],
                           "max_train_vs_test": om["max_train_vs_test"]},
        "runs": runs,
    }
    p = S.dump(out, out_path)
    X.ledger_append({
        "script": "p1_e1_test_eval.py", "tag": a.tag, "output": X.rel(p),
        "output_sha256": X.sha256_file(p), "seeds": list(a.seeds),
        "split_protocol": "3way_plus_external",
        "external_source": D1.SOURCE_TRA,
        "n_external_test": prep["counts"]["n_external_test_final"],
        "n_duplicates_removed": prep["counts"]["n_removed_as_duplicate"],
        "prereg_sha256": gate.get("prereg_sha256"), "prereg_gate": gate.get("gate"),
        "git_commit": out["provenance"]["git_commit"],
        "git_working_tree_dirty_files": out["provenance"]["git_working_tree_dirty_files"],
        "sqa_core_sha256": out["provenance"]["sqa_core_sha256"],
        "rerun_count": guard["rerun_count"], "preserved_as": guard["preserved_as"],
        "previous_sha256": guard["previous_sha256"], "reason": guard["reason"],
    })

    print(f"\nreproduction (dev/val vs published): max abs err = "
          f"{out['reproduction_summary']['max_abs_err_over_seeds']} "
          f"(all_passed={out['reproduction_summary']['all_passed']})")
    for k in X.OP_POINT_NAMES:
        s = summary["op_points"][k]
        print(f"op {k:>10}: target={s['target_coverage']['mean']} "
              f"achieved={s['achieved_coverage']['mean']} "
              f"sel_acc={s['selective_accuracy']['mean']} "
              f"D={s['D_vs_primary_point']['mean']} "
              f"[{s['D_vs_primary_ci_low']['mean']}, {s['D_vs_primary_ci_high']['mean']}]")
    r = summary["retrospective"]
    print(f"retrospective c*_val={r['c_star_val_retrospective']['mean']} vs "
          f"c*_dev={r['c_star_dev']['mean']} vs test achieved="
          f"{r['test_achieved_at_c_star_dev']['mean']} "
          f"(difference (i)-(iii)={r['difference_i_minus_iii']['mean']})")
    print(f"overlap: max dev-vs-test={om['max_dev_vs_test']}, "
          f"max train-vs-test={om['max_train_vs_test']}")
    print("wrote", p)


if __name__ == "__main__":
    main()
