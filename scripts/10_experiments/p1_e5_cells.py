"""E5: re-check the core procedure on an additional task and an additional circuit family.

Design source: docs/03_protocols/02_P1P2_보강실험_설계_v02.md section 8 (E5 / M7 / P1-5), minimum configuration.

What is being asked, and what is deliberately not being asked
------------------------------------------------------------
E5 is not a search for better numbers on a new task.  It checks whether the SIGNS and DIRECTIONS of
three conclusions survive when the task or the circuit family changes (v02 section 8, "목적"):

  (i)   is the break-even coverage positive?
  (ii)  does the sign of the confidence gap hold (mean confidence minus accuracy)?
  (iii) does the classical arm keep its edge at matched coverage?

v01 listed five re-check targets; v02 deleted two of them and this script does not compute them:
  * "is margin within a pre-set delta of confidence?" was an EQUIVALENCE judgement, and v02
    section 2.3 removed equivalence testing altogether.  The paired margin-minus-confidence AUROC
    difference is still reported here as a REFERENCE number with its interval, and no superiority,
    non-inferiority or equivalence is declared from it -- the single confirmatory comparison lives in
    E2, on the primary setting's test split.
  * "does the ECE / gating dissociation keep its direction?" was deleted because one ECE and one
    AUROC per cell cannot establish the direction of a calibration-versus-gating change.  Showing a
    dissociation needs a before/after calibration intervention inside one cell (E4's B0/B1/B2) or a
    correlation structure across many settings (the existing calibration sweep).  Neither is in
    E5's lightweight cells, so this script emits ECE and AUROC as descriptive columns and states
    explicitly that no dissociation claim is made from them.

Minimum configuration (v02 section 8, procedure 2 and the failure-mode section)
------------------------------------------------------------------------------
Two cells, which the audit allowed as the minimum for a NARROW claim:

  * cell A -- (P1 = pendigits, F0 @ L=3): one additional task, same circuit.  pendigits is pen
    trajectory sensor data, not image pixels, so this is a genuinely different dataset and
    modality rather than another label subset of the same image pool.
  * cell B -- (T0 = digits {3,5,8,9}, F1 @ L=9): one additional circuit family, same task.

Both conditions the audit attached to the two-cell minimum are enforced here:
  (a) fixed-operating-point evaluation applies to BOTH cells, not just the task cell;
  (b) the claim is written as "the direction held in these two configurations" and no
      generalisation wording is used.  `claim_scope()` emits that sentence as data.

Fixed-operating-point evaluation (v02 section 8, procedure 4)
-------------------------------------------------------------
For every cell the operating point is fixed on dev and applied to the cell's evaluation split
exactly once.  Each cell's evaluation data and its STATUS are recorded side by side:
  * cell A: pendigits.tes, written by 14 writers who wrote none of pendigits.tra -> independent test;
  * cell B: the UCI optdigits *training* part, which `load_digits` does not contain -> independent
    test (the same split E1 uses, with its non-use and duplicate conditions re-checked).
Neither cell falls back to the "internal sensitivity analysis" or "val-only re-check" tiers, so no
result here is described with those tags.

Interpretation limit carried in every output
--------------------------------------------
F1 @ L=9 changes the entangler block, the rotation set AND the depth at once (the parameter count is
matched to F0's 72, the depth is not).  v02 section 8 therefore forbids reading cell B as the causal
effect of replacing the entangler; it is a comparison between circuit configurations.  Sizes are not
compared across tasks either: a different task difficulty moves c* by construction, so only signs and
directions are judged, and a sign alone is never used to declare equivalence or non-inferiority.

Usage (qja env):
  python scripts/10_experiments/p1_e5_cells.py --cells A --seeds 0 --tag e5_smoke --n-boot 500 \
      --allow-missing-prereg
  python scripts/10_experiments/p1_e5_cells.py --cells A B --seeds 0 1 2 3 4 --tag p1_e5_main \
      --allow-missing-prereg
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sqa_core as S              # noqa: E402  (read-only)
import p1_core_ext as X           # noqa: E402  (E0 common base; read-only)
import p1_e1_data as D1           # noqa: E402  (external optdigits loader; read-only)
import p1_e1_test_eval as E1T     # noqa: E402  (read-only: one definition of the op-point rules)
import p1_e5_task_circuit as TC   # noqa: E402

PRIMARY_BASELINE = "logreg"            # PCA-8 multinomial logistic regression
REFERENCE_BASELINE = "logreg_raw64"    # the raw-feature reference line (64 pixels / 16 coordinates)
GATE_SIGNAL = "margin"
ISO_COVERAGE_POINTS = (0.3, 0.5)       # matched-coverage comparison points (v02 section 8, table 12)
COMPAT_GATE_FILE = "p1_e5_compat.json"

RNG_CONVENTION_E5 = (
    "shots=default_rng(10000+seed), one stream per seed, draw and process in the order "
    "dev -> val -> test (each split drawn and immediately handed to process_signals); "
    "statistical bootstrap=dedicated default_rng(70000+seed); cluster bootstrap "
    "default_rng(70999). E5 trains new models, so no bit-identity with the published dev/val "
    "numbers is claimed for cell B's circuit family; the published configuration is reproduced "
    "separately and exactly by p1_e5_compat.py."
)

CELLS = {
    "A": {
        "cell_id": "A_P1pendigits_F0_L3",
        "task": "P1", "family": "F0_sel", "n_layers": 3,
        "axis": "task axis (circuit held at F0 @ L=3)",
        "eval_status": "independent test",
        "eval_status_detail": "pendigits.tes: 14 writers, none of whom wrote any row of "
                              "pendigits.tra, per the UCI primary description quoted in "
                              "results/p1_e5_external_data.json",
        "raw_feature_description": "16 raw pen coordinates, StandardScaler only",
    },
    "B": {
        "cell_id": "B_T0digits_F1_L9",
        "task": "T0", "family": "F1_basic", "n_layers": 9,
        "axis": "circuit axis (task held at T0 = digits {3,5,8,9})",
        "eval_status": "independent test",
        "eval_status_detail": "UCI optdigits training part (3823 rows), which sklearn's "
                              "load_digits does not contain; non-use and exact-duplicate "
                              "conditions re-checked by p1_e1_data.prepare_external_test",
        "raw_feature_description": "64 raw pixels, StandardScaler only",
    },
}


# --------------------------------------------------------------------------------------
# gates
# --------------------------------------------------------------------------------------
def compat_gate() -> dict:
    """E5 does not run until the backward-compatibility check has passed (v02 section 8, item 1)."""
    p = S.RESULTS / COMPAT_GATE_FILE
    if not p.exists():
        raise SystemExit(
            f"{p} does not exist. v02 section 8 procedure 1 requires the extended code to reproduce "
            f"core_main_L3_s1024_noiseless.json before any E5 cell runs. Run "
            f"scripts/10_experiments/p1_e5_compat.py first.")
    d = json.loads(p.read_text(encoding="utf-8"))
    s = d.get("summary", {})
    if not s.get("gate_passed"):
        raise SystemExit(
            f"the backward-compatibility gate in {p} did not pass "
            f"(max abs err {s.get('max_abs_err_over_seeds')}). v02 sections 2.5 and 8: identify the "
            f"cause before proceeding; do not attribute it to the random-number convention first.")
    return {"path": X.rel(p), "sha256": X.sha256_file(p),
            "max_abs_err_over_seeds": s.get("max_abs_err_over_seeds"),
            "n_seeds_compared": s.get("n_seeds_compared"),
            "n_items_per_seed": s.get("n_items_per_seed"),
            "gate_passed": True}


# --------------------------------------------------------------------------------------
# per-cell data
# --------------------------------------------------------------------------------------
def cell_pools(cell: str, download: bool = True) -> dict:
    """Fitting pool and fixed evaluation pool for one cell, with the source's own checks."""
    spec = CELLS[cell]
    if spec["task"] == "P1":
        prep = TC.prepare_pendigits_pools(TC.TASKS["P1"]["classes"], download=download)
        if not prep["usable_as_independent_evaluation"]:
            raise SystemExit("pendigits.tes shares exact feature vectors with pendigits.tra after "
                             "duplicate removal; resolve before using it as a fixed test split")
        return {"fit_pool": prep["fit_pool"], "eval_pool": prep["eval_pool"],
                "data_report": TC.pendigits_report_dict(prep),
                "fingerprints": prep["fingerprints"],
                "n_eval": prep["counts"]["n_eval_final"]}
    # digits tasks: fit on load_digits, evaluate on the external optdigits training part
    prep = D1.prepare_external_test(download=download)
    if not prep["usable_as_independent_evaluation"]:
        raise SystemExit("the optdigits external split did not pass the non-use / duplicate "
                         "conditions; see results/p1_e1_external_data.json")
    classes = TC.TASKS[spec["task"]]["classes"]
    fx, fy, fi = TC.digits_pool_classes(classes)
    return {
        "fit_pool": (fx, fy, fi, "sklearn.load_digits"),
        "eval_pool": (np.asarray(prep["x_int"], dtype=np.float64), prep["y"],
                      prep["orig_index"], D1.SOURCE_TRA),
        "data_report": D1.report_dict(prep),
        "fingerprints": {
            D1.SOURCE_TRA: prep["fingerprint"],
            f"load_digits_classes_{''.join(str(c) for c in classes)}":
                X.dataset_fingerprint("sklearn.load_digits", fx, fy)},
        "n_eval": prep["counts"]["n_external_test_final"]}


# --------------------------------------------------------------------------------------
# one (cell, seed)
# --------------------------------------------------------------------------------------
def run_cell_seed(cell: str, seed: int, pools: dict, cfg: dict) -> dict:
    spec = CELLS[cell]
    t0 = time.time()
    fam, L = spec["family"], spec["n_layers"]

    split = TC.build_task_split(seed, spec["task"], fit_pool=pools["fit_pool"],
                                eval_pool=pools["eval_pool"])
    raw = TC.build_raw_split(seed, fit_pool=pools["fit_pool"], eval_pool=pools["eval_pool"])
    raw_split, x_raw_test = raw["split"], raw["x_test"]

    # the raw arm of the frozen digits task has a published definition; check we reproduce it
    raw_identity = None
    if spec["task"] == "T0":
        ref = S.build_split_rawpixel(seed)
        raw_identity = {
            "reference": "sqa_core.build_split_rawpixel",
            "max_abs_err": max(float(np.abs(raw_split.x_tr - ref.x_tr).max()),
                               float(np.abs(raw_split.x_dev - ref.x_dev).max()),
                               float(np.abs(raw_split.x_val - ref.x_val).max())),
            "criterion": "max absolute error 0.0"}
        raw_identity["passed"] = bool(raw_identity["max_abs_err"] == 0.0)

    w, tinfo = TC.train_vqc_family(split, seed, n_layers=L, steps=cfg["steps"], family=fam)
    p_dev = TC.vqc_exact_probs_family(split.x_dev, w, L, cfg["depol"], family=fam)
    p_val = TC.vqc_exact_probs_family(split.x_val, w, L, cfg["depol"], family=fam)
    p_test = TC.vqc_exact_probs_family(split.x_test, w, L, cfg["depol"], family=fam)

    # ---- measurement: one shot record per instance, every signal read off that record -----
    rng = np.random.default_rng(X.MEASUREMENT_STREAM_OFFSET + seed)
    rec, sig = {}, {}
    for name, p in (("dev", p_dev), ("val", p_val), ("test", p_test)):
        rec[name] = S.sample_shots(p, cfg["shots"], rng, n_chunks=cfg["chunks"])
        sig[name] = S.process_signals(rec[name], rng)
        sig[name].update(S.posthoc_quantum_signals(rec[name]))

    y = {"dev": split.y_dev, "val": split.y_val, "test": split.y_test}
    corr = {k: rec[k]["p_hat"].argmax(1) == y[k] for k in rec}

    # ---- classical arms: fitted objects, verified against sqa_core.classical_baselines -----
    states = X.fit_classical_states(split, seed, tinfo["n_params"], raw_split=raw_split)
    models = states["models"]
    pr = {"dev": E1T.classical_probs(models, split.x_dev, raw_split.x_dev),
          "val": E1T.classical_probs(models, split.x_val, raw_split.x_val),
          "test": E1T.classical_probs(models, split.x_test, x_raw_test)}
    cls = {}
    cls_corr_test = {}
    for name in pr["test"]:
        c = {k: pr[k][name].argmax(1) == y[k] for k in ("dev", "val", "test")}
        cls_corr_test[name] = c["test"]
        m = {k: E1T.margin_of(pr[k][name]) for k in ("dev", "val", "test")}
        own = []
        for cv in S.COVERAGE_GRID:
            t = S.threshold_for_coverage(m["dev"], cv)
            acc = m["test"] >= t
            ns, kk = int(acc.sum()), int(c["test"][acc].sum())
            own.append({"target_coverage": cv, "achieved_coverage": ns / len(acc),
                        "n_selected": ns,
                        "selective_accuracy": (kk / ns) if ns else float("nan"),
                        "wilson_lower_95": S.wilson_lower(kk, ns)})
        cls[name] = {
            "n_params": (states["reference_probs"].get(name) or {}).get("n_params"),
            "accuracy_dev": float(c["dev"].mean()), "accuracy_val": float(c["val"].mean()),
            "accuracy_test": float(c["test"].mean()),
            "ece_test": S.ece(pr["test"][name], y["test"]),
            "brier_test": S.brier(pr["test"][name], y["test"]),
            "auroc_margin_test": S.auroc(m["test"], c["test"]),
            "own_margin_gate_on_test": own,
        }

    # ---- the operating point is fixed on dev, and only on dev -----------------------------
    s_dev = np.asarray(sig["dev"][GATE_SIGNAL], dtype=np.float64)
    s_val = np.asarray(sig["val"][GATE_SIGNAL], dtype=np.float64)
    s_test = np.asarray(sig["test"][GATE_SIGNAL], dtype=np.float64)
    rc_dev = S.risk_coverage(s_dev, s_dev, corr["dev"])
    c_star_dev = S.break_even_coverage(rc_dev, cls[PRIMARY_BASELINE]["accuracy_dev"])
    c_star_dev_ref = S.break_even_coverage(rc_dev, cls[REFERENCE_BASELINE]["accuracy_dev"])
    t_target = c_star_dev.get("target_coverage") if c_star_dev.get("achieved") else None
    targets = {"0.3": 0.3, "0.5": 0.5, "c_star_dev": t_target}
    thresholds = {k: (S.threshold_for_coverage(s_dev, v) if v is not None else float("nan"))
                  for k, v in targets.items()}

    # ---- applied to the cell's evaluation split exactly once -------------------------------
    boot = np.random.default_rng(X.BOOTSTRAP_STREAM_OFFSET + seed)
    base_corr = {k: v for k, v in cls_corr_test.items()
                 if k in (PRIMARY_BASELINE, REFERENCE_BASELINE)}
    op_eval = {k: E1T.op_point_eval(k, targets[k], thresholds[k], s_test, corr["test"],
                                    base_corr, boot, cfg["n_boot"])
               for k in X.OP_POINT_NAMES}

    # ---- retrospective val summary, for the sign of (i) on the historical basis ------------
    rc_val = S.risk_coverage(s_dev, s_val, corr["val"])
    c_star_val = S.break_even_coverage(rc_val, cls[PRIMARY_BASELINE]["accuracy_val"])
    rc_test = S.risk_coverage(s_dev, s_test, corr["test"])
    c_star_test = S.break_even_coverage(rc_test, cls[PRIMARY_BASELINE]["accuracy_test"])

    # ---- (ii) confidence gap: mean confidence minus accuracy, per split ---------------------
    conf_gap = {}
    for k in ("val", "test"):
        mc = float(rec[k]["p_hat"].max(axis=1).mean())
        conf_gap[k] = {"mean_confidence": mc, "accuracy": float(corr[k].mean()),
                       "gap_mean_confidence_minus_accuracy": mc - float(corr[k].mean()),
                       "sign": "negative" if mc - float(corr[k].mean()) < 0 else
                               "positive" if mc - float(corr[k].mean()) > 0 else "zero",
                       "reading": "negative = under-confident (the published direction); the sign "
                                  "is reported on its own and is not used to declare equivalence "
                                  "or non-inferiority (v02 section 2.3)"}

    # ---- (iii) matched-coverage comparison on the evaluation split --------------------------
    iso = []
    q_rows = {r["target_coverage"]: r for r in rc_test}
    for cv in ISO_COVERAGE_POINTS:
        qa = q_rows[cv]
        cb = next(r for r in cls[PRIMARY_BASELINE]["own_margin_gate_on_test"]
                  if r["target_coverage"] == cv)
        d = (qa["selective_accuracy"] - cb["selective_accuracy"]
             if qa["n_selected"] and cb["n_selected"] else None)
        iso.append({
            "target_coverage": cv,
            "quantum_achieved_coverage": qa["val_coverage"],
            "classical_achieved_coverage": cb["achieved_coverage"],
            "quantum_selective_accuracy": qa["selective_accuracy"],
            "classical_selective_accuracy": cb["selective_accuracy"],
            "delta_quantum_minus_classical": d,
            "sign": None if d is None else ("positive" if d > 0 else
                                            "negative" if d < 0 else "zero"),
            "note": "each arm is gated by its own margin at the dev threshold for this target; the "
                    "achieved coverages are printed because they differ between arms",
        })

    # ---- signal comparison: reference figure only, no verdict -------------------------------
    sig_names = [n for n in X.SIGNAL_ORDER if n in sig["test"] and n in sig["dev"]]
    signals_test = {n: {"auroc": S.auroc(np.asarray(sig["test"][n]), corr["test"]),
                        "separation": S.separation(np.asarray(sig["test"][n]), corr["test"])}
                    for n in sig_names}
    margin_vs_conf = X.auroc_ci_paired(
        np.asarray(sig["test"]["margin"]), np.asarray(sig["test"]["confidence"]),
        corr["test"], np.random.default_rng(X.BOOTSTRAP_STREAM_OFFSET + 1000 + seed),
        n_boot=cfg["n_boot"])
    margin_vs_conf["status"] = (
        "REFERENCE figure for E5. The confirmatory margin-versus-confidence comparison is E2's, on "
        "the primary setting's test split. No superiority, non-inferiority or equivalence is "
        "declared from this interval, and the v01 re-check target that asked whether margin sits "
        "within a pre-set delta of confidence is deleted with equivalence testing (v02 section 2.3).")

    inst = X.dump_instances(
        X.INSTANCES_DIR / f"{cfg['tag']}_{spec['cell_id']}_seed{seed}_test.npz",
        source_name=np.asarray(split.source_per_split["test"]),
        orig_index=np.asarray(split.orig_index["test"], dtype=np.int32),
        instance_id=np.asarray(split.ids["test"]),
        y_true=np.asarray(split.y_test, dtype=np.int8),
        y_pred=rec["test"]["p_hat"].argmax(1).astype(np.int8),
        correct=np.asarray(corr["test"], dtype=bool),
        correct_basis=np.asarray(f"counts@{cfg['shots']}" if cfg["shots"] else "p_exact"),
        p_exact=np.asarray(p_test, dtype=np.float64),
        counts=rec["test"]["counts"], shots=np.asarray(cfg["shots"], dtype=np.int64),
        op_point_names=np.asarray(list(X.OP_POINT_NAMES)),
        op_point_targets=np.asarray([targets[k] if targets[k] is not None else np.nan
                                     for k in X.OP_POINT_NAMES], dtype=np.float64),
        op_point_thresholds=np.asarray(
            [[thresholds[k] for k in X.OP_POINT_NAMES] for _ in sig_names], dtype=np.float64),
        **X.stack_signal_arrays(sig["dev"], sig["test"], sig_names))

    model_ref = X.export_model_state(f"{cfg['tag']}_{spec['cell_id']}", seed, w, tinfo,
                                     classical_models=models, family=fam, n_layers=L,
                                     depol=cfg["depol"])
    split_ref = TC.export_task_split_indices(
        split, seed, spec["task"],
        X.SPLITS_DIR / f"{cfg['tag']}_{spec['cell_id']}_seed{seed}.json")
    preproc_ref = X.export_preprocessor(
        split, seed, "3way_plus_external",
        path=X.PREPROC_DIR / f"{cfg['tag']}_{spec['cell_id']}_seed{seed}.npz")

    row = {
        "cell": cell, "cell_id": spec["cell_id"], "seed": seed,
        "axis": spec["axis"],
        "config": {"family": fam, "n_layers": L, "n_params": tinfo["n_params"],
                   "shots": cfg["shots"], "depolarizing": cfg["depol"],
                   "shot_chunks": cfg["chunks"], "train_steps": cfg["steps"],
                   "gate_signal": GATE_SIGNAL, "primary_baseline": PRIMARY_BASELINE,
                   "n_boot": cfg["n_boot"]},
        "capacity_matching": TC.CAPACITY_CELLS.get((fam, L), {
            "matched_axis": "n/a (this is the reference configuration)",
            "broken_axis": None, "n_params": tinfo["n_params"]}),
        "split_meta": split.meta,
        "evaluation_data": {"status": spec["eval_status"], "detail": spec["eval_status_detail"],
                            "n_test": int(len(split.y_test)),
                            "source": split.source_per_split["test"]},
        "preproc_checks": {
            "classical_state_max_abs_err_vs_classical_baselines":
                states["max_abs_err_vs_classical_baselines"],
            "classical_state_bit_identical": states["all_bit_identical"],
            "raw_arm_identity_vs_published": raw_identity,
            "raw_feature_description": raw["raw_feature_description"],
        },
        "train_info": tinfo,
        "quantum": {
            "accuracy_dev": float(corr["dev"].mean()),
            "accuracy_val": float(corr["val"].mean()),
            "accuracy_test": float(corr["test"].mean()),
            "accuracy_test_exact": float((p_test.argmax(1) == split.y_test).mean()),
            "ece_test": S.ece(rec["test"]["p_hat"], split.y_test),
            "brier_test": S.brier(rec["test"]["p_hat"], split.y_test),
            "ece_val": S.ece(rec["val"]["p_hat"], split.y_val),
            "auroc_margin_test": signals_test["margin"]["auroc"],
            "auroc_confidence_test": signals_test["confidence"]["auroc"],
        },
        "classical": cls,
        "signals_test": signals_test,
        "margin_vs_confidence_reference": margin_vs_conf,
        "dev_operating_point": {
            "classical_dev_accuracy_primary": cls[PRIMARY_BASELINE]["accuracy_dev"],
            "classical_dev_accuracy_reference": cls[REFERENCE_BASELINE]["accuracy_dev"],
            "c_star_dev": c_star_dev, "c_star_dev_vs_reference_baseline": c_star_dev_ref,
            "targets": targets, "thresholds": thresholds,
            "note": "val and test were not consulted for any threshold",
        },
        "fixed_operating_point_on_test": op_eval,
        "break_even_coverage": {
            "c_star_dev": c_star_dev, "c_star_val_retrospective": c_star_val,
            "c_star_test_retrospective": c_star_test,
            "reading_rule": "c*_val and c*_test are retrospective summaries obtained by taking the "
                            "largest coverage on a 10-point grid that meets the criterion, so they "
                            "are upwardly biased (the winner's curse of existing limitation 7). The "
                            "number used for a claim is the fixed operating point above.",
        },
        "confidence_gap": conf_gap,
        "iso_coverage_on_test": iso,
        "artifacts": {"instances_test": inst, "model_state": model_ref,
                      "split_index": split_ref, "preprocessor": preproc_ref},
        "wall_seconds": round(time.time() - t0, 1),
    }
    row["_cluster"] = {
        "accept": (s_test >= thresholds["c_star_dev"] if targets["c_star_dev"] is not None
                   else np.zeros(len(s_test), dtype=bool)),
        "correct_q": corr["test"], "correct_cls": cls_corr_test[PRIMARY_BASELINE]}
    return row


# --------------------------------------------------------------------------------------
# summaries: table 12 and table 13 of v02 section 8
# --------------------------------------------------------------------------------------
def _get(d, path):
    o = d
    for k in path:
        o = (o or {}).get(k) if isinstance(o, dict) else None
    return o


def table12_row(cell: str, runs: list) -> dict:
    """Per-cell descriptive table: accuracy, calibration, gating, c*, fixed operating point."""
    spec = CELLS[cell]
    rs = [r for r in runs if r["cell"] == cell]

    def ag(path):
        return X.agg([v for v in (_get(r, path) for r in rs) if v is not None])

    out = {
        "cell_id": spec["cell_id"], "axis": spec["axis"],
        "task": spec["task"], "classes": list(TC.TASKS[spec["task"]]["classes"]),
        "family": spec["family"], "n_layers": spec["n_layers"],
        "n_params": rs[0]["config"]["n_params"],
        "capacity_matching": rs[0]["capacity_matching"],
        "evaluation_data": rs[0]["evaluation_data"],
        "n_seeds": len(rs),
        "accuracy_test": ag(["quantum", "accuracy_test"]),
        "ece_test": ag(["quantum", "ece_test"]),
        "brier_test": ag(["quantum", "brier_test"]),
        "mean_confidence_test": ag(["confidence_gap", "test", "mean_confidence"]),
        "auroc_margin_test": ag(["quantum", "auroc_margin_test"]),
        "auroc_confidence_test": ag(["quantum", "auroc_confidence_test"]),
        "classical_primary_accuracy_test": ag(["classical", PRIMARY_BASELINE, "accuracy_test"]),
        "classical_reference_accuracy_test": ag(["classical", REFERENCE_BASELINE, "accuracy_test"]),
        "c_star_dev": ag(["break_even_coverage", "c_star_dev", "c_star"]),
        "c_star_val_retrospective": ag(["break_even_coverage", "c_star_val_retrospective",
                                        "c_star"]),
        "c_star_test_retrospective": ag(["break_even_coverage", "c_star_test_retrospective",
                                         "c_star"]),
        "fixed_operating_points": {},
        "iso_coverage": {},
        "selected_dev_acc": ag(["train_info", "selected_dev_acc"]),
        "final_train_loss": X.agg([r["train_info"]["history"][-1]["loss"] for r in rs]),
        "calibration_note": "ECE and the AUROC columns are descriptive. v02 section 8 deleted the "
                            "v01 target that read a calibration-versus-gating dissociation out of "
                            "one ECE and one AUROC per cell; no such claim is made here. The "
                            "dissociation question belongs to E4 (before/after a calibration "
                            "intervention inside one cell) and to the existing calibration sweep.",
    }
    for k in X.OP_POINT_NAMES:
        out["fixed_operating_points"][k] = {
            "target_coverage": ag(["fixed_operating_point_on_test", k, "target_coverage"]),
            "achieved_coverage": ag(["fixed_operating_point_on_test", k, "achieved_coverage"]),
            "selective_accuracy": ag(["fixed_operating_point_on_test", k, "selective_accuracy"]),
            "selective_risk": ag(["fixed_operating_point_on_test", k, "selective_risk"]),
            "wilson_lower_95": ag(["fixed_operating_point_on_test", k, "wilson_lower_95"]),
            "D_vs_primary_point": ag(["fixed_operating_point_on_test", k, "baselines",
                                      PRIMARY_BASELINE, "D_point"]),
            "D_vs_primary_ci_low": ag(["fixed_operating_point_on_test", k, "baselines",
                                       PRIMARY_BASELINE, "D_ci_low"]),
            "D_vs_primary_ci_high": ag(["fixed_operating_point_on_test", k, "baselines",
                                        PRIMARY_BASELINE, "D_ci_high"]),
            "n_seeds_with_D_ci_above_zero": sum(
                1 for r in rs if _get(r, ["fixed_operating_point_on_test", k, "baselines",
                                          PRIMARY_BASELINE, "D_ci_sign"]) == "positive"),
        }
    for cv in ISO_COVERAGE_POINTS:
        vals = [next((i for i in r["iso_coverage_on_test"] if i["target_coverage"] == cv), {})
                for r in rs]
        deltas = [v.get("delta_quantum_minus_classical") for v in vals]
        out["iso_coverage"][str(cv)] = {
            "delta_quantum_minus_classical": X.agg([d for d in deltas if d is not None]),
            "n_seeds_positive": sum(1 for d in deltas if d is not None and d > 0),
            "n_seeds_defined": sum(1 for d in deltas if d is not None),
            "quantum_achieved_coverage": X.agg([v.get("quantum_achieved_coverage") for v in vals
                                                if v.get("quantum_achieved_coverage") is not None]),
            "classical_achieved_coverage": X.agg(
                [v.get("classical_achieved_coverage") for v in vals
                 if v.get("classical_achieved_coverage") is not None]),
        }
    out["margin_vs_confidence_reference"] = {
        "delta_point": ag(["margin_vs_confidence_reference", "delta"]),
        "ci_low": ag(["margin_vs_confidence_reference", "ci_low"]),
        "ci_high": ag(["margin_vs_confidence_reference", "ci_high"]),
        "n_seeds_ci_excludes_zero": sum(
            1 for r in rs if _get(r, ["margin_vs_confidence_reference", "ci_excludes_zero"])),
        "status": rs[0]["margin_vs_confidence_reference"]["status"],
    }
    return out


def table13_row(cell: str, runs: list) -> dict:
    """The three re-check targets: sign and direction per cell. This table is the body of M7."""
    spec = CELLS[cell]
    rs = [r for r in runs if r["cell"] == cell]
    n = len(rs)

    # (i) break-even coverage positive
    cstar_dev = [_get(r, ["break_even_coverage", "c_star_dev", "c_star"]) for r in rs]
    cstar_val = [_get(r, ["break_even_coverage", "c_star_val_retrospective", "c_star"]) for r in rs]
    fixed = [_get(r, ["fixed_operating_point_on_test", "c_star_dev"]) for r in rs]
    i_target = {
        "target": "(i) is the break-even coverage positive?",
        "published_result": "5/5 seeds in all three settings",
        "n_seeds_c_star_dev_positive": sum(1 for v in cstar_dev if v and v > 0),
        "n_seeds_c_star_val_positive": sum(1 for v in cstar_val if v and v > 0),
        "n_seeds": n,
        "fixed_operating_point_achieved_coverage_on_test":
            X.agg([f.get("achieved_coverage") for f in fixed
                   if f and f.get("achieved_coverage") is not None]),
        "fixed_operating_point_selective_risk_on_test":
            X.agg([f.get("selective_risk") for f in fixed
                   if f and f.get("selective_risk") is not None]),
        "direction_held": bool(sum(1 for v in cstar_dev if v and v > 0) == n and n > 0),
    }

    # (ii) sign of the confidence gap
    gaps_test = [_get(r, ["confidence_gap", "test", "gap_mean_confidence_minus_accuracy"])
                 for r in rs]
    gaps_val = [_get(r, ["confidence_gap", "val", "gap_mean_confidence_minus_accuracy"])
                for r in rs]
    ii_target = {
        "target": "(ii) does the sign of the confidence gap hold "
                  "(mean confidence minus accuracy)?",
        "published_result": "negative in all 144 rows (under-confident)",
        "n_seeds_negative_on_test": sum(1 for v in gaps_test if v is not None and v < 0),
        "n_seeds_negative_on_val": sum(1 for v in gaps_val if v is not None and v < 0),
        "n_seeds": n,
        "gap_on_test": X.agg([v for v in gaps_test if v is not None]),
        "gap_on_val": X.agg([v for v in gaps_val if v is not None]),
        "direction_held": bool(sum(1 for v in gaps_test if v is not None and v < 0) == n and n > 0),
    }

    # (iii) classical advantage at matched coverage
    iii_points = {}
    held = True
    for cv in ISO_COVERAGE_POINTS:
        ds = [next((i.get("delta_quantum_minus_classical")
                    for i in r["iso_coverage_on_test"] if i["target_coverage"] == cv), None)
              for r in rs]
        defined = [d for d in ds if d is not None]
        npos = sum(1 for d in defined if d > 0)
        held = held and npos == 0 and len(defined) == n
        iii_points[str(cv)] = {
            "n_seeds_quantum_above_classical": npos,
            "n_seeds_defined": len(defined), "n_seeds": n,
            "delta_quantum_minus_classical": X.agg(defined),
            "quantum_achieved_coverage": X.agg(
                [next((i.get("quantum_achieved_coverage")
                       for i in r["iso_coverage_on_test"] if i["target_coverage"] == cv), None)
                 for r in rs]),
            "classical_achieved_coverage": X.agg(
                [next((i.get("classical_achieved_coverage")
                       for i in r["iso_coverage_on_test"] if i["target_coverage"] == cv), None)
                 for r in rs]),
        }
    iii_target = {
        "target": "(iii) does the classical arm keep its edge at matched coverage?",
        "published_result": "the quantum arm had a positive sign in 0/5 seeds",
        "points": iii_points,
        "direction_held": bool(held),
    }

    return {
        "cell_id": spec["cell_id"], "axis": spec["axis"],
        "evaluation_data_status": rs[0]["evaluation_data"]["status"],
        "evaluation_data_detail": rs[0]["evaluation_data"]["detail"],
        "n_params": rs[0]["config"]["n_params"],
        "capacity_matching": rs[0]["capacity_matching"],
        "targets": [i_target, ii_target, iii_target],
        "all_three_directions_held": bool(i_target["direction_held"]
                                          and ii_target["direction_held"]
                                          and iii_target["direction_held"]),
        "judgement_rule": "signs and directions only. Magnitudes are not compared across tasks, "
                          "because a different task difficulty moves c* by construction, and a sign "
                          "on its own never establishes equivalence or non-inferiority "
                          "(v02 sections 2.3 and 8, procedure 5). A cell in which a direction does "
                          "not hold is reported as such, with no cause asserted.",
    }


def claim_scope(cells_run, pendigits_obtained: bool) -> dict:
    """The sentence M7 is answered with, emitted as data so the manuscript cannot overstate it."""
    cell_ids = [CELLS[c]["cell_id"] for c in cells_run]
    if pendigits_obtained:
        scope = ("The additional task is pendigits (UCI pen-based handwritten digits), a different "
                 "dataset and a different modality from the image pool the study uses, evaluated on "
                 "a writer-independent split of that source. The additional circuit family is F1 "
                 "(BasicEntanglerLayers) at the parameter-matched depth L=9. The claim is that the "
                 "direction of the three re-checked conclusions held in these two configurations; "
                 "no wording implying general validity across tasks or across circuit families is "
                 "used.")
        m7 = ("answered with one independent additional task and one additional circuit family, "
              "under a narrow claim (v02 section 8, procedure 2 conditions (a) and (b))")
    else:
        scope = ("pendigits could not be obtained, so the additional-task check is confined to a "
                 "different class combination of the SAME image pool (sklearn load_digits). "
                 "Generalisation to another dataset or another modality is not verified, and this "
                 "result is not described as a re-check on an independent task.")
        m7 = ("handled by narrowing the generalisation wording -- one of the two routes the review "
              "allowed -- not by claiming an independent additional task (v02 section 8)")
    return {"cells": cell_ids, "pendigits_obtained": bool(pendigits_obtained),
            "claim_sentence": scope, "m7_response_route": m7,
            "fixed_operating_point_applied_to_every_cell": True,
            "equivalence_testing": "not used (v02 section 2.3)",
            "calibration_gating_dissociation": "not claimed in E5 (v02 section 8 deleted that "
                                               "re-check target)",
            "interpretation_rule": TC.INTERPRETATION_RULE}


# --------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", nargs="+", default=["A", "B"], choices=sorted(CELLS))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--shots", type=int, default=1024)
    ap.add_argument("--depol", type=float, default=0.0)
    ap.add_argument("--steps", type=int, default=220)
    ap.add_argument("--chunks", type=int, default=4)
    ap.add_argument("--n-boot", type=int, default=10_000)
    ap.add_argument("--tag", type=str, default="p1_e5_main")
    ap.add_argument("--no-download", action="store_true")
    ap.add_argument("--prereg-sha256", type=str, default=None)
    ap.add_argument("--allow-missing-prereg", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--reason", type=str, default="")
    a = ap.parse_args()

    cfg = {"shots": a.shots, "depol": a.depol, "steps": a.steps, "chunks": a.chunks,
           "n_boot": a.n_boot, "tag": a.tag}

    gate_compat = compat_gate()
    gate_prereg = E1T.prereg_gate(a.prereg_sha256, a.allow_missing_prereg)
    out_path = S.RESULTS / f"p1_e5_cells_{a.tag}.json"
    guard = X.guard_output(out_path, force=a.force, reason=a.reason)
    print(f"compat gate: passed (max abs err {gate_compat['max_abs_err_over_seeds']} over "
          f"{gate_compat['n_seeds_compared']} seeds)")

    pools, data_reports, fingerprints = {}, {}, {}
    for c in a.cells:
        p = cell_pools(c, download=not a.no_download)
        pools[c] = p
        data_reports[CELLS[c]["cell_id"]] = p["data_report"]
        fingerprints.update(p["fingerprints"])
        print(f"cell {c} ({CELLS[c]['cell_id']}): fixed evaluation split n={p['n_eval']} "
              f"[{CELLS[c]['eval_status']}]")

    runs, clusters = [], {}
    for c in a.cells:
        clusters[c] = []
        for seed in a.seeds:
            r = run_cell_seed(c, seed, pools[c], cfg)
            clusters[c].append(r.pop("_cluster"))
            runs.append(r)
            f = r["fixed_operating_point_on_test"]["c_star_dev"]
            print(f"[{c} seed {seed}] q_test_acc={r['quantum']['accuracy_test']:.4f} "
                  f"logreg_test={r['classical'][PRIMARY_BASELINE]['accuracy_test']:.4f} "
                  f"c*_dev={r['break_even_coverage']['c_star_dev']['c_star']} "
                  f"fixed_op_achieved={f.get('achieved_coverage')} "
                  f"sel_risk={f.get('selective_risk')} "
                  f"conf_gap={r['confidence_gap']['test']['gap_mean_confidence_minus_accuracy']:+.4f}"
                  f" ({r['wall_seconds']}s)", flush=True)

    cluster_out = {}
    for c in a.cells:
        cluster_out[CELLS[c]["cell_id"]] = E1T.cluster_bootstrap_seed_mean(
            clusters[c], np.random.default_rng(X.BOOTSTRAP_STREAM_OFFSET + 999),
            n_boot=a.n_boot)

    pendigits_obtained = any(CELLS[c]["task"] == "P1" for c in a.cells)
    out = {
        "experiment": "p1_e5_task_and_circuit_recheck",
        "tag": a.tag,
        "design_source": "docs/03_protocols/02_P1P2_보강실험_설계_v02.md section 8 (E5, minimum configuration)",
        "status_statement": (
            "E5 re-checks the SIGN and DIRECTION of three conclusions on one additional task and "
            "one additional circuit family. It is not a search for better numbers, it does not "
            "compare magnitudes across tasks, and it makes no equivalence, non-inferiority or "
            "calibration-versus-gating claim."),
        "claim_scope": claim_scope(a.cells, pendigits_obtained),
        "one_shot_discipline": {
            "rule": "for every cell the operating point was fixed on dev and applied to that "
                    "cell's evaluation split exactly once; no evaluation split was swept over the "
                    "coverage grid for a maximum",
            "fixed_operating_point_is_mandatory_for_every_cell": True,
            "backward_compatibility_gate": gate_compat,
            "prereg_gate": gate_prereg, "rerun_bookkeeping": guard,
            "ledger": X.rel(X.LEDGER_PATH),
        },
        "config": cfg,
        "cells": {CELLS[c]["cell_id"]: CELLS[c] for c in a.cells},
        "selection_provenance": TC.selection_provenance(
            sorted({CELLS[c]["task"] for c in a.cells})),
        "circuit_spec_table": TC.circuit_spec_table(
            [(CELLS[c]["family"], CELLS[c]["n_layers"]) for c in a.cells]
            + [("F0_sel", 3)]),
        "external_data": data_reports,
        "table12_cell_metrics": {CELLS[c]["cell_id"]: table12_row(c, runs) for c in a.cells},
        "table13_recheck_targets": {CELLS[c]["cell_id"]: table13_row(c, runs) for c in a.cells},
        "cluster_bootstrap": cluster_out,
        "provenance": X.provenance_ext(
            split_protocol="3way_plus_external",
            rng_convention=RNG_CONVENTION_E5,
            model_state={f"{r['cell_id']}_seed{r['seed']}": r["artifacts"]["model_state"]
                         for r in runs},
            dataset_fingerprints=fingerprints,
            release_bundle=X.file_ref(X.RELEASE_DIR / "manifest.json"),
            rerun_count=guard["rerun_count"]),
        "frozen_config": X.frozen_config(),
        "runs": runs,
    }
    p = S.dump(out, out_path)
    X.ledger_append({
        "script": "p1_e5_cells.py", "tag": a.tag, "output": X.rel(p),
        "output_sha256": X.sha256_file(p), "seeds": list(a.seeds),
        "cells": [CELLS[c]["cell_id"] for c in a.cells],
        "split_protocol": "3way_plus_external",
        "external_sources": sorted(fingerprints),
        "compat_gate_sha256": gate_compat["sha256"],
        "prereg_sha256": gate_prereg.get("prereg_sha256"),
        "prereg_gate": gate_prereg.get("gate"),
        "git_commit": out["provenance"]["git_commit"],
        "git_working_tree_dirty_files": out["provenance"]["git_working_tree_dirty_files"],
        "sqa_core_sha256": out["provenance"]["sqa_core_sha256"],
        "rerun_count": guard["rerun_count"], "preserved_as": guard["preserved_as"],
        "previous_sha256": guard["previous_sha256"], "reason": guard["reason"],
    })

    print("\n--- table 13: sign and direction of the three re-check targets ---")
    for cid, t in out["table13_recheck_targets"].items():
        print(f"{cid}  [{t['evaluation_data_status']}]  "
              f"all_three_held={t['all_three_directions_held']}")
        for tg in t["targets"]:
            if tg["target"].startswith("(i)"):
                print(f"   (i)   c*_dev>0 in {tg['n_seeds_c_star_dev_positive']}/{tg['n_seeds']} "
                      f"seeds; fixed op achieved coverage "
                      f"{tg['fixed_operating_point_achieved_coverage_on_test']['mean']}, "
                      f"selective risk "
                      f"{tg['fixed_operating_point_selective_risk_on_test']['mean']}")
            elif tg["target"].startswith("(ii)"):
                print(f"   (ii)  gap<0 in {tg['n_seeds_negative_on_test']}/{tg['n_seeds']} seeds; "
                      f"mean gap {tg['gap_on_test']['mean']}")
            else:
                for cv, d in tg["points"].items():
                    print(f"   (iii) c={cv}: quantum above classical in "
                          f"{d['n_seeds_quantum_above_classical']}/{d['n_seeds']} seeds, "
                          f"mean delta {d['delta_quantum_minus_classical']['mean']}")
    print("\nwrote", p)


if __name__ == "__main__":
    main()
