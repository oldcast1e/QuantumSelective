"""E1 option 1: a four-way re-partition of the same 719 instances -- INTERNAL SENSITIVITY ANALYSIS.

Design source: docs/03_protocols/02_P1P2_보강실험_설계_v02.md section 4, split comparison table and
recommendation 1.

Why this file exists and what it is not
---------------------------------------
Option 1 cuts the 719 instances of classes {3,5,8,9} into 40/20/20/20 and holds the last fifth out
as a test split.  That makes the train and test halves of a single run disjoint, but it does not
make the result an independent evaluation: those same 719 instances have already shaped every
design choice of this study (circuit family, depth, resolution, signal list, preprocessing,
coverage grid), and re-arranging them does not undo that.  v02 downgraded this from v01's "clean
confirmation under an identical-distribution assumption" to an internal sensitivity analysis, and
fixed three consequences that this script carries in its output:

  * P1-1 can be declared complete only from the external evaluation (`p1_e1_test_eval.py`).  If the
    external data had been unavailable, P1-1 would be reported as INCOMPLETE -- never as completed
    by this file.
  * The words "independent evaluation", "unseen data" and "operational verification" are not used
    for these numbers.
  * Resolution R is selected per seed here.  Pooled selection across seeds belongs to option 3
    only, because pooling leaks across seeds whose evaluation splits overlap (section 4,
    procedure 5).

The train half also shrinks from 359 to roughly 288, so VQC accuracy and c* both move for reasons
that have nothing to do with the operating-point question.  The numbers here are therefore NOT
comparable with the stored three-way results, and `comparability` says so in the output instead of
leaving a reader to line the two tables up.

What it keeps from option 3: the operating point is frozen on dev and applied to the internal test
exactly once, with the achieved coverage reported next to the target.  Only the status of the
resulting number differs.

Usage (qja env):
  python scripts/10_experiments/p1_e1_four_way.py --seeds 0 --tag e1_4way_smoke --n-boot 2000
  python scripts/10_experiments/p1_e1_four_way.py --seeds 0 1 2 3 4 --tag p1_e1_four_way
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sqa_core as S          # noqa: E402  (read-only)
import p1_core_ext as X       # noqa: E402
import p1_e1_test_eval as E1  # noqa: E402  (shared operating-point and resampling code)

STATUS = ("INTERNAL SENSITIVITY ANALYSIS over the same 719 instances; NOT an independent "
          "evaluation, NOT unseen data, NOT operational verification (v02 section 4 "
          "recommendation 1)")


def run_one(seed: int, cfg: dict) -> dict:
    t0 = time.time()
    split = X.build_split_four_way(seed)
    split_ref = X.export_split_indices(split, seed, "4way_40_20_20_20")
    preproc_ref = X.export_preprocessor(split, seed, "4way_40_20_20_20")

    # the four-way train half is a different training set, so the model has to be fitted here;
    # E0's preserved state belongs to the three-way protocol and is deliberately not reused
    w, tinfo = S.train_vqc(split, seed, n_layers=cfg["layers"], steps=cfg["steps"])
    p_dev = S.vqc_exact_probs(split.x_dev, w, cfg["layers"], cfg["depol"])
    p_val = S.vqc_exact_probs(split.x_val, w, cfg["layers"], cfg["depol"])
    p_test = S.vqc_exact_probs(split.x_test, w, cfg["layers"], cfg["depol"])

    rng = np.random.default_rng(X.MEASUREMENT_STREAM_OFFSET + seed)
    rec_dev = S.sample_shots(p_dev, cfg["shots"], rng, n_chunks=cfg["chunks"])
    rec_val = S.sample_shots(p_val, cfg["shots"], rng, n_chunks=cfg["chunks"])
    sig_dev = S.process_signals(rec_dev, rng)
    sig_val = S.process_signals(rec_val, rng)
    sig_dev.update(S.posthoc_quantum_signals(rec_dev))
    sig_val.update(S.posthoc_quantum_signals(rec_val))
    rec_test = S.sample_shots(p_test, cfg["shots"], rng, n_chunks=cfg["chunks"])
    sig_test = S.process_signals(rec_test, rng)
    sig_test.update(S.posthoc_quantum_signals(rec_test))

    corr_dev = rec_dev["p_hat"].argmax(1) == split.y_dev
    corr_val = rec_val["p_hat"].argmax(1) == split.y_val
    corr_test = rec_test["p_hat"].argmax(1) == split.y_test

    states = X.fit_classical_states(split, seed, tinfo["n_params"])
    models = states["models"]
    pr = {k: E1.classical_probs(models, getattr(split, f"x_{k}"), None)
          for k in ("dev", "val", "test")}
    cls, cls_correct_test = {}, {}
    for name in pr["test"]:
        c_dev = pr["dev"][name].argmax(1) == split.y_dev
        c_val = pr["val"][name].argmax(1) == split.y_val
        c_te = pr["test"][name].argmax(1) == split.y_test
        cls_correct_test[name] = c_te
        cls[name] = {"accuracy_dev": float(c_dev.mean()), "accuracy_val": float(c_val.mean()),
                     "accuracy_test": float(c_te.mean()),
                     "ece_test": S.ece(pr["test"][name], split.y_test),
                     "auroc_margin_test": S.auroc(E1.margin_of(pr["test"][name]), c_te)}

    s_dev = np.asarray(sig_dev[E1.GATE_SIGNAL], dtype=np.float64)
    s_val = np.asarray(sig_val[E1.GATE_SIGNAL], dtype=np.float64)
    s_test = np.asarray(sig_test[E1.GATE_SIGNAL], dtype=np.float64)
    rc_dev = S.risk_coverage(s_dev, s_dev, corr_dev)
    c_star_dev = S.break_even_coverage(rc_dev, cls[E1.PRIMARY_BASELINE]["accuracy_dev"])
    t_dev = c_star_dev.get("target_coverage") if c_star_dev.get("achieved") else None
    targets = {"0.3": 0.3, "0.5": 0.5, "c_star_dev": t_dev}
    thresholds = {k: (S.threshold_for_coverage(s_dev, v) if v is not None else float("nan"))
                  for k, v in targets.items()}

    boot_rng = np.random.default_rng(X.BOOTSTRAP_STREAM_OFFSET + seed)
    base_corr = {E1.PRIMARY_BASELINE: cls_correct_test[E1.PRIMARY_BASELINE]}
    op_eval = {k: E1.op_point_eval(k, targets[k], thresholds[k], s_test, corr_test,
                                   base_corr, boot_rng, cfg["n_boot"])
               for k in X.OP_POINT_NAMES}

    rc_val = S.risk_coverage(s_dev, s_val, corr_val)
    c_star_val = S.break_even_coverage(rc_val, cls[E1.PRIMARY_BASELINE]["accuracy_val"])
    ext = op_eval["c_star_dev"]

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

    return {
        "seed": seed,
        "status": STATUS,
        "config": {"n_layers": cfg["layers"], "shots": cfg["shots"], "depolarizing": cfg["depol"],
                   "split_protocol": "4way_40_20_20_20", "gate_signal": E1.GATE_SIGNAL,
                   "resolution_selection": "per seed; pooled selection is used in option 3 only",
                   "n_boot": cfg["n_boot"]},
        "split_meta": split.meta,
        "classical_state_check": {
            "max_abs_err_vs_classical_baselines": states["max_abs_err_vs_classical_baselines"],
            "all_bit_identical": states["all_bit_identical"],
            "scope": "the four-way split has no stored counterpart; this only checks that the "
                     "saved estimator states match classical_baselines on this same split"},
        "quantum": {
            "n_params": tinfo["n_params"],
            "accuracy_dev": float(corr_dev.mean()), "accuracy_val": float(corr_val.mean()),
            "accuracy_test": float(corr_test.mean()),
            "ece_test": S.ece(rec_test["p_hat"], split.y_test),
            "auroc_margin_test": S.auroc(s_test, corr_test),
            "train_selected_dev_acc": tinfo["selected_dev_acc"]},
        "classical": cls,
        "signals_test": {n: {"auroc": S.auroc(np.asarray(sig_test[n]), corr_test)} for n in names},
        "signals_obtained": names,
        "dev_operating_point": {
            "classical_dev_accuracy_primary": cls[E1.PRIMARY_BASELINE]["accuracy_dev"],
            "c_star_dev": c_star_dev, "targets": targets, "thresholds": thresholds},
        "test_one_shot_evaluation": op_eval,
        "retrospective_vs_internal_test": {
            "i_c_star_val_retrospective": c_star_val,
            "ii_c_star_dev": c_star_dev,
            "iii_test_at_c_star_dev": {
                "target_coverage": ext.get("target_coverage"),
                "achieved_coverage": ext.get("achieved_coverage"),
                "selective_accuracy": ext.get("selective_accuracy")},
            "difference_i_minus_iii": (
                None if (not c_star_val.get("achieved") or ext.get("achieved_coverage") is None)
                else float(c_star_val["c_star"] - ext["achieved_coverage"])),
            "interpretation_rule":
                "a difference between a retrospective summary and a fixed operating point inside "
                "the same 719 instances. Not a selection-bias estimate, and not an external "
                "measurement either; at most its DIRECTION may be set beside option 3's "
                "(v02 section 4, procedures 3 and the failure-mode note)"},
        "comparability": {
            "vs_stored_three_way_results": "not directly comparable: the train half falls from 359 "
                                           "to about 288, so VQC accuracy and c* move for reasons "
                                           "unrelated to the operating-point question",
            "test_overlaps_between_seeds": "the test split is re-partitioned per seed, so the "
                                           "test sets of different seeds overlap heavily; see "
                                           "overlap_matrix_4way.json"},
        "artifacts": {"instances_test": inst, "split_index": split_ref,
                      "preprocessor": preproc_ref},
        "wall_seconds": round(time.time() - t0, 1),
    }


def overlap_matrix_4way(seeds) -> dict:
    """The real overlaps of option 1, published rather than glossed (v02 section 4, procedure 5)."""
    ids = {}
    for s in seeds:
        sp = X.build_split_four_way(s)
        ids[s] = {k: set(v.tolist()) for k, v in sp.ids.items()}
    return {
        "protocol": "4way_40_20_20_20", "seeds": list(seeds), "status": STATUS,
        "n_per_split": {str(s): {k: len(v) for k, v in ids[s].items()} for s in seeds},
        "dev_vs_test": {f"dev{i}_vs_test{j}": len(ids[i]["dev"] & ids[j]["test"])
                        for i in seeds for j in seeds},
        "train_vs_test": {f"train{i}_vs_test{j}": len(ids[i]["train"] & ids[j]["test"])
                          for i in seeds for j in seeds},
        "test_vs_test": {f"test{i}_vs_test{j}": len(ids[i]["test"] & ids[j]["test"])
                         for i in seeds for j in seeds if i < j},
        "within_seed_dev_vs_test": {str(s): len(ids[s]["dev"] & ids[s]["test"]) for s in seeds},
        "reading": "within one seed the splits are disjoint; across seeds the test sets overlap "
                   "heavily, which is one of the reasons option 1 is not an independent evaluation",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--shots", type=int, default=1024)
    ap.add_argument("--depol", type=float, default=0.0)
    ap.add_argument("--steps", type=int, default=220)
    ap.add_argument("--chunks", type=int, default=4)
    ap.add_argument("--n-boot", type=int, default=10_000)
    ap.add_argument("--tag", type=str, default="p1_e1_four_way")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--reason", type=str, default="")
    a = ap.parse_args()

    cfg = {"layers": a.layers, "shots": a.shots, "depol": a.depol, "steps": a.steps,
           "chunks": a.chunks, "n_boot": a.n_boot, "tag": a.tag}
    out_path = S.RESULTS / f"p1_e1_four_way_{a.tag}.json"
    guard = X.guard_output(out_path, force=a.force, reason=a.reason)

    runs = []
    for seed in a.seeds:
        r = run_one(seed, cfg)
        runs.append(r)
        e = r["test_one_shot_evaluation"]["c_star_dev"]
        print(f"[seed {seed}] n_train={r['split_meta']['n_train']} "
              f"n_test={r['split_meta']['n_test']} "
              f"q_test_acc={r['quantum']['accuracy_test']:.4f} "
              f"c*_dev target={e.get('target_coverage')} "
              f"test achieved={e.get('achieved_coverage')} "
              f"sel_acc={e.get('selective_accuracy')} ({r['wall_seconds']}s)", flush=True)

    om = overlap_matrix_4way(a.seeds)
    S.dump(om, X.SPLITS_DIR / "overlap_matrix_4way.json")

    def across(path):
        vals = []
        for r in runs:
            o = r
            for k in path:
                o = (o or {}).get(k) if isinstance(o, dict) else None
            vals.append(o)
        return X.agg([v for v in vals if v is not None])

    summary = {
        "quantum_accuracy_test": across(["quantum", "accuracy_test"]),
        "classical_primary_accuracy_test": across(["classical", E1.PRIMARY_BASELINE,
                                                   "accuracy_test"]),
        "op_points": {k: {
            "target_coverage": across(["test_one_shot_evaluation", k, "target_coverage"]),
            "achieved_coverage": across(["test_one_shot_evaluation", k, "achieved_coverage"]),
            "n_selected": across(["test_one_shot_evaluation", k, "n_selected"]),
            "selective_accuracy": across(["test_one_shot_evaluation", k, "selective_accuracy"]),
            "selective_risk": across(["test_one_shot_evaluation", k, "selective_risk"]),
            "wilson_lower_95": across(["test_one_shot_evaluation", k, "wilson_lower_95"]),
            "D_vs_primary_point": across(["test_one_shot_evaluation", k, "baselines",
                                          E1.PRIMARY_BASELINE, "D_point"]),
            "D_vs_primary_ci_low": across(["test_one_shot_evaluation", k, "baselines",
                                           E1.PRIMARY_BASELINE, "D_ci_low"]),
            "D_vs_primary_ci_high": across(["test_one_shot_evaluation", k, "baselines",
                                            E1.PRIMARY_BASELINE, "D_ci_high"]),
        } for k in X.OP_POINT_NAMES},
        "retrospective": {
            "c_star_val_retrospective": across(["retrospective_vs_internal_test",
                                                "i_c_star_val_retrospective", "c_star"]),
            "c_star_dev": across(["retrospective_vs_internal_test", "ii_c_star_dev", "c_star"]),
            "test_achieved_at_c_star_dev": across(["retrospective_vs_internal_test",
                                                   "iii_test_at_c_star_dev", "achieved_coverage"]),
            "difference_i_minus_iii": across(["retrospective_vs_internal_test",
                                              "difference_i_minus_iii"]),
        },
    }

    out = {
        "experiment": "p1_e1_four_way_internal_sensitivity",
        "tag": a.tag,
        "design_source": "docs/03_protocols/02_P1P2_보강실험_설계_v02.md section 4 (E1, 안 1)",
        "status_statement": STATUS,
        "p1_1_completion": ("P1-1 is NOT declared complete from this file. Completion comes from "
                            "the external evaluation in p1_e1_test_eval.py; if the external data "
                            "had been unavailable, P1-1 would be reported as incomplete "
                            "(v02 section 4 recommendations 1 and 2)."),
        "config": cfg,
        "provenance": X.provenance_ext(
            split_protocol="4way_40_20_20_20",
            rng_convention=(
                "shots=default_rng(10000+seed), draw order dev->val->test; statistical "
                "bootstrap=dedicated default_rng(70000+seed)"),
            dataset_fingerprints={"load_digits_classes_3589": X.dataset_fingerprint(
                "sklearn.load_digits", *X._digits_pool()[:2])},
            release_bundle=X.file_ref(X.RELEASE_DIR / "manifest.json"),
            rerun_count=guard["rerun_count"]),
        "frozen_config": X.frozen_config(),
        "reproduction_summary": {
            "note": "the four-way protocol has no stored counterpart, so there is nothing to "
                    "compare bit-for-bit; the three-way aggregates are not a valid reference for "
                    "it (v02 section 4, comparability)"},
        "rerun_bookkeeping": guard,
        "summary_over_seeds": summary,
        "overlap_matrix": {"path": X.rel(X.SPLITS_DIR / "overlap_matrix_4way.json"),
                           "within_seed_dev_vs_test": om["within_seed_dev_vs_test"],
                           "test_vs_test_across_seeds": om["test_vs_test"]},
        "runs": runs,
    }
    p = S.dump(out, out_path)
    # the execution ledger covers every one-shot test evaluation, including this one.  Option 1 is
    # a sensitivity analysis rather than the P1-1 answer, but it does read a held-out split once,
    # so an auditor counting test-split reads has to find it here too (v02 section 2.2 item 3).
    X.ledger_append({
        "script": "p1_e1_four_way.py", "tag": a.tag, "output": X.rel(p),
        "output_sha256": X.sha256_file(p), "seeds": list(a.seeds),
        "split_protocol": "4way_40_20_20_20",
        "status": "internal sensitivity analysis; not the P1-1 completion artifact",
        "prereg_sha256": X.prereg_sha256(),
        "git_commit": out["provenance"]["git_commit"],
        "git_working_tree_dirty_files": out["provenance"]["git_working_tree_dirty_files"],
        "sqa_core_sha256": out["provenance"]["sqa_core_sha256"],
        "rerun_count": guard["rerun_count"], "preserved_as": guard["preserved_as"],
        "previous_sha256": guard["previous_sha256"], "reason": guard["reason"],
    })
    for k in X.OP_POINT_NAMES:
        s = summary["op_points"][k]
        print(f"op {k:>10}: target={s['target_coverage']['mean']} "
              f"achieved={s['achieved_coverage']['mean']} "
              f"sel_acc={s['selective_accuracy']['mean']} D={s['D_vs_primary_point']['mean']}")
    print("wrote", p)


if __name__ == "__main__":
    main()
