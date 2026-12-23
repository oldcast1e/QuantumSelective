"""E0: instance-level dump of the core pipeline, with model and preprocessor state preserved.

Design source: docs/03_protocols/02_P1P2_보강실험_설계_v02.md section 3 (E0), schema in section 2.6.

What this adds that `run_core.py` cannot give
---------------------------------------------
The stored `core_*.json` files hold aggregates only (`auroc`, `separation`, `mean_correct`,
`mean_incorrect`, `value_range`, `risk_coverage`), so AURC, the paired instance bootstrap of E2 and
the temperature-scaling comparison of E4 are not computable from them in principle.  This script
re-runs the same pipeline under the same random-number convention and writes, per split:

  * `results/instances/<tag>_seed<k>_<split>.npz` -- exact probabilities, shot counts, sub-run
    chunks (optional), predictions, labels, correctness, every signal score, per-signal acceptance
    masks over the coverage grid, the dev-chosen thresholds and the achieved coverage;
  * `results/splits/<protocol>_seed<k>.json`     -- combined instance identifiers per split;
  * `results/preproc/<protocol>_seed<k>.npz`     -- scaler, PCA, angle map, clip rule;
  * `results/models/<tag>_seed<k>_vqc.npz` and `..._classical.joblib` -- the trained state, so the
    external-test evaluation of E1 needs no re-training.

Nothing pre-existing is modified.  `run_core.py`, `sqa_core.py` and every file already in
`results/` are read-only for this script; the aggregate it writes goes to a new path.

Signal coverage (section 3 item 3)
----------------------------------
Learned post-hoc arms (`aux_*`, `meta_vqc`) are ON by default -- the design deliberately inverted
`run_core.py`'s opt-in so that E2's paired comparison is not promised over signals that were never
dumped.  The two feature-only arms (`ood_*`) are computed here as well, giving 12 of the 13
signals in one pass.  The 13th, `llm_review`, needs a separate model forward pass and is merged in
by `p1_dump_llm.py`; if it is not obtained, E2 compares 12 signals and says so.

Usage (qja env):
  python scripts/10_experiments/p1_dump_core.py --seeds 0 --tag smoke_L3_s1024_noiseless
  python scripts/10_experiments/p1_dump_core.py --seeds 0 1 2 3 4 --tag p1_main_L3_s1024_noiseless
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sqa_core as S          # noqa: E402
import p1_core_ext as X       # noqa: E402
import run_core as RC         # noqa: E402  (read-only reuse of the learned-arm fitters)
import run_feature_ood as OOD  # noqa: E402  (read-only reuse of the feature-only arms)

# stored aggregates this dump can be checked against, keyed by (layers, shots, depolarizing)
REFERENCE_FILES = {
    (3, 1024, 0.0): "core_main_L3_s1024_noiseless.json",
    (3, 1024, 0.01): "core_noise_L3_s1024_d001.json",
    (3, 128, 0.0): "core_lowshot_L3_s128.json",
}
OOD_REFERENCE = "feature_ood_signals.json"


# --------------------------------------------------------------------------------------
def collect_signals(split, rec_dev, rec_val, corr_dev, corr_val, seed, cfg) -> tuple[dict, dict]:
    """The 12 locally computable abstention signals, dev and val, from one shot record each."""
    rng = cfg["rng"]
    sig_dev = S.process_signals(rec_dev, rng)
    sig_val = S.process_signals(rec_val, rng)
    sig_dev.update(S.posthoc_quantum_signals(rec_dev))
    sig_val.update(S.posthoc_quantum_signals(rec_val))

    if cfg["learned_arms"]:
        aux_dev, aux_val = RC.aux_predictor_signals(split.x_dev, rec_dev["p_hat"], corr_dev,
                                                    split.x_val, rec_val["p_hat"], seed)
        sig_dev.update(aux_dev)
        sig_val.update(aux_val)
        meta_dev, meta_val = RC.meta_vqc_signals(split, corr_dev, seed, cfg["layers"],
                                                 cfg["depol"])
        sig_dev["meta_vqc"], sig_val["meta_vqc"] = meta_dev, meta_val

    if cfg["ood_arms"]:
        sd = OOD.feature_ood_scores(split.x_tr, split.y_tr, split.x_dev, k=cfg["knn_k"])
        sv = OOD.feature_ood_scores(split.x_tr, split.y_tr, split.x_val, k=cfg["knn_k"])
        sig_dev.update(sd)
        sig_val.update(sv)
    return sig_dev, sig_val


def signal_summary(sig_eval: dict, sig_dev: dict, correct: np.ndarray, names) -> dict:
    """Aggregates in the same shape as `run_core.py`, plus the full-resolution curve and AURC."""
    out = {}
    for n in names:
        s = np.asarray(sig_eval[n], dtype=np.float64)
        rcf = X.risk_coverage_full(np.asarray(sig_dev[n], dtype=np.float64), s, correct)
        out[n] = {
            "provenance": RC.CATEGORY.get(n, "outside_measurement_distribution"),
            "auroc": S.auroc(s, correct),
            "separation": S.separation(s, correct),
            "mean_correct": float(s[correct].mean()) if correct.any() else None,
            "mean_incorrect": float(s[~correct].mean()) if (~correct).any() else None,
            "value_range": [float(s.min()), float(s.max())],
            "risk_coverage": S.risk_coverage(np.asarray(sig_dev[n], dtype=np.float64), s, correct),
            "risk_coverage_full_n_points": len(rcf["coverage"]),
            "aurc": X.aurc_with_range(rcf["coverage"], rcf["risk"]),
            "e_aurc": X.e_aurc(rcf["coverage"], rcf["risk"], correct),
        }
    return out


def write_instances(path, split, which, rec, p_exact, sig_dev, sig_eval, names, correct,
                    y_true, cfg) -> dict:
    """Pack one split into the section 2.6 schema and write it."""
    stacked = X.stack_signal_arrays(sig_dev, sig_eval, names)
    pred = rec["p_hat"].argmax(axis=1).astype(np.int8)
    arrays = dict(
        source_name=np.asarray(split.source_per_split[which]),
        orig_index=np.asarray(split.orig_index[which], dtype=np.int32),
        instance_id=np.asarray(split.ids[which]),
        y_true=np.asarray(y_true, dtype=np.int8),
        y_pred=pred,
        correct=np.asarray(correct, dtype=bool),
        correct_basis=np.asarray("p_exact" if rec["shots"] == 0 else f"counts@{rec['shots']}"),
        p_exact=np.asarray(p_exact, dtype=np.float64),
        op_point_names=np.asarray(list(X.OP_POINT_NAMES)),
        op_point_targets=np.asarray(cfg["op_point_targets"], dtype=np.float64),
        **stacked,
    )
    if rec["counts"] is not None:
        arrays["counts"] = np.asarray(rec["counts"], dtype=np.int32)
        arrays["shots"] = np.asarray(rec["shots"], dtype=np.int64)
    if cfg["save_chunks"] and rec["chunks"] is not None:
        arrays["chunks"] = np.asarray(rec["chunks"], dtype=np.int16)
    return X.dump_instances(path, **arrays)


def reproduction_check(row: dict, cfg: dict, seed: int) -> dict:
    """Compare this dump against the stored aggregate, criterion of section 2.5 (max abs err 0)."""
    key = (cfg["layers"], cfg["shots"], cfg["depol"])
    fn = REFERENCE_FILES.get(key)
    chk = {"reference_file": fn, "criterion": "max absolute error 0.0 (bit-identical)",
           "items": {}, "note": None}
    if cfg["protocol"] != "3way_50_25_25":
        # the stored aggregates are three-way numbers; comparing a four-way run against them would
        # manufacture a "mismatch" out of a deliberate change of the split
        chk["reference_file"] = None
        chk["note"] = (f"protocol {cfg['protocol']} has no stored counterpart; the three-way "
                       "aggregates are not a valid comparison for it")
        return chk
    if fn is None or not (S.RESULTS / fn).exists():
        chk["note"] = "no stored aggregate for this configuration; nothing to compare"
        return chk
    ref_runs = json.loads((S.RESULTS / fn).read_text(encoding="utf-8"))["runs"]
    ref = next((r for r in ref_runs if r["seed"] == seed), None)
    if ref is None:
        chk["note"] = f"seed {seed} is not in {fn}"
        return chk

    def cmp(name, mine, theirs):
        if mine is None or theirs is None:
            chk["items"][name] = {"max_abs_err": None, "note": "missing on one side"}
        else:
            chk["items"][name] = {"max_abs_err": float(abs(float(mine) - float(theirs)))}

    for k in ("accuracy_val", "accuracy_dev", "accuracy_val_exact", "ece_val", "brier_val"):
        cmp(f"quantum.{k}", row["quantum"].get(k), ref["quantum"].get(k))
    for n, d in ref["signals"].items():
        if n in row["signals"]:
            cmp(f"signals.{n}.auroc", row["signals"][n]["auroc"], d["auroc"])
            cmp(f"signals.{n}.separation", row["signals"][n]["separation"], d["separation"])
    for n, d in ref["classical"].items():
        if n in row["classical"]:
            for k in ("accuracy_val", "ece_val", "auroc_margin"):
                cmp(f"classical.{n}.{k}", row["classical"][n].get(k), d.get(k))

    # the feature-only arms have their own stored file
    p_ood = S.RESULTS / OOD_REFERENCE
    if p_ood.exists() and cfg["ood_arms"]:
        oruns = json.loads(p_ood.read_text(encoding="utf-8"))["runs"]
        oref = next((r for r in oruns if r["seed"] == seed), None)
        if oref:
            for n in OOD.SIGNALS:
                if n in row["signals"]:
                    cmp(f"signals.{n}.auroc(vs {OOD_REFERENCE})",
                        row["signals"][n]["auroc"], oref["signals"][n]["auroc"])
    errs = [v["max_abs_err"] for v in chk["items"].values() if v.get("max_abs_err") is not None]
    chk["max_abs_err_overall"] = float(max(errs)) if errs else None
    chk["n_items"] = len(errs)
    chk["passed"] = bool(errs and max(errs) == 0.0)
    chk["items_above_zero"] = {k: v["max_abs_err"] for k, v in chk["items"].items()
                               if v.get("max_abs_err")}
    if not chk["passed"]:
        chk["note"] = ("mismatch: do NOT attribute this to the random-number convention without "
                       "ruling out library versions, floating-point accumulation order and code "
                       "changes; E1 and later must not proceed until the cause is identified "
                       "(v02 section 2.5)")
    return chk


# --------------------------------------------------------------------------------------
def run_one(seed: int, cfg: dict) -> dict:
    t0 = time.time()
    protocol = cfg["protocol"]
    if protocol == "3way_50_25_25":
        split = X.build_split_three_way_ids(seed)
    elif protocol == "4way_40_20_20_20":
        split = X.build_split_four_way(seed)
    else:
        raise SystemExit("protocol 3way_plus_external belongs to the E1 script "
                         "(p1_core_ext.build_split_external), not to the E0 dump")
    raw_split = S.build_split_rawpixel(seed)

    split_ref = X.export_split_indices(split, seed, protocol)
    preproc_ref = X.export_preprocessor(split, seed, protocol)

    w, tinfo = S.train_vqc(split, seed, n_layers=cfg["layers"], steps=cfg["steps"])
    p_dev_exact = S.vqc_exact_probs(split.x_dev, w, cfg["layers"], cfg["depol"])
    p_val_exact = S.vqc_exact_probs(split.x_val, w, cfg["layers"], cfg["depol"])

    # legacy measurement stream: dev drawn first, then val, and process_signals continues on it
    cfg["rng"] = np.random.default_rng(X.MEASUREMENT_STREAM_OFFSET + seed)
    rec_dev = S.sample_shots(p_dev_exact, cfg["shots"], cfg["rng"], n_chunks=cfg["chunks"])
    rec_val = S.sample_shots(p_val_exact, cfg["shots"], cfg["rng"], n_chunks=cfg["chunks"])
    corr_dev = rec_dev["p_hat"].argmax(axis=1) == split.y_dev
    corr_val = rec_val["p_hat"].argmax(axis=1) == split.y_val

    sig_dev, sig_val = collect_signals(split, rec_dev, rec_val, corr_dev, corr_val, seed, cfg)
    names = [n for n in X.SIGNAL_ORDER if n in sig_val and n in sig_dev]

    # ---- classical arms: the published probabilities, plus the fitted objects to keep ----
    cls = S.classical_baselines(split, seed, tinfo["n_params"])
    states = X.fit_classical_states(split, seed, tinfo["n_params"], raw_split=raw_split)
    cls_summary = {}
    for name, d in cls.items():
        pv, pd = d["val"], d["dev"]
        c_val = pv.argmax(1) == split.y_val
        srt_v = np.sort(pv, axis=1)[:, ::-1]
        srt_d = np.sort(pd, axis=1)[:, ::-1]
        m_val, m_dev = srt_v[:, 0] - srt_v[:, 1], srt_d[:, 0] - srt_d[:, 1]
        cls_summary[name] = {
            "n_params": d["n_params"],
            "accuracy_val": float(c_val.mean()),
            "accuracy_dev": float((pd.argmax(1) == split.y_dev).mean()),
            "ece_val": S.ece(pv, split.y_val),
            "brier_val": S.brier(pv, split.y_val),
            "auroc_margin": S.auroc(m_val, c_val),
            "separation_margin": S.separation(m_val, c_val),
            "risk_coverage_margin": S.risk_coverage(m_dev, m_val, c_val),
        }

    # ---- dev-side operating point c*_dev, frozen without looking at val (section 4) -------
    rc_dev_margin = S.risk_coverage(sig_dev["margin"], sig_dev["margin"], corr_dev)
    c_star_dev = S.break_even_coverage(rc_dev_margin, cls_summary["logreg"]["accuracy_dev"])
    cfg["op_point_targets"] = [0.3, 0.5, float(c_star_dev.get("target_coverage") or 0.0)]

    # ---- instance-level artifacts ---------------------------------------------------------
    tag = cfg["tag"]
    inst = {}
    inst["dev"] = write_instances(X.INSTANCES_DIR / f"{tag}_seed{seed}_dev.npz", split, "dev",
                                  rec_dev, p_dev_exact, sig_dev, sig_dev, names, corr_dev,
                                  split.y_dev, cfg)
    inst["val"] = write_instances(X.INSTANCES_DIR / f"{tag}_seed{seed}_val.npz", split, "val",
                                  rec_val, p_val_exact, sig_dev, sig_val, names, corr_val,
                                  split.y_val, cfg)

    model_ref = X.export_model_state(tag, seed, w, tinfo, classical_models=states["models"],
                                     n_layers=cfg["layers"], depol=cfg["depol"])

    row = {
        "seed": seed,
        "config": {"n_layers": cfg["layers"], "shots": cfg["shots"], "depolarizing": cfg["depol"],
                   "shot_chunks": cfg["chunks"], "train_steps": cfg["steps"],
                   "split_protocol": protocol, "learned_arms": cfg["learned_arms"],
                   "ood_arms": cfg["ood_arms"], "chunks_saved": cfg["save_chunks"]},
        "split_meta": split.meta,
        "quantum": {
            "n_params": tinfo["n_params"],
            "accuracy_val": float(corr_val.mean()),
            "accuracy_dev": float(corr_dev.mean()),
            "accuracy_val_exact": float((p_val_exact.argmax(1) == split.y_val).mean()),
            "ece_val": S.ece(rec_val["p_hat"], split.y_val),
            "brier_val": S.brier(rec_val["p_hat"], split.y_val),
            "train_info": tinfo,
        },
        "classical": cls_summary,
        "classical_state_check": {
            "max_abs_err_vs_classical_baselines": states["max_abs_err_vs_classical_baselines"],
            "all_bit_identical": states["all_bit_identical"],
        },
        "signals": signal_summary(sig_val, sig_dev, corr_val, names),
        "signals_obtained": names,
        "signals_missing_of_13": [n for n in X.SIGNAL_ORDER if n not in names],
        "dev_operating_point": {
            "classical_dev_accuracy_logreg": cls_summary["logreg"]["accuracy_dev"],
            "c_star_dev": c_star_dev,
            "frozen_op_point_targets": cfg["op_point_targets"],
            "note": "chosen on dev only; val was not consulted for any threshold here",
        },
        "artifacts": {"instances": inst, "split_index": split_ref, "preprocessor": preproc_ref,
                      "model_state": model_ref},
        "wall_seconds": round(time.time() - t0, 1),
    }
    row["reproduction_check"] = reproduction_check(row, cfg, seed)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--shots", type=int, default=1024)
    ap.add_argument("--depol", type=float, default=0.0)
    ap.add_argument("--steps", type=int, default=220)
    ap.add_argument("--chunks", type=int, default=4)
    ap.add_argument("--knn-k", type=int, default=10)
    ap.add_argument("--protocol", choices=["3way_50_25_25", "4way_40_20_20_20"],
                    default="3way_50_25_25")
    ap.add_argument("--tag", type=str, default="p1_main_L3_s1024_noiseless")
    ap.add_argument("--no-learned-arms", action="store_true",
                    help="skip aux_*/meta_vqc; the default keeps them, see section 3 item 3")
    ap.add_argument("--no-ood-arms", action="store_true")
    ap.add_argument("--save-chunks", action="store_true",
                    help="store the per-sub-run record as well (E3 needs it)")
    ap.add_argument("--force", action="store_true",
                    help="re-run over an existing aggregate; the old file is preserved")
    ap.add_argument("--reason", type=str, default="")
    a = ap.parse_args()

    cfg = {"layers": a.layers, "shots": a.shots, "depol": a.depol, "steps": a.steps,
           "chunks": a.chunks, "knn_k": a.knn_k, "protocol": a.protocol, "tag": a.tag,
           "learned_arms": not a.no_learned_arms, "ood_arms": not a.no_ood_arms,
           "save_chunks": a.save_chunks}

    out_path = S.RESULTS / f"p1_dump_{a.tag}.json"
    guard = X.guard_output(out_path, force=a.force, reason=a.reason)

    runs = []
    for seed in a.seeds:
        r = run_one(seed, cfg)
        runs.append(r)
        rc = r["reproduction_check"]
        print(f"[seed {seed}] q_acc={r['quantum']['accuracy_val']:.4f} "
              f"margin_auroc={r['signals']['margin']['auroc']:.4f} "
              f"signals={len(r['signals_obtained'])}/13 "
              f"repro_max_abs_err={rc.get('max_abs_err_overall')} "
              f"({r['wall_seconds']}s)", flush=True)

    all_err = [r["reproduction_check"].get("max_abs_err_overall") for r in runs]
    all_err = [e for e in all_err if e is not None]
    out = {
        "experiment": "p1_e0_instance_dump",
        "tag": a.tag,
        "design_source": "docs/03_protocols/02_P1P2_보강실험_설계_v02.md section 3 (E0)",
        "config": {k: v for k, v in cfg.items() if k != "rng"},
        "provenance": X.provenance_ext(
            split_protocol=a.protocol,
            rng_convention=X.RNG_CONVENTION_LEGACY,
            model_state={r["seed"]: r["artifacts"]["model_state"] for r in runs},
            dataset_fingerprints={"load_digits_classes_3589":
                                  X.dataset_fingerprint("sklearn.load_digits",
                                                        *X._digits_pool()[:2])},
            # null until a bundle exists; the final P1 run happens after the bundle is built, so
            # its results point at the manifest that carries their own sources (section 2.4.1)
            release_bundle=X.file_ref(X.RELEASE_DIR / "manifest.json"),
            rerun_count=guard["rerun_count"]),
        "instance_schema_version": X.INSTANCE_SCHEMA_VERSION,
        "frozen_config": X.frozen_config(),
        "rerun_bookkeeping": guard,
        "reproduction_summary": {
            "criterion": "max absolute error 0.0 (bit-identical), v02 section 2.5",
            "max_abs_err_over_seeds": float(max(all_err)) if all_err else None,
            "n_seeds_compared": len(all_err),
            # None, not False: "nothing was comparable" is a different statement from "compared
            # and did not match", and the four-way protocol has no stored counterpart at all
            "all_passed": (bool(max(all_err) == 0.0) if all_err else None),
            "display_precision_caveat":
                "the stored aggregates keep full float repr, so an exact 0 is attainable; any "
                "item that is not comparable at full precision is listed per seed",
        },
        "signals_obtained_union": sorted({n for r in runs for n in r["signals_obtained"]}),
        "runs": runs,
    }
    p = S.dump(out, out_path)
    print(f"\nreproduction: max abs err over seeds = "
          f"{out['reproduction_summary']['max_abs_err_over_seeds']} "
          f"(all_passed={out['reproduction_summary']['all_passed']})")
    print("wrote", p)


if __name__ == "__main__":
    main()
