"""E5 procedure 1: backward-compatibility gate. Run the extended code as the published code.

Design source: docs/03_protocols/02_P1P2_보강실험_설계_v02.md section 8, "구체적 절차" item 1, under the single
reproduction criterion of section 2.5 (max absolute error 0.0; display-precision-limited items are
reported separately with that fact stated).

Why this exists as its own script
---------------------------------
`p1_e5_task_circuit.py` parameterises the circuit family and the class set.  A parameterisation that
quietly perturbs the published configuration would make every E5 sign comparison meaningless, and
the design says so in as many words: "실패하면 원인을 규명하기 전에는 E5를 진행하지 않는다."  So the
extended code is run with `family="F0_sel"` and `classes=(3,5,8,9)` and compared against the stored
`results/core_main_L3_s1024_noiseless.json`.  `p1_e5_cells.py` refuses to run unless this gate has
passed.

Three things are checked, not one:
  1. the class-parameterised digits pool is the same array as `p1_core_ext._digits_pool`;
  2. the family registry's F0 weight shape and parameter count equal `sqa_core`'s;
  3. the whole F0 pipeline (training, exact probabilities, shot record, signals, classical arms)
     reproduces every stored aggregate of the primary setting.
Plus a shape-and-forward smoke test of F1 and F2, so a registry entry that cannot even be executed
is caught here rather than inside a cell.

The learned post-hoc arms (`aux_*`, `meta_vqc`) and the LM arm are deliberately NOT reproduced:
v02 section 8 drops them from E5, and they draw no numbers from the shot stream, so their absence
cannot move the items compared here.

Usage (qja env):
  python scripts/10_experiments/p1_e5_compat.py --seeds 0 1 2 3 4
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
import p1_core_ext as X           # noqa: E402
import p1_e5_task_circuit as TC   # noqa: E402

REFERENCE_CORE = "core_main_L3_s1024_noiseless.json"
OUT_NAME = "p1_e5_compat.json"
# signals E5 reproduces: the judgment-process signals and the measurement-derived meta signal.
# The learned arms are out of E5's scope (v02 section 8, procedure 3).
COMPARED_SIGNALS = ("margin", "confidence", "neg_entropy", "neg_var_Z", "boot_stability",
                    "repeat_consensus")


def pool_identity_check() -> dict:
    """`digits_pool_classes(CLASS_LABELS)` must be `_digits_pool()`, element for element."""
    ax, ay, ai = TC.digits_pool_classes(S.CLASS_LABELS)
    bx, by, bi = X._digits_pool()
    out = {"criterion": "max absolute error 0.0 on features, labels and source row numbers",
           "same_shape": bool(ax.shape == bx.shape),
           "max_abs_err_features": float(np.abs(ax - bx).max()) if ax.shape == bx.shape else None,
           "labels_equal": bool(ax.shape == bx.shape and (ay == by).all()),
           "orig_index_equal": bool(ax.shape == bx.shape and (ai == bi).all())}
    out["passed"] = bool(out["same_shape"] and out["max_abs_err_features"] == 0.0
                         and out["labels_equal"] and out["orig_index_equal"])
    return out


def split_identity_check(seed: int) -> dict:
    """`build_task_split(seed, 'T0')` must land on `sqa_core.build_split(seed)`'s arrays."""
    sp = TC.build_task_split(seed, "T0")
    ref = S.build_split(seed)
    errs = {"x_tr": float(np.abs(sp.x_tr - ref.x_tr).max()),
            "x_dev": float(np.abs(sp.x_dev - ref.x_dev).max()),
            "x_val": float(np.abs(sp.x_val - ref.x_val).max())}
    lab = bool((sp.y_tr == ref.y_tr).all() and (sp.y_dev == ref.y_dev).all()
               and (sp.y_val == ref.y_val).all())
    return {"seed": seed, "max_abs_err": errs, "labels_equal": lab,
            "passed": bool(max(errs.values()) == 0.0 and lab)}


def family_shape_check() -> dict:
    """F0's shape contract against `sqa_core`, and a forward pass for every registered family."""
    import torch
    rows = {}
    f0_ok = True
    for L in (1, 3, 9):
        a = TC.weight_shape_family(L, "F0_sel")
        b = tuple(S.weight_shape(L))
        same = a == b and TC.n_params_family(L, "F0_sel") == S.n_vqc_params(L)
        f0_ok = f0_ok and same
        rows[f"F0_sel@L{L}"] = {"family_shape": list(a), "sqa_core_shape": list(b),
                                "n_params": TC.n_params_family(L, "F0_sel"),
                                "sqa_core_n_params": S.n_vqc_params(L), "equal": bool(same)}
    smoke = {}
    x = np.linspace(0.0, np.pi, 2 * S.N_QUBITS, dtype=np.float64).reshape(2, S.N_QUBITS)
    for fam in TC.FAMILIES:
        for L in ((3, 9) if fam == "F1_basic" else (3,)):
            torch.manual_seed(0)
            w = 0.1 * torch.randn(TC.weight_shape_family(L, fam), dtype=torch.float64)
            p = TC.vqc_exact_probs_family(x, w, L, 0.0, family=fam)
            smoke[f"{fam}@L{L}"] = {
                "n_params": TC.n_params_family(L, fam),
                "probs_shape": list(p.shape),
                "rows_sum_to_one_max_dev": float(np.abs(p.sum(axis=1) - 1.0).max()),
                "finite": bool(np.isfinite(p).all()),
                "forward_ok": bool(p.shape == (2, S.N_CLASSES)
                                   and np.isfinite(p).all()
                                   and float(np.abs(p.sum(axis=1) - 1.0).max()) < 1e-9)}
    return {"f0_shape_rows": rows, "f0_shape_contract_passed": bool(f0_ok),
            "family_forward_smoke": smoke,
            "all_families_forward_ok": bool(all(v["forward_ok"] for v in smoke.values()))}


def pipeline_once(seed: int, shots: int = 1024, layers: int = 3, chunks: int = 4,
                  steps: int = 220) -> dict:
    """The published primary-setting pipeline, driven entirely through the family dispatcher.

    Random-number order is `run_core.py:124-130` verbatim -- `default_rng(10_000 + seed)`, dev then
    val, with `process_signals` continuing on the same stream -- because that order is what the
    stored numbers were produced under (v02 section 2.5).
    """
    split = TC.build_task_split(seed, "T0")
    w, tinfo = TC.train_vqc_family(split, seed, n_layers=layers, steps=steps, family="F0_sel")
    p_dev = TC.vqc_exact_probs_family(split.x_dev, w, layers, 0.0, family="F0_sel")
    p_val = TC.vqc_exact_probs_family(split.x_val, w, layers, 0.0, family="F0_sel")

    rng = np.random.default_rng(X.MEASUREMENT_STREAM_OFFSET + seed)
    rec_dev = S.sample_shots(p_dev, shots, rng, n_chunks=chunks)
    rec_val = S.sample_shots(p_val, shots, rng, n_chunks=chunks)
    sig_dev = S.process_signals(rec_dev, rng)
    sig_val = S.process_signals(rec_val, rng)
    sig_dev.update(S.posthoc_quantum_signals(rec_dev))
    sig_val.update(S.posthoc_quantum_signals(rec_val))

    corr_dev = rec_dev["p_hat"].argmax(1) == split.y_dev
    corr_val = rec_val["p_hat"].argmax(1) == split.y_val
    cls = S.classical_baselines(split, seed, tinfo["n_params"])

    mine = {
        "quantum": {
            "n_params": tinfo["n_params"],
            "accuracy_val": float(corr_val.mean()),
            "accuracy_dev": float(corr_dev.mean()),
            "accuracy_val_exact": float((p_val.argmax(1) == split.y_val).mean()),
            "ece_val": S.ece(rec_val["p_hat"], split.y_val),
            "brier_val": S.brier(rec_val["p_hat"], split.y_val),
        },
        "signals": {n: {"auroc": S.auroc(np.asarray(sig_val[n]), corr_val),
                        "separation": S.separation(np.asarray(sig_val[n]), corr_val)}
                    for n in COMPARED_SIGNALS if n in sig_val},
        "classical": {},
    }
    for name, d in cls.items():
        pv, pd = d["val"], d["dev"]
        c_val = pv.argmax(1) == split.y_val
        c_dev = pd.argmax(1) == split.y_dev
        srt = np.sort(pv, axis=1)[:, ::-1]
        mine["classical"][name] = {
            "n_params": d["n_params"],
            "accuracy_val": float(c_val.mean()), "accuracy_dev": float(c_dev.mean()),
            "ece_val": S.ece(pv, split.y_val), "brier_val": S.brier(pv, split.y_val),
            "auroc_margin": S.auroc(srt[:, 0] - srt[:, 1], c_val),
        }
    return mine


def compare_to_reference(mine: dict, ref: dict) -> dict:
    """Item-by-item max absolute error; a missing item on either side is recorded, not skipped."""
    items = {}

    def cmp(name, a, b):
        if a is None or b is None:
            items[name] = {"max_abs_err": None, "note": "missing on one side",
                           "mine": a, "reference": b}
        else:
            items[name] = {"max_abs_err": float(abs(float(a) - float(b))),
                           "mine": float(a), "reference": float(b)}

    for k in ("n_params", "accuracy_val", "accuracy_dev", "accuracy_val_exact", "ece_val",
              "brier_val"):
        cmp(f"quantum.{k}", mine["quantum"].get(k), ref["quantum"].get(k))
    for n, d in mine["signals"].items():
        for k in ("auroc", "separation"):
            cmp(f"signals.{n}.{k}", d.get(k), (ref["signals"].get(n) or {}).get(k))
    for n, d in mine["classical"].items():
        for k in ("n_params", "accuracy_val", "accuracy_dev", "ece_val", "brier_val",
                  "auroc_margin"):
            cmp(f"classical.{n}.{k}", d.get(k), (ref["classical"].get(n) or {}).get(k))

    errs = [v["max_abs_err"] for v in items.values() if v.get("max_abs_err") is not None]
    nonzero = {k: v["max_abs_err"] for k, v in items.items() if v.get("max_abs_err")}
    return {
        "criterion": "max absolute error 0.0 (bit-identical), v02 section 2.5 single criterion",
        "n_items": len(errs),
        "n_items_missing": sum(1 for v in items.values() if v.get("max_abs_err") is None),
        "max_abs_err_overall": float(max(errs)) if errs else None,
        "items_above_zero": nonzero,
        "passed": bool(errs and max(errs) == 0.0),
        "items": items,
        "failure_rule": "v02 sections 2.5 and 8: a mismatch is not attributed to the random-number "
                        "convention before library versions, floating-point accumulation order and "
                        "code changes have been ruled out, and E5 does not proceed until the cause "
                        "is identified",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--shots", type=int, default=1024)
    ap.add_argument("--chunks", type=int, default=4)
    ap.add_argument("--steps", type=int, default=220)
    a = ap.parse_args()

    ref_path = S.RESULTS / REFERENCE_CORE
    if not ref_path.exists():
        raise SystemExit(f"reference {ref_path} not found; E5's compatibility gate cannot run")
    ref_runs = {r["seed"]: r for r in json.loads(ref_path.read_text(encoding="utf-8"))["runs"]}

    checks = {"pool_identity": pool_identity_check(),
              "family_shapes": family_shape_check(),
              "split_identity": [split_identity_check(s) for s in a.seeds]}
    print(f"pool identity     : passed={checks['pool_identity']['passed']}")
    print(f"F0 shape contract : passed={checks['family_shapes']['f0_shape_contract_passed']}, "
          f"family forward ok={checks['family_shapes']['all_families_forward_ok']}")
    print(f"split identity    : "
          f"passed={all(c['passed'] for c in checks['split_identity'])}")

    per_seed = []
    for seed in a.seeds:
        if seed not in ref_runs:
            print(f"[seed {seed}] not present in {REFERENCE_CORE}; skipped")
            continue
        t0 = time.time()
        mine = pipeline_once(seed, shots=a.shots, layers=a.layers, chunks=a.chunks, steps=a.steps)
        cmpres = compare_to_reference(mine, ref_runs[seed])
        cmpres["seed"] = seed
        cmpres["wall_seconds"] = round(time.time() - t0, 1)
        per_seed.append(cmpres)
        print(f"[seed {seed}] max_abs_err={cmpres['max_abs_err_overall']} "
              f"over {cmpres['n_items']} items "
              f"(passed={cmpres['passed']}, {cmpres['wall_seconds']}s)", flush=True)

    errs = [c["max_abs_err_overall"] for c in per_seed
            if c["max_abs_err_overall"] is not None]
    gate_passed = bool(
        checks["pool_identity"]["passed"]
        and checks["family_shapes"]["f0_shape_contract_passed"]
        and checks["family_shapes"]["all_families_forward_ok"]
        and all(c["passed"] for c in checks["split_identity"])
        and per_seed and all(c["passed"] for c in per_seed))

    out = {
        "experiment": "p1_e5_backward_compatibility_gate",
        "design_source": "docs/03_protocols/02_P1P2_보강실험_설계_v02.md section 8, procedure 1",
        "reference_file": REFERENCE_CORE,
        "config": {"seeds": list(a.seeds), "n_layers": a.layers, "shots": a.shots,
                   "shot_chunks": a.chunks, "train_steps": a.steps, "family": "F0_sel",
                   "task": "T0", "classes": list(S.CLASS_LABELS)},
        "scope_note": "the learned post-hoc arms (aux_*, meta_vqc) and the LM arm are outside E5 "
                      "(v02 section 8, procedure 3) and are not reproduced here; they draw nothing "
                      "from the shot stream, so their absence cannot move the compared items",
        "structural_checks": checks,
        "per_seed_reproduction": per_seed,
        "summary": {
            "criterion": "max absolute error 0.0 (bit-identical)",
            "max_abs_err_over_seeds": float(max(errs)) if errs else None,
            "n_seeds_compared": len(per_seed),
            "n_items_per_seed": per_seed[0]["n_items"] if per_seed else 0,
            "gate_passed": gate_passed,
            "consequence_if_failed": "E5 cells do not run until the cause is identified "
                                     "(v02 sections 2.5 and 8)",
        },
        "circuit_spec_table": TC.circuit_spec_table(
            [("F0_sel", 3), ("F1_basic", 9), ("F1_basic", 3), ("F2_iqp", 3)]),
        "interpretation_rule": TC.INTERPRETATION_RULE,
        "provenance": X.provenance_ext(
            split_protocol="3way_50_25_25",
            rng_convention=("shots=default_rng(10000+seed) shared with process_signals, draw order "
                            "dev->val (legacy run_core.py order, required for bit-identity); no "
                            "statistical bootstrap is drawn by this script")),
        "frozen_config": X.frozen_config(),
    }
    p = S.dump(out, S.RESULTS / OUT_NAME)
    print(f"\ngate_passed = {gate_passed} (max abs err over seeds = "
          f"{out['summary']['max_abs_err_over_seeds']})")
    print("wrote", p)
    if not gate_passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
