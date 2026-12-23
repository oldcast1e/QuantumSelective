"""Offline bit-record analysis, the S41 pre-submission gate and the S41 hardware analysis (plan v18c §3).

Gate (unchanged command line):
  python cc_s41_qpu.py --reference cc_sb_ts_seed0.npz --simulation cc_sb_ts_dn1_s41_seed0.npz --out <gate.json>
Hardware analysis (after qpu_s41_run.py --finish; refuses unless run_end.json exists and every bit array matches its
SHA-256; J <= 3 writes only the jobs and the reason):
  python cc_s41_qpu.py hardware --run-dir results/qpu/s41_<device>_<date> --reference cc_sb_ts_seed0.npz
      --simulation cc_sb_ts_dn1_s41_seed0.npz --sim-record results/device_noise/sb_ts_dn1_s41/seed0.json
      --gate-report <gate.json> --s40-record results/device_noise/sb_ts_dn1/seed0.json --out <analysis.json>

The ladder uses cc_s37_regime_map.ladder_decide_g, the stage list as an argument (plan: "단계 목록을 인자로 받는 함수");
with the main paper's five stages it equals cc_e1_joint_grid.ladder_decide on all three arrays (regression test).
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binom

from cc_e1_joint_grid import fixed_decide
from cc_risk_control import DELTA_FWER, DSHOT_GRID, LAMBDA_GRID, cp_bounds
from cc_s37_regime_map import ladder_decide_g

STAGES = (64, 128, 256)
POLICIES = (("M64", (64,)), ("M128", (128,)), ("M256", (256,)), ("ladder", STAGES))
N_DEV, N_CAL, N_TEST = 500, 1500, 1000
N_INPUTS = N_DEV + N_CAL + N_TEST
CAL_END = N_DEV + N_CAL
SPLITS = (("dev", N_DEV), ("cal", N_CAL), ("test", N_TEST))
D2_SIZE = 390
D2_SEED = (41, 1)
SHUFFLE_SEED = (41, 4)
DESIGNS = ("D0", "D1", "D2")
J_READ_MIN = 4
N_JOBS = 6
PLAN_SHA256 = "8244c70a33f938eae0642c513a27ba9766dc91f7dc75998de3590236a1e8fefb"


def d2_inputs(ids):
    """Plan rule 5: the first 390 calibration inputs present among `ids` in the order of default_rng([41, 1]).permutation
    of the 1,500 calibration positions; None when fewer than 390 are present (then D2 is not computed)."""
    order = N_DEV + np.random.default_rng(list(D2_SEED)).permutation(N_CAL)
    present = order[np.isin(order, np.asarray(ids))]
    return present[:D2_SIZE] if len(present) >= D2_SIZE else None


def policy_decisions(records, stages, threshold, dshot):
    """Return acceptance, predicted bit and consumed shots in record order."""
    trajectory = [records[:, :m].sum(axis=1) for m in stages]
    if len(stages) == 1:
        shots = stages[0]
        accepted, predicted = fixed_decide(trajectory[0], shots, threshold, dshot)
        return accepted, predicted, np.full(len(records), shots)
    return ladder_decide_g(trajectory, threshold, dshot, stages)


def _upper(errors, count, level):
    return float(cp_bounds(errors, count, 2 * level)[1]) if count else None


def _test_summary(accepted, predicted, used, y_test, alpha):
    count = int(accepted.sum())
    errors = int(np.count_nonzero(accepted & (predicted != y_test)))
    risk = errors / count if count else None
    if count:
        lower, upper = (float(x) for x in cp_bounds(errors, count, 0.1))
        two_sided = [float(x) for x in cp_bounds(errors, count, 0.05)]
    else:
        lower = upper = two_sided = None
    return {
        "test_accepted": count, "test_errors": errors,
        "test_coverage": count / len(accepted), "test_risk": risk,
        "test_risk_lower_onesided95": lower, "test_risk_upper_onesided95": upper,
        "test_risk_twosided95": two_sided, "test_mean_shots": float(used.mean()),
        "test_risk_at_or_below_target": risk <= alpha if count else None,
    }


def _certify(records, labels, dev, cal, test, policies, alpha):
    level = DELTA_FWER / (3 * len(policies) * len(DSHOT_GRID))
    min_cal = math.ceil(math.log(level) / math.log1p(-alpha))
    dev_records, cal_records, cal_labels = records[dev], records[cal], labels[cal]
    n_dev, n_cal = len(dev_records), len(cal_records)
    diagnostics, certified = [], []
    for policy, stages in policies:
        for dshot in DSHOT_GRID:
            chain = {"policy": policy, "dshot": dshot, "start": None, "n_certified": 0}
            for threshold in reversed(LAMBDA_GRID.tolist()):
                is_start = chain["start"] is None
                if is_start:
                    dev_accept, _, _ = policy_decisions(dev_records, stages, threshold, dshot)
                    n_dev_accepted = int(dev_accept.sum())
                    if n_dev_accepted * n_cal < 2 * min_cal * n_dev:
                        continue
                accept, predict, used = policy_decisions(cal_records, stages, threshold, dshot)
                n_cal_accepted = int(accept.sum())
                errors = int(np.count_nonzero(accept & (predict != cal_labels)))
                pvalue = float(binom.cdf(errors, n_cal_accepted, alpha)) if n_cal_accepted else 1.0
                if is_start:
                    chain["start"] = {
                        "threshold": threshold, "dev_accepted": n_dev_accepted,
                        "cal_accepted": n_cal_accepted, "cal_errors": errors,
                        "pvalue": pvalue, "cal_risk_upper": _upper(errors, n_cal_accepted, level),
                    }
                if pvalue > level:
                    break
                chain["n_certified"] += 1
                certified.append({
                    "policy": policy, "dshot": dshot, "threshold": threshold,
                    "cal_accepted": n_cal_accepted, "cal_errors": errors,
                    "cal_mean_shots": float(used.mean()), "pvalue": pvalue,
                })
            diagnostics.append(chain)
    deploy = {}
    stages_for = dict(policies)
    test_records, test_labels = records[test], labels[test]
    for budget in STAGES:
        eligible = (row for row in certified if row["cal_mean_shots"] <= budget)
        # Enumeration is already by chain number and descending threshold within a chain.
        chosen = max(eligible, key=lambda row: row["cal_accepted"], default=None)
        if chosen is None:
            deploy[str(budget)] = None
            continue
        accept, predicted, used = policy_decisions(
            test_records, stages_for[chosen["policy"]], chosen["threshold"], chosen["dshot"]
        )
        deploy[str(budget)] = {**chosen, **_test_summary(accept, predicted, used, test_labels, alpha)}
    return {"alpha": alpha, "level": level, "cal_accepted_min_if_zero_errors": min_cal,
            "chains": diagnostics, "n_certified": len(certified), "by_budget": deploy}


def analyze_records(records, labels, auxiliary_alpha, input_ids=None, designs=DESIGNS):
    """Analyze canonical records, or a completed subset keyed by the original row IDs."""
    records, labels = np.asarray(records), np.asarray(labels)
    ids = np.arange(N_INPUTS) if input_ids is None else np.asarray(input_ids)
    if (ids.ndim != 1 or not np.issubdtype(ids.dtype, np.integer)
            or len(np.unique(ids)) != len(ids) or (ids < 0).any() or (ids >= N_INPUTS).any()):
        raise ValueError("input IDs must be unique integers in the canonical range")
    if records.shape != (len(ids), STAGES[-1]) or not np.isin(records, (0, 1)).all():
        raise ValueError("records must have 256 binary values per input ID")
    if labels.shape != (N_INPUTS,) or not np.isin(labels, (0, 1)).all():
        raise ValueError("labels must follow the canonical dev, calibration and test order")
    if not 0 < auxiliary_alpha < 1:
        raise ValueError("the saved auxiliary target must be strictly between zero and one")

    labels = labels[ids]
    dev = ids < N_DEV
    cal = (ids >= N_DEV) & (ids < CAL_END)
    test = ids >= CAL_END
    if not all(mask.any() for mask in (dev, cal, test)):
        raise ValueError("each split must contain an included input")
    if not designs or any(d not in DESIGNS for d in designs):
        raise ValueError(f"designs must be a subset of {DESIGNS}")
    d2_ids = d2_inputs(ids)
    d2 = None if d2_ids is None else np.isin(ids, d2_ids)

    dev_error = float(np.mean((records[dev].sum(1) >= 128) != labels[dev]))
    analyses = {}
    if dev_error >= 0.5:
        return {"dev_error": dev_error, "status": "no_signal", "analyses": analyses}
    for design, subset, policies in (("D0", cal, POLICIES), ("D1", cal, POLICIES[:1]), ("D2", d2, POLICIES)):
        if design not in designs:
            continue
        if subset is None:
            analyses[design] = {"skipped": True, "n_dev": int(dev.sum()), "n_cal_available": int(cal.sum()),
                                "n_test": int(test.sum()),
                                "reason": f"fewer than {D2_SIZE} calibration inputs among the included jobs"}
            continue
        primary = _certify(records, labels, dev, subset, test, policies, 0.8 * dev_error) if dev_error else None
        auxiliary = _certify(records, labels, dev, subset, test, policies, auxiliary_alpha)
        analyses[design] = {"n_dev": int(dev.sum()), "n_cal": int(subset.sum()), "n_test": int(test.sum()),
                            "primary": primary, "auxiliary": auxiliary}
    return {"dev_error": dev_error, "status": "ok" if dev_error else "primary_undefined", "analyses": analyses}


def simulate_gate(noisy_p1, noiseless_p1, labels, auxiliary_alpha):
    """Apply the preregistered gate to the S41 simulation probabilities in canonical input order."""
    noisy_p1, noiseless_p1 = np.asarray(noisy_p1), np.asarray(noiseless_p1)
    for values in (noisy_p1, noiseless_p1):
        if values.shape != (N_INPUTS,) or not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
            raise ValueError("expected 3,000 finite canonical probabilities in [0, 1]")
    records = np.random.default_rng([41, 3]).random((N_INPUTS, STAGES[-1])) < noisy_p1[:, None]
    report = analyze_records(records, labels, auxiliary_alpha)
    primary = report["analyses"].get("D0", {}).get("primary")
    source_margin = 2 * noiseless_p1 - 1
    denominator = float(source_margin @ source_margin)
    report["margin_retention"] = float(source_margin @ (2 * noisy_p1 - 1)) / denominator if denominator else None
    report["passed"] = primary is not None and primary["by_budget"]["256"] is not None
    return report


def _sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _pearson(x, y):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if len(x) < 2 or x.std() == 0 or y.std() == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def _origin_slope(response, regressor):
    """Least squares through the origin of `response` on `regressor`."""
    denominator = float(regressor @ regressor)
    return float(regressor @ response) / denominator if denominator else None


def _coverage_b256(report):
    primary = (report.get("analyses", {}).get("D0") or {}).get("primary") or {}
    chosen = (primary.get("by_budget") or {}).get("256")
    return None if chosen is None else chosen["test_coverage"]


def shuffled_records(records, input_ids):
    """Shot-order sensitivity (plan §3): every input's 256 bits permuted by default_rng([41, 4, input id])."""
    out = np.empty_like(records)
    for row, input_id in enumerate(np.asarray(input_ids)):
        out[row] = records[row][np.random.default_rng([*SHUFFLE_SEED, int(input_id)]).permutation(records.shape[1])]
    return out


def compare_predictions(records, input_ids, labels, model_p, noiseless_p, hardware_report, gate_report):
    """The descriptive comparison of plan §3 ("예측과의 대조") on the included inputs; model_p and noiseless_p are the
    canonical (3000, 2) probability arrays [Pr(0), Pr(1)]."""
    ids = np.asarray(input_ids)
    freq = np.asarray(records, dtype=float).mean(axis=1)
    model_p, noiseless_p = np.asarray(model_p)[ids], np.asarray(noiseless_p)[ids]
    model, free, y = model_p[:, 1], noiseless_p[:, 1], np.asarray(labels)[ids]
    dev = ids < N_DEV
    margin_hw, margin_model, margin_free = 2 * freq - 1, 2 * model - 1, 2 * free - 1
    gate_cov = _coverage_b256(gate_report)
    return {
        "n_inputs": int(len(ids)), "n_dev": int(dev.sum()),
        "dev_error": {"hardware": hardware_report["dev_error"],
                      "model_k1": float(np.mean(model_p[dev].argmax(axis=1) != y[dev])),
                      "noise_free": float(np.mean(noiseless_p[dev].argmax(axis=1) != y[dev]))},
        "pearson_r": {"model_k1": _pearson(freq, model), "noise_free": _pearson(freq, free)},
        "margin_slope_through_origin": {"model_k1": _origin_slope(margin_hw, margin_model),
                                        "noise_free": _origin_slope(margin_hw, margin_free)},
        "d0_primary_b256_test_coverage": {"hardware": _coverage_b256(hardware_report), "model_simulation": gate_cov},
        "notes": {"model_and_noise_free_prediction": "argmax of p_exact (as A1.alpha_from_dev)",
                  "hardware_prediction": "majority of the 256 bits, a tie predicts 1 (plan §3)",
                  "margin": "2 x (frequency of 1 or p1) - 1",
                  "model_simulation": "the gate report's D0, primary target, B = 256 (plan: the gate's records)"},
    }


def _load_reference(path):
    with np.load(path, allow_pickle=False) as ref:
        if int(ref["seed"]) != 0:
            raise SystemExit("REFUSED: expected seed 0")
        labels = np.concatenate([np.asarray(ref[f"y_{s}"]) for s, _n in SPLITS])
        p = np.concatenate([np.asarray(ref[f"p_exact_{s}"]) for s, _n in SPLITS])
        dev_wrong = np.asarray(ref["p_exact_dev"]).argmax(axis=1) != np.asarray(ref["y_dev"])
    if labels.shape != (N_INPUTS,) or p.shape != (N_INPUTS, 2):
        raise SystemExit("REFUSED: unexpected reference dimensions")
    return labels, p, 0.8 * float(np.mean(dev_wrong))


def _load_model_p(path):
    with np.load(path, allow_pickle=False) as sim:
        p = np.concatenate([np.asarray(sim[f"p_exact_{s}"]) for s, _n in SPLITS])
    if p.shape != (N_INPUTS, 2) or not np.isfinite(p).all():
        raise SystemExit("REFUSED: unexpected simulation dimensions")
    return p


def _check_run(args):
    """Every precondition of the hardware analysis that does not open a bit array."""
    run_end_path = args.run_dir / "run_end.json"
    if not run_end_path.exists():
        raise SystemExit("REFUSED: run_end.json is missing (qpu_s41_run.py --finish has not run)")
    run_end = json.loads(run_end_path.read_text(encoding="utf-8"))
    if run_end.get("schema") != "qpu-s41-run-end-v1":
        raise SystemExit("REFUSED: run_end.json is not of qpu_s41_run.py")
    slots = run_end["slots"]
    J = int(run_end["J"])
    if J != len(slots) or [s["slot"] for s in slots] != list(range(1, J + 1)) or J > N_JOBS:
        raise SystemExit("REFUSED: run_end.json slots are not the prefix 1..J")
    revisions = {s["revision"] for s in slots} or {max(int(p.name[1:]) for p in (args.run_dir / "prep").glob("r*"))}
    if len(revisions) != 1:
        raise SystemExit("REFUSED: the included jobs used different prepare revisions")
    prep = json.loads((args.run_dir / "prep" / f"r{revisions.pop()}" / "prepare.json").read_text(encoding="utf-8"))
    # keyed by role, not by file name: the two side records are both named seed0.json
    sha, files = {}, {}
    for slot in slots:
        path = args.run_dir / slot["bits_file"]
        listed = (path.parent / "bits.sha256").read_text(encoding="utf-8").split()[0]
        actual = _sha256(path)
        if not actual == listed == slot["bits_sha256"]:
            raise SystemExit(f"REFUSED: bits of slot {slot['slot']} do not match their SHA-256")
        sha[f"bits_slot{slot['slot']}"] = actual
        files[f"bits_slot{slot['slot']}"] = slot["bits_file"]
    for role in ("reference", "simulation", "sim_record", "gate_report", "s40_record"):
        path = getattr(args, role)
        sha[role] = _sha256(path)
        files[role] = f"{path.parent.name}/{path.name}"
    sha["run_end"], files["run_end"] = _sha256(run_end_path), "run_end.json"
    if args.reference.name != "cc_sb_ts_seed0.npz" or args.simulation.name != "cc_sb_ts_dn1_s41_seed0.npz":
        raise SystemExit("REFUSED: expected Spambase seed 0 and its S41 noise-model dump")
    if sha["reference"] != prep["reference"]["sha256"]:
        raise SystemExit("REFUSED: the reference dump differs from the one the run was prepared from")
    if sha["gate_report"] != prep["gate_report"]["sha256"]:
        raise SystemExit("REFUSED: the gate report differs from the one the run was prepared from")
    if sha["sim_record"] != prep["sim_record"]["sha256"]:
        raise SystemExit("REFUSED: the S41 simulation record differs from the one the run was prepared from")
    sim_record = json.loads(args.sim_record.read_text(encoding="utf-8"))
    if sim_record["output_dump"]["sha256"] != sha["simulation"]:
        raise SystemExit("REFUSED: the simulation dump differs from its side record")
    gate = json.loads(args.gate_report.read_text(encoding="utf-8"))
    if gate.get("inputs_sha256", {}) != {args.reference.name: sha["reference"],
                                         args.simulation.name: sha["simulation"]}:
        raise SystemExit("REFUSED: the gate report was made from other dumps")
    s40 = json.loads(args.s40_record.read_text(encoding="utf-8"))
    if s40.get("schema") != "device-noise-dump-v1" or s40.get("tag") != "sb_ts_dn1":
        raise SystemExit("REFUSED: --s40-record must be an S40 side record of sb_ts_dn1")
    snapshots = {"s41_sha256": prep["snapshot"]["sha256"], "s40_sha256": s40["snapshot"]["sha256"],
                 "s41_query_time_utc": prep["snapshot"]["query_time_utc"],
                 "s40_query_time_utc": s40["snapshot"].get("query_time_utc"),
                 "differs": prep["snapshot"]["sha256"] != s40["snapshot"]["sha256"]}
    return run_end, prep, gate, sha, files, snapshots


def hardware_analysis(args):
    run_end, prep, gate, sha, files, snapshots = _check_run(args)
    J = int(run_end["J"])
    jobs = [{k: a.get(k) for k in ("attempt", "kind", "slot", "job_id", "status", "charged_seconds", "pilot_verdict",
                                   "resubmission_of")} for a in run_end["attempts"]]
    out = {"schema": "s41-hardware-analysis-v1", "plan_sha256": PLAN_SHA256,
           "created_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
           "J": J, "readable": J >= J_READ_MIN, "reduced": J_READ_MIN <= J < N_JOBS, "run_end_reason": run_end["reason"],
           "included_counts": run_end["included_counts"], "device": prep["device"], "q8": prep["q8"],
           "measured_physical": prep["measured_physical"], "jobs": jobs,
           "job_ids_included": [s["job_id"] for s in run_end["slots"]], "snapshots": snapshots,
           "inputs_sha256": sha, "inputs_files": files, "code_sha256": {"cc_s41_qpu.py": _sha256(__file__)},
           "run_code_sha256": run_end.get("code"), "prepare_code_sha256": prep.get("code"),
           "prepare_revision": prep.get("revision"),
           "gate": {"passed": gate.get("passed"), "margin_retention": gate.get("margin_retention"),
                    "d0_primary_b256_test_coverage": _coverage_b256(gate)}}
    if J < J_READ_MIN:
        out["status"] = "not_read"
        return out
    ids, rows = [], []
    for slot in run_end["slots"]:
        with np.load(args.run_dir / slot["bits_file"], allow_pickle=False) as z:
            slot_ids, bits = np.asarray(z["input_ids"]), np.asarray(z["bits"])
        if slot_ids.tolist() != prep["submission"]["slots"][slot["slot"] - 1]:
            raise SystemExit(f"REFUSED: slot {slot['slot']} holds other inputs than the prepared permutation")
        if bits.shape != (len(slot_ids), STAGES[-1], 1) or not np.isin(bits, (0, 1)).all():
            raise SystemExit(f"REFUSED: slot {slot['slot']} bits have shape {bits.shape} or non-binary values")
        ids.append(slot_ids)
        rows.append(bits[:, :, 0])
    ids, records = np.concatenate(ids), np.concatenate(rows).astype(np.int64)
    order = np.argsort(ids, kind="stable")
    ids, records = ids[order], records[order]
    labels, noiseless_p, auxiliary_alpha = _load_reference(args.reference)
    model_p = _load_model_p(args.simulation)
    report = analyze_records(records, labels, auxiliary_alpha, input_ids=ids)
    shuffled = analyze_records(shuffled_records(records, ids), labels, auxiliary_alpha, input_ids=ids, designs=("D0",))
    d2 = d2_inputs(ids)
    out.update({"status": report["status"], "auxiliary_alpha": auxiliary_alpha, "analysis": report,
                "shuffled_d0": {"dev_error": shuffled["dev_error"], "status": shuffled["status"],
                                "D0": shuffled["analyses"].get("D0")},
                "d2_input_ids": None if d2 is None else d2.tolist(),
                "comparison": compare_predictions(records, ids, labels, model_p, noiseless_p, report, gate)})
    return out


def hardware_main(argv):
    parser = argparse.ArgumentParser(description="S41 hardware analysis (plan v18c §3), offline")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True, help="cc_sb_ts_seed0.npz")
    parser.add_argument("--simulation", type=Path, required=True, help="cc_sb_ts_dn1_s41_seed0.npz")
    parser.add_argument("--sim-record", type=Path, required=True, help="results/device_noise/sb_ts_dn1_s41/seed0.json")
    parser.add_argument("--gate-report", type=Path, required=True)
    parser.add_argument("--s40-record", type=Path, required=True, help="results/device_noise/sb_ts_dn1/seed0.json")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.out.exists():
        parser.error(f"output already exists: {args.out}")
    out = hardware_analysis(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(out, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"S41 hardware analysis: J = {out['J']}, status {out['status']}; {args.out}")
    return 0


def main(argv=None):
    """Write the masked, offline gate report for an already verified S41 simulation dump."""
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv and argv[0] == "hardware":
        return hardware_main(argv[1:])
    parser = argparse.ArgumentParser(description="Offline bit-record analysis and the S41 pre-submission gate "
                                                 "(plan v18c §3).")
    parser.add_argument("--reference", type=Path, required=True, help="original cc_sb_ts_seed0.npz")
    parser.add_argument("--simulation", type=Path, required=True, help="verified cc_sb_ts_dn1_s41_seed0.npz")
    parser.add_argument("--out", type=Path, required=True, help="new gate report JSON")
    args = parser.parse_args(argv)
    if args.out.exists():
        parser.error(f"output already exists: {args.out}")
    if (args.reference.name, args.simulation.name) != ("cc_sb_ts_seed0.npz", "cc_sb_ts_dn1_s41_seed0.npz"):
        parser.error("expected Spambase seed 0 and its S41 noise-model dump")

    reference_p1, simulation_p1, labels = [], [], []
    with np.load(args.reference, allow_pickle=False) as ref, np.load(args.simulation, allow_pickle=False) as sim:
        for key in ("seed", "weights", "scales", "y_dev", "y_cal", "y_test"):
            if not np.array_equal(ref[key], sim[key]):
                parser.error(f"simulation differs in invariant field {key}")
        if int(ref["seed"]) != 0:
            parser.error("expected seed 0")
        for split, size in SPLITS:
            p_ref, p_sim, y = ref[f"p_exact_{split}"], sim[f"p_exact_{split}"], ref[f"y_{split}"]
            if p_ref.shape != (size, 2) or p_sim.shape != (size, 2) or y.shape != (size,):
                parser.error(f"unexpected dimensions for {split}")
            reference_p1.append(p_ref[:, 1])
            simulation_p1.append(p_sim[:, 1])
            labels.append(y)
        auxiliary_alpha = 0.8 * float(np.mean(ref["p_exact_dev"].argmax(axis=1) != labels[0]))
    report = simulate_gate(np.concatenate(simulation_p1), np.concatenate(reference_p1), np.concatenate(labels), auxiliary_alpha)
    report["inputs_sha256"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (args.reference, args.simulation)}
    with args.out.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"S41 offline gate: {'PASS' if report['passed'] else 'STOP'}; {args.out}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
