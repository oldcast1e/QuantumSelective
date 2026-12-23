# -*- coding: utf-8 -*-
"""S40 schedule-assumption sensitivity (plan docs/03_protocols/06_audit_response_plan_v18c.md section 2, reading rules:
"일정 가정의 민감도: sb_ts 시드 0, k = 1만 ALAP 일정으로도 계산해 ASAP과의 차이(개발 오류율, 마진 회귀 기울기)를 기술 값으로
적는다").

Uses the existing device-noise code without modifying it: run_device_noise_dump.load_context / model_placement /
compile_model / build_inputs / online_check / run_sim and device_noise_sim.noise_events(..., mode="alap"), whose schedule
argument is passed to qpu_circuit.schedule_ops ("asap" or "alap"). The ASAP program is the one compile_model builds; the
ALAP program differs only in the schedule of the idle intervals (same transpiled circuit, gates, readout).

Check before any value is written: the recomputed ASAP probabilities equal the stored dump cc_sb_ts_dn1_seed0.npz (every
split, max |dp| <= 1e-12), so the sensitivity is computed for the program the S40 dumps used. The placement reading is the
reference (common) placement of decision D74.

Values (descriptive): per schedule, the dev error rate of the argmax decision and, per split and pooled, the slope of the
least-squares line through the origin of the noisy margin on the noise-free margin (margin = 2 p1 - 1, noise-free = the
sb_ts dump's p_exact), plus ALAP - ASAP differences. Nothing is written under <results-dir>/instances (checked by a listing
before and after). Output: <results-dir>/cc_s40_schedule_sensitivity_sb_ts_seed0_k1.json (exclusive create).

Environment: the Qiskit venv (qs_ibm). CPU only, at most 2 worker processes.
  python -B scripts/20_analysis/cc_s40_schedule_sensitivity.py --snapshot <snapshot.json> --placement <placement.json>
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse                                                     # noqa: E402
import datetime as _dt                                              # noqa: E402
import hashlib                                                      # noqa: E402
import json                                                         # noqa: E402
import platform                                                     # noqa: E402
import sys                                                          # noqa: E402
import time                                                         # noqa: E402
from pathlib import Path                                            # noqa: E402

import numpy as np                                                  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXP = ROOT / "scripts" / "10_experiments"
if str(EXP) not in sys.path:
    sys.path.insert(0, str(EXP))

import qpu_circuit as Q                                             # noqa: E402
import device_noise_sim as D                                        # noqa: E402
import run_device_noise_dump as R                                   # noqa: E402

PLAN = "docs/03_protocols/06_audit_response_plan_v18c.md section 2 (reading rules: schedule sensitivity)"
BASE, SEED, K, TAG = "sb_ts", 0, 1, "sb_ts_dn1"
READING = "reference"                                               # decision D74: one common placement
SPLITS = ("dev", "cal", "test")
TOL_ASAP_DUMP = 1e-12
OUT_NAME = "cc_s40_schedule_sensitivity_sb_ts_seed0_k1.json"


def sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def listing(folder: Path) -> dict:
    if not folder.exists():
        return {}
    return {p.name: (p.stat().st_size, p.stat().st_mtime_ns) for p in sorted(folder.iterdir())}


def slope_through_origin(x, y) -> float | None:
    x, y = np.asarray(x, float), np.asarray(y, float)
    den = float(np.dot(x, x))
    return None if den == 0.0 else float(np.dot(x, y) / den)


def schedule_values(p: dict, p_free: dict, y: dict) -> dict:
    """Dev error rate (argmax), per-split error rates and margin slopes (noisy on noise-free, through the origin)."""
    out = {"error_rate": {}, "margin_slope": {}}
    for sp in SPLITS:
        out["error_rate"][sp] = float((p[sp].argmax(1) != y[sp]).mean())
        out["margin_slope"][sp] = slope_through_origin(2.0 * p_free[sp][:, 1] - 1.0, 2.0 * p[sp][:, 1] - 1.0)
    xs = np.concatenate([2.0 * p_free[sp][:, 1] - 1.0 for sp in SPLITS])
    ys = np.concatenate([2.0 * p[sp][:, 1] - 1.0 for sp in SPLITS])
    out["margin_slope"]["pooled"] = slope_through_origin(xs, ys)
    out["dev_error_rate"] = out["error_rate"]["dev"]
    return out


def _diff(a, b):
    return None if a is None or b is None else float(a - b)


def build_parser():
    ap = argparse.ArgumentParser(description="S40 schedule sensitivity: sb_ts seed 0, k = 1, ALAP vs ASAP")
    ap.add_argument("--snapshot", required=True, help="the calibration snapshot the S40 dumps used")
    ap.add_argument("--placement", required=True, help="the common placement JSON the S40 dumps used (D74)")
    ap.add_argument("--results-dir", default=None, help="read only: instances/cc_sb_ts_seed0.npz and "
                                                        "instances/cc_sb_ts_dn1_seed0.npz (default: QS_RESULTS_DIR or results/)")
    ap.add_argument("--out", default=None, help=f"output JSON (default <results-dir>/{OUT_NAME}); never overwritten")
    ap.add_argument("--workers", type=int, default=1, choices=(1, 2), help="simulation processes (CPU)")
    return ap


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    res = R.results_root(a.results_dir).resolve()
    inst = res / "instances"
    out = Path(a.out).resolve() if a.out else res / OUT_NAME
    try:
        out.relative_to(inst)
        raise SystemExit(f"REFUSED: the output {out} must not be under {inst}")
    except ValueError:
        pass
    if out.exists():
        raise SystemExit(f"REFUSED: output {out} already exists")
    before = listing(inst)
    t0 = time.perf_counter()
    ctx = R.load_context(a.snapshot, a.placement, READING)
    src = R.source_path(res, BASE, SEED)
    dn = R.out_path(res, TAG, SEED)
    for p in (src, dn):
        if not p.exists():
            raise SystemExit(f"REFUSED: {p} is missing")
    srcd = R._load_npz(src)
    src_sha = Q.sha256_file(src)
    w, s = srcd["weights"].astype(np.float64), srcd["scales"].astype(np.float64)
    q8, tseed = R.model_placement(ctx, BASE, SEED, src_sha)
    ref = ctx["pl"]["reference_model"]
    t8, prog_asap, cp_asap, cp0 = R.compile_model(ctx, w, q8, tseed, K,
                                                  ref_check=(ref["tag"] == BASE and int(ref["seed"]) == SEED))
    prog_alap = D.noise_events(t8, ctx["view"], q8, K, mode="alap")
    cp_alap = D.CompiledProgram(prog_alap)
    if prog_asap.info["schedule"] != "asap" or prog_alap.info["schedule"] != "alap":
        raise SystemExit("STOP: schedule labels of the two programs are not asap / alap")
    X = R.build_inputs(BASE, SEED)
    for sp in SPLITS:
        if X[sp].shape[0] != srcd[f"p_exact_{sp}"].shape[0]:
            raise SystemExit(f"STOP: rebuilt {sp} split has {X[sp].shape[0]} rows, dump has {srcd[f'p_exact_{sp}'].shape[0]}")
    angles = {sp: Q.input_angles(X[sp], s) for sp in SPLITS}
    chk = R.online_check(w, t8, cp0, angles, srcd)
    pool = R.make_pool(a.workers)
    p = {"asap": {}, "alap": {}}
    try:
        for sp in SPLITS:
            p["asap"][sp] = D.probs2(R.run_sim(cp_asap, angles[sp], pool, a.workers)[0])
            p["alap"][sp] = D.probs2(R.run_sim(cp_alap, angles[sp], pool, a.workers)[0])
    finally:
        if pool is not None:
            pool.shutdown(wait=True)
    dnd = R._load_npz(dn)
    asap_vs_dump = {sp: float(np.abs(p["asap"][sp] - np.asarray(dnd[f"p_exact_{sp}"], float)).max()) for sp in SPLITS}
    worst = max(asap_vs_dump.values())
    if worst > TOL_ASAP_DUMP:
        raise SystemExit(f"STOP (no output written): recomputed ASAP differs from {dn.name} by {worst:.3e} > {TOL_ASAP_DUMP}")
    y = {sp: np.asarray(srcd[f"y_{sp}"]).astype(int) for sp in SPLITS}
    p_free = {sp: np.asarray(srcd[f"p_exact_{sp}"], float) for sp in SPLITS}
    v_free = {"error_rate": {sp: float((p_free[sp].argmax(1) != y[sp]).mean()) for sp in SPLITS}}
    v = {m: schedule_values(p[m], p_free, y) for m in ("asap", "alap")}
    diff = {"dev_error_rate": _diff(v["alap"]["dev_error_rate"], v["asap"]["dev_error_rate"]),
            "error_rate": {sp: _diff(v["alap"]["error_rate"][sp], v["asap"]["error_rate"][sp]) for sp in SPLITS},
            "margin_slope": {k_: _diff(v["alap"]["margin_slope"][k_], v["asap"]["margin_slope"][k_])
                             for k_ in v["asap"]["margin_slope"]},
            "max_abs_p1_difference": {sp: float(np.abs(p["alap"][sp][:, 1] - p["asap"][sp][:, 1]).max()) for sp in SPLITS}}
    after = listing(inst)
    if after != before:
        raise SystemExit(f"STOP (no output written): {inst} changed during the run")
    keys = ("t_end_s", "n_idle_intervals", "idle_total_s", "tr", "tr_t2_clipped", "dep1", "dep2", "clip_dep1",
            "clip_dep2", "clip_readout", "n_events", "measured_physical")
    rec = {
        "schema": "s40-schedule-sensitivity-v1",
        "config": {"plan": PLAN, "base_tag": BASE, "tag": TAG, "seed": SEED, "k": K, "schedules": ["asap", "alap"],
                   "placement_reading": READING, "margin": "2 p1 - 1",
                   "margin_slope": "least squares through the origin of the noisy margin on the noise-free margin "
                                   "(noise-free = p_exact of the sb_ts dump), per split and pooled over the three splits",
                   "error_rate": "mean over inputs of [argmax p != y] (every input accepted)",
                   "difference": "ALAP - ASAP", "values_are": "descriptive (plan reading rules)"},
        "noise_free": v_free, "asap": v["asap"], "alap": v["alap"], "difference_alap_minus_asap": diff,
        "noise_program": {m: {k_: prog.info.get(k_) for k_ in keys} for m, prog in (("asap", prog_asap), ("alap", prog_alap))},
        "checks": {"asap_equals_dump": {"dump": dn.name, "max_abs_diff_by_split": asap_vs_dump, "tolerance": TOL_ASAP_DUMP,
                                        "pass": True},
                   "online_check": chk, "instances_unchanged": True,
                   "n_inputs": {sp: int(angles[sp].shape[0]) for sp in SPLITS}},
        "provenance": {"script": f"scripts/20_analysis/{Path(__file__).name}", "script_sha256": sha256_file(__file__),
                       "created": _dt.datetime.now().astimezone().isoformat(timespec="seconds"),
                       "python": platform.python_version(), "executable": Path(sys.executable).name,
                       "snapshot": {"file": Path(a.snapshot).name, "sha256": ctx["snapshot_sha256"]},
                       "placement": {"file": Path(a.placement).name, "sha256": ctx["placement_sha256"]},
                       "source_dump": {"file": src.name, "sha256": src_sha},
                       "asap_dump": {"file": dn.name, "sha256": Q.sha256_file(dn)},
                       "code_sha256": {n: sha256_file(EXP / n) for n in ("device_noise_sim.py", "qpu_circuit.py",
                                                                          "run_device_noise_dump.py")},
                       "transpiled": {"q8": list(q8), "transpile_seed": int(tseed),
                                      "structure_sha256": Q.structure_sha256(t8)},
                       "elapsed_sec": round(time.perf_counter() - t0, 1), "workers": a.workers},
    }
    text = json.dumps(rec, indent=1, ensure_ascii=False, allow_nan=False)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "x", encoding="utf-8", newline="\n") as f:
        f.write(text)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
