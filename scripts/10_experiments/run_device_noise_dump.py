# -*- coding: utf-8 -*-
"""S40 device-noise dumps (plan v18c section 2, "산출"; section 5 item 2 for the timing run).

For a new tag T = <base>_dn<k>[_<suffix>] (base sb_ts or mg_ts, k 1 or 3; e.g. sb_ts_dn1, mg_ts_dn3, sb_ts_dn1_s41) and every
requested seed s, the dump results/instances/cc_T_seed<s>.npz is the main-tag dump cc_<base>_seed<s>.npz with the same keys
and dtypes in which only p_exact_dev, p_exact_cal and p_exact_test are replaced by the probabilities of the device noise
model (Pr(1) after readout errors, as [Pr(0), Pr(1)] clipped at 0 and renormalised like cc_tscale.exact_probs_tscale).
Every other key is copied unchanged; the labels are copied and never used in a computation.

Inputs: the main-tag dump (weights, scales, p_exact_* for the online input check), the split rebuilt from the data
(sb: run_spambase.build_split_sb(seed, 8), mg: cc_third_dataset.build_split("mg", seed, n_components=8); only the x arrays
are used), a calibration snapshot of qpu_snapshot.py and a placement JSON of qpu_circuit.py made from that snapshot. The
placement uses the two-direction mean readout rule and Spambase seed 0. All S40 models use the same device, 8-qubit set
and transpiler seed from that placement.

Per seed: transpile the model's reduced circuit on the placement (q8, transpile seed), build the noise program
(device_noise_sim.noise_events), compile it once, simulate all inputs in chunks (workers <= 2, CPU only, one BLAS thread per
process), check a few inputs online (logical Statevector equals the dump's p_exact within 1e-9, so the rebuilt inputs are
the dumped inputs; the zero-noise simulator equals the transpiled circuit's Statevector within 1e-10; the transpiled
circuit's Statevector equals the dump within the plan tolerance of 1e-9), write the dump through
a part file and os.rename (never overwrites) and a side record results/device_noise/<T>/seed<s>.json (hashes of the source
dump, output dump, snapshot, placement and code; noise program counts and clips; timing). Finished seeds are verified and
skipped on a rerun. A tag lock (results/device_noise/<T>/LOCK) refuses concurrent runs. Each run writes
results/device_noise/<T>/run_<UTC>.log and summary_<UTC>.json (exclusive).

Tag names (audit 41b, section 5, item 13): a tag never contains "seed", so the glob cc_<tag>_seed*.npz of one tag never
matches the dumps of another tag (A1 _dump_files takes the first 20 sorted matches of that glob).

Modes:
  dump     python run_device_noise_dump.py --tag sb_ts_dn1 --seeds 0-19 --snapshot S --placement P
                 --placement-reading reference --workers 2
  verify   ... --verify (read only: keys, dtypes, shapes, identity of the unchanged keys, value ranges, SHA-256 of the
                 source and output dumps, snapshot, placement and model placements against the side record)
  time     ... --time-only 200 (first N inputs of the first seed in dev, cal, test order; writes nothing, keeps no
                 probabilities; prints seconds per input, peak working set and the projection)
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse                                                     # noqa: E402
import datetime as _dt                                              # noqa: E402
import json                                                         # noqa: E402
import math                                                         # noqa: E402
import re                                                           # noqa: E402
import sys                                                          # noqa: E402
import time                                                         # noqa: E402
from pathlib import Path                                            # noqa: E402

import numpy as np                                                  # noqa: E402

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import qpu_circuit as Q                                             # noqa: E402
import device_noise_sim as D                                        # noqa: E402

PLAN = "docs/03_protocols/06_audit_response_plan_v18c.md section 2"
SCHEMA_SIDE = "device-noise-dump-v1"
TAG_RE = re.compile(r"^(sb_ts|mg_ts)_dn([13])(?:_([a-z0-9]+))?$")
SPLITS = ("dev", "cal", "test")
P_KEYS = tuple(f"p_exact_{s}" for s in SPLITS)
READINGS = ("reference", "per_model")
ONLINE_CHECK_N = 4
TOL_INPUTS = 1e-9            # logical Statevector vs dump p_exact (input reconstruction)
TOL_SIM = 1e-10              # zero-noise simulator vs Statevector of the transpiled circuit
TOL_TRANSPILE_PLAN = 1e-9    # transpiled circuit vs dump p_exact (plan 1 and contract (ii))
CHUNK = 256
BATCH = 64
TOTAL_RUNS_PLAN = 720_800    # 2 tasks x 20 seeds x 2 factors (sb 3,000 and mg 15,020 inputs per seed)
MIN_HEADROOM_GB = 6.0


# ----------------------------------------------------------------------------------
# names and paths
# ----------------------------------------------------------------------------------
def parse_tag(tag: str) -> dict:
    if "seed" in tag:
        raise ValueError(f"tag {tag!r} contains 'seed' (audit 41b item 13: glob collisions)")
    m = TAG_RE.match(tag)
    if not m:
        raise ValueError(f"tag {tag!r} is not <sb_ts|mg_ts>_dn<1|3>[_<suffix of a-z0-9>]")
    base = m.group(1)
    if f"cc_{tag}_seed0.npz".startswith(f"cc_{base}_seed"):
        raise AssertionError("the main-tag glob would match the new dumps")
    return {"tag": tag, "base": base, "k": int(m.group(2)), "suffix": m.group(3)}


def results_root(arg=None) -> Path:
    return Path(arg) if arg else Q.RESULTS


def source_path(res: Path, base: str, seed: int) -> Path:
    return res / "instances" / f"cc_{base}_seed{seed}.npz"


def out_path(res: Path, tag: str, seed: int) -> Path:
    return res / "instances" / f"cc_{tag}_seed{seed}.npz"


def work_dir(res: Path, tag: str) -> Path:
    return res / "device_noise" / tag


def side_path(res: Path, tag: str, seed: int) -> Path:
    return work_dir(res, tag) / f"seed{seed}.json"


def parts_dir(res: Path, tag: str) -> Path:
    return work_dir(res, tag) / "parts"


def _stamp() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")


def glob_problems(res: Path, tag: str) -> list[str]:
    """Files matched by A1's glob cc_<tag>_seed*.npz that are not exactly cc_<tag>_seed<int>.npz."""
    pat = re.compile(rf"^cc_{re.escape(tag)}_seed\d+\.npz$")
    inst = res / "instances"
    if not inst.exists():
        return []
    return [p.name for p in inst.glob(f"cc_{tag}_seed*.npz") if not pat.match(p.name)]


# ----------------------------------------------------------------------------------
# environment checks
# ----------------------------------------------------------------------------------
def peak_working_set() -> int | None:
    try:
        import psutil
        mi = psutil.Process().memory_info()
        return int(getattr(mi, "peak_wset", 0) or mi.rss)
    except Exception:                                               # noqa: BLE001
        return None


def commit_headroom_bytes() -> int | None:
    """CommitLimit - CommittedBytes (GlobalMemoryStatusEx.ullAvailPageFile) on Windows, None elsewhere."""
    if os.name != "nt":
        return None
    import ctypes

    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
    st = MEMORYSTATUSEX()
    st.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
        return None
    return int(st.ullAvailPageFile)


# ----------------------------------------------------------------------------------
# inputs
# ----------------------------------------------------------------------------------
def build_inputs(base: str, seed: int) -> dict:
    """x arrays of the dev, cal and test splits of the main-tag model (labels are not returned)."""
    if base == "sb_ts":
        from run_spambase import build_split_sb
        sp = build_split_sb(int(seed), Q.N_QUBITS)
    elif base == "mg_ts":
        import cc_third_dataset as T3
        sp = T3.build_split("mg", int(seed), n_components=Q.N_QUBITS)
    else:
        raise ValueError(base)
    return {s: np.asarray(getattr(sp, f"x_{s}"), dtype=np.float64) for s in SPLITS}


def load_context(snapshot, placement, reading: str, model_placements=None) -> dict:
    if reading not in READINGS:
        raise ValueError(f"placement reading must be one of {READINGS} (chair decision, no default)")
    pl = json.loads(Path(placement).read_text(encoding="utf-8"))
    if pl.get("schema") != Q.SCHEMA_PLACEMENT:
        raise SystemExit("STOP: the placement file is not a qpu_circuit.py placement")
    rule = pl.get("rule", {})
    if rule.get("optimization_level") != Q.OPT_LEVEL:
        raise SystemExit(f"STOP: placement optimization level must be {Q.OPT_LEVEL}")
    if rule.get("readout_rule") != Q.PLAN_READOUT_RULE:
        raise SystemExit(f"STOP: placement readout rule must be {Q.PLAN_READOUT_RULE}")
    ref = pl.get("reference_model", {})
    if (ref.get("tag"), ref.get("seed")) != (Q.PLAN_REFERENCE_TAG, Q.PLAN_REFERENCE_SEED):
        raise SystemExit(f"STOP: placement reference model must be {Q.PLAN_REFERENCE_TAG} seed {Q.PLAN_REFERENCE_SEED}")
    snap_sha = Q.sha256_file(snapshot)
    if pl["snapshot"]["sha256"] != snap_sha:
        raise SystemExit("STOP: the placement was not made from this snapshot (SHA-256 differs)")
    snap = Q.load_snapshot(snapshot)
    sel = pl["selected"]
    rec = [r for r in snap["backends"] if r["name"] == sel["device"]]
    if len(rec) != 1:
        raise SystemExit(f"STOP: device {sel['device']} not (uniquely) in the snapshot")
    ctx = {"snapshot": Path(snapshot), "snapshot_sha256": snap_sha, "snapshot_query_time": snap.get("query_time_utc"),
           "placement": Path(placement), "placement_sha256": Q.sha256_file(placement), "pl": pl, "sel": sel,
           "view": Q.device_view(rec[0]), "rule": pl["rule"]["readout_rule"], "reading": reading,
           "model_placements": None, "model_placements_sha256": None, "mp": None}
    if reading == "per_model":
        if not model_placements:
            raise SystemExit("STOP: --placement-reading per_model needs --model-placements (qpu_circuit.py check-models)")
        mp = json.loads(Path(model_placements).read_text(encoding="utf-8"))
        if mp.get("schema") != "qpu-model-placements-v1":
            raise SystemExit("STOP: not a check-models file")
        if mp["snapshot"]["sha256"] != snap_sha or mp["placement"]["sha256"] != ctx["placement_sha256"]:
            raise SystemExit("STOP: the model placements were made from another snapshot or placement")
        ctx.update(model_placements=Path(model_placements), model_placements_sha256=Q.sha256_file(model_placements),
                   mp=mp)
    elif model_placements:
        raise SystemExit("STOP: --model-placements given with the reference reading")
    return ctx


def model_placement(ctx: dict, base: str, seed: int, src_sha: str) -> tuple[list, int]:
    if ctx["reading"] == "reference":
        return list(ctx["sel"]["q8"]), int(ctx["sel"]["transpile_seed"])
    rows = [r for r in ctx["mp"]["models"] if r["tag"] == base and int(r["seed"]) == int(seed)]
    if len(rows) != 1:
        raise SystemExit(f"STOP: no (unique) model placement for {base} seed {seed}")
    if rows[0]["dump_sha256"] != src_sha:
        raise SystemExit(f"STOP: model placement of {base} seed {seed} was made from another dump")
    own = rows[0]["own_placement"]
    return list(own["q8"]), int(own["transpile_seed"])


def compile_model(ctx: dict, weights, q8, tseed: int, k: int, ref_check: bool):
    view = ctx["view"]
    _, adj, _ = Q.usable_graph(view, ctx["rule"])
    t8 = Q.transpile_on(Q.reduced_circuit(weights), Q.reduced_coupling_map(view, q8, adj), tseed)
    Q.check_parameter_order(t8)
    Q.embed_for_device(t8, view.num_qubits, q8, view.coupling)
    if ref_check and Q.structure_sha256(t8) != ctx["sel"]["structure_sha256"]:
        raise SystemExit("STOP: the reference model does not reproduce the placement's transpiled structure")
    prog = D.noise_events(t8, view, q8, k)
    cp = D.CompiledProgram(prog)
    cp0 = D.CompiledProgram(D.noise_events(t8, view, q8, k, zero=True))
    return t8, prog, cp, cp0


# ----------------------------------------------------------------------------------
# simulation (chunks, optional process pool)
# ----------------------------------------------------------------------------------
def _sim_chunk(job):
    cp, A, batch = job
    return D.simulate(cp, A, batch=batch, readout=True), peak_working_set()


def run_sim(cp, A, pool=None, workers: int = 1) -> tuple[np.ndarray, int | None]:
    n = A.shape[0]
    size = max(1, min(CHUNK, math.ceil(n / max(1, workers))))
    jobs = [(cp, A[i: i + size], BATCH) for i in range(0, n, size)]
    res = [_sim_chunk(j) for j in jobs] if pool is None else list(pool.map(_sim_chunk, jobs))
    peaks = [r[1] for r in res if r[1] is not None]
    return np.concatenate([r[0] for r in res]), (max(peaks) if peaks else None)


def make_pool(workers: int):
    if workers <= 1:
        return None
    from concurrent.futures import ProcessPoolExecutor
    return ProcessPoolExecutor(max_workers=int(workers))


def online_check(weights, t8, cp0, angles: dict, src: dict, n: int = ONLINE_CHECK_N,
                 tol_transpile: float = TOL_TRANSPILE_PLAN) -> dict:
    """First n inputs of every split: logical Statevector vs dump p_exact (inputs, 1e-9), zero-noise simulator vs
    Statevector of the transpiled circuit (simulator, 1e-10), transpiled Statevector vs dump p_exact (plan 1 and contract
    (ii): 1e-9 unless the chair passes another tolerance; level-3 two-qubit resynthesis is approximate, see the report)."""
    logical = Q.logical_circuit(weights)
    d_in = d_sim = d_tr = 0.0
    for s in SPLITS:
        A = angles[s][:n]
        ref = np.asarray(src[f"p_exact_{s}"][:n, 1], dtype=np.float64)
        p_log = Q.statevector_p1(logical, A)
        p_t8 = Q.statevector_p1(t8, A)
        p_0 = D.simulate(cp0, A, readout=False)
        d_in = max(d_in, float(np.abs(p_log - ref).max()))
        d_sim = max(d_sim, float(np.abs(p_0 - p_t8).max()))
        d_tr = max(d_tr, float(np.abs(p_t8 - ref).max()))
    out = {"n_per_split": n, "max_abs_logical_vs_dump": d_in, "max_abs_zero_noise_sim_vs_transpiled_statevector": d_sim,
           "max_abs_transpiled_statevector_vs_dump": d_tr, "tol_inputs": TOL_INPUTS, "tol_sim": TOL_SIM,
           "tol_transpile": float(tol_transpile), "tol_transpile_is_plan_value": float(tol_transpile) == TOL_TRANSPILE_PLAN}
    if d_in > TOL_INPUTS:
        raise SystemExit(f"STOP: rebuilt inputs do not reproduce the dump (max |dp| {d_in:.3e})")
    if d_sim > TOL_SIM:
        raise SystemExit(f"STOP: zero-noise simulator differs from the transpiled Statevector ({d_sim:.3e})")
    if d_tr > tol_transpile:
        raise SystemExit(f"STOP: transpiled circuit differs from the dump p_exact by {d_tr:.3e} > {tol_transpile:g} "
                         "(plan 1 / contract (ii))")
    return out


# ----------------------------------------------------------------------------------
# verification (read only)
# ----------------------------------------------------------------------------------
def _load_npz(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as z:
        return {k: np.array(z[k]) for k in z.files}


def check_arrays(src: dict, new: dict) -> list[str]:
    fails = []
    if set(src) != set(new):
        fails.append(f"keys differ: {sorted(set(src) ^ set(new))}")
    for key in sorted(set(src) & set(new)):
        a, b = src[key], new[key]
        if a.dtype != b.dtype:
            fails.append(f"dtype {key}: {b.dtype} != {a.dtype}")
        if a.shape != b.shape:
            fails.append(f"shape {key}: {b.shape} != {a.shape}")
        if key in P_KEYS:
            if b.dtype != np.float64 or b.ndim != 2 or b.shape[1] != 2:
                fails.append(f"{key} is not float64 (N, 2)")
            elif not np.all(np.isfinite(b)) or b.min() < 0.0 or b.max() > 1.0:
                fails.append(f"{key} outside [0, 1]")
            elif np.abs(b.sum(axis=1) - 1.0).max() > 1e-12:
                fails.append(f"{key} rows do not sum to 1")
        elif a.shape == b.shape and not np.array_equal(a, b):
            fails.append(f"unchanged key {key} differs")
    return fails


def verify_seed(res: Path, ti: dict, seed: int, ctx: dict | None) -> list[str]:
    tag = ti["tag"]
    out, side, src = out_path(res, tag, seed), side_path(res, tag, seed), source_path(res, ti["base"], seed)
    for p in (out, side, src):
        if not p.exists():
            return [f"missing {p.name}"]
    rec = json.loads(side.read_text(encoding="utf-8"))
    fails = []
    if rec.get("schema") != SCHEMA_SIDE or rec.get("tag") != tag or int(rec.get("seed", -1)) != seed \
            or rec.get("k") != ti["k"]:
        fails.append("side record does not belong to this tag, seed or k")
    if Q.sha256_file(out) != rec["output_dump"]["sha256"]:
        fails.append("output dump SHA-256 differs from the side record")
    if Q.sha256_file(src) != rec["source_dump"]["sha256"]:
        fails.append("source dump SHA-256 differs from the side record")
    if ctx is not None:
        if ctx["snapshot_sha256"] != rec["snapshot"]["sha256"]:
            fails.append("snapshot SHA-256 differs from the side record")
        if ctx["placement_sha256"] != rec["placement"]["sha256"]:
            fails.append("placement SHA-256 differs from the side record")
        if ctx["reading"] != rec["placement"]["reading"]:
            fails.append("placement reading differs from the side record")
        if ctx["model_placements_sha256"] != (rec.get("model_placements") or {}).get("sha256"):
            fails.append("model placements SHA-256 differs from the side record")
    fails += check_arrays(_load_npz(src), _load_npz(out))
    return fails


# ----------------------------------------------------------------------------------
# one seed
# ----------------------------------------------------------------------------------
class Logger:
    def __init__(self, path: Path | None):
        self.f = None if path is None else open(path, "x", encoding="utf-8", newline="\n")

    def __call__(self, msg: str) -> None:
        line = f"{_dt.datetime.now(_dt.timezone.utc).isoformat(timespec='seconds')} {msg}"
        print(line, flush=True)
        if self.f:
            self.f.write(line + "\n")
            self.f.flush()

    def close(self):
        if self.f:
            self.f.close()


def _code_hashes() -> dict:
    return {"run_device_noise_dump.py": Q.sha256_file(Path(__file__)),
            "device_noise_sim.py": Q.sha256_file(HERE / "device_noise_sim.py"),
            "qpu_circuit.py": Q.sha256_file(HERE / "qpu_circuit.py"), **Q._versions()}


def _finish_pending_side(res: Path, tag: str, seed: int) -> bool:
    """A crash between the two renames leaves the dump without its side record; finish it if the hashes agree."""
    sp = parts_dir(res, tag) / f"seed{seed}.json.part"
    out = out_path(res, tag, seed)
    if not sp.exists() or not out.exists():
        return False
    rec = json.loads(sp.read_text(encoding="utf-8"))
    if rec.get("output_dump", {}).get("sha256") != Q.sha256_file(out):
        return False
    os.rename(sp, side_path(res, tag, seed))
    return True


def dump_seed(res: Path, ti: dict, seed: int, ctx: dict, pool, workers: int, log,
              tol_transpile: float = TOL_TRANSPILE_PLAN) -> dict:
    tag, base, k = ti["tag"], ti["base"], ti["k"]
    out, side, src = out_path(res, tag, seed), side_path(res, tag, seed), source_path(res, base, seed)
    if out.exists() and not side.exists():
        if _finish_pending_side(res, tag, seed):
            log(f"seed {seed}: finished the side record of an interrupted run")
    if out.exists() or side.exists():
        fails = verify_seed(res, ti, seed, ctx)
        if fails:
            raise SystemExit(f"STOP: seed {seed} exists but does not verify: {fails}")
        log(f"seed {seed}: exists and verifies, skipped")
        return {"seed": seed, "status": "skipped (verified)", "output_sha256": Q.sha256_file(out)}
    for stale in (parts_dir(res, tag) / f"cc_{tag}_seed{seed}.npz.part", parts_dir(res, tag) / f"seed{seed}.json.part"):
        if stale.exists():                   # left by an interrupted run of this tag (the tag lock is held)
            stale.unlink()
            log(f"seed {seed}: removed the stale part file {stale.name}")
    t0 = time.perf_counter()
    srcd = _load_npz(src)
    src_sha = Q.sha256_file(src)
    w, s = srcd["weights"].astype(np.float64), srcd["scales"].astype(np.float64)
    q8, tseed = model_placement(ctx, base, seed, src_sha)
    ref = ctx["pl"]["reference_model"]
    t8, prog, cp, cp0 = compile_model(ctx, w, q8, tseed, k,
                                      ref_check=(ref["tag"] == base and int(ref["seed"]) == seed
                                                 and ctx["reading"] == "reference"))
    t_compile = time.perf_counter() - t0
    X = build_inputs(base, seed)
    for sp in SPLITS:
        if X[sp].shape[0] != srcd[f"p_exact_{sp}"].shape[0]:
            raise SystemExit(f"STOP: rebuilt {sp} split has {X[sp].shape[0]} rows, dump has "
                             f"{srcd[f'p_exact_{sp}'].shape[0]}")
    angles = {sp: Q.input_angles(X[sp], s) for sp in SPLITS}
    t_split = time.perf_counter() - t0 - t_compile
    chk = online_check(w, t8, cp0, angles, srcd, tol_transpile=tol_transpile)
    t1 = time.perf_counter()
    new = dict(srcd)
    peak = None
    for sp in SPLITS:
        p, pk = run_sim(cp, angles[sp], pool, workers)
        new[f"p_exact_{sp}"] = D.probs2(p)
        peak = pk if peak is None else max(peak, pk or 0)
    t_sim = time.perf_counter() - t1
    fails = check_arrays(srcd, new)
    if fails:
        raise SystemExit(f"STOP: seed {seed}: output layout differs from the source dump: {fails}")
    n_inputs = sum(angles[sp].shape[0] for sp in SPLITS)
    pdir = parts_dir(res, tag)
    pdir.mkdir(parents=True, exist_ok=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    part = pdir / f"cc_{tag}_seed{seed}.npz.part"
    with open(part, "xb") as f:
        np.savez_compressed(f, **new)
    out_sha = Q.sha256_file(part)
    view = ctx["view"]
    rec = {
        "schema": SCHEMA_SIDE, "tag": tag, "base_tag": base, "k": k, "seed": int(seed), "plan": PLAN,
        "created_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "source_dump": {"file": src.name, "sha256": src_sha},
        "output_dump": {"file": out.name, "sha256": out_sha},
        "replaced_keys": list(P_KEYS), "unchanged_keys": sorted(set(srcd) - set(P_KEYS)),
        "snapshot": {"file": ctx["snapshot"].name, "sha256": ctx["snapshot_sha256"],
                     "query_time_utc": ctx["snapshot_query_time"]},
        "placement": {"file": ctx["placement"].name, "sha256": ctx["placement_sha256"], "reading": ctx["reading"],
                      "device": view.name, "calibration_id": view.calibration_id, "readout_rule": ctx["rule"]},
        "model_placements": None if ctx["model_placements"] is None else
        {"file": ctx["model_placements"].name, "sha256": ctx["model_placements_sha256"]},
        "transpiled": {"q8": list(q8), "transpile_seed": int(tseed), "counts": Q.gate_counts(t8),
                       "depth": int(t8.depth()), "structure_sha256": Q.structure_sha256(t8),
                       "measured_physical": prog.info["measured_physical"]},
        "noise_program": prog.info, "n_events_kept_light_cone": cp.n_events_kept,
        "online_check": chk,
        "timing": {"compile_s": round(t_compile, 3), "split_s": round(t_split, 3), "sim_s": round(t_sim, 3),
                   "n_inputs": n_inputs, "sim_s_per_input": t_sim / n_inputs, "workers": workers,
                   "batch": BATCH, "chunk_max": CHUNK},
        "peak_working_set_bytes": {"main": peak_working_set(), "simulation": peak},
        "code": _code_hashes(),
    }
    side_part = pdir / f"seed{seed}.json.part"
    Q.write_json_new(side_part, rec)
    os.rename(part, out)                     # fails if `out` appeared meanwhile (never overwrites)
    os.rename(side_part, side)
    log(f"seed {seed}: wrote {out.name} sha256 {out_sha[:16]} ({n_inputs} inputs, sim {t_sim:.1f} s, "
        f"{t_sim / n_inputs * 1e3:.2f} ms/input, compile {t_compile:.1f} s)")
    return {"seed": seed, "status": "written", "output_sha256": out_sha, "side_sha256": Q.sha256_file(side),
            "sim_s": round(t_sim, 3), "n_inputs": n_inputs}


# ----------------------------------------------------------------------------------
# modes
# ----------------------------------------------------------------------------------
def run_dump(a, ti: dict, seeds: list[int], res: Path) -> int:
    probs = glob_problems(res, ti["tag"])
    if probs:
        raise SystemExit(f"STOP: files matching cc_{ti['tag']}_seed*.npz with a foreign name: {probs}")
    for sd in seeds:
        if not source_path(res, ti["base"], sd).exists():
            raise SystemExit(f"STOP: source dump {source_path(res, ti['base'], sd).name} missing")
    head = commit_headroom_bytes()
    if head is not None and head < a.min_headroom_gb * 2 ** 30:
        raise SystemExit(f"STOP: commit headroom {head / 2 ** 30:.2f} GB < {a.min_headroom_gb} GB")
    ctx = load_context(a.snapshot, a.placement, a.placement_reading, a.model_placements)
    wd = work_dir(res, ti["tag"])
    wd.mkdir(parents=True, exist_ok=True)
    lock = wd / "LOCK"
    try:
        with open(lock, "x", encoding="utf-8") as f:
            f.write(json.dumps({"pid": os.getpid(), "started_utc": _stamp()}))
    except FileExistsError:
        raise SystemExit(f"STOP: {lock} exists (another run, or a stale lock to be removed by hand)") from None
    stamp = _stamp()
    log = Logger(wd / f"run_{stamp}.log")
    pool = None
    rows = []
    t0 = time.perf_counter()
    try:
        log(f"start tag {ti['tag']} k {ti['k']} seeds {seeds[0]}-{seeds[-1]} ({len(seeds)}) workers {a.workers} "
            f"reading {ctx['reading']} device {ctx['view'].name} snapshot {ctx['snapshot_sha256'][:16]} "
            f"placement {ctx['placement_sha256'][:16]} headroom_gb "
            f"{None if head is None else round(head / 2 ** 30, 2)}")
        pool = make_pool(a.workers)
        for sd in seeds:
            rows.append(dump_seed(res, ti, sd, ctx, pool, a.workers, log, tol_transpile=a.transpile_tol))
        summary = {"schema": "device-noise-run-v1", "tag": ti["tag"], "k": ti["k"], "base_tag": ti["base"],
                   "seeds": seeds, "workers": a.workers, "reading": ctx["reading"],
                   "snapshot_sha256": ctx["snapshot_sha256"], "placement_sha256": ctx["placement_sha256"],
                   "model_placements_sha256": ctx["model_placements_sha256"], "rows": rows,
                   "seconds": round(time.perf_counter() - t0, 1), "code": _code_hashes(),
                   "finished_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")}
        Q.write_json_new(wd / f"summary_{stamp}.json", summary)
        log(f"done: {sum(r['status'] == 'written' for r in rows)} written, "
            f"{sum(r['status'] != 'written' for r in rows)} skipped, {summary['seconds']} s")
    finally:
        if pool is not None:
            pool.shutdown()
        log.close()
        try:
            lock.unlink()
        except FileNotFoundError:
            pass
    return 0


def run_verify(a, ti: dict, seeds: list[int], res: Path) -> int:
    ctx = load_context(a.snapshot, a.placement, a.placement_reading, a.model_placements)
    probs = glob_problems(res, ti["tag"])
    bad = 0
    if probs:
        print(f"FAIL glob: foreign names {probs}")
        bad += 1
    for sd in seeds:
        fails = verify_seed(res, ti, sd, ctx)
        print(f"{'OK  ' if not fails else 'FAIL'} {ti['tag']} seed {sd}" + ("" if not fails else f": {fails}"))
        bad += bool(fails)
    print(f"verify: {len(seeds) - bad} ok, {bad} failed")
    return 1 if bad else 0


def run_time_only(a, ti: dict, seeds: list[int], res: Path) -> int:
    """Seconds per input on the first N inputs of the first seed (dev, cal, test order). Writes nothing; the simulated
    probabilities are discarded without being stored or summarised."""
    n = int(a.time_only)
    sd = seeds[0]
    ctx = load_context(a.snapshot, a.placement, a.placement_reading, a.model_placements)
    src = source_path(res, ti["base"], sd)
    with np.load(src) as z:
        w, s = np.array(z["weights"], np.float64), np.array(z["scales"], np.float64)
    q8, tseed = model_placement(ctx, ti["base"], sd, Q.sha256_file(src))
    t0 = time.perf_counter()
    t8, prog, cp, _ = compile_model(ctx, w, q8, tseed, ti["k"], ref_check=False)
    t_compile = time.perf_counter() - t0
    X = build_inputs(ti["base"], sd)
    A = Q.input_angles(np.concatenate([X[sp] for sp in SPLITS])[:n], s)
    del X
    pool = make_pool(a.workers)
    try:
        run_sim(cp, A[: 2 * a.workers], pool, a.workers)              # warm-up (and start the workers) before timing
        t1 = time.perf_counter()
        p, peak = run_sim(cp, A, pool, a.workers)
        dt = time.perf_counter() - t1
        del p
    finally:
        if pool is not None:
            pool.shutdown()
    per = dt / A.shape[0]
    out = {"tag": ti["tag"], "seed": sd, "k": ti["k"], "n_inputs": int(A.shape[0]), "workers": a.workers,
           "wall_s": round(dt, 3), "wall_s_per_input": per, "compile_s": round(t_compile, 3),
           "transpiled_counts": Q.gate_counts(t8), "n_events": len(prog.events), "n_events_kept": cp.n_events_kept,
           "peak_working_set_bytes": {"main": peak_working_set(), "simulation": peak},
           "projection_total_runs": TOTAL_RUNS_PLAN,
           "projection_hours_at_these_workers": round(per * TOTAL_RUNS_PLAN / 3600.0, 2),
           "projection_compile_hours_80_seed_tags": round(80 * t_compile / 3600.0, 3),
           "device": ctx["view"].name, "snapshot_sha256": ctx["snapshot_sha256"]}
    print(json.dumps(out, indent=1))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="S40 device-noise dumps (plan v18c section 2)")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--seeds", default="0-19", help="'0-19', '0,3' or '7'")
    ap.add_argument("--snapshot", required=True)
    ap.add_argument("--placement", required=True)
    ap.add_argument("--placement-reading", default="reference", choices=("reference",),
                    help="reuse the placement selected with Spambase seed 0 for all models")
    ap.add_argument("--model-placements", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--workers", type=int, default=1, help="CPU processes, at most 2")
    ap.add_argument("--results-dir", default=None, help="default: $QS_RESULTS_DIR or <project>/results")
    ap.add_argument("--min-headroom-gb", type=float, default=MIN_HEADROOM_GB)
    ap.add_argument("--transpile-tol", type=float, default=TOL_TRANSPILE_PLAN,
                    help="fixed plan tolerance for |transpiled - dump p_exact| (1e-9)")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--verify", action="store_true")
    g.add_argument("--time-only", type=int, default=None, metavar="N")
    a = ap.parse_args(argv)
    if a.transpile_tol != TOL_TRANSPILE_PLAN:
        raise SystemExit(f"STOP: transpilation tolerance is fixed at {TOL_TRANSPILE_PLAN:g}")
    if not 1 <= a.workers <= 2:
        raise SystemExit("workers must be 1 or 2")
    ti = parse_tag(a.tag)
    seeds = Q._parse_seeds(a.seeds)
    res = results_root(a.results_dir)
    if a.verify:
        return run_verify(a, ti, seeds, res)
    if a.time_only is not None:
        return run_time_only(a, ti, seeds, res)
    return run_dump(a, ti, seeds, res)


if __name__ == "__main__":
    sys.exit(main())
