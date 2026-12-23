# -*- coding: utf-8 -*-
"""Qiskit circuits, device placement and the shared ASAP schedule for S40 and S41.

Plan: docs/03_protocols/06_audit_response_plan_v18c.md (section 1; section 2 "noise model" for the idle intervals; section 3
"device and snapshot"). Audit notes: docs/05_review/41_fable_audit_plan_v18c.md (R2, section 5) and 41b (section 5).

Logical circuit (cc_tscale._body_tscale, 3 layers, 8 qubits). Per layer l: RY(s[l, i] * x[i]) on every qubit i, then one
StronglyEntanglingLayers layer: Rot(w[l, i, 0], w[l, i, 1], w[l, i, 2]) = RZ(w2) RY(w1) RZ(w0), i.e. in time order rz(w0),
ry(w1), rz(w2), on every qubit, then the ring CNOT(0, 1), CNOT(1, 2), ..., CNOT(6, 7), CNOT(7, 0). Readout: Z of qubit 0,
p_1 = Pr(1).

Reduced (executed) circuit, used by S40 and S41: identical except that the ring of the LAST layer omits CNOT(0, 1) and
CNOT(7, 0) and logical qubit 7 is measured (22 CNOTs). Z_0 after the full last ring equals Z_1 ... Z_7 before it, and so does
Z_7 after the trimmed ring, so p_1 is unchanged (a circuit reduction that does not change the measured value).

Angles. The 24 input-dependent angles s[l, i] * x[i] are the elements t[l * 8 + i] of ParameterVector("t", 24); the trained
Rot angles are constants. Column j of an angle array is t[j] (input_angles). ParameterVector elements sort by index, so
circuit.parameters is t[0], ..., t[23] before and after transpilation (checked by check_parameter_order). Circuit name
"circuit", registers "q" and "c", empty metadata (plan 3, security (2)).

Device placement (plan 1, rules 1-5), offline from a snapshot JSON written by qpu_snapshot.py (coupling map, gate errors and
lengths, T1, T2, readout errors in both directions):
  1. exclusion: non-operational qubits and edges, edges whose reported CZ error is >= 0.05 or missing, qubits whose readout
     error is >= 0.10, qubits without T1 or T2;
  2. candidates: every connected 8-qubit set of the remaining graph, ordered by the sum of the CZ errors of the edges inside
     the set (ties: lexicographic qubit tuple), first 300 kept;
  3. transpilation: q8 = the set in ascending order, coupling map of the snapshot reduced to q8,
     generate_preset_pass_manager(optimization_level=1, coupling_map, basis_gates=["cz", "rz", "sx", "x"],
     seed_transpiler=s) for s = 41, 42, 43, 44; the seed with the smallest score is the transpilation of the candidate
     (ties: smaller seed);
  4. score = sum(CZ error of its edge per CZ) + sum(gate error of its qubit per sx or x) + readout error of the measured
     physical qubit + sum over ASAP idle intervals of t / (6 T1) + t / (3 T2); smallest score wins (ties: lexicographic q8);
     across devices: smallest score, then fewer pending jobs, then name (plan 3);
  5. submission circuit = QuantumCircuit(device qubits, 1).compose(transpiled 8-qubit circuit, qubits=q8, clbits=[0]) with
     assertions (embed_for_device).

The S40/S41 placement CLI uses the mean of the two readout error directions (`mean2`) and places Spambase seed 0.
S40 reuses the selected 8-qubit set and transpiler seed for every model. The placement helpers also support comparison
against the separately reported `readout_error` in offline diagnostics.

Idle intervals (plan 2, shared by the score here and the noise simulator in device_noise_sim.py: schedule_ops and
idle_intervals are the single definition). Gate lengths from the snapshot (rz 0); ASAP (or ALAP for the sensitivity check).
For every qubit, from the end of its first gate to the start of its last two-qubit gate (measured qubit: to the start of the
measurement), every interval in which no gate of positive length acts on the qubit is one idle interval. Zero-length gates
(rz) neither start nor split an interval; the relaxation channel of an interval is placed immediately before the gate that
ends it (it commutes with rz). Times are integer picoseconds.

Command line (offline, no network):
  python scripts/10_experiments/qpu_circuit.py place --snapshot <snapshot.json> --readout-rule mean2 \
      --ref-tag sb_ts --ref-seed 0 --out results/qpu/s40_placement_<snapshot stem>.json
  python scripts/10_experiments/qpu_circuit.py check-models --snapshot <snapshot.json> --placement <placement.json> \
      --tags sb_ts mg_ts --seeds 0-19 --workers 2 --out results/qpu/s40_model_placements_<snapshot stem>.json
(check-models compares transpilation on the common placement with each model's own placement on the same device.)
Outputs are written with exclusive create. Only the keys `weights` and `scales` of the main-tag dumps are read.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RESULTS = Path(os.environ.get("QS_RESULTS_DIR", str(ROOT / "results")))

N_QUBITS = 8
N_LAYERS = 3
N_ANGLES = N_LAYERS * N_QUBITS
PARAM_NAME = "t"
CIRCUIT_NAME = "circuit"
BASIS_GATES = ("cz", "rz", "sx", "x")
OPT_LEVEL = 1
TRANSPILE_SEEDS = (41, 42, 43, 44)
N_CANDIDATES = 300
CZ_ERROR_MAX = 0.05          # an edge is excluded if its CZ error is >= this value or missing
READOUT_ERROR_MAX = 0.10     # a qubit is excluded if its readout error is >= this value
READOUT_RULES = ("mean2", "reported")
PLAN_READOUT_RULE = "mean2"
PLAN_REFERENCE_TAG, PLAN_REFERENCE_SEED = "sb_ts", 0
DEVICE_NAMES = ("ibm_fez", "ibm_kingston", "ibm_marrakesh")
REMOVED_LAST_LAYER = ((0, 1), (N_QUBITS - 1, 0))     # CNOT(control, target) omitted from the last ring
SCHEMA_PLACEMENT = "qpu-placement-v1"
PS = 1e-12                   # schedule unit: one picosecond


class PlanGapError(RuntimeError):
    """The snapshot contains a case the plan has no rule for; stop and report instead of choosing."""


# ----------------------------------------------------------------------------------
# circuits
# ----------------------------------------------------------------------------------
def _qiskit():
    from qiskit import QuantumCircuit
    from qiskit.circuit import ParameterVector
    return QuantumCircuit, ParameterVector


def _check_weights(weights) -> np.ndarray:
    w = np.asarray(weights, dtype=np.float64)
    if w.ndim != 3 or w.shape[2] != 3 or w.shape[1] < 2:
        raise ValueError(f"weights must have shape (layers, qubits, 3), got {w.shape}")
    return w


def _layers(qc, w: np.ndarray, th, reduced: bool) -> None:
    n_layers, n = w.shape[0], w.shape[1]
    for l in range(n_layers):
        for i in range(n):
            qc.ry(th[l * n + i], i)
        for i in range(n):                        # Rot(phi, theta, omega) = RZ(omega) RY(theta) RZ(phi)
            qc.rz(float(w[l, i, 0]), i)
            qc.ry(float(w[l, i, 1]), i)
            qc.rz(float(w[l, i, 2]), i)
        last = l == n_layers - 1
        for i in range(n):
            c, t = i, (i + 1) % n
            if reduced and last and (c, t) in ((0, 1), (n - 1, 0)):
                continue
            qc.cx(c, t)


def logical_circuit(weights, measure: bool = True):
    """cc_tscale._body_tscale as a Qiskit circuit; measures qubit 0 (n qubits from weights.shape[1])."""
    QuantumCircuit, ParameterVector = _qiskit()
    w = _check_weights(weights)
    n = w.shape[1]
    th = ParameterVector(PARAM_NAME, w.shape[0] * n)
    qc = QuantumCircuit(n, 1, name=CIRCUIT_NAME)
    _layers(qc, w, th, reduced=False)
    if measure:
        qc.measure(0, 0)
    qc.metadata = {}
    return qc


def reduced_circuit(weights, measure: bool = True):
    """The executed circuit: last ring without CNOT(0, 1) and CNOT(n-1, 0); measures qubit n-1."""
    QuantumCircuit, ParameterVector = _qiskit()
    w = _check_weights(weights)
    n = w.shape[1]
    th = ParameterVector(PARAM_NAME, w.shape[0] * n)
    qc = QuantumCircuit(n, 1, name=CIRCUIT_NAME)
    _layers(qc, w, th, reduced=True)
    if measure:
        qc.measure(n - 1, 0)
    qc.metadata = {}
    return qc


def input_angles(x, scales) -> np.ndarray:
    """(N, L * n) angle array; column l * n + i is scales[l, i] * x[:, i] (the element t[l * n + i])."""
    x = np.asarray(x, dtype=np.float64)
    s = np.asarray(scales, dtype=np.float64)
    if x.ndim != 2 or s.ndim != 2 or x.shape[1] != s.shape[1]:
        raise ValueError(f"x {x.shape} and scales {s.shape} do not match")
    return (s[None, :, :] * x[:, None, :]).reshape(x.shape[0], s.shape[0] * s.shape[1])


def param_index_map(circ) -> list[int]:
    """Indices of circuit.parameters in the vector t; raises if a parameter is not an element of t."""
    from qiskit.circuit import ParameterVectorElement
    out = []
    for p in circ.parameters:
        if not isinstance(p, ParameterVectorElement) or p.vector.name != PARAM_NAME:
            raise ValueError(f"unexpected parameter {p!r}")
        out.append(int(p.index))
    return out


def check_parameter_order(circ, n_angles: int = N_ANGLES) -> None:
    """Column j of an angle array must be t[j]: circuit.parameters must be exactly t[0], ..., t[n-1] in this order."""
    names = [p.name for p in circ.parameters]
    want = [f"{PARAM_NAME}[{j}]" for j in range(n_angles)]
    if names != want or param_index_map(circ) != list(range(n_angles)):
        raise AssertionError(f"parameter order differs from t[0..{n_angles - 1}]: {names[:6]} ...")


def measured_qubit(circ) -> int:
    """Index of the qubit measured by the single measure instruction (into clbit 0)."""
    ms = [inst for inst in circ.data if inst.operation.name == "measure"]
    if len(ms) != 1:
        raise AssertionError(f"expected exactly one measurement, found {len(ms)}")
    if circ.find_bit(ms[0].clbits[0]).index != 0:
        raise AssertionError("the measurement does not write clbit 0")
    return circ.find_bit(ms[0].qubits[0]).index


def statevector_p1(circ, angles) -> np.ndarray:
    """Exact Pr(1) of the measured qubit for every row of `angles` (qiskit.quantum_info.Statevector).

    The angles are bound by parameter identity (t[j] gets column j), the measurement is removed after its qubit has been
    recorded, and the marginal of that qubit is read (Qiskit's qubit 0 is the least significant bit).
    """
    from qiskit.quantum_info import Statevector
    m = measured_qubit(circ)
    base = circ.remove_final_measurements(inplace=False)
    params = list(base.parameters)
    idx = param_index_map(base)
    a = np.asarray(angles, dtype=np.float64)
    out = np.empty(a.shape[0])
    for r in range(a.shape[0]):
        bound = base.assign_parameters({p: float(a[r, j]) for p, j in zip(params, idx)}, inplace=False)
        out[r] = Statevector(bound).probabilities([m])[1]
    return out


# ----------------------------------------------------------------------------------
# circuit inspection
# ----------------------------------------------------------------------------------
ALLOWED_OPS = ("cz", "rz", "sx", "x", "measure")


def circuit_ops(circ) -> list[tuple]:
    """[(name, local qubits, params)] in circuit order; refuses operations outside cz, rz, sx, x, measure."""
    ops = []
    for inst in circ.data:
        name = inst.operation.name
        if name not in ALLOWED_OPS:
            raise AssertionError(f"unexpected operation {name!r} in the transpiled circuit")
        ops.append((name, tuple(circ.find_bit(q).index for q in inst.qubits), list(inst.operation.params)))
    return ops


def angle_spec(param) -> tuple:
    """(j, a, b) with angle = a * t[j] + b; j is None for a constant angle (a = 0). Refuses non-affine expressions."""
    from qiskit.circuit import ParameterExpression
    if not isinstance(param, ParameterExpression) or not param.parameters:
        return None, 0.0, float(param)
    ps = list(param.parameters)
    if len(ps) != 1:
        raise AssertionError(f"angle {param} depends on {len(ps)} parameters")
    p = ps[0]
    from qiskit.circuit import ParameterVectorElement
    if not isinstance(p, ParameterVectorElement) or p.vector.name != PARAM_NAME:
        raise AssertionError(f"angle {param} depends on an unexpected parameter")
    f = lambda v: float(param.bind({p: v}))          # noqa: E731
    b = f(0.0)
    a = f(1.0) - b
    for v in (-2.7, 3.1):
        if abs(f(v) - (a * v + b)) > 1e-12:
            raise AssertionError(f"angle {param} is not affine in {p.name}")
    return int(p.index), a, b


def structure(circ) -> list:
    """Gate structure without numeric angles: [(name, qubits, parameter index or None)]."""
    out = []
    for name, qs, params in circuit_ops(circ):
        j = angle_spec(params[0])[0] if name == "rz" else None
        out.append([name, list(qs), j])
    return out


def structure_sha256(circ) -> str:
    return hashlib.sha256(json.dumps(structure(circ), separators=(",", ":")).encode()).hexdigest()


def gate_counts(circ) -> dict:
    c = dict(circ.count_ops())
    return {k: int(c.get(k, 0)) for k in ("cz", "sx", "x", "rz", "measure")}


# ----------------------------------------------------------------------------------
# snapshot
# ----------------------------------------------------------------------------------
def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_snapshot(path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        snap = json.load(f)
    if snap.get("schema") != "qpu-snapshot-v1":
        raise ValueError(f"unknown snapshot schema {snap.get('schema')!r}")
    return snap


@dataclass
class DeviceView:
    """Calibration of one device from a snapshot record (seconds and probabilities as reported)."""
    name: str
    num_qubits: int
    operational: bool
    pending_jobs: object
    calibration_id: object
    properties_last_update: object
    coupling: list                     # directed edges [(a, b)] of the snapshot coupling map
    qubit: dict                        # q -> dict
    cz: dict                           # (a, b) -> dict(error, duration, operational)
    record: dict = field(repr=False, default_factory=dict)

    def cz_entry(self, a: int, b: int) -> dict:
        e = self.cz.get((a, b))
        if e is None:
            e = self.cz.get((b, a))
        if e is None:
            raise PlanGapError(f"{self.name}: no cz entry for ({a}, {b})")
        return e

    def edge_error(self, a: int, b: int):
        """CZ error of the undirected edge {a, b}; None if missing; PlanGapError if the two directions disagree."""
        vals = [self.cz[k]["error"] for k in ((a, b), (b, a)) if k in self.cz]
        if not vals:
            return None
        if len(vals) == 2 and vals[0] != vals[1]:
            raise PlanGapError(f"{self.name}: cz error of ({a}, {b}) differs between directions {vals}")
        return vals[0]


def device_view(record: dict) -> DeviceView:
    qubit = {}
    for qr in record.get("qubits", []):
        q = int(qr["index"])
        d = dict(qr)
        for g in ("sx", "x"):
            gr = (record.get("gates_1q", {}).get(g) or {}).get(str(q))
            d[f"{g}_error"] = None if gr is None else gr.get("error")
            d[f"{g}_duration"] = None if gr is None else gr.get("duration")
            d[f"{g}_operational"] = None if gr is None else gr.get("operational")
        qubit[q] = d
    cz = {}
    for e in record.get("cz", []):
        a, b = (int(v) for v in e["qubits"])
        cz[(a, b)] = {"error": e.get("error"), "duration": e.get("duration"), "operational": e.get("operational")}
    return DeviceView(name=record["name"], num_qubits=int(record["num_qubits"]),
                      operational=bool(record.get("status", {}).get("operational", False)),
                      pending_jobs=record.get("status", {}).get("pending_jobs"),
                      calibration_id=record.get("calibration_id"),
                      properties_last_update=record.get("properties_last_update"),
                      coupling=[(int(a), int(b)) for a, b in record.get("coupling_map", [])],
                      qubit=qubit, cz=cz, record=record)


def check_readout_rule(rule: str) -> str:
    if rule not in READOUT_RULES:
        raise ValueError(f"readout_rule must be one of {READOUT_RULES} (chair decision, no default); got {rule!r}")
    return rule


def readout_error(rec: dict, rule: str):
    """Scalar readout error of a qubit record under `rule` ('mean2' or 'reported'); None if not available."""
    check_readout_rule(rule)
    if rule == "mean2":
        e01, e10 = rec.get("prob_meas1_prep0"), rec.get("prob_meas0_prep1")
        return None if e01 is None or e10 is None else 0.5 * (float(e01) + float(e10))
    v = rec.get("readout_error")
    return None if v is None else float(v)


# ----------------------------------------------------------------------------------
# rules 1 and 2: exclusion and candidates
# ----------------------------------------------------------------------------------
def usable_graph(view: DeviceView, readout_rule: str):
    """(usable qubits, adjacency of usable undirected edges, exclusion reasons)."""
    check_readout_rule(readout_rule)
    reasons_q, reasons_e = {}, {}
    usable_q = set()
    for q in range(view.num_qubits):
        rec = view.qubit.get(q)
        if rec is None:
            reasons_q[q] = "no record"
        elif not rec.get("operational", False):
            reasons_q[q] = "not operational"
        elif rec.get("t1") is None or rec.get("t2") is None:
            reasons_q[q] = "T1 or T2 missing"
        else:
            ro = readout_error(rec, readout_rule)
            if ro is not None and ro >= READOUT_ERROR_MAX:
                reasons_q[q] = f"readout error >= {READOUT_ERROR_MAX}"
            else:
                usable_q.add(q)
    adj = {q: set() for q in usable_q}
    und = sorted({(min(a, b), max(a, b)) for a, b in view.coupling})
    for a, b in und:
        key = f"{a}-{b}"
        if a not in usable_q or b not in usable_q:
            reasons_e[key] = "endpoint excluded"
            continue
        ents = [view.cz[k] for k in ((a, b), (b, a)) if k in view.cz]
        if not ents:
            reasons_e[key] = "no cz entry"
        elif any(e.get("operational") is False for e in ents):
            reasons_e[key] = "not operational"
        elif any(e.get("error") is None for e in ents):
            reasons_e[key] = "cz error missing"
        elif any(float(e["error"]) >= CZ_ERROR_MAX for e in ents):
            reasons_e[key] = f"cz error >= {CZ_ERROR_MAX}"
        else:
            adj[a].add(b)
            adj[b].add(a)
    return usable_q, adj, {"qubits": reasons_q, "edges": reasons_e}


def connected_subsets(adj: dict, k: int) -> list[tuple]:
    """Every connected k-vertex set of the graph exactly once (ESU enumeration), as sorted tuples, sorted."""
    out = []
    for v in sorted(adj):
        stack = [([v], {u for u in adj[v] if u > v}, {v} | adj[v])]
        while stack:
            sub, ext, closed = stack.pop()
            if len(sub) == k:
                out.append(tuple(sorted(sub)))
                continue
            ext = set(ext)
            while ext:
                w = min(ext)
                ext.remove(w)
                new = {u for u in adj[w] if u > v and u not in closed}
                stack.append((sub + [w], ext | new, closed | adj[w] | {w}))
    if len(out) != len(set(out)):
        raise AssertionError("connected subset enumeration produced duplicates")
    return sorted(out)


def internal_edges(adj: dict, sub) -> list[tuple]:
    s = set(sub)
    return sorted({(min(a, b), max(a, b)) for a in s for b in adj[a] if b in s})


def candidates(view: DeviceView, readout_rule: str, k: int = N_QUBITS, n_max: int = N_CANDIDATES):
    """Rule 2: connected k-sets of the usable graph ordered by (sum of internal CZ errors, qubit tuple), first n_max."""
    usable_q, adj, reasons = usable_graph(view, readout_rule)
    subs = connected_subsets(adj, k)
    keyed = []
    for s in subs:
        tot = 0.0
        for a, b in internal_edges(adj, s):
            tot += float(view.edge_error(a, b))
        keyed.append((tot, s))
    keyed.sort()
    info = {"n_usable_qubits": len(usable_q), "n_usable_edges": sum(len(v) for v in adj.values()) // 2,
            "n_connected_sets": len(subs), "n_excluded_qubits": len(reasons["qubits"]),
            "n_excluded_edges": sum(1 for r in reasons["edges"].values() if r != "endpoint excluded"),
            "excluded_qubits": {str(q): r for q, r in sorted(reasons["qubits"].items())}}
    return [s for _, s in keyed[:n_max]], [t for t, _ in keyed[:n_max]], adj, info


# ----------------------------------------------------------------------------------
# rule 3: transpilation
# ----------------------------------------------------------------------------------
def reduced_coupling_map(view: DeviceView, q8, adj: dict | None = None):
    """Snapshot coupling map reduced to q8 (index i of the reduced map is q8[i]).

    If `adj` (usable edges) is given, every edge of the reduced map must be usable; on heavy-hex devices this always holds
    because a connected set of 8 qubits contains no cycle (girth 12). Otherwise the plan's two readings (full map or map
    after exclusion) would differ and PlanGapError is raised.
    """
    from qiskit.transpiler import CouplingMap
    q8 = list(q8)
    if q8 != sorted(q8):
        raise ValueError("q8 must be in ascending order")
    red = CouplingMap(couplinglist=[list(e) for e in view.coupling]).reduce(q8)
    if adj is not None:
        for a, b in red.get_edges():
            pa, pb = q8[a], q8[b]
            if pb not in adj.get(pa, ()):
                raise PlanGapError(f"{view.name}: the reduced map of {q8} contains the excluded edge ({pa}, {pb})")
    return red


def check_trial_count_fixed() -> None:
    """Sabre runs a fixed number of trials unless QISKIT_SABRE_ALL_THREADS or sabre_all_threads is set, in which case
    the trial count (and so the transpiled circuit) depends on the CPU count; refuse that."""
    from qiskit.user_config import get_config
    if os.getenv("QISKIT_SABRE_ALL_THREADS") or get_config().get("sabre_all_threads"):
        raise RuntimeError("QISKIT_SABRE_ALL_THREADS / sabre_all_threads is set: transpilation would depend on the CPU count")


def transpile_on(circ, cmap, seed: int):
    from qiskit.transpiler import generate_preset_pass_manager
    check_trial_count_fixed()
    pm = generate_preset_pass_manager(optimization_level=OPT_LEVEL, coupling_map=cmap, basis_gates=list(BASIS_GATES),
                                      seed_transpiler=int(seed))
    t = pm.run(circ)
    t.name = CIRCUIT_NAME
    t.metadata = {}
    return t


# ----------------------------------------------------------------------------------
# shared schedule and idle intervals (plan 2)
# ----------------------------------------------------------------------------------
def to_ps(seconds) -> int:
    return int(round(float(seconds) / PS))


def op_durations_ps(ops, view: DeviceView, q8) -> list[int]:
    """Length of every op in integer picoseconds from the snapshot (rz 0; measure = readout_length or 0)."""
    out = []
    for name, qs, _ in ops:
        phys = tuple(q8[i] for i in qs)
        if name == "rz":
            out.append(0)
        elif name in ("sx", "x"):
            d = view.qubit[phys[0]].get(f"{name}_duration")
            if d is None:
                raise PlanGapError(f"{view.name}: {name} length of qubit {phys[0]} missing")
            out.append(to_ps(d))
        elif name == "cz":
            d = view.cz_entry(*phys).get("duration")
            if d is None:
                raise PlanGapError(f"{view.name}: cz length of {phys} missing")
            out.append(to_ps(d))
        elif name == "measure":
            d = view.qubit[phys[0]].get("readout_length")
            out.append(0 if d is None else to_ps(d))
        else:
            raise AssertionError(name)
    return out


def schedule_ops(ops, durations_ps, mode: str = "asap") -> dict:
    """Start and end (ps) of every op; 'asap' or 'alap' (ALAP pushes every op towards the ASAP makespan)."""
    n = 1 + max((q for _, qs, _ in ops for q in qs), default=-1)
    start, end = [0] * len(ops), [0] * len(ops)
    avail = [0] * n
    for j, (_, qs, _) in enumerate(ops):
        s = max(avail[q] for q in qs)
        start[j], end[j] = s, s + int(durations_ps[j])
        for q in qs:
            avail[q] = end[j]
    makespan = max(end, default=0)
    if mode == "alap":
        latest = [makespan] * n
        for j in range(len(ops) - 1, -1, -1):
            qs = ops[j][1]
            e = min(latest[q] for q in qs)
            start[j], end[j] = e - int(durations_ps[j]), e
            for q in qs:
                latest[q] = start[j]
    elif mode != "asap":
        raise ValueError(f"unknown schedule mode {mode!r}")
    meas = [j for j, (nm, _, _) in enumerate(ops) if nm == "measure"]
    return {"mode": mode, "start": start, "end": end, "t_end": max(end, default=0),
            "t_measure_start": start[meas[0]] if meas else None}


def idle_intervals(ops, sched: dict) -> list[tuple]:
    """[(qubit, t0, t1, j)]: idle interval [t0, t1] (ps) of `qubit`, ended by op j (the channel goes right before op j)."""
    start, end = sched["start"], sched["end"]
    per_q = {}
    for j, (_, qs, _) in enumerate(ops):
        for q in qs:
            per_q.setdefault(q, []).append(j)
    meas = [ops[j][1][0] for j, (nm, _, _) in enumerate(ops) if nm == "measure"]
    out = []
    for q in sorted(per_q):
        idx = per_q[q]
        if q in meas:
            bound = next(j for j in idx if ops[j][0] == "measure")
        else:
            two = [j for j in idx if len(ops[j][1]) == 2]
            if not two:
                continue
            bound = two[-1]
        first = idx[0]
        cur = end[first]
        for j in idx:
            if j <= first:
                continue
            if j > bound:
                break
            if end[j] - start[j] == 0 and j != bound:
                continue                                   # zero-length gates neither start nor split an interval
            if start[j] > cur:
                out.append((q, cur, start[j], j))
            cur = max(cur, end[j])
    return out


# ----------------------------------------------------------------------------------
# rule 4: score
# ----------------------------------------------------------------------------------
def score_terms(t8, view: DeviceView, q8, readout_rule: str, mode: str = "asap") -> dict:
    ops = circuit_ops(t8)
    dur = op_durations_ps(ops, view, q8)
    sched = schedule_ops(ops, dur, mode)
    gaps = idle_intervals(ops, sched)
    cz = oneq = 0.0
    for name, qs, _ in ops:
        phys = tuple(q8[i] for i in qs)
        if name == "cz":
            e = view.cz_entry(*phys).get("error")
            if e is None:
                raise PlanGapError(f"{view.name}: cz error of {phys} missing")
            cz += float(e)
        elif name in ("sx", "x"):
            e = view.qubit[phys[0]].get(f"{name}_error")
            if e is None:
                raise PlanGapError(f"{view.name}: {name} error of qubit {phys[0]} missing")
            oneq += float(e)
    m = measured_qubit(t8)
    ro = readout_error(view.qubit[q8[m]], readout_rule)
    if ro is None:
        raise PlanGapError(f"{view.name}: readout error of the measured qubit {q8[m]} missing")
    idle = 0.0
    for q, t0, t1, _ in gaps:
        rec = view.qubit[q8[q]]
        t = (t1 - t0) * PS
        idle += t / (6.0 * float(rec["t1"])) + t / (3.0 * float(rec["t2"]))
    total = cz + oneq + ro + idle
    return {"total": total, "cz": cz, "oneq": oneq, "readout": ro, "idle": idle,
            "measured_local": m, "measured_physical": int(q8[m]), "n_idle_intervals": len(gaps),
            "idle_total_s": sum(t1 - t0 for _, t0, t1, _ in gaps) * PS,
            "t_end_s": sched["t_end"] * PS,
            "t_measure_start_s": None if sched["t_measure_start"] is None else sched["t_measure_start"] * PS}


# ----------------------------------------------------------------------------------
# placement on one device and across devices
# ----------------------------------------------------------------------------------
def place_on_device(circ, view: DeviceView, readout_rule: str, n_max: int = N_CANDIDATES,
                    seeds=TRANSPILE_SEEDS, k: int | None = None) -> dict:
    """Rules 1-4 on one device for the circuit `circ` (normally reduced_circuit(weights))."""
    check_readout_rule(readout_rule)
    k = circ.num_qubits if k is None else k
    t0 = time.perf_counter()
    cands, sums, adj, info = candidates(view, readout_rule, k=k, n_max=n_max)
    best = None
    for q8, s_cz in zip(cands, sums):
        cmap = reduced_coupling_map(view, q8, adj)
        per_seed = []
        for sd in seeds:
            t = transpile_on(circ, cmap, sd)
            sc = score_terms(t, view, q8, readout_rule)
            per_seed.append((sc["total"], int(sd), t, sc))
        tot, sd, t, sc = min(per_seed, key=lambda r: (r[0], r[1]))
        key = (tot, tuple(q8))
        if best is None or key < best["key"]:
            best = {"key": key, "q8": list(q8), "seed": sd, "circuit": t, "score": sc, "cand_cz_sum": s_cz,
                    "scores_by_seed": {str(r[1]): r[0] for r in per_seed}}
    info["n_candidates"] = len(cands)
    info["seconds"] = round(time.perf_counter() - t0, 2)
    return {"device": view.name, "info": info, "best": best}


def choose_device(results: list[dict], views: dict) -> dict | None:
    """Smallest score; ties: fewer pending jobs (unknown counts last), then device name (plan 3)."""
    ok = [r for r in results if r["best"] is not None]
    if not ok:
        return None

    def key(r):
        pj = views[r["device"]].pending_jobs
        return (r["best"]["key"][0], float("inf") if pj is None else int(pj), r["device"])
    return min(ok, key=key)


# ----------------------------------------------------------------------------------
# rule 5: embedding
# ----------------------------------------------------------------------------------
def embed_for_device(t8, num_qubits: int, q8, coupling) -> object:
    """QuantumCircuit(num_qubits, 1).compose(t8, qubits=q8, clbits=[0]) with the plan's assertions."""
    QuantumCircuit, _ = _qiskit()
    q8 = list(q8)
    full = QuantumCircuit(num_qubits, 1, name=CIRCUIT_NAME)
    full.compose(t8, qubits=q8, clbits=[0], inplace=True)
    full.metadata = {}
    assert_embedding(full, q8, coupling, n_angles=len(t8.parameters))
    return full


def assert_embedding(full, q8, coupling, n_angles: int = N_ANGLES) -> dict:
    used = sorted({full.find_bit(q).index for inst in full.data for q in inst.qubits})
    if used != sorted(q8):
        raise AssertionError(f"embedded circuit uses qubits {used}, expected {sorted(q8)}")
    edges = {(int(a), int(b)) for a, b in coupling}
    bad = []
    for inst in full.data:
        if inst.operation.name == "cz":
            a, b = (full.find_bit(q).index for q in inst.qubits)
            if (a, b) not in edges:
                bad.append((a, b))
        elif inst.operation.name not in ALLOWED_OPS:
            raise AssertionError(f"unexpected operation {inst.operation.name!r}")
    if bad:
        raise AssertionError(f"cz on non-edges {bad[:5]}")
    check_parameter_order(full, n_angles)
    if full.metadata:
        raise AssertionError("circuit metadata must be empty")
    if [r.name for r in full.cregs] != ["c"] or full.num_clbits != 1:
        raise AssertionError("classical register must be the single bit 'c'")
    m = measured_qubit(full)
    return {"used_qubits": used, "measured_physical": m}


# ----------------------------------------------------------------------------------
# placement record and command line
# ----------------------------------------------------------------------------------
def _calibration_of(view: DeviceView, q8, t8) -> dict:
    keys = ("t1", "t2", "prob_meas1_prep0", "prob_meas0_prep1", "readout_error", "readout_length",
            "sx_error", "sx_duration", "x_error", "x_duration")
    qs = {str(q): {k: view.qubit[q].get(k) for k in keys} for q in q8}
    cz = {}
    for name, ql, _ in circuit_ops(t8):
        if name == "cz":
            a, b = (q8[i] for i in ql)
            e = view.cz_entry(a, b)
            cz[f"{min(a, b)}-{max(a, b)}"] = {"error": e.get("error"), "duration": e.get("duration")}
    return {"qubits": qs, "cz": dict(sorted(cz.items()))}


def placement_record(res: dict, view: DeviceView) -> dict:
    b = res["best"]
    t8 = b["circuit"]
    cnt = gate_counts(t8)
    lay = t8.layout
    full = embed_for_device(t8, view.num_qubits, b["q8"], view.coupling)
    return {
        "device": view.name, "num_qubits": view.num_qubits, "calibration_id": view.calibration_id,
        "properties_last_update": view.properties_last_update, "pending_jobs": view.pending_jobs,
        "q8": b["q8"], "transpile_seed": b["seed"],
        "measured_local": b["score"]["measured_local"], "measured_physical": b["score"]["measured_physical"],
        "cz_count": cnt["cz"], "oneq_pulses": cnt["sx"] + cnt["x"], "sx_count": cnt["sx"], "x_count": cnt["x"],
        "rz_count": cnt["rz"], "depth": int(t8.depth()),
        "t_end_s": b["score"]["t_end_s"], "t_measure_start_s": b["score"]["t_measure_start_s"],
        "n_idle_intervals": b["score"]["n_idle_intervals"], "idle_total_s": b["score"]["idle_total_s"],
        "score": {k: b["score"][k] for k in ("total", "cz", "oneq", "readout", "idle")},
        "scores_by_seed": b["scores_by_seed"], "candidate_cz_sum": b["cand_cz_sum"],
        "structure_sha256": structure_sha256(t8),
        "layout": {"initial": None if lay is None else [int(v) for v in lay.initial_index_layout(filter_ancillas=True)],
                   "final": None if lay is None else [int(v) for v in lay.final_index_layout(filter_ancillas=True)]},
        "calibration": _calibration_of(view, b["q8"], t8),
        "embedding": {"used_qubits": sorted(b["q8"]), "equals_q8": True, "all_cz_on_device_edges": True,
                      "parameters": [p.name for p in full.parameters]},
    }


def load_model(tag: str, seed: int, results: Path | None = None):
    """(weights, scales, dump path) of a main-tag dump; only these two keys are read."""
    p = (RESULTS if results is None else Path(results)) / "instances" / f"cc_{tag}_seed{seed}.npz"
    with np.load(p) as z:
        return np.array(z["weights"], dtype=np.float64), np.array(z["scales"], dtype=np.float64), p


def _versions() -> dict:
    import qiskit
    out = {"python": sys.version.split()[0], "numpy": np.__version__, "qiskit": qiskit.__version__}
    try:
        import qiskit_ibm_runtime
        out["qiskit_ibm_runtime"] = qiskit_ibm_runtime.__version__
    except Exception:                                     # noqa: BLE001
        out["qiskit_ibm_runtime"] = None
    return out


def place(snapshot_path, ref_tag: str, ref_seed: int, readout_rule: str, n_max: int = N_CANDIDATES,
          devices=None, results: Path | None = None) -> dict:
    snap = load_snapshot(snapshot_path)
    w, s, dump = load_model(ref_tag, ref_seed, results)
    circ = reduced_circuit(w)
    views, per_dev = {}, []
    for rec in snap["backends"]:
        if devices and rec["name"] not in devices:
            continue
        if not rec.get("available", True):
            per_dev.append({"device": rec["name"], "operational": False, "best": None, "info": {"available": False}})
            continue
        v = device_view(rec)
        views[v.name] = v
        if not v.operational:
            per_dev.append({"device": v.name, "operational": False, "best": None, "info": {}})
            continue
        r = place_on_device(circ, v, readout_rule, n_max=n_max)
        r["operational"] = True
        per_dev.append(r)
        print(f"  {v.name}: {r['info']['n_connected_sets']} connected sets, {r['info']['n_candidates']} candidates, "
              f"best score {r['best']['key'][0]:.6f} q8 {r['best']['q8']} seed {r['best']['seed']} "
              f"({r['info']['seconds']} s)", flush=True)
    win = choose_device(per_dev, views)
    if win is None:
        raise SystemExit("STOP: no operational device with a usable placement in the snapshot")
    return {
        "schema": SCHEMA_PLACEMENT,
        "plan": "docs/03_protocols/06_audit_response_plan_v18c.md section 1 (rules 1-5), section 3 (device choice)",
        "created_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "snapshot": {"file": Path(snapshot_path).name, "sha256": sha256_file(snapshot_path),
                     "query_time_utc": snap.get("query_time_utc"), "source": snap.get("source")},
        "reference_model": {"tag": ref_tag, "seed": int(ref_seed), "dump": dump.name, "dump_sha256": sha256_file(dump),
                            "keys_read": ["weights", "scales"]},
        "rule": {"cz_error_max": CZ_ERROR_MAX, "readout_error_max": READOUT_ERROR_MAX, "n_candidates": n_max,
                 "transpile_seeds": list(TRANSPILE_SEEDS), "basis_gates": list(BASIS_GATES),
                 "optimization_level": OPT_LEVEL, "readout_rule": readout_rule, "schedule": "asap",
                 "circuit": "reduced (last ring without CNOT(0, 1) and CNOT(7, 0), logical qubit 7 measured)",
                 "device_tie_break": ["score", "pending_jobs", "name"]},
        "code": {"qpu_circuit.py": sha256_file(Path(__file__)), **_versions()},
        "devices": [{"device": r["device"], "operational": r.get("operational"),
                     "info": r.get("info", {}),
                     "best": None if r["best"] is None else {
                         "score": r["best"]["key"][0], "q8": r["best"]["q8"], "transpile_seed": r["best"]["seed"],
                         "score_terms": {k: r["best"]["score"][k] for k in ("cz", "oneq", "readout", "idle")},
                         "cz_count": gate_counts(r["best"]["circuit"])["cz"]}} for r in per_dev],
        "selected": placement_record(win, views[win["device"]]),
    }


def _parse_seeds(text: str) -> list[int]:
    """'0-19' or '0,3,5' or '7' -> sorted unique seeds."""
    out = set()
    for part in str(text).split(","):
        part = part.strip()
        if "-" in part:
            a, b = (int(v) for v in part.split("-", 1))
            if b < a:
                raise ValueError(f"bad seed range {part!r}")
            out.update(range(a, b + 1))
        elif part:
            out.add(int(part))
    return sorted(out)


def _model_task(job: dict) -> dict:
    """One model: transpilation on the reference placement and its own placement (rules 1-4) on the same device."""
    snap = load_snapshot(job["snapshot"])
    view = device_view(next(r for r in snap["backends"] if r["name"] == job["device"]))
    w, _, dump = load_model(job["tag"], job["seed"], job["results"])
    circ = reduced_circuit(w)
    t0 = time.perf_counter()
    _, adj, _ = usable_graph(view, job["readout_rule"])
    t_ref = transpile_on(circ, reduced_coupling_map(view, job["q8"], adj), job["transpile_seed"])
    sc_ref = score_terms(t_ref, view, job["q8"], job["readout_rule"])
    own = place_on_device(circ, view, job["readout_rule"], n_max=job["n_max"])["best"]
    return {
        "tag": job["tag"], "seed": int(job["seed"]), "dump": dump.name, "dump_sha256": sha256_file(dump),
        "on_reference_placement": {"q8": list(job["q8"]), "transpile_seed": int(job["transpile_seed"]),
                                   "counts": gate_counts(t_ref), "depth": int(t_ref.depth()),
                                   "structure_sha256": structure_sha256(t_ref),
                                   "score": {k: sc_ref[k] for k in ("total", "cz", "oneq", "readout", "idle")},
                                   "measured_physical": sc_ref["measured_physical"],
                                   "n_idle_intervals": sc_ref["n_idle_intervals"], "t_end_s": sc_ref["t_end_s"]},
        "own_placement": {"q8": own["q8"], "transpile_seed": int(own["seed"]), "counts": gate_counts(own["circuit"]),
                          "depth": int(own["circuit"].depth()), "structure_sha256": structure_sha256(own["circuit"]),
                          "score": {k: own["score"][k] for k in ("total", "cz", "oneq", "readout", "idle")},
                          "measured_physical": own["score"]["measured_physical"]},
        "same_q8": own["q8"] == list(job["q8"]), "same_transpile_seed": int(own["seed"]) == int(job["transpile_seed"]),
        "seconds": round(time.perf_counter() - t0, 2),
    }


def check_models(snapshot_path, placement_path, tags, seeds, n_max: int = N_CANDIDATES, workers: int = 1,
                 results: Path | None = None) -> dict:
    """Plan reading check for S40 (one placement for 40 models, or one per model): for every model, the transpilation on
    the selected placement of `placement_path` and the model's own placement by rules 1-4 on the same device.

    Uses only calibration values and the keys weights and scales of the main-tag dumps (no probabilities, no labels).
    """
    pl = json.loads(Path(placement_path).read_text(encoding="utf-8"))
    if pl.get("schema") != SCHEMA_PLACEMENT:
        raise ValueError("not a placement JSON of qpu_circuit.py")
    snap_sha = sha256_file(snapshot_path)
    if pl["snapshot"]["sha256"] != snap_sha:
        raise SystemExit("STOP: the placement was not made from this snapshot (SHA-256 differs)")
    sel = pl["selected"]
    rule = pl["rule"]["readout_rule"]
    jobs = [{"snapshot": str(snapshot_path), "device": sel["device"], "q8": sel["q8"],
             "transpile_seed": sel["transpile_seed"], "readout_rule": rule, "n_max": n_max, "tag": t, "seed": s,
             "results": None if results is None else str(results)} for t in tags for s in seeds]
    t0 = time.perf_counter()
    if workers <= 1:
        rows = [_model_task(j) for j in jobs]
    else:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=min(int(workers), 2)) as ex:
            rows = list(ex.map(_model_task, jobs))
    ref_struct = sel["structure_sha256"]
    for r in rows:
        r["structure_equals_selected_record"] = r["on_reference_placement"]["structure_sha256"] == ref_struct
    return {
        "schema": "qpu-model-placements-v1",
        "created_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "snapshot": {"file": Path(snapshot_path).name, "sha256": snap_sha},
        "placement": {"file": Path(placement_path).name, "sha256": sha256_file(placement_path),
                      "device": sel["device"], "q8": sel["q8"], "transpile_seed": sel["transpile_seed"],
                      "reference_model": pl["reference_model"]},
        "rule": {"readout_rule": rule, "n_candidates": n_max, "transpile_seeds": list(TRANSPILE_SEEDS),
                 "device": "fixed to the selected device of the placement (per-model device choice not computed)"},
        "code": {"qpu_circuit.py": sha256_file(Path(__file__)), **_versions()},
        "summary": {"n_models": len(rows), "n_same_q8": sum(r["same_q8"] for r in rows),
                    "n_same_q8_and_seed": sum(r["same_q8"] and r["same_transpile_seed"] for r in rows),
                    "n_structure_equals_selected_record": sum(r["structure_equals_selected_record"] for r in rows),
                    "cz_counts_on_reference_placement": sorted({r["on_reference_placement"]["counts"]["cz"]
                                                                for r in rows}),
                    "seconds": round(time.perf_counter() - t0, 1)},
        "models": rows,
    }


def write_json_new(path: Path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "x", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(obj, indent=2, ensure_ascii=True, default=float))


def main(argv=None) -> int:
    os.environ.setdefault("RAYON_NUM_THREADS", "1")       # one CPU thread per process for the Rust passes
    ap = argparse.ArgumentParser(description="S40/S41 device placement (plan v18c section 1), offline")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("place")
    p.add_argument("--snapshot", required=True)
    p.add_argument("--readout-rule", default=PLAN_READOUT_RULE, choices=(PLAN_READOUT_RULE,),
                   help="readout error of rules 1 and 4: mean of the two directions")
    p.add_argument("--ref-tag", default=PLAN_REFERENCE_TAG, choices=(PLAN_REFERENCE_TAG,))
    p.add_argument("--ref-seed", type=int, default=PLAN_REFERENCE_SEED, choices=(PLAN_REFERENCE_SEED,))
    p.add_argument("--candidates", type=int, default=N_CANDIDATES)
    p.add_argument("--devices", nargs="*", default=None)
    p.add_argument("--out", required=True)
    m = sub.add_parser("check-models", help="compare common and per-model placements offline on the selected device")
    m.add_argument("--snapshot", required=True)
    m.add_argument("--placement", required=True)
    m.add_argument("--tags", nargs="+", default=["sb_ts", "mg_ts"])
    m.add_argument("--seeds", default="0-19")
    m.add_argument("--candidates", type=int, default=N_CANDIDATES)
    m.add_argument("--workers", type=int, default=1, help="processes (at most 2)")
    m.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"refusing: {out} exists (results are never overwritten)")
    if a.cmd == "check-models":
        if a.workers > 2:
            raise SystemExit("at most 2 workers")
        rec = check_models(a.snapshot, a.placement, a.tags, _parse_seeds(a.seeds), n_max=a.candidates,
                           workers=a.workers)
        write_json_new(out, rec)
        print(json.dumps(rec["summary"]), flush=True)
        print(f"wrote {out} sha256 {sha256_file(out)}", flush=True)
        return 0
    rec = place(a.snapshot, a.ref_tag, a.ref_seed, a.readout_rule, n_max=a.candidates, devices=a.devices)
    write_json_new(out, rec)
    sel = rec["selected"]
    print(f"selected {sel['device']} q8 {sel['q8']} seed {sel['transpile_seed']} measured {sel['measured_physical']} "
          f"cz {sel['cz_count']} depth {sel['depth']} score {sel['score']['total']:.6f}", flush=True)
    print(f"wrote {out} sha256 {sha256_file(out)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
