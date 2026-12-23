# -*- coding: utf-8 -*-
"""Batched simulator of the S40 device noise model (plan v18c, section 2 "noise model" and "simulator").

Noise model on the transpiled circuit (input angles bound afterwards, the circuit is never re-optimised):
  * gate errors: the reported error r is taken as the average gate infidelity. After every sx and x: one-qubit
    depolarizing channel DepolarizingChannel(p), p = 3 k r / 2 (average gate infidelity 2p/3). After every cz: the
    two-qubit depolarizing channel with probability q/15 on each of the 15 non-identity Paulis, q = 5 k r / 4 (average gate
    infidelity 4q/5); never a product of one-qubit channels. p is clipped at 3/4 and q at 15/16; clips are counted. rz is
    error free (virtual gate).
  * idle relaxation: for every idle interval of qpu_circuit.idle_intervals (ASAP schedule of qpu_circuit.schedule_ops, the
    same definition as the placement score) ThermalRelaxationError(pe=0, t1=T1/k, t2=min(T2, 2 T1)/k, tg=interval length),
    placed immediately before the gate that ends the interval. Qubits whose T2 was clipped to 2 T1 are counted.
  * readout: p_obs = p (1 - k e_10) + (1 - p) k e_01 with e_01 = prob_meas1_prep0 and e_10 = prob_meas0_prep1 of the measured
    physical qubit, k e clipped at 0.5 (clips counted).
  * k in {1, 3}.

Simulator. The state is kept in the Pauli transfer (Pauli coefficient) representation: a real tensor with one axis of
length 4 (I, X, Y, Z) per qubit and a leading batch axis, c_P = Tr(rho P), so that the initial state |0> has (1, 0, 0, 1)
on every qubit and Pr(1) of the measured qubit m is (1 - c_{Z_m}) / 2. Every gate and channel is a real 4x4 or 16x16
transfer matrix. The program is compiled once per transpiled circuit:
  * light cone: events that cannot reach the measured qubit are dropped (exact: a trace-preserving map on qubits outside
    the backward light cone leaves the reduced state of m unchanged);
  * fusion: all one-qubit events of a qubit between its two-qubit events are multiplied into one 4x4 matrix (a batch of
    matrices when it contains an input-dependent rz), and folded with the cz and its two-qubit channel into one 16x16 matrix;
  * qubits enter the tensor at their first two-qubit event and are traced out (index I) after their last one.
The reference is PennyLane default.mixed (reference_p_obs), used by the contract tests only.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

import qpu_circuit as Q

# ----------------------------------------------------------------------------------
# Pauli transfer matrices
# ----------------------------------------------------------------------------------
_I2 = np.eye(2, dtype=complex)
_X = np.array([[0, 1], [1, 0]], dtype=complex)
_Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
_Z = np.array([[1, 0], [0, -1]], dtype=complex)
PAULI1 = (_I2, _X, _Y, _Z)
SX_U = 0.5 * np.array([[1 + 1j, 1 - 1j], [1 - 1j, 1 + 1j]], dtype=complex)
X_U = _X
CZ_U = np.diag([1, 1, 1, -1]).astype(complex)
V0 = np.array([1.0, 0.0, 0.0, 1.0])                    # |0><0| in Pauli coefficients


def pauli_basis(k: int) -> list:
    out = [np.eye(1, dtype=complex)]
    for _ in range(k):
        out = [np.kron(a, p) for a in out for p in PAULI1]
    return out


def ptm_from_kraus(kraus, k: int) -> np.ndarray:
    """R[i, j] = Tr(P_i E(P_j)) / 2^k (first qubit = most significant Pauli index)."""
    P = pauli_basis(k)
    d = 2 ** k
    R = np.zeros((4 ** k, 4 ** k))
    for j, Pj in enumerate(P):
        out = sum(K @ Pj @ K.conj().T for K in kraus)
        for i, Pi in enumerate(P):
            R[i, j] = np.real(np.trace(Pi @ out)) / d
    return R


def ptm_unitary(U, k: int) -> np.ndarray:
    return ptm_from_kraus([U], k)


PTM_SX = ptm_unitary(SX_U, 1)
PTM_X = ptm_unitary(X_U, 1)
PTM_CZ = ptm_unitary(CZ_U, 2)


def ptm_rz(theta: float) -> np.ndarray:
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[1, 0, 0, 0], [0, c, -s, 0], [0, s, c, 0], [0, 0, 0, 1]], dtype=float)


def ptm_dep1(p: float) -> np.ndarray:
    f = 1.0 - 4.0 * p / 3.0
    return np.diag([1.0, f, f, f])


def ptm_dep2(q: float) -> np.ndarray:
    g = 1.0 - 16.0 * q / 15.0
    return np.diag([1.0] + [g] * 15)


def ptm_tr(t1: float, t2: float, tg: float) -> np.ndarray:
    """Thermal relaxation with pe = 0: gamma = 1 - exp(-tg/t1) towards |0>, coherences scaled by exp(-tg/t2)."""
    gam = 1.0 - math.exp(-tg / t1)
    e2 = math.exp(-tg / t2)
    return np.array([[1, 0, 0, 0], [0, e2, 0, 0], [0, 0, e2, 0], [gam, 0, 0, 1 - gam]], dtype=float)


def kraus_dep1(p: float) -> list:
    return [math.sqrt(1 - p) * _I2] + [math.sqrt(p / 3) * P for P in (_X, _Y, _Z)]


def kraus_dep2(q: float) -> list:
    P = pauli_basis(2)
    return [math.sqrt(1 - q) * P[0]] + [math.sqrt(q / 15) * Pk for Pk in P[1:]]


def readout_kraus(e01: float, e10: float) -> list:
    """Classical confusion as a channel: Pr(read 1 | 0) = e01, Pr(read 0 | 1) = e10."""
    k0 = np.zeros((2, 2), complex); k0[0, 0] = math.sqrt(1 - e01)
    k1 = np.zeros((2, 2), complex); k1[1, 0] = math.sqrt(e01)
    k2 = np.zeros((2, 2), complex); k2[1, 1] = math.sqrt(1 - e10)
    k3 = np.zeros((2, 2), complex); k3[0, 1] = math.sqrt(e10)
    return [k0, k1, k2, k3]


def avg_gate_infidelity_ptm(R: np.ndarray) -> float:
    """1 - F_avg of a channel with Pauli transfer matrix R (d = 2^k): F_pro = Tr R / d^2, F_avg = (d F_pro + 1) / (d + 1)."""
    d = int(round(math.sqrt(R.shape[0])))
    fpro = float(np.trace(R)) / d ** 2
    return 1.0 - (d * fpro + 1.0) / (d + 1.0)


def dep1_param(r: float, k: float) -> tuple:
    p = 1.5 * k * float(r)
    return (0.75, True) if p > 0.75 else (p, False)


def dep2_param(r: float, k: float) -> tuple:
    q = 1.25 * k * float(r)
    return (15.0 / 16.0, True) if q > 15.0 / 16.0 else (q, False)


def readout_param(e: float, k: float) -> tuple:
    v = k * float(e)
    return (0.5, True) if v > 0.5 else (v, False)


def tr_param(T1: float, T2: float, k: float) -> tuple:
    """(t1, t2, clipped): t1 = T1/k, t2 = min(T2, 2 T1)/k computed so that t2 <= 2 t1 holds exactly in floating point."""
    t1 = float(T1) / k
    t2 = float(T2) / k
    clipped = float(T2) > 2.0 * float(T1)
    if t2 > 2.0 * t1 or clipped:
        t2 = 2.0 * t1
    return t1, t2, clipped


# ----------------------------------------------------------------------------------
# events (the noise model on a transpiled circuit)
# ----------------------------------------------------------------------------------
@dataclass
class NoiseProgram:
    events: list                      # [(kind, qubits, data)] in time order
    n: int
    measured: int                     # local index of the measured qubit
    readout: tuple                    # (e01_eff, e10_eff)
    info: dict = field(default_factory=dict)


def noise_events(t8, view: Q.DeviceView, q8, k: float, mode: str = "asap", zero: bool = False) -> NoiseProgram:
    """Events of the noise model on the transpiled circuit t8 placed on q8 of `view` (zero=True: no errors at all)."""
    ops = Q.circuit_ops(t8)
    dur = Q.op_durations_ps(ops, view, q8)
    sched = Q.schedule_ops(ops, dur, mode)
    gaps = Q.idle_intervals(ops, sched)
    before = {}
    for g in gaps:
        before.setdefault(g[3], []).append(g)
    m = Q.measured_qubit(t8)
    mj = [j for j, o in enumerate(ops) if o[0] == "measure"]
    if any(m in o[1] for o in ops[mj[0] + 1:]):
        raise AssertionError("an operation acts on the measured qubit after the measurement")
    ev = []
    cnt = {"dep1": 0, "dep2": 0, "tr": 0, "clip_dep1": 0, "clip_dep2": 0, "tr_t2_clipped": 0}
    t2_clipped_q = set()
    for j, (name, qs, params) in enumerate(ops):
        if not zero:
            for q, t0, t1_, _ in before.get(j, []):
                rec = view.qubit[q8[q]]
                tt1, tt2, clipped = tr_param(rec["t1"], rec["t2"], k)
                if clipped:
                    cnt["tr_t2_clipped"] += 1
                    t2_clipped_q.add(int(q8[q]))
                ev.append(("tr", (q,), (tt1, tt2, (t1_ - t0) * Q.PS)))
                cnt["tr"] += 1
        if name == "measure":
            continue
        if name == "rz":
            ev.append(("rz", qs, Q.angle_spec(params[0])))
        elif name in ("sx", "x"):
            ev.append((name, qs, None))
            if not zero:
                r = view.qubit[q8[qs[0]]].get(f"{name}_error")
                if r is None:
                    raise Q.PlanGapError(f"{name} error of qubit {q8[qs[0]]} missing")
                p, c = dep1_param(r, k)
                cnt["clip_dep1"] += c
                ev.append(("dep1", qs, p))
                cnt["dep1"] += 1
        elif name == "cz":
            ev.append(("cz", qs, None))
            if not zero:
                r = view.cz_entry(q8[qs[0]], q8[qs[1]]).get("error")
                if r is None:
                    raise Q.PlanGapError(f"cz error of {(q8[qs[0]], q8[qs[1]])} missing")
                q2, c = dep2_param(r, k)
                cnt["clip_dep2"] += c
                ev.append(("dep2", qs, q2))
                cnt["dep2"] += 1
    rec = view.qubit[q8[m]]
    if zero:
        ro, clip_ro = (0.0, 0.0), 0
    else:
        if rec.get("prob_meas1_prep0") is None or rec.get("prob_meas0_prep1") is None:
            raise Q.PlanGapError(f"readout errors of the measured qubit {q8[m]} missing")
        e01, c1 = readout_param(rec["prob_meas1_prep0"], k)
        e10, c2 = readout_param(rec["prob_meas0_prep1"], k)
        ro, clip_ro = (e01, e10), int(c1) + int(c2)
    T2c = sorted(int(p) for p in q8 if view.qubit[p]["t2"] is not None and view.qubit[p]["t1"] is not None
                 and float(view.qubit[p]["t2"]) > 2.0 * float(view.qubit[p]["t1"]))
    info = {"k": k, "schedule": mode, "zero_noise": bool(zero), "n_ops": len(ops), "n_events": len(ev),
            "n_idle_intervals": len(gaps), "idle_total_s": sum(b - a for _, a, b, _ in gaps) * Q.PS,
            "t_end_s": sched["t_end"] * Q.PS, "measured_local": m, "measured_physical": int(q8[m]),
            "readout_eff": {"e01": ro[0], "e10": ro[1]}, "clip_readout": clip_ro,
            "t2_clipped_qubits_in_q8": T2c, "t2_clipped_qubits_used": sorted(t2_clipped_q), **cnt}
    return NoiseProgram(events=ev, n=t8.num_qubits, measured=m, readout=ro, info=info)


# ----------------------------------------------------------------------------------
# compiled batched simulator
# ----------------------------------------------------------------------------------
def light_cone(events, measured: int) -> list[bool]:
    L = {measured}
    keep = [False] * len(events)
    for i in range(len(events) - 1, -1, -1):
        qs = events[i][1]
        if any(q in L for q in qs):
            keep[i] = True
            if len(qs) == 2:
                L.update(qs)
    return keep


def _chain_items(evts) -> list:
    """One-qubit events -> list of ('F', 4x4) and ('R', j, a, b), consecutive fixed matrices multiplied."""
    items = []
    for kind, _, data in evts:
        if kind == "rz":
            j, a, b = data
            if j is None:
                M = ptm_rz(b)
            else:
                items.append(("R", j, a, b))
                continue
        elif kind == "sx":
            M = PTM_SX
        elif kind == "x":
            M = PTM_X
        elif kind == "dep1":
            M = ptm_dep1(data)
        elif kind == "tr":
            M = ptm_tr(*data)
        else:
            raise AssertionError(kind)
        if items and items[-1][0] == "F":
            items[-1] = ("F", M @ items[-1][1])
        else:
            items.append(("F", M))
    return items


def _chain_eval(items, angles, B: int):
    """4x4 matrix (or (B, 4, 4) batch) of a chain for a batch of angle rows."""
    M = None                                              # None = identity
    batched = False
    for it in items:
        if it[0] == "F":
            M = it[1] if M is None else (np.matmul(it[1], M))
        else:
            _, j, a, b = it
            th = a * angles[:, j] + b
            c, s = np.cos(th), np.sin(th)
            if M is None:
                M = np.broadcast_to(np.eye(4), (B, 4, 4)).copy()
            elif not batched:
                M = np.broadcast_to(M, (B, 4, 4)).copy()
            batched = True
            r1, r2 = M[:, 1, :].copy(), M[:, 2, :].copy()
            M[:, 1, :] = c[:, None] * r1 - s[:, None] * r2
            M[:, 2, :] = s[:, None] * r1 + c[:, None] * r2
    return M


def _kron_b(A, Bm):
    if A is None:
        A = np.eye(4)
    if Bm is None:
        Bm = np.eye(4)
    if A.ndim == 2 and Bm.ndim == 2:
        return np.kron(A, Bm)
    if A.ndim == 2:
        A = A[None]
    if Bm.ndim == 2:
        Bm = Bm[None]
    out = np.einsum("bij,bkl->bikjl", np.broadcast_to(A, (max(A.shape[0], Bm.shape[0]), 4, 4)),
                    np.broadcast_to(Bm, (max(A.shape[0], Bm.shape[0]), 4, 4)))
    return out.reshape(out.shape[0], 16, 16)


class CompiledProgram:
    """Input-independent compilation of a NoiseProgram; p1(angles) and p_obs(angles) evaluate batches of inputs."""

    def __init__(self, prog: NoiseProgram):
        self.prog = prog
        m = prog.measured
        keep = light_cone(prog.events, m)
        ev = [e for e, k in zip(prog.events, keep) if k]
        self.n_events_kept = len(ev)
        last2 = {}
        for i, e in enumerate(ev):
            if len(e[1]) == 2:
                for q in e[1]:
                    last2[q] = i
        pending = {}
        steps = []
        i = 0
        while i < len(ev):
            kind, qs, data = ev[i]
            if len(qs) == 1:
                pending.setdefault(qs[0], []).append(ev[i])
                i += 1
                continue
            if kind != "cz":
                raise AssertionError(f"two-qubit event {kind} without a preceding cz")
            G = PTM_CZ
            nxt = i + 1
            if nxt < len(ev) and ev[nxt][0] == "dep2" and tuple(ev[nxt][1]) == tuple(qs):
                G = ptm_dep2(ev[nxt][2]) @ G
                nxt += 1
            a, b = qs
            ia, ib = _chain_items(pending.pop(a, [])), _chain_items(pending.pop(b, []))
            fixed = all(it[0] == "F" for it in ia + ib)
            trace = [q for q in (a, b) if q != m and last2.get(q) in (i, nxt - 1)]
            S = G @ _kron_b(_chain_eval(ia, None, 0) if ia else None, _chain_eval(ib, None, 0) if ib else None) \
                if fixed else None
            steps.append((a, b, G, ia, ib, S, trace))
            i = nxt
        for q, evs in pending.items():
            if q != m and evs:
                raise AssertionError(f"one-qubit events on qubit {q} after its last two-qubit event survived the light cone")
        self.final = _chain_items(pending.get(m, []))
        self.steps = steps

    # -- tensor helpers ------------------------------------------------------------------
    @staticmethod
    def _apply2(X, S, i: int, j: int):
        Xt = np.moveaxis(X, (i + 1, j + 1), (1, 2))
        shp = Xt.shape
        Y = np.matmul(S, Xt.reshape(shp[0], 16, -1))
        return np.moveaxis(Y.reshape(shp), (1, 2), (i + 1, j + 1))

    def p1(self, angles) -> np.ndarray:
        """Pr(1) of the measured qubit before readout errors, for every row of `angles`."""
        A = np.asarray(angles, dtype=np.float64)
        B = A.shape[0]
        X = np.ones((B,))
        active = []
        for a, b, G, ia, ib, S, trace in self.steps:
            for q in (a, b):
                if q not in active:
                    X = X[..., None] * V0
                    active.append(q)
            if S is None:
                Ma = _chain_eval(ia, A, B) if ia else None
                Mb = _chain_eval(ib, A, B) if ib else None
                S = np.matmul(G, _kron_b(Ma, Mb))
            X = self._apply2(X, S, active.index(a), active.index(b))
            for q in trace:
                X = X.take(0, axis=1 + active.index(q))
                active.remove(q)
        m = self.prog.measured
        for q in [q for q in active if q != m]:
            X = X.take(0, axis=1 + active.index(q))
            active.remove(q)
        y = X if active == [m] else np.broadcast_to(V0, (B, 4))
        Mf = _chain_eval(self.final, A, B) if self.final else None
        if Mf is not None:
            y = np.einsum("ij,bj->bi", Mf, y) if Mf.ndim == 2 else np.einsum("bij,bj->bi", Mf, y)
        return 0.5 * (1.0 - y[:, 3])

    def p_obs(self, angles) -> np.ndarray:
        """Observed Pr(1) after the readout errors: p (1 - e10) + (1 - p) e01."""
        p = self.p1(angles)
        e01, e10 = self.prog.readout
        return p * (1.0 - e10) + (1.0 - p) * e01


def probs2(p1) -> np.ndarray:
    """(N, 2) [Pr(0), Pr(1)] clipped at 0 and renormalised (cc_tscale.exact_probs_tscale's treatment)."""
    p = np.stack([1.0 - np.asarray(p1, dtype=np.float64), np.asarray(p1, dtype=np.float64)], axis=1)
    p = np.clip(p, 0.0, None)
    return p / p.sum(axis=1, keepdims=True)


def simulate(cp: CompiledProgram, angles, batch: int = 64, readout: bool = True) -> np.ndarray:
    A = np.asarray(angles, dtype=np.float64)
    out = np.empty(A.shape[0])
    for s in range(0, A.shape[0], batch):
        out[s: s + batch] = cp.p_obs(A[s: s + batch]) if readout else cp.p1(A[s: s + batch])
    return out


# ----------------------------------------------------------------------------------
# reference: PennyLane default.mixed (contract tests)
# ----------------------------------------------------------------------------------
def reference_p_obs(prog: NoiseProgram, angles_row, readout: bool = True) -> float:
    import pennylane as qml
    dev = qml.device("default.mixed", wires=prog.n)
    row = np.asarray(angles_row, dtype=np.float64)

    @qml.qnode(dev)
    def circ():
        for kind, qs, data in prog.events:
            if kind == "rz":
                j, a, b = data
                qml.RZ(b if j is None else a * row[j] + b, wires=qs[0])
            elif kind == "sx":
                qml.SX(wires=qs[0])
            elif kind == "x":
                qml.PauliX(wires=qs[0])
            elif kind == "cz":
                qml.CZ(wires=list(qs))
            elif kind == "dep1":
                qml.DepolarizingChannel(data, wires=qs[0])
            elif kind == "dep2":
                qml.QubitChannel(kraus_dep2(data), wires=list(qs))
            elif kind == "tr":
                t1, t2, tg = data
                qml.ThermalRelaxationError(0.0, t1, t2, tg, wires=qs[0])
            else:
                raise AssertionError(kind)
        if readout:
            qml.QubitChannel(readout_kraus(*prog.readout), wires=prog.measured)
        return qml.probs(wires=[prog.measured])

    return float(np.asarray(circ())[1])
