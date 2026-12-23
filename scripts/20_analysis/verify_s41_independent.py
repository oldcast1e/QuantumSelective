# -*- coding: utf-8 -*-
"""Independent re-computation of the S41 hardware numbers (plan v18c, section 3).

Written from the plan text. This module does NOT import cc_s41_qpu.py or any other
project module; it uses only numpy, scipy and (for the QPY check) qiskit. It reads the
stored raw bit arrays, the two reference dumps and the run records, recomputes the
quantities of checks A to F, and writes one JSON file (path given by --out) plus a
text log on stdout. Nothing under results/ is written.

Environment (no hard-coded data paths):
  S41_VERIFY_MIRROR_ROOT  root of the D: mirror of the project tree (default D:/AIMLAB)

Checks
  A  SHA-256 of the six main bits.npz files against run_end.json, bits.sha256, the mirror
  B  QPY circuit: physical qubits, measured qubit, CZ count, depth, identifier scan
  C  input mapping: default_rng([41, 0]) permutation, job rows, angle rows
  D  D0 primary target (chains, start points, certification, deployment, test)
  E  D0 auxiliary target, D1 and D2 (primary and auxiliary)
  F  descriptive comparison (correlation and through-origin slope)
  G  transcription of docs/02_evidence/54_s41_qpu_results_v02.md against the stored analysis JSON
  extra: re-computation of the pre-run gate records (default_rng([41, 3])) and of the shot-order sensitivity
         (default_rng([41, 4, i]) permutation of the 256 bits), compared with the stored values

Usage (working directory = project root, CPU only, no network):
  python -B scripts/20_analysis/verify_s41_independent.py --out <json outside results/>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
from pathlib import Path

import numpy as np
from scipy.stats import beta, binom

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "results" / "qpu" / "s41_ibm_kingston_20261211"
MIRROR_ROOT = Path(os.environ.get("S41_VERIFY_MIRROR_ROOT", "D:/AIMLAB"))
MIRROR_RUN = MIRROR_ROOT / "projects" / "QuantumSelective" / "results" / "qpu" / "s41_ibm_kingston_20261211"
DUMP_REF = ROOT / "results" / "instances" / "cc_sb_ts_seed0.npz"
DUMP_DN1 = ROOT / "results" / "instances" / "cc_sb_ts_dn1_s41_seed0.npz"

LAMBDAS = np.round(np.linspace(0.02, 0.60, 20), 4)
DSHOTS = [0.01, 0.05, 0.10]
DELTA = 0.10
N_DEV, N_CAL, N_TEST = 500, 1500, 1000
R = 256


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def log(*a):
    print(*a, flush=True)


# ---------------------------------------------------------------------------------------
# A. integrity
# ---------------------------------------------------------------------------------------
def check_A():
    end = json.loads((RUN / "run_end.json").read_text(encoding="utf-8"))
    rows = []
    for s in end["slots"]:
        rel = s["bits_file"]
        f = RUN / rel
        sha = sha256_file(f)
        side = (f.parent / "bits.sha256").read_text(encoding="utf-8").split()[0]
        mf = MIRROR_RUN / rel
        msha = sha256_file(mf) if mf.exists() else None
        z = np.load(f)
        rows.append({
            "slot": s["slot"], "file": rel, "sha256_recomputed": sha,
            "run_end": s["bits_sha256"], "sidecar": side, "mirror": msha,
            "match_run_end": sha == s["bits_sha256"], "match_sidecar": sha == side,
            "match_mirror": (msha == sha) if msha else None,
            "keys": list(z.files),
            "bits_shape": list(z["bits"].shape), "bits_dtype": str(z["bits"].dtype),
            "ids_shape": list(z["input_ids"].shape), "ids_dtype": str(z["input_ids"].dtype),
            "bits_values": sorted(int(v) for v in np.unique(z["bits"])),
        })
    # SHA256SUMS.txt of the run directory
    sums = {}
    for line in (RUN / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        if line.strip():
            h, name = line.split(None, 1)
            sums[name.strip()] = h
    n_ok, n_bad, n_missing = 0, [], []
    for name, h in sums.items():
        f = RUN / name
        if not f.exists():
            n_missing.append(name)
        elif sha256_file(f) == h:
            n_ok += 1
        else:
            n_bad.append(name)
    return {"rows": rows, "sha256sums_total": len(sums), "sha256sums_ok": n_ok,
            "sha256sums_bad": n_bad, "sha256sums_missing": n_missing,
            "mirror_exists": MIRROR_RUN.exists()}


# ---------------------------------------------------------------------------------------
# B. circuit
# ---------------------------------------------------------------------------------------
IDENT_PATTERNS = [b"Quantum", b"quantum", b"Selective", b"selective", b"spam", b"Spam", b"AIMLAB", b"aimlab",
                  b"sb_ts", b"oldcast", b"Users", b"projects", b"C:\\", b"D:\\", b"seed", b"label"]


def qpy_equivalence(c, used, meas, n_rows):
    """Exact p_1 of the stored (transpiled) circuit, restricted to its 8 active physical qubits, against the dump.
    Uses the reference dump and angles.npy; row i of angles.npy is reference input i."""
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Statevector
    ref = np.load(DUMP_REF)
    p_dump = np.concatenate([ref["p_exact_dev"][:, 1], ref["p_exact_cal"][:, 1], ref["p_exact_test"][:, 1]])
    ang = np.load(RUN / "prep" / "r1" / "angles.npy")
    uidx = {q: i for i, q in enumerate(used)}
    small = QuantumCircuit(len(used))
    for inst in c.data:
        op = inst.operation
        if op.name in ("measure", "barrier"):
            continue
        small.append(op, [uidx[c.find_bit(q).index] for q in inst.qubits])
    names = {p.name: p for p in small.parameters}
    rows = np.random.default_rng(7).choice(3000, n_rows, replace=False)
    diffs = []
    for r in rows:
        bind = {names[f"t[{j}]"]: float(ang[r, j]) for j in range(24) if f"t[{j}]" in names}
        sv = Statevector(small.assign_parameters(bind))
        p1 = float(sv.probabilities([uidx[meas]])[1])
        diffs.append(abs(p1 - p_dump[r]))
    diffs = np.array(diffs)
    return {"n_rows": int(n_rows), "max_abs_diff": float(diffs.max()), "mean_abs_diff": float(diffs.mean()),
            "n_gt_1e-9": int((diffs > 1e-9).sum()), "n_gt_1e-6": int((diffs > 1e-6).sum()),
            "n_parameters_in_active_part": len(names)}


def check_B():
    from qiskit import qpy
    f = RUN / "prep" / "r1" / "circuit.qpy"
    with open(f, "rb") as fh:
        circs = qpy.load(fh)
    out = {"n_circuits": len(circs), "qpy_sha256": sha256_file(f)}
    c = circs[0]
    used, measured, two_q = set(), [], {}
    op_names = {}
    labels = []
    for inst in c.data:
        op = inst.operation
        qs = [c.find_bit(q).index for q in inst.qubits]
        op_names[op.name] = op_names.get(op.name, 0) + 1
        if getattr(op, "label", None):
            labels.append(op.label)
        if op.name == "barrier":
            continue
        used.update(qs)
        if op.name == "measure":
            measured.append(qs[0])
        elif len(qs) == 2:
            two_q[op.name] = two_q.get(op.name, 0) + 1
    out.update({
        "name": c.name, "num_qubits": c.num_qubits, "num_clbits": c.num_clbits,
        "qregs": [(r.name, r.size) for r in c.qregs], "cregs": [(r.name, r.size) for r in c.cregs],
        "parameters": [p.name for p in c.parameters], "n_parameters": len(c.parameters),
        "metadata": c.metadata, "global_phase": str(c.global_phase),
        "used_physical_qubits": sorted(used), "measured_physical": measured,
        "two_qubit_gate_counts": two_q, "n_two_qubit": int(sum(two_q.values())),
        "depth": int(c.depth()), "count_ops": op_names, "op_labels": labels,
        "layout_is_none": c.layout is None,
        "calibrations": str(getattr(c, "calibrations", None)),
    })
    # compare with the placement record and prepare.json (read after the circuit numbers above are fixed)
    pl = json.loads((ROOT / "results" / "qpu" / "s41_placement_20261211T140252Z.json").read_text(encoding="utf-8"))["selected"]
    prep = json.loads((RUN / "prep" / "r1" / "prepare.json").read_text(encoding="utf-8"))
    out["placement_compare"] = {
        "q8_placement": pl["q8"], "q8_match": sorted(used) == pl["q8"],
        "measured_placement": pl["measured_physical"], "measured_match": measured == [pl["measured_physical"]],
        "cz_placement": pl["cz_count"], "cz_match": two_q.get("cz", 0) == pl["cz_count"],
        "depth_placement": pl["depth"], "depth_match": int(c.depth()) == pl["depth"],
        "sx_placement": pl["sx_count"], "sx_match": op_names.get("sx", 0) == pl["sx_count"],
        "rz_placement": pl["rz_count"], "rz_match": op_names.get("rz", 0) == pl["rz_count"],
        "prepare_used_qubits": prep.get("used_qubits"), "prepare_measured_physical": prep.get("measured_physical"),
        "prepare_q8": prep.get("q8"),
    }
    out["equivalence"] = qpy_equivalence(c, sorted(used), measured[0], n_rows=300)
    raw = f.read_bytes()
    out["ident_hits_in_qpy_bytes"] = {p.decode("latin1"): raw.count(p) for p in IDENT_PATTERNS if raw.count(p)}
    strs = sorted({m.decode("latin1") for m in re.findall(rb"[ -~]{4,}", raw)})
    out["printable_strings_in_qpy"] = strs[:200]
    out["n_printable_strings"] = len(strs)
    return out


# ---------------------------------------------------------------------------------------
# C. input mapping
# ---------------------------------------------------------------------------------------
def numpy_ref_p1(weights, angles):
    """Noise-free p_1 of the logical 8-qubit circuit (3 layers), numpy state vector, batch over inputs."""
    n = angles.shape[0]
    nq = 8
    psi = np.zeros((n,) + (2,) * nq, dtype=complex)
    psi[(slice(None),) + (0,) * nq] = 1.0

    def apply1(psi, U, q):  # U: (2,2) or (n,2,2)
        pm = np.moveaxis(psi, q + 1, -1)
        if U.ndim == 2:
            new = np.einsum("ab,n...b->n...a", U, pm)
        else:
            new = np.einsum("nab,n...b->n...a", U, pm)
        return np.moveaxis(new, -1, q + 1)

    def ry(t):
        t = np.asarray(t, float)
        c, s = np.cos(t / 2), np.sin(t / 2)
        U = np.zeros(t.shape + (2, 2), dtype=complex)
        U[..., 0, 0], U[..., 0, 1], U[..., 1, 0], U[..., 1, 1] = c, -s, s, c
        return U

    def rz(t):
        return np.array([[np.exp(-0.5j * t), 0], [0, np.exp(0.5j * t)]])

    def cnot(psi, c, t):
        idx = [slice(None)] * (nq + 1)
        idx[c + 1] = 1
        sub = psi[tuple(idx)]
        # axes of sub: batch + 7 wires (control axis removed); position of the target wire in sub
        pos = 1 + (t if t < c else t - 1)
        out = psi.copy()
        out[tuple(idx)] = np.flip(sub, axis=pos)
        return out

    for l in range(3):
        for q in range(nq):
            psi = apply1(psi, ry(angles[:, l * nq + q]), q)
        for q in range(nq):
            phi, th, om = weights[l, q]
            U = rz(om) @ ry(np.array(th))[...] @ rz(phi)
            psi = apply1(psi, U, q)
        for q in range(nq):
            psi = cnot(psi, q, (q + 1) % nq)
    prob = np.abs(psi) ** 2
    p1 = prob.sum(axis=tuple(range(2, nq + 1)))[:, 1]  # wire 0 = axis 1
    return p1


def pearson(x, y):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    return float(np.corrcoef(x, y)[0, 1])


def check_C(ref):
    perm = np.random.default_rng([41, 0]).permutation(3000)
    end = json.loads((RUN / "run_end.json").read_text(encoding="utf-8"))
    slots = []
    all_ids = []
    for s in end["slots"]:
        j = s["slot"]
        exp = perm[(j - 1) * 500: j * 500]
        intent = json.loads((RUN / Path(s["bits_file"]).parent / "intent.json").read_text(encoding="utf-8"))
        z = np.load(RUN / s["bits_file"])
        ids_npz = z["input_ids"]
        slots.append({
            "slot": j, "attempt": s["attempt"],
            "perm_eq_intent": bool(np.array_equal(exp, np.array(intent["input_ids"]))),
            "perm_eq_npz_ids": bool(np.array_equal(exp, ids_npz)),
            "intent_eq_npz_ids": bool(np.array_equal(np.array(intent["input_ids"]), ids_npz)),
            "intent_angles_sha256": intent["angles_sha256"], "intent_qpy_sha256": intent["circuit_qpy_sha256"],
            "intent_rows": intent["rows"], "intent_shots": intent["shots"],
        })
        all_ids.append(ids_npz)
    cat = np.concatenate(all_ids)
    coverage_ok = bool(np.array_equal(np.sort(cat), np.arange(3000)))
    # pilot
    pil_ids = np.random.default_rng([41, 2]).choice(500, 16, replace=False)
    pz = np.load(RUN / "attempts" / "a01_pilot" / "bits.npz")
    pil = {"pilot_ids_expected": [int(v) for v in pil_ids], "pilot_ids_npz": [int(v) for v in pz["input_ids"]],
           "equal": bool(np.array_equal(pil_ids, pz["input_ids"])), "pilot_bits_shape": list(pz["bits"].shape)}
    # angles
    ang_path = RUN / "prep" / "r1" / "angles.npy"
    ang = np.load(ang_path)
    sha_ang = sha256_file(ang_path)
    # independent noise-free p_1 from angles rows and dump weights (row i vs dump index i)
    p1_np = numpy_ref_p1(ref["weights"], ang)
    p_dump = np.concatenate([ref["p_exact_dev"][:, 1], ref["p_exact_cal"][:, 1], ref["p_exact_test"][:, 1]])
    dif = np.abs(p1_np - p_dump)
    ang_check = {"angles_shape": list(ang.shape), "angles_sha256": sha_ang,
                 "max_abs_diff_numpy_p1_vs_dump": float(dif.max()),
                 "n_rows_diff_gt_1e-9": int((dif > 1e-9).sum()),
                 "n_rows_diff_gt_1e-6": int((dif > 1e-6).sum())}
    # per-job correlation with hardware bits (row alignment)
    jobs_corr = []
    for s in end["slots"]:
        z = np.load(RUN / s["bits_file"])
        ids = z["input_ids"]
        f1 = z["bits"][:, :, 0].mean(1)
        jobs_corr.append({"slot": s["slot"], "pearson_hw_vs_noisefree_p1": pearson(f1, p_dump[ids]),
                          "pearson_hw_vs_row_shuffled": pearson(f1, p_dump[np.roll(ids, 1)])})
    return {"perm_first5": [int(v) for v in perm[:5]], "slots": slots, "coverage_ok": coverage_ok,
            "pilot": pil, "angles": ang_check, "jobs_corr": jobs_corr}


# ---------------------------------------------------------------------------------------
# D/E. selective certification on stored records
# ---------------------------------------------------------------------------------------
_TABLES = {}


def tables(M, eta):
    """For k = 0..M ones in the first M bits: lower/upper bound of the margin |2 p1 - 1| (two-sided CP at level eta)."""
    key = (M, round(eta, 12))
    if key not in _TABLES:
        k = np.arange(M + 1, dtype=float)
        lo = np.zeros(M + 1)
        hi = np.ones(M + 1)
        pos = k > 0
        lo[pos] = beta.ppf(eta / 2, k[pos], M - k[pos] + 1)
        neg = k < M
        hi[neg] = beta.ppf(1 - eta / 2, k[neg] + 1, M - k[neg])
        a, b = np.abs(2 * lo - 1), np.abs(2 * hi - 1)
        straddle = (lo <= 0.5) & (hi >= 0.5)
        under = np.where(straddle, 0.0, np.minimum(a, b))
        over = np.maximum(a, b)
        _TABLES[key] = (under, over)
    return _TABLES[key]


def decide(policy, dshot, lam, cum, stages):
    """policy: ('fixed', M) or ('ladder', stages). cum[M]: cumulative ones in the first M bits, per input.
    Returns accept (bool), pred (0/1), shots (float)."""
    if policy[0] == "fixed":
        M = policy[1]
        k = cum[M]
        und, _ = tables(M, dshot)
        return und[k] > lam, (2 * k >= M).astype(int), np.full(len(k), float(M))
    st = policy[1]
    n = len(cum[st[0]])
    eta = dshot / len(st)
    acc = np.zeros(n, bool)
    pred = np.zeros(n, int)
    shots = np.full(n, float(st[-1]))
    done = np.zeros(n, bool)
    for M in st:
        k = cum[M]
        und, ove = tables(M, eta)
        a = (~done) & (und[k] > lam)
        d = (~done) & (ove[k] < lam) & (~a)
        acc[a] = True
        pred[a] = (2 * k[a] >= M).astype(int)
        shots[a] = M
        shots[d] = M
        done |= a | d
    acc[~done] = False
    return acc, pred, shots


def cp_one(k, n, a):
    """Clopper-Pearson lower and upper bound, each one-sided with tail probability a."""
    lo = 0.0 if k == 0 else float(beta.ppf(a, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - a, k + 1, n - k))
    return lo, hi


def crosscheck_cp(designs):
    """Cross-check the beta-quantile Clopper-Pearson bounds against scipy.stats.binomtest(...).proportion_ci."""
    from scipy.stats import binomtest
    worst = 0.0
    n = 0
    for M, etas in ((64, (0.01, 0.05, 0.10)), (128, (0.01, 0.05, 0.10)), (256, (0.01, 0.05, 0.10, 0.10 / 3, 0.05 / 3, 0.01 / 3))):
        for eta in etas:
            for k in range(M + 1):
                ci = binomtest(k, M).proportion_ci(confidence_level=1 - eta, method="exact")
                lo = 0.0 if k == 0 else float(beta.ppf(eta / 2, k, M - k + 1))
                hi = 1.0 if k == M else float(beta.ppf(1 - eta / 2, k + 1, M - k))
                worst = max(worst, abs(ci.low - lo), abs(ci.high - hi))
                n += 1
    worst_dep = 0.0
    n_dep = 0
    for key, d in designs.items():
        for B, v in d["deploy"].items():
            if v.get("deployed") and v["test_accepted"] > 0:
                k, m = v["test_errors"], v["test_accepted"]
                ci1 = binomtest(k, m).proportion_ci(confidence_level=0.90, method="exact")
                ci2 = binomtest(k, m).proportion_ci(confidence_level=0.95, method="exact")
                worst_dep = max(worst_dep, abs(ci1.low - v["cp_one_sided_lower"]), abs(ci1.high - v["cp_one_sided_upper"]),
                                abs(ci2.low - v["cp_two_sided_lower"]), abs(ci2.high - v["cp_two_sided_upper"]))
                n_dep += 1
    return {"n_interval_tables": n, "max_abs_diff_tables": worst, "n_deployed_intervals": n_dep,
            "max_abs_diff_deployed": worst_dep}


def make_cum(bits, Ms):
    c = np.cumsum(bits.astype(np.int64), axis=1)
    return {M: c[:, M - 1] for M in Ms}


def run_design(name, rec, y, idx, alpha, level, policies, ratio_cal_dev, Ms_used, cal_subset=None, verbose=True):
    """rec: (3000, R) bit records in the reference order (dev 0..499, cal 500..1999, test 2000..2999).
    idx: dict 'dev','cal','test' -> index arrays into the reference order. policies: list of policy tuples,
    chain = (policy index) * 3 + (dshot index)."""
    cum = {s: make_cum(rec[idx[s]], Ms_used) for s in ("dev", "cal", "test")}
    yv = {s: y[s] for s in ("dev", "cal", "test")}
    n_dev, n_cal, n_test = len(idx["dev"]), len(idx["cal"]), len(idx["test"])
    need = 2 * math.ceil(math.log(level) / math.log(1 - alpha))
    chains = []
    for pi, pol in enumerate(policies):
        for di, dsh in enumerate(DSHOTS):
            c = pi * len(DSHOTS) + di
            # start point from development records
            m_dev = []
            for lam in LAMBDAS:
                a, _, _ = decide(pol, dsh, lam, cum["dev"], None)
                m_dev.append(int(a.sum()))
            m_dev = np.array(m_dev)
            ok = [h for h in range(len(LAMBDAS)) if m_dev[h] * ratio_cal_dev >= need]
            start = max(ok) if ok else None
            rec_c = {"chain": c, "policy": [pol[0], list(pol[1]) if isinstance(pol[1], tuple) else pol[1]],
                     "dshot": dsh, "start_h": start, "start_lambda": float(LAMBDAS[start]) if start is not None else None,
                     "m_dev_at_start": int(m_dev[start]) if start is not None else None, "nodes": [], "n_certified": 0}
            if start is not None:
                for h in range(start, -1, -1):
                    a, p_, s_ = decide(pol, dsh, LAMBDAS[h], cum["cal"], None)
                    m = int(a.sum())
                    k = int((p_[a] != yv["cal"][a]).sum())
                    pval = 1.0 if m == 0 else float(binom.cdf(k, m, alpha))
                    rej = pval <= level
                    node = {"h": h, "lambda": float(LAMBDAS[h]), "m": m, "k": k, "p": pval, "reject": bool(rej),
                            "cost": float(s_.mean()), "cov": m / n_cal,
                            "risk_upper_onesided95": (cp_one(k, m, 0.05)[1] if m else None),
                            # one-sided Clopper-Pearson upper bound at tail probability = chain level
                            # (p <= level  <=>  this bound <= alpha). The plan does not define the stored
                            # column "cal_risk_upper"; the first run assumed 0.05 and disagreed (see report).
                            "risk_upper_at_chain_level": (cp_one(k, m, level)[1] if m else None)}
                    rec_c["nodes"].append(node)
                    if not rej:
                        break
                    rec_c["n_certified"] += 1
            chains.append(rec_c)
    certified = []
    for rc in chains:
        for nd in rc["nodes"][:rc["n_certified"]]:
            certified.append({"chain": rc["chain"], "h": nd["h"], "lambda": nd["lambda"], "m": nd["m"],
                              "k": nd["k"], "p": nd["p"],
                              "cost": nd["cost"], "dshot": rc["dshot"], "policy": rc["policy"]})
    n_cert = len(certified)
    deploy = {}
    for B in (64, 128, 256):
        cands = [c for c in certified if c["cost"] <= B + 1e-9]
        if not cands:
            if certified:
                deploy[str(B)] = {"deployed": False, "reason": "certified exist but none within budget"}
            else:
                deploy[str(B)] = {"deployed": False, "reason": "no certified configuration"}
            continue
        best = sorted(cands, key=lambda c: (-c["m"], c["chain"], -c["h"]))[0]
        pol = policies[best["chain"] // len(DSHOTS)]
        a, p_, s_ = decide(pol, best["dshot"], best["lambda"], cum["test"], None)
        m = int(a.sum())
        k = int((p_[a] != yv["test"][a]).sum())
        lo1, hi1 = cp_one(k, m, 0.05) if m else (None, None)
        lo2, hi2 = cp_one(k, m, 0.025) if m else (None, None)
        deploy[str(B)] = {
            "deployed": True, "chain": best["chain"], "policy": best["policy"], "dshot": best["dshot"],
            "lambda": best["lambda"], "cal_m": best["m"], "cal_k": best["k"], "cal_p": best["p"],
            "cal_cov": best["m"] / n_cal, "cal_cost": best["cost"],
            "test_accepted": m, "test_errors": k, "test_cov": m / n_test,
            "test_risk": (k / m) if m else None, "cp_one_sided_lower": lo1, "cp_one_sided_upper": hi1,
            "cp_two_sided_lower": lo2, "cp_two_sided_upper": hi2, "mean_test_shots": float(s_.mean()),
            "risk_le_alpha": (k / m <= alpha) if m else None,
        }
    return {"name": name, "alpha": alpha, "level": level, "need_m_cal_x_ratio": need,
            "n_dev": n_dev, "n_cal": n_cal, "n_test": n_test, "chains": chains,
            "n_certified": n_cert, "deploy": deploy}

# ---------------------------------------------------------------------------------------
# comparison against the stored analysis
# ---------------------------------------------------------------------------------------
def pname(pol):
    return "ladder" if pol[0] == "ladder" else f"M{pol[1]}"


def close(a, b, rel=1e-9):
    if a is None or b is None:
        return a is None and b is None
    return abs(a - b) <= rel * max(1.0, abs(a), abs(b))


class Rows:
    def __init__(self):
        self.rows = []

    def add(self, item, stored, mine, kind="num"):
        if kind == "num":
            ok = close(stored, mine)
        else:
            ok = stored == mine
        self.rows.append({"item": item, "stored": stored, "recomputed": mine, "match": bool(ok)})

    def summary(self):
        n = len(self.rows)
        bad = [r for r in self.rows if not r["match"]]
        return {"n": n, "n_match": n - len(bad), "n_mismatch": len(bad), "mismatches": bad}


def compare_analysis(mine, stored, label, rows, designs=("D0", "D1", "D2")):
    for dk in designs:
        for tk, tm in (("primary", "primary"), ("auxiliary", "aux")):
            s = stored[dk][tk]
            m = mine[f"{dk}_{tm}"]
            tag = f"{label} {dk} {tk}"
            rows.add(tag + " alpha", s["alpha"], m["alpha"])
            rows.add(tag + " level", s["level"], m["level"])
            rows.add(tag + " min accepted at zero errors", s["cal_accepted_min_if_zero_errors"], m["need_m_cal_x_ratio"] // 2)
            rows.add(tag + " n_certified", s["n_certified"], m["n_certified"])
            for sc, mc in zip(s["chains"], m["chains"]):
                nm = f"{tag} chain{mc['chain']}"
                rows.add(nm + " policy", sc["policy"], pname(mc["policy"]) if mc["policy"][0] == "ladder" else f"M{mc['policy'][1]}", "eq")
                rows.add(nm + " dshot", sc["dshot"], mc["dshot"])
                st = sc["start"]
                if st is None:
                    rows.add(nm + " start", None, mc["start_lambda"], "eq")
                else:
                    n0 = mc["nodes"][0]
                    rows.add(nm + " start threshold", st["threshold"], mc["start_lambda"])
                    rows.add(nm + " dev_accepted", st["dev_accepted"], mc["m_dev_at_start"])
                    rows.add(nm + " first cal_accepted", st["cal_accepted"], n0["m"])
                    rows.add(nm + " first cal_errors", st["cal_errors"], n0["k"])
                    rows.add(nm + " first pvalue", st["pvalue"], n0["p"])
                    rows.add(nm + " first cal_risk_upper (one-sided CP, tail = chain level)", st["cal_risk_upper"],
                             n0["risk_upper_at_chain_level"])
                rows.add(nm + " n_certified", sc["n_certified"], mc["n_certified"])
            for B in ("64", "128", "256"):
                sb = s["by_budget"][B]
                mb = m["deploy"][B]
                nm = f"{tag} B{B}"
                if sb is None or not mb["deployed"]:
                    rows.add(nm + " deployed", sb is not None, mb["deployed"], "eq")
                    continue
                rows.add(nm + " deployed", True, True, "eq")
                rows.add(nm + " policy", sb["policy"], pname(mb["policy"]) if mb["policy"][0] == "ladder" else f"M{mb['policy'][1]}", "eq")
                rows.add(nm + " dshot", sb["dshot"], mb["dshot"])
                rows.add(nm + " threshold", sb["threshold"], mb["lambda"])
                rows.add(nm + " cal_accepted", sb["cal_accepted"], mb["cal_m"])
                rows.add(nm + " cal_errors", sb["cal_errors"], mb["cal_k"])
                rows.add(nm + " cal_mean_shots", sb["cal_mean_shots"], mb["cal_cost"])
                rows.add(nm + " pvalue", sb["pvalue"], mb["cal_p"])
                rows.add(nm + " test_accepted", sb["test_accepted"], mb["test_accepted"])
                rows.add(nm + " test_errors", sb["test_errors"], mb["test_errors"])
                rows.add(nm + " test_coverage", sb["test_coverage"], mb["test_cov"])
                rows.add(nm + " test_risk", sb["test_risk"], mb["test_risk"])
                rows.add(nm + " one-sided lower", sb["test_risk_lower_onesided95"], mb["cp_one_sided_lower"])
                rows.add(nm + " one-sided upper", sb["test_risk_upper_onesided95"], mb["cp_one_sided_upper"])
                rows.add(nm + " two-sided lower", sb["test_risk_twosided95"][0], mb["cp_two_sided_lower"])
                rows.add(nm + " two-sided upper", sb["test_risk_twosided95"][1], mb["cp_two_sided_upper"])
                rows.add(nm + " test_mean_shots", sb["test_mean_shots"], mb["mean_test_shots"])
                rows.add(nm + " risk<=alpha", sb["test_risk_at_or_below_target"], mb["risk_le_alpha"], "eq")


def all_designs(rec, y, idx, alpha_p, alpha_a, d2_cal, designs=("D0", "D1", "D2")):
    pol4 = [("fixed", 64), ("fixed", 128), ("fixed", 256), ("ladder", (64, 128, 256))]
    pol1 = [("fixed", 64)]
    res = {}
    for tname, alpha in (("primary", alpha_p), ("aux", alpha_a)):
        if "D0" in designs:
            res[f"D0_{tname}"] = run_design(f"D0_{tname}", rec, y, idx, alpha, DELTA / 36, pol4, 3.0, (64, 128, 256))
        if "D1" in designs:
            res[f"D1_{tname}"] = run_design(f"D1_{tname}", rec[:, :64], y, idx, alpha, DELTA / 9, pol1, 3.0, (64,))
        if "D2" in designs:
            idx2 = {"dev": idx["dev"], "cal": idx["cal"][d2_cal], "test": idx["test"]}
            y2 = {"dev": y["dev"], "cal": y["cal"][d2_cal], "test": y["test"]}
            res[f"D2_{tname}"] = run_design(f"D2_{tname}", rec, y2, idx2, alpha, DELTA / 36, pol4, 390 / 500, (64, 128, 256))
    return res


# ---------------------------------------------------------------------------------------
# G. transcription of the evidence document
# ---------------------------------------------------------------------------------------
POLDOC = {"M64": "고정 64", "M128": "고정 128", "M256": "고정 256", "ladder": "사다리 (64, 128, 256)"}
TGTDOC = {"primary": "주 목표", "auxiliary": "보조 목표"}


def g3(x):
    return f"{x:.3g}"


def cfgtxt(b):
    return f"{POLDOC[b['policy']]}, δ_shot = {b['dshot']}, λ = {b['threshold']}"


def main_row(dk, tk, B, sb, none_text="인증된 구성 없음"):
    if sb is None:
        return f"| {dk} | {TGTDOC[tk]} | {B} | {none_text} | | | | | | | |"
    return (f"| {dk} | {TGTDOC[tk]} | {B} | {cfgtxt(sb)} | {sb['test_accepted']} | {sb['test_errors']} | "
            f"{sb['test_coverage']:.4f} | {sb['test_risk']:.4f} | {sb['test_risk_lower_onesided95']:.4f} | "
            f"{sb['test_risk_upper_onesided95']:.4f} | {sb['test_mean_shots']:.1f} |")


def chain_row(ch):
    st = ch["start"]
    return (f"| {POLDOC[ch['policy']]} | {ch['dshot']} | {st['threshold']} | {st['dev_accepted']} | {st['cal_accepted']} | "
            f"{st['cal_errors']} | {g3(st['pvalue'])} | {st['cal_risk_upper']:.4f} | {ch['n_certified']} |")


def check_doc(doc_path, stored, gate, shuffled, rows, root):
    lines = doc_path.read_text(encoding="utf-8").splitlines()
    lineset = set(lines)
    text = "\n".join(lines)
    A = stored["analysis"]["analyses"]

    def need_line(item, expected):
        rows.add(item, "present in doc" if expected in lineset else "ABSENT: " + expected[:90], "present in doc", "eq")

    def need_text(item, expected):
        rows.add(item, "present in doc" if expected in text else "ABSENT: " + expected[:90], "present in doc", "eq")

    # main table (three designs, two targets, three budgets)
    for dk in ("D0", "D1", "D2"):
        for tk in ("primary", "auxiliary"):
            for B in ("64", "128", "256"):
                need_line(f"doc main table {dk} {tk} B{B}", main_row(dk, tk, B, A[dk][tk]["by_budget"][B]))
    # chain tables (hardware)
    for dk in ("D0", "D1", "D2"):
        for tk in ("primary", "auxiliary"):
            a = A[dk][tk]
            hdr = f"{dk}, {TGTDOC[tk]}."
            rows.add(f"doc chain header {dk} {tk}", hdr in lineset, True, "eq")
            need_text(f"doc chain intro {dk} {tk}",
                      f"사슬 수준 {a['level']:.6g}, 오류 0일 때 인증에 필요한 최소 교정 수락 수 {a['cal_accepted_min_if_zero_errors']}, 인증된 구성 {a['n_certified']}개.")
            for ci, ch in enumerate(a["chains"]):
                need_line(f"doc chain row {dk} {tk} chain{ci}", chain_row(ch))
    # gate tables
    G = gate["analyses"]
    for dk in ("D0", "D1", "D2"):
        for tk in ("primary", "auxiliary"):
            a = G[dk][tk]
            for B in ("64", "128", "256"):
                need_line(f"doc gate main {dk} {tk} B{B}", main_row(dk, tk, B, a["by_budget"][B]))
            need_text(f"doc gate chain intro {dk} {tk}",
                      f"사슬 수준 {a['level']:.6g}, 오류 0일 때 인증에 필요한 최소 교정 수락 수 {a['cal_accepted_min_if_zero_errors']}, 인증된 구성 {a['n_certified']}개.")
            for ci, ch in enumerate(a["chains"]):
                need_line(f"doc gate chain row {dk} {tk} chain{ci}", chain_row(ch))
    # shuffled
    for tk in ("primary", "auxiliary"):
        for B in ("64", "128", "256"):
            sb = shuffled["D0"][tk]["by_budget"][B]
            need_line(f"doc shuffled {tk} B{B}", main_row("D0", tk, B, sb, "그 예산 안에 인증된 구성 없음"))
    # H1 text
    b = A["D0"]["primary"]["by_budget"]["256"]
    need_text("doc H1 config", f"배포 구성: 사다리 (64, 128, 256), δ_shot = {b['dshot']}, λ = {b['threshold']}"
                              f"(교정 수락 {b['cal_accepted']:,}, 교정 오류 {b['cal_errors']}, 교정 평균 샷 {b['cal_mean_shots']:.1f}).")
    need_text("doc H1 test", f"시험 수락 {b['test_accepted']}, 시험 오류 {b['test_errors']}, 시험 커버리지 {b['test_coverage']:.4f}, "
                             f"선택 위험 점추정 {b['test_risk']:.4f}, 단측 95% Clopper-Pearson 하한 {b['test_risk_lower_onesided95']:.4f}, "
                             f"상한 {b['test_risk_upper_onesided95']:.4f}, 양측 95% 구간 [{b['test_risk_twosided95'][0]:.4f}, {b['test_risk_twosided95'][1]:.4f}], "
                             f"시험 평균 샷 {b['test_mean_shots']:.1f}")
    a_hw = A["D0"]["primary"]["alpha"]
    need_text("doc alpha_hw", f"α_hw = {a_hw:.4f}.")
    need_text("doc hw dev error", f"하드웨어 개발 오류율 {stored['analysis']['dev_error']:.4f}")
    need_text("doc aux alpha", f"보조 목표 α {stored['auxiliary_alpha']:.4f}")
    bh = A["D0"]["auxiliary"]["by_budget"]["256"]
    need_text("doc H3 config", f"배포 구성: 고정 256, δ_shot = {bh['dshot']}, λ = {bh['threshold']}"
                              f"(교정 수락 {bh['cal_accepted']:,}, 교정 오류 {bh['cal_errors']}, 교정 평균 샷 {bh['cal_mean_shots']:.1f}).")
    # H2 tables
    for tk, dnames in (("primary", "H2"), ("auxiliary", "H3")):
        for dk, ncal in (("D1", "1,500"), ("D2", "390")):
            for B in ("64", "128", "256"):
                sb = A[dk][tk]["by_budget"][B]
                s0 = A["D0"][tk]["by_budget"][B]
                if sb is None:
                    expect = f"| {dk} | {ncal} | {B} | 인증된 구성 없음 | 없음 | {s0['test_coverage']:.4f} | 없음 |"
                else:
                    expect = (f"| {dk} | {ncal} | {B} | {cfgtxt(sb)} | {sb['test_coverage']:.4f} | {s0['test_coverage']:.4f} | "
                              f"{sb['test_coverage'] - s0['test_coverage']:+.4f} |")
                need_line(f"doc {dnames} table {dk} {tk} B{B}", expect)
    # description
    c = stored["comparison"]
    need_text("doc comparison dev errors", f"개발 오류율은 하드웨어 {c['dev_error']['hardware']:.4f}, S40 모형(k = 1) {c['dev_error']['model_k1']:.4f}, 잡음 없음 {c['dev_error']['noise_free']:.4f}다.")
    need_text("doc comparison r and slope", f"피어슨 상관은 {c['pearson_r']['model_k1']:.4f}, 하드웨어 마진을 모형 마진에 원점을 지나는 최소제곱으로 회귀한 기울기는 {c['margin_slope_through_origin']['model_k1']:.4f}다(잡음 없는 p_1에 대해서는 {c['pearson_r']['noise_free']:.4f}, {c['margin_slope_through_origin']['noise_free']:.4f}).")
    need_text("doc comparison coverage", f"시험 커버리지는 하드웨어 {c['d0_primary_b256_test_coverage']['hardware']:.4f}, 모형 모의 {c['d0_primary_b256_test_coverage']['model_simulation']:.4f}다.")
    need_text("doc gate margin retention", f"마진 유지율(모형 마진을 잡음 없는 마진에 원점을 지나는 최소제곱으로 회귀한 기울기) {gate['margin_retention']:.4f}. 모의 개발 오류율 {gate['dev_error']:.4f}.")
    need_text("doc shuffled dev error", f"섞은 기록의 개발 오류율 {shuffled['dev_error']:.4f}.")
    # job table
    end = json.loads((RUN / "run_end.json").read_text(encoding="utf-8"))
    for at in end["attempts"]:
        kind = "사전 잡" if at["kind"] == "pilot" else "주 잡"
        slot = "" if at["slot"] is None else str(at["slot"])
        verdict = at["pilot_verdict"] or ""
        resub = "" if at["resubmission_of"] is None else str(at["resubmission_of"])
        need_line(f"doc job row attempt{at['attempt']}",
                  f"| {at['attempt']} | {kind} | {slot} | `{at['job_id']}` | {at['status']} | {at['charged_seconds']:.1f} | {verdict} | {resub} |")
    # input-file SHA table
    where = {
        "cc_s41_qpu_hardware_ibm_kingston_20261211.json": root / "results",
        "06_audit_response_plan_v18c.md": root / "docs" / "03_protocols",
        "qpu/s41_gate_20261211T140252Z.json": root / "results",
        "instances/cc_sb_ts_seed0.npz": root / "results",
        "instances/cc_sb_ts_dn1_s41_seed0.npz": root / "results",
        "sb_ts_dn1/seed0.json": root / "results" / "device_noise",
        "sb_ts_dn1_s41/seed0.json": root / "results" / "device_noise",
        "run_end.json": RUN,
    }
    for ln in lines:
        m = re.match(r"^\| `([^`]+)` \| `([0-9a-f]{64})` \|$", ln)
        if not m:
            continue
        rel, h = m.group(1), m.group(2)
        base = where.get(rel, RUN if rel.startswith("attempts/") else None)
        if rel.startswith("qpu/"):
            base = root / "results"
        f = (base / rel) if base is not None else None
        got = sha256_file(f) if f is not None and f.exists() else "FILE NOT FOUND"
        rows.add(f"doc input SHA {rel}", h, got, "eq")
    # code SHA line
    scripts = {"cc_s41_qpu.py": root / "scripts" / "20_analysis" / "cc_s41_qpu.py",
               "qpu_circuit.py": root / "scripts" / "10_experiments" / "qpu_circuit.py",
               "qpu_s41_run.py": root / "scripts" / "10_experiments" / "qpu_s41_run.py",
               "qpu_snapshot.py": root / "scripts" / "10_experiments" / "qpu_snapshot.py",
               "run_spambase.py": root / "scripts" / "10_experiments" / "run_spambase.py"}
    for nm, f in scripts.items():
        got = sha256_file(f) if f.exists() else "FILE NOT FOUND"
        need_text(f"doc code SHA {nm}", f"`{nm}` `{got}`")
    gen = root / "scripts" / "20_analysis" / "cc_s41_doc.py"
    need_text("doc generator SHA", f"SHA-256 `{sha256_file(gen)}`")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="path of the JSON file to write (outside results/)")
    ap.add_argument("--skip", nargs="*", default=[], help="checks to skip, e.g. B")
    a = ap.parse_args()
    out = {}
    ref = {k: np.load(DUMP_REF)[k] for k in np.load(DUMP_REF).files}
    dn1 = {k: np.load(DUMP_DN1)[k] for k in np.load(DUMP_DN1).files}
    out["dump_sha256"] = {"ref": sha256_file(DUMP_REF), "dn1": sha256_file(DUMP_DN1)}

    if "A" not in a.skip:
        out["A"] = check_A()
        log("A done")
    if "B" not in a.skip:
        out["B"] = check_B()
        log("B done")
    if "C" not in a.skip:
        out["C"] = check_C(ref)
        log("C done")

    # assemble hardware records in the reference order (dev 0..499, cal 500..1999, test 2000..2999)
    rec = np.full((3000, R), 255, dtype=np.uint8)
    seen = np.zeros(3000, int)
    end = json.loads((RUN / "run_end.json").read_text(encoding="utf-8"))
    for s in end["slots"]:
        z = np.load(RUN / s["bits_file"])
        ids = z["input_ids"]
        rec[ids] = z["bits"][:, :, 0]
        seen[ids] += 1
    assert (seen == 1).all() and (rec <= 1).all()
    y = {"dev": ref["y_dev"].astype(int), "cal": ref["y_cal"].astype(int), "test": ref["y_test"].astype(int)}
    idx = {"dev": np.arange(0, 500), "cal": np.arange(500, 2000), "test": np.arange(2000, 3000)}

    # hardware development error (256-shot majority, tie counts as 1)
    k256 = rec.sum(1).astype(int)
    pred256 = (2 * k256 >= R).astype(int)
    hw_dev_err = float((pred256[idx["dev"]] != y["dev"]).mean())
    nf_dev_err = float((ref["p_exact_dev"].argmax(1) != y["dev"]).mean())
    alpha_hw = 0.8 * hw_dev_err
    alpha_aux = 0.8 * nf_dev_err
    out["targets"] = {"hw_dev_err": hw_dev_err, "hw_dev_errors": int((pred256[idx["dev"]] != y["dev"]).sum()),
                      "n_dev_ties": int((2 * k256[idx["dev"]] == R).sum()), "alpha_hw": alpha_hw,
                      "nf_dev_err": nf_dev_err, "alpha_aux": alpha_aux,
                      "hw_cal_err": float((pred256[idx["cal"]] != y["cal"]).mean()),
                      "hw_test_err": float((pred256[idx["test"]] != y["test"]).mean())}
    log("targets", out["targets"])

    # D2: 390 calibration inputs = first 390 of default_rng([41, 1]).permutation(1500); counts do not depend on their order
    perm_cal = np.random.default_rng([41, 1]).permutation(N_CAL)
    d2_cal = np.sort(perm_cal[:390])
    out["D2_subset_first10"] = [int(v) for v in perm_cal[:10]]
    out["designs"] = all_designs(rec, y, idx, alpha_hw, alpha_aux, d2_cal)
    log("hardware designs done")
    out["cp_crosscheck"] = crosscheck_cp(out["designs"])
    log("cp crosscheck", out["cp_crosscheck"])

    # F. descriptive comparison
    f1 = rec.mean(1)
    mh = 2 * f1 - 1
    desc = {}
    p1s = {}
    for nm, d in (("model_dn1", dn1), ("noise_free", ref)):
        p1 = np.concatenate([d["p_exact_dev"][:, 1], d["p_exact_cal"][:, 1], d["p_exact_test"][:, 1]])
        p1s[nm] = p1
        mm = 2 * p1 - 1
        desc[nm] = {"pearson": pearson(f1, p1), "slope_through_origin": float((mh * mm).sum() / (mm * mm).sum()),
                    "dev_error_argmax": float((d["p_exact_dev"].argmax(1) != y["dev"]).mean())}
    mm_model = 2 * p1s["model_dn1"] - 1
    mm_nf = 2 * p1s["noise_free"] - 1
    desc["margin_retention_model_on_noisefree"] = float((mm_model * mm_nf).sum() / (mm_nf * mm_nf).sum())
    out["F"] = desc
    out["mean_hw_freq"] = float(f1.mean())

    # gate (records drawn from the model probabilities, plan section 3 "pre-run gate")
    rng_g = np.random.default_rng([41, 3])
    gate_rec = (rng_g.random((3000, R)) < p1s["model_dn1"][:, None]).astype(np.uint8)
    kg = gate_rec.sum(1).astype(int)
    pg = (2 * kg >= R).astype(int)
    g_dev_err = float((pg[idx["dev"]] != y["dev"]).mean())
    out["gate"] = {"dev_error": g_dev_err, "alpha": 0.8 * g_dev_err}
    out["gate_designs"] = all_designs(gate_rec, y, idx, 0.8 * g_dev_err, alpha_aux, d2_cal)
    log("gate designs done")

    # shot-order sensitivity (D0 only): per input default_rng([41, 4, input number]) permutes the 256 bits
    rec_sh = np.empty_like(rec)
    for i in range(3000):
        rec_sh[i] = rec[i][np.random.default_rng([41, 4, i]).permutation(R)]
    ksh = rec_sh.sum(1).astype(int)
    psh = (2 * ksh >= R).astype(int)
    sh_dev_err = float((psh[idx["dev"]] != y["dev"]).mean())
    out["shuffled"] = {"dev_error": sh_dev_err}
    out["shuffled_designs"] = all_designs(rec_sh, y, idx, 0.8 * sh_dev_err, alpha_aux, d2_cal, designs=("D0",))
    log("shuffled designs done")

    # comparison with the stored analysis and the evidence document
    stored = json.loads((ROOT / "results" / "cc_s41_qpu_hardware_ibm_kingston_20261211.json").read_text(encoding="utf-8"))
    gate_stored = json.loads((ROOT / "results" / "qpu" / "s41_gate_20261211T140252Z.json").read_text(encoding="utf-8"))
    rows_hw, rows_gate, rows_sh, rows_misc, rows_doc = Rows(), Rows(), Rows(), Rows(), Rows()
    compare_analysis(out["designs"], stored["analysis"]["analyses"], "hardware", rows_hw)
    compare_analysis(out["gate_designs"], gate_stored["analyses"], "gate", rows_gate)
    compare_analysis(out["shuffled_designs"], stored["shuffled_d0"], "shuffled", rows_sh, designs=("D0",))
    c = stored["comparison"]
    rows_misc.add("hardware dev error", stored["analysis"]["dev_error"], hw_dev_err)
    rows_misc.add("auxiliary alpha", stored["auxiliary_alpha"], alpha_aux)
    rows_misc.add("dev error model k=1", c["dev_error"]["model_k1"], desc["model_dn1"]["dev_error_argmax"])
    rows_misc.add("dev error noise free", c["dev_error"]["noise_free"], desc["noise_free"]["dev_error_argmax"])
    rows_misc.add("pearson model", c["pearson_r"]["model_k1"], desc["model_dn1"]["pearson"])
    rows_misc.add("pearson noise free", c["pearson_r"]["noise_free"], desc["noise_free"]["pearson"])
    rows_misc.add("slope model", c["margin_slope_through_origin"]["model_k1"], desc["model_dn1"]["slope_through_origin"])
    rows_misc.add("slope noise free", c["margin_slope_through_origin"]["noise_free"], desc["noise_free"]["slope_through_origin"])
    rows_misc.add("gate margin retention", gate_stored["margin_retention"], desc["margin_retention_model_on_noisefree"])
    rows_misc.add("gate dev error", gate_stored["dev_error"], g_dev_err)
    rows_misc.add("shuffled dev error", stored["shuffled_d0"]["dev_error"], sh_dev_err)
    rows_misc.add("model simulation D0 primary B256 test coverage", c["d0_primary_b256_test_coverage"]["model_simulation"],
                  out["gate_designs"]["D0_primary"]["deploy"]["256"]["test_cov"])
    rows_misc.add("hardware D0 primary B256 test coverage", c["d0_primary_b256_test_coverage"]["hardware"],
                  out["designs"]["D0_primary"]["deploy"]["256"]["test_cov"])
    # the stored ids live in the reference index space 0..2999 (calibration inputs start at 500)
    rows_misc.add("d2_input_ids (order and values, stored = 500 + position in calibration split)",
                  stored["d2_input_ids"], [int(v) + 500 for v in perm_cal[:390]], "eq")
    check_doc(ROOT / "docs" / "02_evidence" / "54_s41_qpu_results_v02.md", stored, gate_stored, stored["shuffled_d0"], rows_doc, ROOT)
    out["compare"] = {"hardware": rows_hw.summary(), "gate": rows_gate.summary(), "shuffled": rows_sh.summary(),
                      "misc": rows_misc.summary(), "doc": rows_doc.summary()}
    out["compare_rows_misc"] = rows_misc.rows
    out["compare_rows_doc"] = rows_doc.rows
    for k, v in out["compare"].items():
        log("compare", k, "n", v["n"], "match", v["n_match"], "mismatch", v["n_mismatch"])
        for r in v["mismatches"][:40]:
            log("   MISMATCH", json.dumps(r, ensure_ascii=False)[:300])

    Path(a.out).write_text(json.dumps(out, indent=1, ensure_ascii=False,
                                      default=lambda o: o.item() if hasattr(o, "item") else str(o)), encoding="utf-8")
    log("written", a.out)


if __name__ == "__main__":
    main()
