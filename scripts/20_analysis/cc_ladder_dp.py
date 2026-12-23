# -*- coding: utf-8 -*-
"""Exact per-input quantities of the manuscript ladder and of fixed budgets (no Monte Carlo).

Theory: docs/01_narrative/03_theory_measurement_cost_v01.md section 4 (U and E[N] dynamic programme,
judged correct by the proof audit docs/05_review/09_fable_proof_audit_measurement_cost_v01.md).
Plan: docs/03_protocols/06_audit_response_plan_v10.md section 4 (S7) and section 3.5 test (vi) of S6.

The ladder is `cc_e2_heterogeneity.ladder_decide`: cumulative stages 64, 128, 256, 512, 1024, the
Clopper-Pearson interval at level 1 - delta_shot / 5 from `cc_risk_control.cp_bounds`, pushed through
`cc_risk_control.margin_interval`. At stage s an input is accepted if the lower margin > lambda and deferred
if the upper margin < lambda (the two sets are disjoint); otherwise it continues. After the last stage an
unresolved input is deferred and has used 1024 shots. A fixed budget M accepts when the lower margin of the
interval at level 1 - delta_shot exceeds lambda (`cc_e2_heterogeneity.fixed_decide`).

For an input with class-1 probability p the partial probabilities f_s(k) = P(K_s = k, not stopped before s)
obey f_1 = Bin(M_1, p), f_{s+1} = (f_s restricted to the continue set) * Bin(M_{s+1} - M_s, p) (convolution;
the increments are independent, assumption (S) of the note). Then
    a(p)         = sum_s sum_{k in Acc_s} f_s(k)
    E[N 1{A=1}]  = sum_s M_s sum_{k in Acc_s} f_s(k)
    E[N 1{A=0}]  = sum_s M_s sum_{k in Def_s} f_s(k) + M_S sum_{k in Cont_S} f_S(k)
This module imports the analysis functions unmodified and is imported by the S7 script and by the S6
contract test (vi); the S6 script does not import it.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.stats import binom

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cc_risk_control import cp_bounds, margin_interval, STAGES, INCR, MMAX  # noqa: E402


def ladder_stage_sets(lam: float, dshot: float):
    """Per stage: (accept mask over k = 0..M_s, defer mask over k = 0..M_s), as in ladder_decide."""
    eta = dshot / len(STAGES)
    out = []
    for M in STAGES:
        k = np.arange(M + 1, dtype=float)
        lo, hi = cp_bounds(k, M, eta)
        und, ove = margin_interval(lo, hi)
        acc = und > lam
        dfr = (ove < lam) & ~acc
        out.append((acc, dfr))
    return out


def ladder_exact(p1, lam: float, dshot: float):
    """Exact (accept probability, E[N 1{A=1}], E[N 1{A=0}]) per input for the manuscript ladder.

    p1: array of class-1 probabilities. Returns three float arrays of the same length.
    """
    p1 = np.asarray(p1, dtype=float)
    sets = ladder_stage_sets(lam, dshot)
    n = len(p1)
    a = np.zeros(n)
    n_acc = np.zeros(n)
    n_rej = np.zeros(n)
    for i, p in enumerate(p1):
        f = binom.pmf(np.arange(INCR[0] + 1), INCR[0], p)
        for s, M in enumerate(STAGES):
            acc, dfr = sets[s]
            pa = float(f[acc].sum())
            pd = float(f[dfr].sum())
            a[i] += pa
            n_acc[i] += M * pa
            n_rej[i] += M * pd
            cont = f.copy()
            cont[acc | dfr] = 0.0
            if s == len(STAGES) - 1:
                n_rej[i] += MMAX * float(cont.sum())
                break
            inc = INCR[s + 1]
            f = np.convolve(cont, binom.pmf(np.arange(inc + 1), inc, p))
    return a, n_acc, n_rej


def fixed_accept_set(M: int, lam: float, dshot: float):
    """Accept mask over k = 0..M of the fixed budget M (fixed_decide)."""
    k = np.arange(M + 1, dtype=float)
    lo, hi = cp_bounds(k, M, dshot)
    und, _ = margin_interval(lo, hi)
    return und > lam


def fixed_accept_prob(p1, M: int, lam: float, dshot: float, chunk: int = 2000):
    """Exact acceptance probability per input of the fixed budget M."""
    p1 = np.asarray(p1, dtype=float)
    acc = fixed_accept_set(M, lam, dshot)
    ks = np.arange(M + 1)[acc]
    out = np.empty(len(p1))
    for i in range(0, len(p1), chunk):
        pp = p1[i:i + chunk]
        out[i:i + chunk] = binom.pmf(ks[None, :], M, pp[:, None]).sum(axis=1) if len(ks) else 0.0
    return out
