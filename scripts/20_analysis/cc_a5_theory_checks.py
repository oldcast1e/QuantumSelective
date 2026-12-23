# -*- coding: utf-8 -*-
"""A5 theory checks for the shot-faithfulness theorem (plan v03, section 4.5).

Modes
-----
exhaustive  A5-1 auxiliary check: a Clopper-Pearson interval at level 1-eta (eta < 1) always
            contains k/M. Exhaustive over M in {64,128,256,512,1024} (this set already contains
            the AS-VQC stages 128..1024), k = 0..M, eta in {d, d/4, d/5} for
            d = delta_shot in {0.01, 0.05, 0.10} (fixed policy: 1 stage, AS-VQC: 4 stages,
            our ladder: 5 stages). Uses cc_risk_control.cp_bounds unchanged. Also checks the
            premise of the analytic argument: P_{k/M}(X >= k) >= 1/2 and P_{k/M}(X <= k) >= 1/2.
mc          A5-1 Monte Carlo on the instance dumps (test split, p_exact as ground truth): pooled
            frequency of {A=1 and (Delta <= lambda or yhat_shot != yhat)} for the ladder and the
            fixed policies at every (lambda, delta_shot) of the E1 grid. Shot stream
            np.random.default_rng([9000 + seed, r]), r < 20 (implementation choice, not in plan v03).
cs          A5-2 beta-binomial mixture confidence sequence (Howard et al. 2021, Prop. 7,
            eqs. (56)-(57); threshold 1/alpha, l0 = 1; rho from Prop. 3 eq. (21) at t* = 256,
            t* in {64, 1024} sensitivity) vs the union-bound Clopper-Pearson ladder: validity MC,
            margin half-widths, ladder-only LTT certification on both datasets, adoption rule.
all         Run every part and write results/cc_a5_theory_checks.json ONCE (refuses if it exists).

The individual modes only print. The JSON is written only by `all`, so that the file holds all
parts computed in one run.

Theory: docs/01_narrative/02_theory_guarantees_v02.md
CPU only. Existing scripts are imported, never run.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.special import betaln, expit, lambertw
from scipy.stats import beta as beta_dist
from scipy.stats import binom

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from cc_risk_control import (cp_bounds, margin_interval, ltt_certify, RESULTS, STAGES,  # noqa: E402
                             INCR, MMAX, LAMBDA_GRID, DSHOT_GRID, DELTA_FWER)
from cc_e1_joint_grid import ladder_sim, ladder_decide, fixed_sim, fixed_decide  # noqa: E402

OUT_PATH = RESULTS / "cc_a5_theory_checks.json"

EXH_MS = [64, 128, 256, 512, 1024]
EXH_DELTAS = [0.01, 0.05, 0.10]
EXH_DIVISORS = {"delta": 1, "delta/4": 4, "delta/5": 5}


# --------------------------------------------------------------------------------------------
# exhaustive
# --------------------------------------------------------------------------------------------
def run_exhaustive(verbose: bool = True) -> dict:
    """Count violations of l <= k/M <= u over the full grid. Expected: zero."""
    assert set(STAGES) == set(EXH_MS), "ladder stages changed; re-check the grid"
    rows = []
    tot_cases = tot_viol = tot_strict_viol = 0
    for M in EXH_MS:
        k = np.arange(M + 1, dtype=float)
        phat = k / M
        for d in EXH_DELTAS:
            for name, div in EXH_DIVISORS.items():
                eta = d / div
                lo, hi = cp_bounds(k, M, eta)
                viol_lo = phat < lo
                viol_hi = phat > hi
                viol = viol_lo | viol_hi
                # strict containment l < k/M (0<k) and k/M < u (k<M), as stated in the lemma
                inner_lo = k > 0
                inner_hi = k < M
                strict_viol = (inner_lo & ~(lo < phat)) | (inner_hi & ~(phat < hi))
                # boundary cases: k=0 -> l=0, k=M -> u=1
                edge_ok = bool(lo[0] == 0.0 and hi[-1] == 1.0)
                gap_lo = float(np.min((phat - lo)[inner_lo]))
                gap_hi = float(np.min((hi - phat)[inner_hi]))
                rows.append({"M": M, "delta_shot": d, "eta_rule": name, "eta": eta,
                             "n_k": int(M + 1), "violations": int(viol.sum()),
                             "violations_lower": int(viol_lo.sum()),
                             "violations_upper": int(viol_hi.sum()),
                             "strict_violations": int(strict_viol.sum()),
                             "edge_cases_ok": edge_ok,
                             "min_gap_lower": gap_lo, "min_gap_upper": gap_hi})
                tot_cases += M + 1
                tot_viol += int(viol.sum())
                tot_strict_viol += int(strict_viol.sum())

    # premise of the analytic argument: median of Bin(M, k/M) is k
    prem_rows = []
    prem_fail = 0
    min_tail = 1.0
    for M in EXH_MS:
        k = np.arange(M + 1)
        p = k / M
        up = binom.sf(k - 1, M, p)       # P(X >= k)
        dn = binom.cdf(k, M, p)          # P(X <= k)
        m = float(min(up.min(), dn.min()))
        min_tail = min(min_tail, m)
        f = int(((up < 0.5) | (dn < 0.5)).sum())
        prem_fail += f
        prem_rows.append({"M": M, "min_tail_prob": m, "failures": f})

    out = {"grid": {"M": EXH_MS, "delta_shot": EXH_DELTAS, "eta_rules": list(EXH_DIVISORS),
                    "note": "M set contains the AS-VQC stages 128..1024; eta=delta/4 is the AS-VQC "
                            "per-stage level, delta/5 ours, delta the fixed policy"},
           "n_cases": tot_cases, "total_violations": tot_viol,
           "total_strict_violations": tot_strict_viol,
           "all_edge_cases_ok": all(r["edge_cases_ok"] for r in rows),
           "min_gap_lower": min(r["min_gap_lower"] for r in rows),
           "min_gap_upper": min(r["min_gap_upper"] for r in rows),
           "rows": rows,
           "median_premise": {"statement": "P_{k/M}(X>=k) >= 1/2 and P_{k/M}(X<=k) >= 1/2",
                              "failures": prem_fail, "min_tail_prob": min_tail,
                              "rows": prem_rows}}
    if verbose:
        print("A5-1 exhaustive check: l <= k/M <= u for CP at level 1-eta")
        print(f"{'M':>5} {'delta':>6} {'eta_rule':>8} {'eta':>8} {'n_k':>5} {'viol':>5} "
              f"{'strict':>6} {'edge':>5} {'min(k/M-l)':>11} {'min(u-k/M)':>11}")
        for r in rows:
            print(f"{r['M']:>5} {r['delta_shot']:>6.2f} {r['eta_rule']:>8} {r['eta']:>8.4f} "
                  f"{r['n_k']:>5} {r['violations']:>5} {r['strict_violations']:>6} "
                  f"{str(r['edge_cases_ok']):>5} {r['min_gap_lower']:>11.3e} "
                  f"{r['min_gap_upper']:>11.3e}")
        print(f"\ncases={tot_cases}  violations={tot_viol}  strict violations={tot_strict_viol}  "
              f"edge cases ok={out['all_edge_cases_ok']}")
        print(f"median premise failures={prem_fail}  min tail prob={min_tail:.4f}")
    return out


# --------------------------------------------------------------------------------------------
# shared helpers (Phase B)
# --------------------------------------------------------------------------------------------
FIXED_MS = [64, 128, 256, 512, 1024]
MC_R = 20                                   # shot replicates per seed and configuration
MC_STREAM = 9000                            # np.random.default_rng([9000 + seed, r])
CS_TSTARS = [256, 64, 1024]                 # 256 is primary; 64 and 1024 are sensitivity only
CS_TSTAR_MAIN = 256
CS_GRID_N = 40001                           # logit grid size for the inversion
CS_GRID_Z = 25.0
VAL_PS = [0.5, 0.75, 0.9]
VAL_N = 20000
VAL_STREAM = 9900                           # np.random.default_rng([9900, j])
WIDTH_PS = [0.5, 0.6, 0.75, 0.9, 0.97]
ALPHA_SCALE = 0.8
L_LADDER = len(LAMBDA_GRID) * len(DSHOT_GRID)   # 60
ADOPT_SHOT_FRAC = 0.95
TAGS = ["q12", "sb"]
N_SEEDS = 20


def _dumps(tag: str) -> list[Path]:
    files = [RESULTS / "instances" / f"cc_{tag}_seed{s}.npz" for s in range(N_SEEDS)]
    missing = [f for f in files if not f.exists()]
    if missing:
        raise SystemExit(f"missing dumps: {missing[:3]}")
    return files


def cp_upper_one_sided(x: int, n: int, level: float = 0.95) -> float:
    """One-sided Clopper-Pearson upper bound for a binomial proportion."""
    if x >= n:
        return 1.0
    return float(beta_dist.ppf(level, x + 1, n - x))


def margin_tables_cp(eta: float) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Per stage: (lo, hi, under, over) over k = 0..M from cp_bounds / margin_interval."""
    out = []
    for M in STAGES:
        k = np.arange(M + 1, dtype=float)
        lo, hi = cp_bounds(k, M, eta)
        und, ove = margin_interval(lo, hi)
        out.append((lo, hi, und, ove))
    return out


def fixed_table_cp(M: int, eta: float):
    k = np.arange(M + 1, dtype=float)
    lo, hi = cp_bounds(k, M, eta)
    und, ove = margin_interval(lo, hi)
    return lo, hi, und, ove


def ladder_decide_tab(traj, tabs, lam):
    """Same logic as cc_e1_joint_grid.ladder_decide, intervals read from k-indexed tables."""
    n = len(traj[0])
    acc = np.zeros(n, bool)
    pred = np.zeros(n, np.int8)
    shots = np.full(n, float(MMAX))
    done = np.zeros(n, bool)
    for M, k, (_, _, und_t, ove_t) in zip(STAGES, traj, tabs):
        ki = k.astype(np.int64)
        und, ove = und_t[ki], ove_t[ki]
        a = (~done) & (und > lam)
        d = (~done) & (ove < lam)
        for mask, v in ((a, True), (d, False)):
            if mask.any():
                acc[mask] = v
                if v:
                    pred[mask] = (k[mask] / M >= 0.5).astype(np.int8)
                shots[mask] = M
                done[mask] = True
    acc[~done] = False
    return acc, pred, shots


# --------------------------------------------------------------------------------------------
# beta-binomial mixture confidence sequence (Howard et al. 2021, Prop. 7, eqs. (56)-(57))
# --------------------------------------------------------------------------------------------
def lambert_c(alpha: float) -> float:
    """c(alpha) = -W_{-1}(-alpha^2 / (e l0^2)) - 1 with l0 = 1 (Prop. 3, eq. (21))."""
    return float(-lambertw(-alpha * alpha / np.e, k=-1).real - 1.0)


def log_m57(s, v, g, h, r):
    """log of m_{g,h}(s, v) in eq. (57), literal form (B1 = ordinary Beta function)."""
    gh = g + h
    t1 = (v / (g * h)) * np.log(gh)
    t2 = -(1.0 / gh) * ((v / h + s) * np.log(g) + (v / g - s) * np.log(h))
    t3 = (betaln((r + v - g * s) / (g * gh), (r + v + h * s) / (h * gh))
          - betaln(r / (g * gh), r / (h * gh)))
    return t1 + t2 + t3


def cs_log_m(mu, k, t, alpha, tstar):
    """log m(S_t, V_t) for hypothesized mean mu of Bernoulli shots, a=0, b=1 (page 18)."""
    g = mu
    h = 1.0 - mu
    c = lambert_c(alpha)
    rho = mu * (1.0 - mu) * tstar / c
    r = rho - g * h
    s = k - t * mu
    v = mu * (1.0 - mu) * t
    return log_m57(s, v, g, h, r)


def cs_log_m_simplified(mu, k, t, alpha, tstar):
    """Reduced form for g + h = 1 (unit check only)."""
    n0 = tstar / lambert_c(alpha) - 1.0
    return (betaln(k + mu * n0, t - k + (1 - mu) * n0) - betaln(mu * n0, (1 - mu) * n0)
            - k * np.log(mu) - (t - k) * np.log1p(-mu))


def cs_table(t: int, alpha: float, tstar: float, grid_n: int = CS_GRID_N):
    """Hull [mu_lo, mu_hi] of {mu : m < 1/alpha} for k = 0..t, plus diagnostics."""
    c = lambert_c(alpha)
    assert tstar > c, "rho > g h fails"
    z = np.linspace(-CS_GRID_Z, CS_GRID_Z, grid_n)
    mu = expit(z)
    thr = np.log(1.0 / alpha)
    lo = np.zeros(t + 1)
    hi = np.ones(t + 1)
    n_segments = np.zeros(t + 1, np.int64)
    min_rho_minus_gh = float(np.min(mu * (1 - mu) * (tstar / c - 1.0)))
    chunk = 32
    for k0 in range(0, t + 1, chunk):
        ks = np.arange(k0, min(t + 1, k0 + chunk), dtype=float)
        lm = cs_log_m(mu[None, :], ks[:, None], float(t), alpha, tstar)
        inside = lm < thr
        for j, k in enumerate(ks):
            ins = inside[j]
            idx = np.flatnonzero(ins)
            if idx.size == 0:
                raise RuntimeError(f"empty CS set t={t} k={k} alpha={alpha} tstar={tstar}")
            n_segments[int(k)] = int(np.sum(np.diff(ins.astype(np.int8)) == 1) + int(ins[0]))
            f = (lambda m_, k_=k: float(cs_log_m(m_, k_, float(t), alpha, tstar) - thr))
            i0, i1 = int(idx[0]), int(idx[-1])
            lo[int(k)] = 0.0 if i0 == 0 else brentq(f, mu[i0 - 1], mu[i0], xtol=1e-14,
                                                   rtol=1e-12, maxiter=200)
            hi[int(k)] = 1.0 if i1 == grid_n - 1 else brentq(f, mu[i1], mu[i1 + 1], xtol=1e-14,
                                                            rtol=1e-12, maxiter=200)
    kk = np.arange(t + 1) / t
    contain_viol = int(np.sum((kk < lo) | (kk > hi)))
    return {"lo": lo, "hi": hi, "n_segments": n_segments, "contain_violations": contain_viol,
            "min_r": min_rho_minus_gh}


def build_cs_tables(grid_n: int = CS_GRID_N, verbose: bool = True):
    """tabs[(dshot, tstar)] = list over stages of (lo, hi, under, over); plus diagnostics."""
    tabs, diag = {}, []
    for tstar in CS_TSTARS:
        for dsh in DSHOT_GRID:
            per_stage = []
            for M in STAGES:
                t0 = time.time()
                tb = cs_table(M, dsh, tstar, grid_n)
                und, ove = margin_interval(tb["lo"], tb["hi"])
                per_stage.append((tb["lo"], tb["hi"], und, ove))
                diag.append({"tstar": tstar, "delta_shot": dsh, "t": M,
                             "c_alpha": lambert_c(dsh), "n0": tstar / lambert_c(dsh) - 1.0,
                             "min_r_on_grid": tb["min_r"],
                             "max_segments": int(tb["n_segments"].max()),
                             "n_k_multi_segment": int(np.sum(tb["n_segments"] > 1)),
                             "khat_containment_violations": tb["contain_violations"],
                             "sec": time.time() - t0})
                if verbose:
                    d = diag[-1]
                    print(f"  CS table t*={tstar:>4} dshot={dsh:.2f} t={M:>4}: segments<= "
                          f"{d['max_segments']} k/t viol={d['khat_containment_violations']} "
                          f"({d['sec']:.1f}s)")
            tabs[(dsh, tstar)] = per_stage
    return tabs, diag


def cs_unit_checks() -> dict:
    """eq. (57) literal form equals the reduced Beta-mixture likelihood ratio."""
    rng = np.random.default_rng(12345)
    worst = 0.0
    for _ in range(2000):
        t = int(rng.choice(STAGES))
        k = int(rng.integers(0, t + 1))
        mu = float(rng.uniform(1e-4, 1 - 1e-4))
        a = float(rng.choice(DSHOT_GRID))
        ts = float(rng.choice(CS_TSTARS))
        x1 = cs_log_m(mu, k, t, a, ts)
        x2 = cs_log_m_simplified(mu, k, t, a, ts)
        worst = max(worst, abs(x1 - x2) / max(1.0, abs(x2)))
    # m at the MLE is <= 1 (mixture of likelihoods <= max likelihood)
    max_log_m_at_mle = -np.inf
    for t in STAGES:
        for k in range(1, t):
            for a in DSHOT_GRID:
                for ts in CS_TSTARS:
                    max_log_m_at_mle = max(max_log_m_at_mle, cs_log_m(k / t, k, t, a, ts))
    return {"eq57_vs_reduced_max_rel_diff": worst,
            "max_log_m_at_mle_interior": float(max_log_m_at_mle),
            "c_alpha": {str(a): lambert_c(a) for a in DSHOT_GRID}}


# --------------------------------------------------------------------------------------------
# mc: Monte Carlo of the Theorem 2 joint event on the instance dumps (test split)
# --------------------------------------------------------------------------------------------
def _regression_check_decisions(p: np.ndarray, seed: int, lad_tabs, fix_tabs) -> int:
    """Table-based decisions must equal cc_e1_joint_grid.ladder_decide / fixed_decide."""
    bad = 0
    rng = np.random.default_rng([MC_STREAM + seed, 0])
    traj = ladder_sim(p, rng)
    for dsh in DSHOT_GRID:
        for lam in LAMBDA_GRID[::4]:
            a1, p1, s1 = ladder_decide(traj, lam, dsh)
            a2, p2, s2 = ladder_decide_tab(traj, lad_tabs[dsh], lam)
            bad += int(np.any(a1 != a2) or np.any(p1[a1] != p2[a2]) or np.any(s1 != s2))
    for M in FIXED_MS:
        rng = np.random.default_rng([MC_STREAM + seed, 0])
        k = fixed_sim(p, M, rng)
        for dsh in DSHOT_GRID:
            und_t = fix_tabs[(M, dsh)][2]
            for lam in LAMBDA_GRID[::4]:
                a1, p1 = fixed_decide(k, M, lam, dsh)
                a2 = und_t[k.astype(np.int64)] > lam
                p2 = (k / M >= 0.5).astype(np.int8)
                bad += int(np.any(a1 != a2) or np.any(p1 != p2))
    return bad


def run_mc(verbose: bool = True, n_seeds: int = N_SEEDS, R: int = MC_R) -> dict:
    lad_tabs = {dsh: margin_tables_cp(dsh / len(STAGES)) for dsh in DSHOT_GRID}
    fix_tabs = {(M, dsh): fixed_table_cp(M, dsh) for M in FIXED_MS for dsh in DSHOT_GRID}
    policies = ["ladder"] + [f"M{M}" for M in FIXED_MS]
    out = {"stream": "np.random.default_rng([9000 + seed, r]), r = 0..R-1, fresh per policy, "
                     "shared across (lambda, delta_shot); implementation choice not listed in "
                     "plan v03",
           "R": R, "n_seeds": n_seeds, "split": "test, p_exact as ground truth",
           "event": "A=1 and (Delta <= lambda or yhat_shot != argmax p_exact)",
           "per_tag": {}}
    all_ok = True
    for tag in TAGS:
        files = _dumps(tag)[:n_seeds]
        shape = (len(policies), len(DSHOT_GRID), len(LAMBDA_GRID))
        ev = np.zeros(shape, np.int64)
        ev_margin = np.zeros(shape, np.int64)
        ev_class = np.zeros(shape, np.int64)
        n_acc = np.zeros(shape, np.int64)
        n_tot = 0
        reg_bad = 0
        t0 = time.time()
        for fi, f in enumerate(files):
            d = np.load(f)
            seed = int(d["seed"])
            p = d["p_exact_test"]
            p1 = p[:, 1]
            Delta = np.abs(2 * p1 - 1)
            yhat = p.argmax(1).astype(np.int8)
            n = len(p1)
            if fi < 2:
                reg_bad += _regression_check_decisions(p, seed, lad_tabs, fix_tabs)
            for r in range(R):
                n_tot += n
                rng = np.random.default_rng([MC_STREAM + seed, r])
                traj = ladder_sim(p, rng)
                for di, dsh in enumerate(DSHOT_GRID):
                    for li, lam in enumerate(LAMBDA_GRID):
                        acc, pred, _ = ladder_decide_tab(traj, lad_tabs[dsh], lam)
                        mm = acc & (Delta <= lam)
                        cm = acc & (pred != yhat)
                        ev[0, di, li] += int(np.sum(mm | cm))
                        ev_margin[0, di, li] += int(mm.sum())
                        ev_class[0, di, li] += int(cm.sum())
                        n_acc[0, di, li] += int(acc.sum())
                for pi, M in enumerate(FIXED_MS, start=1):
                    rng = np.random.default_rng([MC_STREAM + seed, r])
                    k = fixed_sim(p, M, rng)
                    ki = k.astype(np.int64)
                    pred = (k / M >= 0.5).astype(np.int8)
                    mis = pred != yhat
                    for di, dsh in enumerate(DSHOT_GRID):
                        und = fix_tabs[(M, dsh)][2][ki]
                        for li, lam in enumerate(LAMBDA_GRID):
                            acc = und > lam
                            mm = acc & (Delta <= lam)
                            cm = acc & mis
                            ev[pi, di, li] += int(np.sum(mm | cm))
                            ev_margin[pi, di, li] += int(mm.sum())
                            ev_class[pi, di, li] += int(cm.sum())
                            n_acc[pi, di, li] += int(acc.sum())
            if verbose:
                print(f"  mc {tag} seed {seed:>2} done ({time.time() - t0:.0f}s)")
        freq = ev / n_tot
        dsh_arr = np.array(DSHOT_GRID)[None, :, None]
        ratio = freq / dsh_arr
        rows = []
        for pi, pol in enumerate(policies):
            for di, dsh in enumerate(DSHOT_GRID):
                for li, lam in enumerate(LAMBDA_GRID):
                    rows.append({"policy": pol, "delta_shot": dsh, "lambda": float(lam),
                                 "events": int(ev[pi, di, li]),
                                 "events_margin": int(ev_margin[pi, di, li]),
                                 "events_class": int(ev_class[pi, di, li]),
                                 "accepted": int(n_acc[pi, di, li]),
                                 "freq": float(freq[pi, di, li])})
        per_dsh = {}
        for di, dsh in enumerate(DSHOT_GRID):
            sl = (slice(None), di, slice(None))
            idx = np.unravel_index(np.argmax(freq[sl]), freq[sl].shape)
            x = int(ev[sl][idx])
            per_dsh[str(dsh)] = {"max_freq": float(freq[sl][idx]),
                                 "argmax": {"policy": policies[idx[0]],
                                            "lambda": float(LAMBDA_GRID[idx[1]])},
                                 "max_events": x,
                                 "cp95_upper_of_max": cp_upper_one_sided(x, n_tot),
                                 "max_freq_le_delta": bool(freq[sl][idx] <= dsh),
                                 "cp95_upper_le_delta": bool(cp_upper_one_sided(x, n_tot) <= dsh)}
        imax = np.unravel_index(np.argmax(ratio), ratio.shape)
        xmax = int(ev[imax])
        ok = bool(np.all(freq <= dsh_arr))
        all_ok &= ok
        out["per_tag"][tag] = {
            "n_test": int(n_tot // (len(files) * R)), "n_total_per_config": int(n_tot),
            "n_configs": int(freq.size), "regression_mismatches": int(reg_bad),
            "all_configs_freq_le_delta_shot": ok,
            "n_configs_with_any_event": int(np.sum(ev > 0)),
            "max_freq_over_delta_shot": float(ratio[imax]),
            "argmax_ratio": {"policy": policies[imax[0]], "delta_shot": DSHOT_GRID[imax[1]],
                             "lambda": float(LAMBDA_GRID[imax[2]]), "events": xmax,
                             "freq": float(freq[imax]),
                             "cp95_upper": cp_upper_one_sided(xmax, n_tot)},
            "per_delta_shot": per_dsh, "rows": rows}
        all_ok &= reg_bad == 0
        if verbose:
            print(f"\nA5-1 MC on dumps [{tag}]  n_test={out['per_tag'][tag]['n_test']}  "
                  f"draws/config={n_tot}  regression mismatches={reg_bad}")
            for dsh, v in per_dsh.items():
                print(f"  delta_shot={dsh:>5}: max freq={v['max_freq']:.3e} at "
                      f"{v['argmax']}  events={v['max_events']}  CP95 upper="
                      f"{v['cp95_upper_of_max']:.3e}  freq<=d:{v['max_freq_le_delta']}  "
                      f"UB<=d:{v['cp95_upper_le_delta']}")
            print(f"  all {freq.size} configs freq <= delta_shot: {ok}; configs with any event: "
                  f"{out['per_tag'][tag]['n_configs_with_any_event']}; max freq/delta_shot="
                  f"{ratio[imax]:.3e}")
    out["pass"] = bool(all_ok)
    return out


# --------------------------------------------------------------------------------------------
# cs: anytime-valid confidence sequence vs union-bound Clopper-Pearson
# --------------------------------------------------------------------------------------------
def _validity_mc(cs_tabs, verbose: bool) -> list[dict]:
    rows = []
    j = 0
    cp_tabs = {dsh: margin_tables_cp(dsh / len(STAGES)) for dsh in DSHOT_GRID}
    for p in VAL_PS:
        for dsh in DSHOT_GRID:
            for tstar in CS_TSTARS:
                rng = np.random.default_rng([VAL_STREAM, j])
                cum = np.zeros(VAL_N)
                miss_cs = np.zeros(VAL_N, bool)
                miss_cp = np.zeros(VAL_N, bool)
                for si, inc in enumerate(INCR):
                    cum = cum + rng.binomial(inc, p, size=VAL_N)
                    ki = cum.astype(np.int64)
                    lo, hi = cs_tabs[(dsh, tstar)][si][0][ki], cs_tabs[(dsh, tstar)][si][1][ki]
                    miss_cs |= (p < lo) | (p > hi)
                    lo2, hi2 = cp_tabs[dsh][si][0][ki], cp_tabs[dsh][si][1][ki]
                    miss_cp |= (p < lo2) | (p > hi2)
                x = int(miss_cs.sum())
                x2 = int(miss_cp.sum())
                rows.append({"p": p, "delta_shot": dsh, "tstar": tstar, "stream_j": j,
                             "n": VAL_N, "miss_cs": x, "rate_cs": x / VAL_N,
                             "cp95_upper_cs": cp_upper_one_sided(x, VAL_N),
                             "pass_cs": bool(cp_upper_one_sided(x, VAL_N) <= dsh),
                             "miss_cp_union": x2, "rate_cp_union": x2 / VAL_N,
                             "cp95_upper_cp_union": cp_upper_one_sided(x2, VAL_N)})
                j += 1
                if verbose:
                    r = rows[-1]
                    print(f"  validity p={p:.2f} dshot={dsh:.2f} t*={tstar:>4}: CS miss="
                          f"{r['rate_cs']:.4f} (UB {r['cp95_upper_cs']:.4f}) "
                          f"pass={r['pass_cs']}  | CP-union miss={r['rate_cp_union']:.4f}")
    return rows


def _widths(cs_tabs) -> list[dict]:
    rows = []
    for si, M in enumerate(STAGES):
        for p in WIDTH_PS:
            k = int(round(p * M))
            for dsh in DSHOT_GRID:
                lo_u, hi_u = [float(v[0]) for v in cp_bounds(np.array([float(k)]), M,
                                                             dsh / len(STAGES))]
                lo_1, hi_1 = [float(v[0]) for v in cp_bounds(np.array([float(k)]), M, dsh)]
                row = {"M": M, "p": p, "k": k, "delta_shot": dsh,
                       "cp_union_halfwidth_margin": hi_u - lo_u,
                       "cp_single_halfwidth_margin": hi_1 - lo_1,
                       "cp_union_margin_interval": [float(x[0]) for x in margin_interval(
                           np.array([lo_u]), np.array([hi_u]))],
                       "ratio_cp_union_over_single": (hi_u - lo_u) / (hi_1 - lo_1)}
                for tstar in CS_TSTARS:
                    lo_c = float(cs_tabs[(dsh, tstar)][si][0][k])
                    hi_c = float(cs_tabs[(dsh, tstar)][si][1][k])
                    row[f"cs{tstar}_halfwidth_margin"] = hi_c - lo_c
                    row[f"cs{tstar}_margin_interval"] = [float(x[0]) for x in margin_interval(
                        np.array([lo_c]), np.array([hi_c]))]
                    row[f"ratio_cs{tstar}_over_cp_union"] = (hi_c - lo_c) / (hi_u - lo_u)
                    row[f"ratio_cs{tstar}_over_single"] = (hi_c - lo_c) / (hi_1 - lo_1)
                rows.append(row)
    return rows


def _ltt_ladder(trc, trt, yc, yt, alpha, tabs_by_dsh):
    """Ladder-only LTT (60 configs, Bonferroni delta/60); returns best + per-config test stats."""
    th = DELTA_FWER / L_LADDER
    best = None
    n_cert = 0
    cfg = []
    for dsh in DSHOT_GRID:
        for lam in LAMBDA_GRID:
            acc, pred, sh = ladder_decide_tab(trc, tabs_by_dsh[dsh], lam)
            m = int(acc.sum())
            cert = False
            pval = 1.0
            if m > 0:
                k = int((pred[acc] != yc[acc]).sum())
                pval = float(binom.cdf(k, m, alpha))
                cert = pval <= th
            at, pt, st = ladder_decide_tab(trt, tabs_by_dsh[dsh], lam)
            cfg.append({"cal_cov": m / len(yc), "cal_shots": float(sh.mean()),
                        "test_cov": float(at.mean()), "test_shots": float(st.mean()),
                        "certified": bool(cert), "p": pval})
            if cert:
                n_cert += 1
                if best is None or m > best["m"]:
                    tr = float((pt[at] != yt[at]).mean()) if at.any() else float("nan")
                    best = {"lambda": float(lam), "dshot": float(dsh), "m": m,
                            "cal_cov": m / len(yc), "cal_shots": float(sh.mean()),
                            "test_cov": float(at.mean()), "test_risk": tr,
                            "test_shots": float(st.mean()), "held": bool(tr <= alpha),
                            "p": pval}
    return best, n_cert, cfg


def run_cs(verbose: bool = True, n_seeds: int = N_SEEDS, grid_n: int = CS_GRID_N) -> dict:
    t0 = time.time()
    unit = cs_unit_checks()
    if verbose:
        print(f"CS unit checks: {unit}")
    cs_tabs, diag = build_cs_tables(grid_n, verbose)
    validity = _validity_mc(cs_tabs, verbose)
    widths = _widths(cs_tabs)
    if verbose:
        print("\n(a) margin half-widths (u - l), delta_shot=0.05")
        print(f"{'M':>5} {'p':>5} {'CP(d)':>8} {'CP(d/5)':>8} {'CS256':>8} {'CS/CPu':>7} "
              f"{'CPu/CP1':>8} {'CS/CP1':>7}")
        for r in widths:
            if r["delta_shot"] == 0.05:
                print(f"{r['M']:>5} {r['p']:>5.2f} {r['cp_single_halfwidth_margin']:>8.4f} "
                      f"{r['cp_union_halfwidth_margin']:>8.4f} {r['cs256_halfwidth_margin']:>8.4f} "
                      f"{r['ratio_cs256_over_cp_union']:>7.3f} "
                      f"{r['ratio_cp_union_over_single']:>8.3f} {r['ratio_cs256_over_single']:>7.3f}")

    methods = ["cp_union"] + [f"cs_t{ts}" for ts in CS_TSTARS]
    method_tabs = {"cp_union": {dsh: margin_tables_cp(dsh / len(STAGES)) for dsh in DSHOT_GRID}}
    for ts in CS_TSTARS:
        method_tabs[f"cs_t{ts}"] = {dsh: cs_tabs[(dsh, ts)] for dsh in DSHOT_GRID}

    ladder = {}
    for tag in TAGS:
        files = _dumps(tag)[:n_seeds]
        per_seed = {mth: [] for mth in methods}
        cfg_acc = {mth: [] for mth in methods}
        reg_bad = 0
        for fi, f in enumerate(files):
            d = np.load(f)
            seed = int(d["seed"])
            yd, yc, yt = (d["y_dev"].astype(int), d["y_cal"].astype(int),
                          d["y_test"].astype(int))
            alpha = ALPHA_SCALE * float((d["p_exact_dev"].argmax(1) != yd).mean())
            trc = ladder_sim(d["p_exact_cal"], np.random.default_rng(1000 + seed))
            trt = ladder_sim(d["p_exact_test"], np.random.default_rng(2000 + seed))
            for mth in methods:
                best, n_cert, cfg = _ltt_ladder(trc, trt, yc, yt, alpha, method_tabs[mth])
                per_seed[mth].append({"seed": seed, "alpha": alpha, "n_certified": n_cert,
                                      "best": best})
                cfg_acc[mth].append(cfg)
            if fi < 3:
                # regression: our CP selection equals cc_risk_control.ltt_certify (L = 60)
                b_ref, _, th_ref = ltt_certify(d["p_exact_cal"], yc,
                                               np.random.default_rng(1000 + seed), alpha)
                b_our = per_seed["cp_union"][-1]["best"]
                same = (b_ref is None and b_our is None) or (
                    b_ref is not None and b_our is not None
                    and abs(b_ref["lambda"] - b_our["lambda"]) < 1e-12
                    and b_ref["dshot"] == b_our["dshot"] and b_ref["m"] == b_our["m"])
                reg_bad += int(not same) + int(abs(th_ref - DELTA_FWER / L_LADDER) > 1e-15)
            if verbose:
                s = "  ".join(
                    f"{m_}:{(per_seed[m_][-1]['best'] or {}).get('test_cov', float('nan')):.3f}/"
                    f"{(per_seed[m_][-1]['best'] or {}).get('test_shots', float('nan')):.0f}"
                    for m_ in methods)
                print(f"  ladder {tag} seed {seed:>2} alpha={alpha:.4f}  cov/shots  {s}")
        summ = {}
        for mth in methods:
            rows = per_seed[mth]
            summ[mth] = {"n_certified_seeds": sum(r["best"] is not None for r in rows),
                         "coverage_C": float(np.mean([r["best"]["test_cov"] if r["best"] else 0.0
                                                      for r in rows])),
                         "held": sum(bool(r["best"] and r["best"]["held"]) for r in rows),
                         "mean_test_risk": float(np.nanmean([r["best"]["test_risk"]
                                                             for r in rows if r["best"]]))
                         if any(r["best"] for r in rows) else float("nan")}
        both = [i for i in range(len(files))
                if per_seed["cp_union"][i]["best"] is not None]
        for mth in methods:
            idx = [i for i in both if per_seed[mth][i]["best"] is not None]
            summ[mth]["shots_N_on_seeds_certified_by_both"] = float(np.mean(
                [per_seed[mth][i]["best"]["test_shots"] for i in idx])) if idx else float("nan")
            summ[mth]["n_seeds_certified_by_both"] = len(idx)
            # N must use the same seed set for CP and the method
            summ[mth]["cp_shots_on_same_seeds"] = float(np.mean(
                [per_seed["cp_union"][i]["best"]["test_shots"] for i in idx])) if idx else float("nan")
        # descriptive per-config means over seeds (same trajectories)
        cfg_desc = {}
        for mth in methods:
            arr_cov = np.array([[c["test_cov"] for c in cfg] for cfg in cfg_acc[mth]])
            arr_sh = np.array([[c["test_shots"] for c in cfg] for cfg in cfg_acc[mth]])
            arr_cert = np.array([[c["certified"] for c in cfg] for cfg in cfg_acc[mth]])
            cfg_desc[mth] = {"test_cov_mean": arr_cov.mean(0).tolist(),
                             "test_shots_mean": arr_sh.mean(0).tolist(),
                             "certified_count": arr_cert.sum(0).astype(int).tolist()}
        ladder[tag] = {"summary": summ, "per_seed": per_seed, "per_config_descriptive": cfg_desc,
                       "config_order": [{"delta_shot": dsh, "lambda": float(lam)}
                                        for dsh in DSHOT_GRID for lam in LAMBDA_GRID],
                       "regression_mismatches_vs_ltt_certify": reg_bad}
        if verbose:
            print(f"\n(b) ladder-only LTT [{tag}] (regression mismatches vs ltt_certify: {reg_bad})")
            for mth in methods:
                s = summ[mth]
                print(f"  {mth:>9}: certified seeds={s['n_certified_seeds']:>2}  C={s['coverage_C']:.4f}"
                      f"  N={s['shots_N_on_seeds_certified_by_both']:.1f} "
                      f"(CP on same seeds {s['cp_shots_on_same_seeds']:.1f})  held={s['held']}"
                      f"  mean risk={s['mean_test_risk']:.4f}")

    # adoption rule (primary t* = 256 only)
    main = f"cs_t{CS_TSTAR_MAIN}"
    crit = {}
    for tag in TAGS:
        s_cp = ladder[tag]["summary"]["cp_union"]
        s_cs = ladder[tag]["summary"][main]
        n_cs, n_cp = s_cs["shots_N_on_seeds_certified_by_both"], s_cs["cp_shots_on_same_seeds"]
        crit[tag] = {"N_cs": n_cs, "N_cp": n_cp,
                     "shot_change_frac": n_cs / n_cp - 1.0,
                     "shots_fall_ge_5pct": bool(n_cs <= ADOPT_SHOT_FRAC * n_cp),
                     "C_cs": s_cs["coverage_C"], "C_cp": s_cp["coverage_C"],
                     "coverage_ge": bool(s_cs["coverage_C"] >= s_cp["coverage_C"]),
                     "cert_seeds_ge": bool(s_cs["n_certified_seeds"] >= s_cp["n_certified_seeds"])}
        crit[tag]["all"] = bool(crit[tag]["shots_fall_ge_5pct"] and crit[tag]["coverage_ge"]
                                and crit[tag]["cert_seeds_ge"])
    adopt = all(crit[t]["all"] for t in TAGS)
    validity_ok = all(r["pass_cs"] for r in validity)
    khat_ok = all(dg["khat_containment_violations"] == 0 for dg in diag)
    if verbose:
        print(f"\nadoption criteria (t*={CS_TSTAR_MAIN}): {json.dumps(crit, indent=1)}")
        print(f"DECISION: {'ADOPT' if adopt else 'FOOTNOTE ONLY'}   validity all pass: "
              f"{validity_ok}   k/t containment ok: {khat_ok}   ({time.time() - t0:.0f}s)")
    return {"source": {"paper": "S. R. Howard, A. Ramdas, J. McAuliffe, J. Sekhon, Time-uniform, "
                                "nonparametric, nonasymptotic confidence sequences, Ann. Statist. "
                                "49(2):1055-1080, 2021, arXiv:1810.08240v9, doi 10.1214/20-AOS1991",
                       "formula": "Proposition 7, PDF page 29, eqs. (56)-(57); application PDF "
                                  "page 18 Section 5 item 2; threshold 1/alpha (l0 = 1)",
                       "rho": "Prop. 3 eq. (21): rho(mu) = mu(1-mu) t* / (-W_{-1}(-alpha^2/e) - 1)"},
            "settings": {"alpha": "delta_shot, one two-sided sequence over all stages",
                         "tstar_main": CS_TSTAR_MAIN, "tstar_all": CS_TSTARS,
                         "grid": f"mu = expit(z), z in [-{CS_GRID_Z}, {CS_GRID_Z}], {grid_n} points, "
                                 "brentq refinement, hull",
                         "validity_stream": "np.random.default_rng([9900, j])",
                         "ltt": {"L": L_LADDER, "delta": DELTA_FWER,
                                 "threshold": DELTA_FWER / L_LADDER,
                                 "alpha": "0.8 x dev error of argmax p_exact_dev",
                                 "cal_stream": "default_rng(1000+seed)",
                                 "test_stream": "default_rng(2000+seed)"},
                         "adoption_rule": "adopt iff on both q12 and sb: N_cs <= 0.95 N_cp, "
                                          "C_cs >= C_cp, certified seeds cs >= cp (t* = 256)"},
            "unit_checks": unit, "table_diagnostics": diag,
            "khat_containment_ok": khat_ok,
            "validity_mc": validity, "validity_all_pass": validity_ok,
            "widths": widths, "ladder": ladder,
            "adoption": {"criteria": crit, "adopt": adopt,
                         "decision": "adopt" if adopt else "footnote only"},
            "elapsed_sec": time.time() - t0}


# --------------------------------------------------------------------------------------------
def write_all(out_path: Path = OUT_PATH) -> None:
    if out_path.exists():
        raise SystemExit(f"refusing to overwrite existing {out_path}")
    t0 = time.time()
    payload = {"script": "scripts/20_analysis/cc_a5_theory_checks.py",
               "plan": "docs/03_protocols/06_audit_response_plan_v03.md section 4.5",
               "exhaustive": run_exhaustive(),
               "mc": run_mc(),
               "cs": run_cs()}
    payload["elapsed_sec"] = time.time() - t0
    if out_path.exists():
        raise SystemExit(f"refusing to overwrite existing {out_path}")
    payload["checks"] = {
        "exhaustive_zero_violations": bool(
            payload["exhaustive"]["total_violations"] == 0
            and payload["exhaustive"]["total_strict_violations"] == 0
            and payload["exhaustive"]["median_premise"]["failures"] == 0),
        "mc_pass": payload["mc"]["pass"],
        "cs_validity_all_pass": payload["cs"]["validity_all_pass"],
        "cs_khat_containment_ok": payload["cs"]["khat_containment_ok"],
        "cs_decision": payload["cs"]["adoption"]["decision"]}
    with open(out_path, "x", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=1, default=float)
    print(f"wrote {out_path}")
    print(json.dumps(payload["checks"], indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["exhaustive", "mc", "cs", "all"])
    ap.add_argument("--smoke", action="store_true",
                    help="mc/cs only: 2 seeds, R=2, coarse CS grid; prints, never writes")
    ap.add_argument("--tags", nargs="+", default=None,
                    help="dump tags for mc and cs (default q12 sb)")
    ap.add_argument("--out", default=None, help="mode all: output JSON (default results/cc_a5_theory_checks.json)")
    a = ap.parse_args()
    if a.tags:
        TAGS[:] = a.tags
    if a.mode == "exhaustive":
        r = run_exhaustive()
        if r["total_violations"] or r["total_strict_violations"] or r["median_premise"]["failures"]:
            raise SystemExit("A5-1 exhaustive check FAILED")
    elif a.mode == "mc":
        run_mc(n_seeds=2, R=2) if a.smoke else run_mc()
    elif a.mode == "cs":
        run_cs(n_seeds=2, grid_n=4001) if a.smoke else run_cs()
    else:
        write_all(Path(a.out) if a.out else OUT_PATH)


if __name__ == "__main__":
    main()
