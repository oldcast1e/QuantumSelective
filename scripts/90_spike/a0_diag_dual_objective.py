# -*- coding: utf-8 -*-
"""A0 diagnostic: dual objective (min cost s.t. coverage >= c) versus E1's primal rule.

Is the ladder's value cost reduction at matched coverage rather than coverage maximisation
at matched budget?

E1 selects  argmax coverage  s.t.  cost <= B.  That rule never rewards leftover budget,
so a ladder costing 272 competes at B=512 against a fixed M=512 with a much tighter CP
interval.  The dual rule  argmin cost  s.t.  coverage >= c  is the one an operator with a
coverage target would use.  Both are legitimate; this checks whether the headline flips.

Origin: session diagnostics that motivated plan v03 section 3
(docs/03_protocols/06_audit_response_plan_v03.md). Date: 2026-11-12.
Copied from the session scratchpad; absolute paths replaced by ROOT = parents[2].
The computation is unchanged.

Random streams: calibration draws use np.random.default_rng(1000 + seed) (fixed-M binomial
and ladder trajectory); test deployment uses np.random.default_rng(2000 + seed) per call.
seed is read from each instance file (first 20 sorted files per tag).

Reads the frozen dumps only.  CPU, read-only, writes nothing.
"""
import sys
from pathlib import Path
import glob
import numpy as np
from scipy.stats import binom

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts' / '20_analysis'))
from cc_risk_control import (cp_bounds, margin_interval, LAMBDA_GRID, DSHOT_GRID,
                             DELTA_FWER, STAGES, INCR, MMAX)

INST = str(ROOT / 'results' / 'instances')
FIXED_MS = [64, 128, 256, 512, 1024]
L_JOINT = (len(FIXED_MS) + 1) * len(LAMBDA_GRID) * len(DSHOT_GRID)


def fixed_decide(k, M, lam, dshot):
    lo, hi = cp_bounds(k, M, dshot)
    und, _ = margin_interval(lo, hi)
    return und > lam, (k / M >= 0.5).astype(np.int8)


def ladder_sim(p, rng):
    cum = np.zeros(len(p))
    traj = []
    for inc in INCR:
        cum = cum + rng.binomial(inc, p[:, 1])
        traj.append(cum.copy())
    return traj


def ladder_decide(traj, lam, dshot):
    n = len(traj[0])
    acc = np.zeros(n, bool)
    pred = np.zeros(n, np.int8)
    shots = np.full(n, float(MMAX))
    done = np.zeros(n, bool)
    eta = dshot / len(STAGES)
    for M, k in zip(STAGES, traj):
        lo, hi = cp_bounds(k, M, eta)
        und, ove = margin_interval(lo, hi)
        a = (~done) & (und > lam)
        d = (~done) & (ove < lam) & (~a)
        if a.any():
            acc[a] = True
            pred[a] = (k[a] / M >= 0.5).astype(np.int8)
            shots[a] = M
            done |= a
        if d.any():
            shots[d] = M
            done |= d
    acc[~done] = False
    return acc, pred, shots


def certified_set(d, alpha_scale=0.8):
    """All (policy, lam, dsh, cal_cov, cal_cost) certified under one Bonferroni delta/360."""
    seed = int(d['seed'])
    yd, yc = d['y_dev'].astype(int), d['y_cal'].astype(int)
    alpha = alpha_scale * float((d['p_exact_dev'].argmax(1) != yd).mean())
    th = DELTA_FWER / L_JOINT
    out = []
    for M in FIXED_MS:
        kc = np.random.default_rng(1000 + seed).binomial(M, d['p_exact_cal'][:, 1]).astype(float)
        for dsh in DSHOT_GRID:
            for lam in LAMBDA_GRID:
                acc, pred = fixed_decide(kc, M, lam, dsh)
                m = int(acc.sum())
                if m == 0:
                    continue
                k = int((pred[acc] != yc[acc]).sum())
                if binom.cdf(k, m, alpha) <= th:
                    out.append((f'M{M}', float(lam), float(dsh), m / len(yc), float(M)))
    trc = ladder_sim(d['p_exact_cal'], np.random.default_rng(1000 + seed))
    for dsh in DSHOT_GRID:
        for lam in LAMBDA_GRID:
            acc, pred, sh = ladder_decide(trc, lam, dsh)
            m = int(acc.sum())
            if m == 0:
                continue
            k = int((pred[acc] != yc[acc]).sum())
            if binom.cdf(k, m, alpha) <= th:
                out.append(('ladder', float(lam), float(dsh), m / len(yc), float(sh.mean())))
    return out, alpha


def deploy(d, pol, lam, dsh):
    seed = int(d['seed'])
    rt = np.random.default_rng(2000 + seed)
    yt = d['y_test'].astype(int)
    if pol == 'ladder':
        acc, pred, sh = ladder_decide(ladder_sim(d['p_exact_test'], rt), lam, dsh)
        cost = float(sh.mean())
    else:
        M = int(pol[1:])
        kt = rt.binomial(M, d['p_exact_test'][:, 1]).astype(float)
        acc, pred = fixed_decide(kt, M, lam, dsh)
        cost = float(M)
    return float(acc.mean()), cost, acc, pred, yt


def pareto_front(cert):
    """Non-dominated (cal_cov up, cal_cost down) members of the certified set."""
    front = []
    for c in cert:
        if not any((o[3] >= c[3] and o[4] <= c[4] and (o[3] > c[3] or o[4] < c[4]))
                   for o in cert):
            front.append(c)
    return front


def main():
    print('[rng] calibration: default_rng(1000+seed) per fixed M and per ladder trajectory; '
          'test deployment: default_rng(2000+seed) per call; seed = instance file seed '
          '(first 20 sorted files per tag)')
    for tag, label in [('q12', 'CreditCard (q12)'), ('sb', 'Spambase (sb)')]:
        files = sorted(glob.glob(f'{INST}/cc_{tag}_seed*.npz'))[:20]
        print(f'\n{"=" * 92}\n{label}   {len(files)} seeds   |Lambda|={L_JOINT}\n{"=" * 92}')

        targets = [0.40, 0.50, 0.60, 0.70]
        dual = {c: {'pol': {}, 'cost': [], 'cov': [], 'risk': [], 'held': 0, 'n': 0}
                for c in targets}
        front_pol = {}
        n_front = []

        for f in files:
            d = np.load(f)
            cert, alpha = certified_set(d)
            if not cert:
                continue
            fr = pareto_front(cert)
            n_front.append(len(fr))
            for c in fr:
                front_pol[c[0]] = front_pol.get(c[0], 0) + 1
            # dual rule: min cal_cost among certified with cal_cov >= target
            for c in targets:
                cands = [x for x in cert if x[3] >= c]
                if not cands:
                    continue
                pol, lam, dsh, ccov, ccost = min(cands, key=lambda x: x[4])
                tcov, tcost, acc, pred, yt = deploy(d, pol, lam, dsh)
                trisk = float((pred[acc] != yt[acc]).mean()) if acc.any() else float('nan')
                r = dual[c]
                r['pol'][pol] = r['pol'].get(pol, 0) + 1
                r['cost'].append(tcost)
                r['cov'].append(tcov)
                r['risk'].append(trisk)
                r['held'] += int(trisk <= alpha)
                r['n'] += 1

        print(f'  mean |Pareto front| over seeds: {np.mean(n_front):.1f}')
        print(f'  policies appearing on the front (seed-count): '
              f'{ {k: v for k, v in sorted(front_pol.items(), key=lambda x: -x[1])} }')
        print()
        print(f'  DUAL rule:  argmin mean-shots  s.t.  calibration coverage >= c')
        print(f'  {"target c":>8} | {"selected policy (seeds)":>40} | {"test cov":>8} '
              f'{"test cost":>9} {"risk":>7} {"held":>7}')
        print('  ' + '-' * 90)
        for c in targets:
            r = dual[c]
            if not r['n']:
                print(f'  {c:>8.2f} |  -- nothing certified reaches this coverage --')
                continue
            ps = ', '.join(f'{k}:{v}' for k, v in sorted(r['pol'].items(), key=lambda x: -x[1]))
            print(f'  {c:>8.2f} | {ps:>40} | {np.mean(r["cov"]):>8.3f} '
                  f'{np.mean(r["cost"]):>9.1f} {np.nanmean(r["risk"]):>7.4f} '
                  f'{r["held"]:>3}/{r["n"]:<3}')


if __name__ == '__main__':
    main()
