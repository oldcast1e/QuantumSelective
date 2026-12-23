# -*- coding: utf-8 -*-
"""A2 feasibility probe: would a BETTER-FIT model on the same task produce the
heterogeneous margin distribution the ladder needs?

The dumps already store logistic-regression and SVM probabilities on the identical
splits.  Those are better-fit models of the same tasks, so their margin distributions
are a zero-cost proxy for "what the margin distribution looks like once the
representation bottleneck is removed" -- which is exactly the audit's own hypothesis
for why Spambase sits in the homogeneous regime.

Then the ladder-vs-fixed comparison is replayed against those margin distributions:
if the ladder wins there, path 2 (restore representational capacity) is predicted to
work; if it does not, no amount of retraining will help and the task must change.

Origin: session diagnostics that motivated plan v03 section 3 (A2 path 5 choice, claim (나)
in docs/03_protocols/06_audit_response_plan_v03.md). Date: 2026-11-12.
Copied from the session scratchpad; absolute paths replaced by ROOT = parents[2].
The computation is unchanged.

Random streams: calibration draws use np.random.default_rng(1000 + seed) and test draws use
np.random.default_rng(2000 + seed), created per call. The LogReg and SVM probabilities come
from the stored dumps (no random draws here). seed is read from each instance file.

Reads the frozen dumps only.  CPU, read-only, writes nothing.
"""
import sys
from pathlib import Path
import glob
import numpy as np
from scipy.stats import binom

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts' / '20_analysis'))
from cc_risk_control import (cp_bounds, margin_interval, DSHOT_GRID,
                             DELTA_FWER, STAGES, INCR, MMAX)

INST = str(ROOT / 'results' / 'instances')
FIXED_MS = [64, 128, 256, 512, 1024]
# widened grid, as E2 does, so every family is certified on the same ladder of lambdas
LAMBDA_GRID = np.round(np.linspace(0.02, 0.95, 28), 4)
L_FAMILY = len(LAMBDA_GRID) * len(DSHOT_GRID)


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


def certify(decide_cal, y_cal, alpha):
    th = DELTA_FWER / L_FAMILY
    best = None
    for dsh in DSHOT_GRID:
        for lam in LAMBDA_GRID:
            acc, pred = decide_cal(lam, dsh)
            m = int(acc.sum())
            if m == 0:
                continue
            k = int((pred[acc] != y_cal[acc]).sum())
            if binom.cdf(k, m, alpha) <= th and (best is None or m > best[0]):
                best = (m, lam, dsh)
    return best


def dominated(cov, sh, others):
    for c, s in others:
        if c != c:
            continue
        if c >= cov and s <= sh and (c > cov or s < sh):
            return True
    return False


def shape_stats(m):
    """Margin-distribution shape: what the ladder actually cares about."""
    return dict(mean=float(m.mean()), sd=float(m.std()),
                hi=float((m > 0.90).mean()), lo=float((m < 0.20).mean()),
                mid=float(((m >= 0.20) & (m <= 0.90)).mean()),
                p95=float(np.percentile(m, 95)))


def main():
    print('[rng] calibration: default_rng(1000+seed) per call; test: default_rng(2000+seed) '
          'per call; LogReg/SVM from stored dumps (no draws); seed = instance file seed '
          '(first 20 sorted files per tag)')
    for tag, label in [('q12', 'CreditCard'), ('sb', 'Spambase')]:
        files = sorted(glob.glob(f'{INST}/cc_{tag}_seed*.npz'))[:20]
        print(f'\n{"=" * 104}')
        print(f'{label}   {len(files)} seeds')
        print('=' * 104)

        # ---- 1. margin-distribution shape of each model on the SAME task ----
        print('\n  margin-distribution shape on test (pooled over seeds)')
        print(f'  {"model":>10} {"mean":>7} {"sd":>7} {"p95":>6} '
              f'{"frac>0.90":>10} {"frac<0.20":>10} {"frac mid":>9}')
        print('  ' + '-' * 70)
        for key, name in [('p_exact', 'VQC'), ('p_logreg', 'LogReg'), ('p_svm', 'SVM')]:
            ms = np.concatenate([np.abs(2 * np.load(f)[f'{key}_test'][:, 1] - 1) for f in files])
            s = shape_stats(ms)
            print(f'  {name:>10} {s["mean"]:>7.3f} {s["sd"]:>7.3f} {s["p95"]:>6.3f} '
                  f'{s["hi"]:>10.3f} {s["lo"]:>10.3f} {s["mid"]:>9.3f}')

        # ---- 2. replay the ladder-vs-fixed contest against each model ----
        print('\n  ladder vs certified fixed-M, same protocol, substituting the model that '
              'defines p(x)')
        print(f'  {"model":>10} | ' + " ".join(f"{'M' + str(M):>12}" for M in FIXED_MS)
              + f" | {'ladder':>14} {'non-dominated':>14}")
        print('  ' + '-' * 100)
        for key, name in [('p_exact', 'VQC'), ('p_logreg', 'LogReg'), ('p_svm', 'SVM')]:
            rec = {f'M{M}': [] for M in FIXED_MS}
            rec['ladder_cov'] = []
            rec['ladder_sh'] = []
            wins = 0
            n_eval = 0
            for f in files:
                d = np.load(f)
                seed = int(d['seed'])
                yc, yt = d['y_cal'].astype(int), d['y_test'].astype(int)
                pc, pt = d[f'{key}_cal'], d[f'{key}_test']
                if key == 'p_exact':
                    pdv = d['p_exact_dev']
                    alpha = 0.8 * float((pdv.argmax(1) != d['y_dev'].astype(int)).mean())
                else:
                    # no dev probabilities stored for the classical models: use the
                    # calibration-set error of the same model, which is the analogous
                    # quantity and keeps alpha comparable across models
                    alpha = 0.8 * float((pc.argmax(1) != yc).mean())
                if alpha <= 0:
                    continue
                pts = []
                for M in FIXED_MS:
                    kc = np.random.default_rng(1000 + seed).binomial(M, pc[:, 1]).astype(float)
                    b = certify(lambda lam, dsh, kc=kc, M=M: fixed_decide(kc, M, lam, dsh),
                                yc, alpha)
                    if b is None:
                        pts.append((float('nan'), float(M)))
                        continue
                    kt = np.random.default_rng(2000 + seed).binomial(M, pt[:, 1]).astype(float)
                    ac, _ = fixed_decide(kt, M, b[1], b[2])
                    cov = float(ac.mean())
                    rec[f'M{M}'].append(cov)
                    pts.append((cov, float(M)))
                trc = ladder_sim(pc, np.random.default_rng(1000 + seed))
                b = certify(lambda lam, dsh: ladder_decide(trc, lam, dsh)[:2], yc, alpha)
                if b is None:
                    continue
                ac, _, sh = ladder_decide(
                    ladder_sim(pt, np.random.default_rng(2000 + seed)), b[1], b[2])
                lcov, lsh = float(ac.mean()), float(sh.mean())
                rec['ladder_cov'].append(lcov)
                rec['ladder_sh'].append(lsh)
                n_eval += 1
                if not dominated(lcov, lsh, pts):
                    wins += 1

            def mn(v):
                return float(np.mean(v)) if len(v) else float('nan')

            cells = " ".join(f"{mn(rec['M' + str(M)]):>5.3f}/{M:<6d}" for M in FIXED_MS)
            print(f'  {name:>10} | {cells} | '
                  f"{mn(rec['ladder_cov']):>6.3f}/{mn(rec['ladder_sh']):<7.1f} "
                  f"{wins:>6}/{n_eval:<7}")
        print('  cell = mean certified coverage / shots per instance')


if __name__ == '__main__':
    main()
