# -*- coding: utf-8 -*-
"""A0 diagnostic: headroom of a looser threshold (A1 payoff estimate).

Does a 20x looser threshold rescue the Spambase seeds that certify nothing at the Bonferroni
threshold? Logged result (results/log_a0_diagnostics.txt): only seed 19 certifies nothing;
seed 0 certifies one hypothesis (min p 2.657e-04 < 2.778e-04).

Bonferroni over the joint grid uses delta/360 = 2.78e-4.
A fixed-sequence procedure over 18 pre-ordered (policy, delta_shot) chains would use
delta/18 = 5.56e-3 for the FIRST hypothesis in each chain. So the question is where each
seed's minimum p-value falls.

IMPORTANT (read before using the numbers):
- The counts printed as "n cert @FS-th" are the number of hypotheses (all policies, deltas
  and lambdas) whose CALIBRATION p-value is <= delta/18. They are an UPPER BOUND on what a
  fixed-sequence procedure could certify. They are NOT fixed-sequence certifications: no chain
  order is applied and no sequential stopping is simulated here.
- The p-values are calibration-split p-values that were examined BEFORE viewing (plan v03,
  section 2, item 1, a pre-viewing record). Those p-values are the same calibration
  quantities the certification uses, so this is not an independent check.

Origin: session diagnostics that motivated plan v03 section 3
(docs/03_protocols/06_audit_response_plan_v03.md). Date: 2026-11-12.
Copied from the session scratchpad; absolute paths replaced by ROOT = parents[2].
The computation is unchanged.

Random streams: calibration draws only, np.random.default_rng(1000 + seed), created per
fixed M and per ladder trajectory. No test stream is used. seed is read from each file.

Read-only, CPU, writes nothing.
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
L_JOINT = 360
N_CHAIN = (len(FIXED_MS) + 1) * len(DSHOT_GRID)      # 18


def fixed_decide(k, M, lam, dshot):
    lo, hi = cp_bounds(k, M, dshot)
    und, _ = margin_interval(lo, hi)
    return und > lam, (k / M >= 0.5).astype(np.int8)


def ladder_decide(traj, lam, dshot):
    n = len(traj[0])
    acc = np.zeros(n, bool)
    pred = np.zeros(n, np.int8)
    done = np.zeros(n, bool)
    shots = np.full(n, float(MMAX))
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


def main():
    print('[rng] calibration only: default_rng(1000+seed) per fixed M and per ladder trajectory; '
          'no test draws; seed = instance file seed (first 20 sorted files per tag)')
    print("NOTE: 'n cert @FS-th' counts ALL hypotheses with calibration p <= delta/18. It is an "
          "UPPER BOUND, NOT a fixed-sequence certification (no chain order, no sequential stop).")
    print('NOTE: p-values come from calibration splits examined BEFORE viewing '
          '(plan v03 section 2, item 1).')
    th_bonf = DELTA_FWER / L_JOINT
    th_fs = DELTA_FWER / N_CHAIN
    print(f'Bonferroni threshold  delta/{L_JOINT} = {th_bonf:.3e}')
    print(f'Fixed-sequence        delta/{N_CHAIN}  = {th_fs:.3e}   ({th_fs / th_bonf:.0f}x looser)\n')

    for tag in ['sb', 'q12']:
        files = sorted(glob.glob(f'{INST}/cc_{tag}_seed*.npz'))[:20]
        print(f'=== {tag} ===')
        print(f'{"seed":>5} {"alpha":>7} {"min p":>11} {"n cert @Bonf":>13} '
              f'{"n cert @FS-th":>14} {"best cov @Bonf":>15} {"best cov @FS-th":>16}')
        for f in files:
            d = np.load(f)
            seed = int(d['seed'])
            yc = d['y_cal'].astype(int)
            alpha = 0.8 * float((d['p_exact_dev'].argmax(1) != d['y_dev'].astype(int)).mean())
            ps, covs = [], []
            for M in FIXED_MS:
                kc = np.random.default_rng(1000 + seed).binomial(
                    M, d['p_exact_cal'][:, 1]).astype(float)
                for dsh in DSHOT_GRID:
                    for lam in LAMBDA_GRID:
                        acc, pred = fixed_decide(kc, M, lam, dsh)
                        m = int(acc.sum())
                        if m == 0:
                            continue
                        k = int((pred[acc] != yc[acc]).sum())
                        ps.append(binom.cdf(k, m, alpha))
                        covs.append(m / len(yc))
            cum = np.zeros(len(yc))
            traj = []
            rc = np.random.default_rng(1000 + seed)
            for inc in INCR:
                cum = cum + rc.binomial(inc, d['p_exact_cal'][:, 1])
                traj.append(cum.copy())
            for dsh in DSHOT_GRID:
                for lam in LAMBDA_GRID:
                    acc, pred, _ = ladder_decide(traj, lam, dsh)
                    m = int(acc.sum())
                    if m == 0:
                        continue
                    k = int((pred[acc] != yc[acc]).sum())
                    ps.append(binom.cdf(k, m, alpha))
                    covs.append(m / len(yc))
            ps, covs = np.array(ps), np.array(covs)
            nb, nf = int((ps <= th_bonf).sum()), int((ps <= th_fs).sum())
            cb = covs[ps <= th_bonf].max() if nb else float('nan')
            cf = covs[ps <= th_fs].max() if nf else float('nan')
            flag = '   <-- rescued' if (nb == 0 and nf > 0) else ''
            if tag == 'q12' and nb > 0 and seed not in (0, 19):
                continue
            print(f'{seed:>5} {alpha:>7.4f} {ps.min():>11.3e} {nb:>13} {nf:>14} '
                  f'{cb:>15.3f} {cf:>16.3f}{flag}')
        print()


if __name__ == '__main__':
    main()
