# -*- coding: utf-8 -*-
"""A0 diagnostic: stage profile of the adaptive shot ladder on the real tasks.

Asks why the adaptive ladder is rarely selected on Credit Card and Spambase: per stage, the
fraction accepted and the fraction deferred, the mean shot cost, and the ladder coverage
against the nearest fixed budget with the same or lower cost.

Origin: session diagnostics that motivated plan v03 section 3
(docs/03_protocols/06_audit_response_plan_v03.md). Date: 2026-11-12.
Copied from the session scratchpad; absolute paths replaced by ROOT = parents[2].
The computation is unchanged.

Random streams: ladder_profile and fixed_cov each create np.random.default_rng(7) per call
(a diagnostic stream, not the test stream 2000+seed; see plan section 3). The temper-mixture
rows create np.random.default_rng(50000) per row. Instances: results/instances, seed 0.

Reads the frozen instance dumps only. CPU, read-only, writes nothing.
"""
import sys
from pathlib import Path
import glob
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts' / '20_analysis'))
from cc_risk_control import cp_bounds, margin_interval, STAGES, INCR

INST = str(ROOT / 'results' / 'instances')


def temper(p, T):
    q = np.power(np.clip(p, 1e-12, None), 1.0 / T)
    return q / q.sum(axis=1, keepdims=True)


def mix(p, h, rng, te=0.3, th=2.5):
    hard = rng.random(len(p)) < h
    out = temper(p, te).copy()
    if hard.any():
        out[hard] = temper(p[hard], th)
    return out


def ladder_profile(p, lam, dshot, seed=7):
    """Per-stage accept/defer fractions and mean shot cost."""
    n = len(p)
    rng = np.random.default_rng(seed)
    cum = np.zeros(n)
    done = np.zeros(n, bool)
    shots = np.full(n, float(STAGES[-1]))
    eta = dshot / len(STAGES)
    prof = []
    acc_tot = np.zeros(n, bool)
    for M, inc in zip(STAGES, INCR):
        cum = cum + rng.binomial(inc, p[:, 1])
        lo, hi = cp_bounds(cum, M, eta)
        und, ove = margin_interval(lo, hi)
        a = (~done) & (und > lam)
        d = (~done) & (ove < lam) & (~a)
        prof.append((M, float(a.mean()), float(d.mean())))
        acc_tot |= a
        shots[a | d] = M
        done |= (a | d)
    return prof, float(done.mean()), float(acc_tot.mean()), float(shots.mean())


def fixed_cov(p, M, lam, dshot, seed=7):
    rng = np.random.default_rng(seed)
    k = rng.binomial(M, p[:, 1]).astype(float)
    lo, hi = cp_bounds(k, M, dshot)
    und, _ = margin_interval(lo, hi)
    return float((und > lam).mean())


def main():
    print('[rng] ladder_profile and fixed_cov: default_rng(7) per call; temper rows: '
          'default_rng(50000) per row; instance seed 0 (cc_q12_seed0, cc_sb_seed0)')
    rows = []
    for tag, label in [('q12', 'CreditCard q12'), ('sb', 'Spambase sb')]:
        f = sorted(glob.glob(f'{INST}/cc_{tag}_seed*.npz'))[0]
        rows.append((label, np.load(f)['p_exact_test']))
    p0 = np.load(sorted(glob.glob(f'{INST}/cc_q12_seed*.npz'))[0])['p_exact_test']
    for h in [0.0, 0.3, 0.7, 1.0]:
        rows.append((f'temper h={h:.2f}', mix(p0, h, np.random.default_rng(50000))))

    for lam, dshot in [(0.30, 0.05), (0.50, 0.05)]:
        print(f'\n=== lambda={lam}  delta_shot={dshot} ===')
        hdr = (f"{'source':>16} {'mMarg':>6} {'p95':>5} {'>0.9':>5} | "
               + " ".join(f"{'M' + str(M):>11}" for M in STAGES)
               + f" | {'acc':>5} {'shots':>6} | ladder vs fixed coverage")
        print(hdr)
        print('-' * len(hdr))
        for label, p in rows:
            m = np.abs(2 * p[:, 1] - 1)
            prof, res, acc, sh = ladder_profile(p, lam, dshot)
            cells = " ".join(f"{a:>5.2f}/{d:<5.2f}" for _, a, d in prof)
            # nearest fixed budget with the same or lower cost
            cands = [M for M in STAGES if M <= sh]
            best = max(cands) if cands else STAGES[0]
            fc = fixed_cov(p, best, lam, dshot)
            flag = 'LADDER' if acc > fc else 'fixed '
            print(f"{label:>16} {m.mean():>6.3f} {np.percentile(m, 95):>5.2f} "
                  f"{(m > 0.9).mean():>5.2f} | {cells} | {acc:>5.3f} {sh:>6.1f} | "
                  f"{acc:.3f} vs M={best} {fc:.3f}  -> {flag}")
        print('  cell = accept-fraction / defer-fraction resolved AT that stage')


if __name__ == '__main__':
    main()
