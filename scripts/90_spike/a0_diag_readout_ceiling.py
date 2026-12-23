# -*- coding: utf-8 -*-
"""Is the VQC margin ceiling caused by the single-wire readout?

The deployed circuit reads qml.probs(wires=[0]), so p1 = (1 - <Z_0>)/2 is computed from
the REDUCED state of wire 0.  Entangling layers leave that reduced state mixed, which
bounds |<Z_0>| away from 1 and therefore caps the Born margin.  A parity readout
<Z_0 Z_1 ... Z_{n-1}> is a global observable with no such cap (a GHZ state reaches +-1),
and it is still a two-outcome Born distribution, so every piece of the Clopper-Pearson /
Theorem 2 machinery carries over unchanged.

This probe takes the ALREADY TRAINED Spambase weights and recomputes both readouts on the
same states.  It does not retrain, so parity ACCURACY is meaningless here; the question is
only whether the margin ceiling is a property of the readout.

Origin: session diagnostics that motivated plan v03 section 3 (A2 path 5, claim (다)).
Date: 2026-11-12. Copied from the session scratchpad; absolute paths replaced by
ROOT = parents[2]. The computation is unchanged.

Random streams: none drawn in this script. The Spambase split is built by
run_spambase.build_split_sb(0, 8), whose train_test_split uses random_state=0. The trained
weights come from results/instances/cc_sb_seed0.npz.

Read-only, CPU, writes nothing.
"""
import sys
from pathlib import Path
import numpy as np
import torch
import pennylane as qml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts' / '10_experiments'))
import cc_core as C

C.N_QUBITS = 8
import run_spambase as SB


def main():
    print('[rng] no random draws in this script; Spambase split = build_split_sb(0, 8) '
          '(train_test_split random_state=0); weights from cc_sb_seed0.npz (seed 0)')
    seed = 0
    split = SB.build_split_sb(seed, 8)
    d = np.load(ROOT / 'results' / 'instances' / f'cc_sb_seed{seed}.npz')
    w = torch.tensor(d['weights'], dtype=torch.float64)
    n_layers = int(d['n_layers'])

    dev = qml.device('default.qubit', wires=8)

    @qml.qnode(dev, interface='torch')
    def full(x, weights):
        C._body(x, weights, n_layers)
        return qml.probs(wires=range(8))

    x = torch.tensor(split.x_test, dtype=torch.float64)
    with torch.no_grad():
        P = np.asarray(full(x, w))                      # (n, 256) full outcome distribution

    bits = ((np.arange(256)[:, None] >> np.arange(8)[None, :]) & 1)
    par = bits.sum(1) % 2                               # parity of each basis state
    w0 = bits[:, 7]                                     # wire 0 is the most significant bit

    p1_wire0 = P[:, w0 == 1].sum(1)
    p1_par = P[:, par == 1].sum(1)

    # cross-check against the stored dump: single-wire readout must reproduce it
    stored = d['p_exact_test'][:, 1]
    err = np.abs(p1_wire0 - stored).max()

    for name, p1 in [('single-wire  <Z_0>', p1_wire0), ('parity  <Z_0...Z_7>', p1_par)]:
        m = np.abs(2 * p1 - 1)
        print(f'{name:>22}  mean={m.mean():.4f}  max={m.max():.4f}  '
              f'frac>0.90={(m > 0.90).mean():.4f}  frac>0.99={(m > 0.99).mean():.4f}')
    print(f'\n  single-wire reproduces the stored dump to {err:.2e}  '
          f'(sanity check, should be ~1e-15)')

    # purity of the reduced readout state bounds |<Z_0>|
    print('\n  reduced-state purity of wire 0 (1.0 = pure, 0.5 = maximally mixed):')
    # |<Z_0>| <= sqrt(2*purity - 1)
    pur = []
    for i in range(0, len(P), 1):
        pass
    p0 = 1 - p1_wire0
    # Bloch length r satisfies purity = (1+r^2)/2 ; |<Z_0>| <= r
    # we can only bound r from below by |<Z_0>|, so report the achieved |<Z_0>| spread
    print(f'    achieved |<Z_0>| : mean={np.abs(2*p1_wire0-1).mean():.4f} '
          f'max={np.abs(2*p1_wire0-1).max():.4f}')
    print(f'    achieved |<Z_par>|: mean={np.abs(2*p1_par-1).mean():.4f} '
          f'max={np.abs(2*p1_par-1).max():.4f}')


if __name__ == '__main__':
    main()
