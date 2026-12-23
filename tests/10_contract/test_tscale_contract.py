# -*- coding: utf-8 -*-
"""Contract tests (i)-(xi) for the trainable input scale VQC (plan v08, section 3.4 (c)).

Modules under test: scripts/10_experiments/cc_tscale.py and run_tscale.py.

Data use. Function-level tests build the PILOT seed 100 Spambase split and keep only its train and
dev rows (calibration and test rows are dropped right after the split). Runner tests train tiny models
on main seeds 0 and 1 (2 to 60 steps) inside a temporary results folder, because the runner dumps
calibration and test probabilities and the plan reserves pilot seeds for train and dev rows. The real
results/ folder is only read (the reference dump cc_sb_seed0.npz, labels and key names); every write
goes to pytest's tmp_path (C.RESULTS is monkeypatched and each test asserts the redirection).

Measured maxima are printed with the prefix "MEASURED" (run pytest with -s to see them).
"""
from __future__ import annotations

import json
import shutil
import sys
import warnings
from pathlib import Path

import numpy as np
import pennylane as qml
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT / "scripts" / "10_experiments", ROOT / "scripts" / "20_analysis"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import cc_core as C                       # noqa: E402
import cc_readout as R                    # noqa: E402
import cc_tscale as T                     # noqa: E402
import run_tscale as RT                   # noqa: E402
from run_spambase import build_split_sb   # noqa: E402

REAL_RESULTS = C.RESULTS
REF_DUMP = REAL_RESULTS / "instances" / "cc_sb_seed0.npz"
PILOT_SEED = 100
TEST_THREADS = 2          # torch intra-op threads used by every training in this file
READOUTS = ("wire0", "parity")


# ----------------------------------------------------------------------------------
# helpers and fixtures
# ----------------------------------------------------------------------------------
@pytest.fixture(autouse=True)
def _restore_state():
    nq, thr, res = C.N_QUBITS, torch.get_num_threads(), C.RESULTS
    torch.set_num_threads(TEST_THREADS)
    yield
    R.set_readout("wire0")
    C.N_QUBITS = nq
    C.RESULTS = res
    torch.set_num_threads(thr)


def _train_dev_only(seed: int, nq: int) -> C.Split:
    """Pilot split: keep train and dev rows, drop calibration and test rows at once."""
    sp = build_split_sb(seed, nq)
    return C.Split(x_tr=sp.x_tr, y_tr=sp.y_tr, x_dev=sp.x_dev, y_dev=sp.y_dev,
                   x_cal=None, y_cal=None, x_test=None, y_test=None, meta=sp.meta)


@pytest.fixture(scope="module")
def pilot_split():
    return _train_dev_only(PILOT_SEED, 8)


def _rand(seed, L, nq=8, n=64):
    rng = np.random.default_rng(seed)
    x = torch.tensor(rng.uniform(-np.pi, np.pi, (n, nq)), dtype=torch.float64)
    w = torch.tensor(rng.normal(0.0, 1.0, (L, nq, 3)), dtype=torch.float64)
    s = torch.tensor(rng.uniform(0.4, 1.8, (L, nq)), dtype=torch.float64)
    return x, w, s


def _ref_qnode(L: int, readout: str):
    """Independent reference: AngleEmbedding(x * s[l]) per layer (template path, not explicit RY)."""
    n = C.N_QUBITS
    dev = qml.device("default.qubit", wires=n)

    @qml.qnode(dev, interface="torch", diff_method="backprop")
    def circ(x, w, s):
        for l in range(L):
            qml.AngleEmbedding(x * s[l], wires=range(n), rotation="Y")
            qml.StronglyEntanglingLayers(w[l: l + 1], wires=range(n))
        if readout == "wire0":
            return qml.probs(wires=[0])
        obs = qml.PauliZ(0)
        for i in range(1, n):
            obs = obs @ qml.PauliZ(i)
        return qml.expval(obs)

    def probs(x, w, s):
        out = circ(x, w, s)
        if readout == "wire0":
            return out
        return torch.stack([(1.0 + out) / 2.0, (1.0 - out) / 2.0], dim=1)

    return probs


def _odd_mass_gap(p_par: np.ndarray, hw: np.ndarray) -> float:
    return float(np.abs(p_par[:, 1] - hw[:, 1::2].sum(1)).max())


def _use_tmp_results(monkeypatch, base: Path) -> Path:
    res = base / "results"
    res.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(C, "RESULTS", res)
    assert C.RESULTS == res and REAL_RESULTS not in res.parents and res != REAL_RESULTS
    return res


def _tree(p: Path) -> set:
    return {str(q.relative_to(p)) for q in p.rglob("*")}


def _real_test_files() -> list:
    """Files of this test module's tags under the REAL results folder (must stay empty).

    Other jobs may write to results/ while the tests run, so only the test tags are checked.
    """
    return [p for pat in ("cc_tst_*", "cc_e1_joint_grid_tst_*") for p in REAL_RESULTS.rglob(pat)]


# Runner runs shared by (v), (vi), (vii), (ix), (xi): built once per module in a tmp folder.
E2E_TAG, FLIP_TAG, PAR_TAG = "tst_e2e", "tst_flip", "tst_par"
E2E_ARGS = ["--dataset", "sb", "--readout", "wire0", "--layers", "2", "--steps", "40",
            "--qubits", "4", "--threads", str(TEST_THREADS)]
FLIP_STEPS = 60


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    base = tmp_path_factory.mktemp("tscale_runs")
    mp = pytest.MonkeyPatch()
    nq, thr = C.N_QUBITS, torch.get_num_threads()
    try:
        res = _use_tmp_results(mp, base)
        assert not _real_test_files()
        # two "processes" with disjoint seeds, produced in the order 1 then 0
        assert RT.main(E2E_ARGS + ["--tag", E2E_TAG, "--seeds", "1"]) == 0
        assert RT.main(E2E_ARGS + ["--tag", E2E_TAG, "--seeds", "0"]) == 0
        assert RT.main(["--merge", "--tag", E2E_TAG, "--seeds", "0", "1"]) == 0

        # constructed interior selection: dev labels flipped, so dev NLL rises while the train fit improves
        real_build = RT.build_split

        def flipped(dataset, seed):
            sp = real_build(dataset, seed)
            sp.y_dev = (1 - sp.y_dev).astype(sp.y_dev.dtype)
            return sp

        mp.setattr(RT, "build_split", flipped)
        flip_args = ["--dataset", "sb", "--readout", "wire0", "--layers", "2", "--steps", str(FLIP_STEPS),
                     "--qubits", "4", "--threads", str(TEST_THREADS), "--tag", FLIP_TAG, "--seeds", "0"]
        assert RT.main(flip_args) == 0
        mp.setattr(RT, "build_split", real_build)

        # parity readout with the default qubit count (8 for sb)
        assert RT.main(["--dataset", "sb", "--readout", "parity", "--layers", "1", "--steps", "2",
                        "--threads", str(TEST_THREADS), "--tag", PAR_TAG, "--seeds", "0"]) == 0
        assert not _real_test_files()                    # nothing of these test tags in the real results
    finally:
        mp.undo()
        C.N_QUBITS = nq
        torch.set_num_threads(thr)
    return {"base": base, "res": res, "flipped_build": flipped}


# ----------------------------------------------------------------------------------
# (i) scales fixed at 1 reproduce the existing circuits (8 qubits, random inputs and weights)
# ----------------------------------------------------------------------------------
@pytest.mark.parametrize("L", [1, 3])
def test_i_unit_scales_equal_existing_circuits(L):
    C.N_QUBITS = 8
    x, w, _ = _rand(11 + L, L)
    ones = torch.ones((L, 8), dtype=torch.float64)
    d_w0 = float((T.make_qnode_tscale(L, "wire0")(x, w, ones) - R._ORIG_MAKE_QNODE(L)(x, w)).abs().max())
    d_par = float((T.make_qnode_tscale(L, "parity")(x, w, ones) - R.make_qnode_parity(L)(x, w)).abs().max())
    xn = x.numpy()
    R.set_readout("wire0")
    d_ep0 = float(np.abs(T.exact_probs_tscale(xn, w, ones, L, "wire0") - C.exact_probs(xn, w, L)).max())
    R.set_readout("parity")
    d_ep1 = float(np.abs(T.exact_probs_tscale(xn, w, ones, L, "parity") - C.exact_probs(xn, w, L)).max())
    d_hw = float(np.abs(T.hamming_weight_probs_tscale(xn, w, ones, L, chunk=32)
                        - R.hamming_weight_probs(xn, w, L, chunk=32)).max())
    print(f"MEASURED (i) L={L}: qnode wire0 {d_w0:.1e}, qnode parity {d_par:.1e}, exact wire0 {d_ep0:.1e}, "
          f"exact parity {d_ep1:.1e}, hamming {d_hw:.1e}")
    for d in (d_w0, d_par, d_ep0, d_ep1, d_hw):
        assert d <= 1e-12


# ----------------------------------------------------------------------------------
# (ii) train_scales=False reproduces cc_readout.train_vqc_select(select="nll")
#
# Contract (plan v08 3.4 (c), first clause): BIT-IDENTICAL weights, selected step and history when
# both runs use the SAME torch thread count. Thread counts used here: 1 and TEST_THREADS = 2, each set
# explicitly with torch.set_num_threads for both runs of a pair. Tolerance: 0.0 (exact equality).
#
# Weights are reproducible bit for bit only at the same thread count (the same --threads value of
# run_tscale.py). The plan's second clause ("at most 1e-8 when the thread counts differ") is not
# attainable even for the existing train_vqc_select against itself (measured 2026-11-14 at this
# setting: 4.8e-8 wire0, 3.1e-8 parity between 1 and 2 threads after 40 steps), so no cross-thread
# tolerance is asserted; test_ii_cross_thread_informational only measures and warns.
# ----------------------------------------------------------------------------------
II_KW = dict(n_layers=2, steps=40, lr=0.08, batch=256)
_II_CACHE: dict = {}


def _ii_train(split, fn: str, readout: str, threads: int):
    """Cached trainings for (ii): fn 'select' = existing train_vqc_select(select='nll'),
    'tscale' = train_vqc_tscale(train_scales=False); explicit torch thread count."""
    key = (fn, readout, threads)
    if key not in _II_CACHE:
        C.N_QUBITS = 8
        prev = torch.get_num_threads()
        torch.set_num_threads(threads)
        try:
            if fn == "select":
                R.set_readout(readout)
                w, info = R.train_vqc_select(split, PILOT_SEED, select="nll", class_weight=False, **II_KW)
                s = None
            else:
                w, s, info = T.train_vqc_tscale(split, PILOT_SEED, readout=readout, train_scales=False, **II_KW)
                assert info["torch_threads"] == threads
        finally:
            torch.set_num_threads(prev)
            R.set_readout("wire0")
        _II_CACHE[key] = (w, s, info)
    return _II_CACHE[key]


@pytest.mark.parametrize("threads", [1, TEST_THREADS])
@pytest.mark.parametrize("readout", READOUTS)
def test_ii_fixed_scales_reproduce_train_vqc_select(pilot_split, readout, threads):
    w_ref, _, info_ref = _ii_train(pilot_split, "select", readout, threads)
    w_ts, s_ts, info_ts = _ii_train(pilot_split, "tscale", readout, threads)
    d_same = float((w_ts - w_ref).abs().max())
    print(f"MEASURED (ii) {readout}: max|dw| new vs existing at equal threads "
          f"({threads}/{threads}) = {d_same:.1e}; selected step {info_ts['selected_step']} "
          f"(existing {info_ref['selected_step']})")
    assert d_same == 0.0 and torch.equal(w_ts, w_ref)
    assert torch.equal(s_ts, torch.ones((2, 8), dtype=torch.float64))
    assert info_ts["selected_step"] == info_ref["selected_step"]
    assert info_ts["selected_dev_nll"] == info_ref["selected_dev_nll"]
    assert info_ts["selected_dev_bacc"] == info_ref["selected_dev_bacc"]
    assert info_ts["history"] == info_ref["history"]
    assert info_ts["n_params"] == C.n_vqc_params(2) == 48 and info_ts["train_scales"] is False


@pytest.mark.parametrize("readout", READOUTS)
def test_ii_cross_thread_informational(pilot_split, readout):
    """Informational, always passes: 1 thread versus TEST_THREADS for the existing function against
    itself and for the new function against the existing one. Warns if the new-versus-existing gap is
    more than 10 times the existing-versus-existing gap. No tolerance is asserted (see above)."""
    ex1 = _ii_train(pilot_split, "select", readout, 1)[0]
    ex2 = _ii_train(pilot_split, "select", readout, TEST_THREADS)[0]
    new1 = _ii_train(pilot_split, "tscale", readout, 1)[0]
    new2 = _ii_train(pilot_split, "tscale", readout, TEST_THREADS)[0]
    d_ex = float((ex1 - ex2).abs().max())
    d_new_a = float((new1 - ex2).abs().max())
    d_new_b = float((new2 - ex1).abs().max())
    d_new = max(d_new_a, d_new_b)
    d_eq1 = float((new1 - ex1).abs().max())
    print(f"MEASURED (ii-info) {readout}: existing vs existing (1 vs {TEST_THREADS} threads) = {d_ex:.1e}; "
          f"new vs existing across threads = {d_new_a:.1e} (new 1 thr vs existing {TEST_THREADS}), "
          f"{d_new_b:.1e} (new {TEST_THREADS} vs existing 1); new vs existing both at 1 thread = {d_eq1:.1e}")
    if d_new > 10.0 * d_ex:
        warnings.warn(f"(ii-info) {readout}: new-versus-existing cross-thread gap {d_new:.1e} exceeds 10x the "
                      f"existing-versus-existing gap {d_ex:.1e}")


# ----------------------------------------------------------------------------------
# (iii) + (viii, part 2): trainable scales move, shapes, parameter count
# ----------------------------------------------------------------------------------
@pytest.mark.parametrize("readout", READOUTS)
def test_iii_viii_scales_train(pilot_split, readout):
    C.N_QUBITS = 8
    L = 2
    w, s, info = T.train_vqc_tscale(pilot_split, PILOT_SEED, n_layers=L, steps=3, batch=256,
                                    readout=readout, train_scales=True)
    assert tuple(w.shape) == (L, 8, 3) and tuple(s.shape) == (L, 8)
    assert info["n_params"] == L * 8 * 3 + L * 8 == 64
    assert info["n_params_weights"] == 48 and info["n_params_scales"] == 16
    assert info["train_scales"] is True and info["readout"] == readout and info["select"] == "nll"
    assert info["torch_threads"] == TEST_THREADS
    dmax = float((s - 1.0).abs().max())
    print(f"MEASURED (iii) {readout}: after 3 steps max|s-1| = {dmax:.3e}, all entries moved: "
          f"{bool((s != 1.0).all())}")
    assert dmax > 0.0 and not info["scale_summary"]["all_equal_1"]
    assert [h["step"] for h in info["history"]] == [3]
    assert set(info["history"][0]) == {"step", "loss", "dev_bacc", "dev_nll"}


# ----------------------------------------------------------------------------------
# (viii, part 1): scale gradient equals a central finite difference at random scales
# ----------------------------------------------------------------------------------
@pytest.mark.parametrize("readout", READOUTS)
def test_viii_scale_gradient_matches_finite_difference(readout):
    C.N_QUBITS = 8
    L = 2
    x, w, s0 = _rand(77, L, n=48)
    y = torch.tensor(np.random.default_rng(78).integers(0, 2, len(x)), dtype=torch.long)
    circ = T.make_qnode_tscale(L, readout)

    def loss_of(s):
        p = circ(x, w, s).clamp_min(1e-12)
        return torch.nn.functional.nll_loss(p.log(), y)

    s = s0.clone().requires_grad_(True)
    loss_of(s).backward()
    g_ad = s.grad.detach().clone()
    h = 1e-5
    g_fd = torch.zeros_like(s0)
    with torch.no_grad():
        for l in range(L):
            for i in range(8):
                sp_, sm_ = s0.clone(), s0.clone()
                sp_[l, i] += h
                sm_[l, i] -= h
                g_fd[l, i] = (loss_of(sp_) - loss_of(sm_)) / (2 * h)
    rel = float((g_ad - g_fd).abs().max() / g_fd.abs().max())
    rel_norm = float((g_ad - g_fd).norm() / g_fd.norm())
    print(f"MEASURED (viii) {readout}: max|g_ad - g_fd| / max|g_fd| = {rel:.2e}, norm-wise {rel_norm:.2e}, "
          f"max|g| = {float(g_fd.abs().max()):.3e}")
    assert float(g_fd.abs().max()) > 1e-4
    assert rel <= 1e-6 and rel_norm <= 1e-6


# ----------------------------------------------------------------------------------
# (iv) and (x): parity class-1 probability equals the odd Hamming-weight mass, at unit and random
#      scales; at random scales the circuit equals an independent reference, and a scale-unaware
#      Hamming-weight function is detected.
# ----------------------------------------------------------------------------------
@pytest.mark.parametrize("unit", [True, False], ids=["unit_scales", "random_scales"])
def test_iv_x_parity_equals_odd_hamming_mass(unit):
    C.N_QUBITS = 8
    L = 3
    x, w, s = _rand(5, L, n=96)
    if unit:
        s = torch.ones((L, 8), dtype=torch.float64)
    xn = x.numpy()
    p_par = T.exact_probs_tscale(xn, w, s, L, "parity")
    hw = T.hamming_weight_probs_tscale(xn, w, s, L, chunk=40)
    gap = _odd_mass_gap(p_par, hw)
    assert hw.shape == (len(xn), 9)
    assert np.abs(hw.sum(1) - 1.0).max() < 1e-12 and np.abs(p_par.sum(1) - 1.0).max() < 1e-12
    assert np.abs(p_par[:, 0] - hw[:, 0::2].sum(1)).max() <= 1e-12
    print(f"MEASURED ({'iv' if unit else 'x'}) parity vs odd Hamming mass: {gap:.1e}")
    assert gap <= 1e-12
    if not unit:
        # a scale-unaware Hamming-weight function (scales = 1) must fail the same comparison
        gap_unaware = _odd_mass_gap(p_par, R.hamming_weight_probs(xn, w, L, chunk=40))
        gap_unaware2 = _odd_mass_gap(T.exact_probs_tscale(xn, w, torch.ones_like(s), L, "parity"), hw)
        print(f"MEASURED (x) scale-unaware gaps: hamming {gap_unaware:.3f}, exact {gap_unaware2:.3f}")
        assert gap_unaware > 1e-3 and gap_unaware2 > 1e-3


@pytest.mark.parametrize("readout", READOUTS)
def test_x_random_scales_equal_independent_reference(readout):
    C.N_QUBITS = 8
    L = 3
    x, w, s = _rand(21, L)
    got = T.make_qnode_tscale(L, readout)(x, w, s)
    ref = _ref_qnode(L, readout)(x, w, s)
    d_ref = float((got - ref).abs().max())
    # layer-constant scales: equals the EXISTING production circuit fed with x * c
    c = s[0].clone()
    s_const = c.expand(L, 8).clone()
    got_c = T.make_qnode_tscale(L, readout)(x, w, s_const)
    prod = (R._ORIG_MAKE_QNODE(L) if readout == "wire0" else R.make_qnode_parity(L))(x * c, w)
    d_prod = float((got_c - prod).abs().max())
    d_unit = float((got - T.make_qnode_tscale(L, readout)(x, w, torch.ones_like(s))).abs().max())
    print(f"MEASURED (x) {readout}: vs AngleEmbedding reference {d_ref:.1e}, layer-constant vs production "
          f"{d_prod:.1e}, change vs unit scales {d_unit:.3f}")
    assert d_ref <= 1e-12 and d_prod <= 1e-12
    assert d_unit > 1e-3                                   # the scales do act on the circuit


# ----------------------------------------------------------------------------------
# (v) runner guards: no overwrite, seed guard, seed claim, merge preconditions
# ----------------------------------------------------------------------------------
def _train_args(tag, *seeds):
    return E2E_ARGS + ["--tag", tag, "--seeds", *map(str, seeds)]


@pytest.mark.parametrize("args,needle", [
    (_train_args("tst_g", 0, 0), "duplicate"),
    (_train_args("tst_g", 25), "takes main"),
    (_train_args("tst_g_cf", 5), "takes confirm"),
    (_train_args("tst_g", 19, 20), "mixes"),
    (_train_args("tst_g", 100), "pilot"),
    (_train_args("tst_g", -1), "neither"),
    (_train_args("../tst_g", 0), "must match"),
    (["--merge", "--tag", "tst_g", "--seeds", "3", "100"], "pilot"),
    (["--verify", "--tag", "tst_g_cf", "--seeds", "3"], "takes confirm"),
])
def test_v_seed_guard_refuses_before_writing(tmp_path, monkeypatch, args, needle):
    res = _use_tmp_results(monkeypatch, tmp_path)
    with pytest.raises(SystemExit) as e:
        RT.main(args)
    assert needle in str(e.value)
    assert _tree(res) == set()


def test_v_seed_guard_accepts_confirmation_tag(tmp_path, monkeypatch):
    _use_tmp_results(monkeypatch, tmp_path)
    assert RT.seed_guard("sb_ts_cf", [20, 39]) == [20, 39]
    assert RT.seed_guard("sb_ts", [0, 19]) == [0, 19]


def test_v_refuses_existing_outputs_and_claimed_seeds(tmp_path, monkeypatch):
    res = _use_tmp_results(monkeypatch, tmp_path)
    tag = "tst_v"
    blockers = [RT.dump_path(tag, 0), RT.piece_path(tag, 0), RT.lock_path(tag, 0),
                RT.partial_path(tag, 0), RT.merged_path(tag)]
    for b in blockers:
        b.parent.mkdir(parents=True, exist_ok=True)
        b.write_bytes(b"sentinel")
        before = _tree(res)
        with pytest.raises(SystemExit) as e:
            RT.main(_train_args(tag, 0, 1))
        assert "already exists" in str(e.value)
        assert _tree(res) == before and b.read_bytes() == b"sentinel"
        b.unlink()
    # a second process claiming a seed between the existence check and training is refused too
    real_claim = RT._claim

    def racing_claim(path):
        if path.name.endswith("seed1.lock"):
            raise FileExistsError(path)
        real_claim(path)

    monkeypatch.setattr(RT, "_claim", racing_claim)
    with pytest.raises(SystemExit) as e:
        RT.main(_train_args(tag, 0, 1))
    assert "claimed" in str(e.value)
    assert not RT.lock_path(tag, 0).exists()               # its own partial claim was released


def test_v_merge_refuses_overwrite_missing_and_stray(runs, tmp_path, monkeypatch):
    monkeypatch.setattr(C, "RESULTS", runs["res"])
    out = RT.merged_path(E2E_TAG)
    before = out.read_bytes()
    with pytest.raises(SystemExit) as e:
        RT.main(["--merge", "--tag", E2E_TAG, "--seeds", "0", "1"])
    assert "overwrite" in str(e.value) and out.read_bytes() == before
    # missing piece, stray seed, and a pending claim, in a copy
    res2 = _use_tmp_results(monkeypatch, tmp_path / "copy")
    (res2 / "instances").mkdir()
    (res2 / "_pieces").mkdir()
    for sd in (0, 1):
        shutil.copy2(runs["res"] / "instances" / f"cc_{E2E_TAG}_seed{sd}.npz", res2 / "instances")
        shutil.copy2(runs["res"] / "_pieces" / f"cc_{E2E_TAG}_seed{sd}.json", res2 / "_pieces")
    with pytest.raises(SystemExit) as e:
        RT.main(["--merge", "--tag", E2E_TAG, "--seeds", "0", "1", "2"])
    assert "missing" in str(e.value)
    with pytest.raises(SystemExit) as e:
        RT.main(["--merge", "--tag", E2E_TAG, "--seeds", "0"])
    assert "outside --seeds" in str(e.value)
    RT.lock_path(E2E_TAG, 1).write_text("x")
    with pytest.raises(SystemExit) as e:
        RT.main(["--merge", "--tag", E2E_TAG, "--seeds", "0", "1"])
    assert "claimed" in str(e.value)
    assert not RT.merged_path(E2E_TAG).exists()


# ----------------------------------------------------------------------------------
# (vi) merging is independent of the order in which pieces were produced
# ----------------------------------------------------------------------------------
def test_vi_merge_byte_identical_across_orders(runs, tmp_path, monkeypatch):
    texts = []
    for name, order, seeds_arg in (("a", (0, 1), ["0", "1"]), ("b", (1, 0), ["1", "0"])):
        res = _use_tmp_results(monkeypatch, tmp_path / name)
        (res / "instances").mkdir()
        (res / "_pieces").mkdir()
        for sd in order:                                   # copy in a different production order
            shutil.copy(runs["res"] / "_pieces" / f"cc_{E2E_TAG}_seed{sd}.json", res / "_pieces")
            shutil.copy(runs["res"] / "instances" / f"cc_{E2E_TAG}_seed{sd}.npz", res / "instances")
        assert RT.main(["--merge", "--tag", E2E_TAG, "--seeds", *seeds_arg]) == 0
        texts.append(RT.merged_path(E2E_TAG).read_bytes())
    original = (runs["res"] / f"cc_{E2E_TAG}.json").read_bytes()   # pieces were produced as seed 1, then 0
    assert texts[0] == texts[1] == original
    m = json.loads(original)
    assert [r["seed"] for r in m["runs"]] == [0, 1] and m["seeds"] == [0, 1]
    for k in ("provenance", "n_qubits", "dataset", "readout", "select", "schema_version", "complete", "runs"):
        assert k in m
    assert m["schema_version"] == "tscale-v1" and m["complete"] is True and m["select"] == "nll"
    assert m["torch_threads"] == [TEST_THREADS]
    assert m["torch_threads_by_seed"] == {"0": TEST_THREADS, "1": TEST_THREADS}
    assert all(r["train_info"]["torch_threads"] == TEST_THREADS for r in m["runs"])
    ref_run_fields = {"seed", "tag", "readout", "select", "n_layers", "split_meta", "elapsed", "timing_sec",
                      "train_info", "history", "vqc", "classical", "dump", "class_weight"}
    assert all(ref_run_fields <= set(r) for r in m["runs"])


# ----------------------------------------------------------------------------------
# (vii) dump keys and labels equal those of the reference dump (seed 0)
# ----------------------------------------------------------------------------------
def test_vii_dump_keys_and_labels_match_reference(runs):
    ref = np.load(REF_DUMP)                               # read-only
    ref_keys = set(ref.files)
    for tag, extra in ((E2E_TAG, {"readout", "select", "scales"}),
                       (PAR_TAG, {"readout", "select", "scales", "p_hw_dev", "p_hw_cal", "p_hw_test"})):
        z = np.load(runs["res"] / "instances" / f"cc_{tag}_seed0.npz")
        assert set(z.files) == ref_keys | extra, sorted(set(z.files) ^ (ref_keys | extra))
        for k in ref_keys - {"weights", "schema_version"}:
            assert z[k].dtype == ref[k].dtype and z[k].shape == ref[k].shape, k
        for part in ("dev", "cal", "test"):
            assert np.array_equal(z[f"y_{part}"], ref[f"y_{part}"]), (tag, part)
        assert str(z["schema_version"]) == "tscale-v1" and str(z["select"]) == "nll"
        assert int(z["seed"]) == 0
    zp = np.load(runs["res"] / "instances" / f"cc_{PAR_TAG}_seed0.npz")
    assert str(zp["readout"]) == "parity" and zp["p_hw_test"].shape == (len(ref["y_test"]), 9)
    assert zp["weights"].shape == (1, 8, 3) and zp["scales"].shape == (1, 8)


# ----------------------------------------------------------------------------------
# (ix) round trip: dumped weights and scales reproduce p_exact_dev and the selected dev NLL,
#      including a constructed case whose selected step is interior
# ----------------------------------------------------------------------------------
def _round_trip(res: Path, tag: str, build):
    z = np.load(res / "instances" / f"cc_{tag}_seed0.npz")
    piece = json.loads((res / "_pieces" / f"cc_{tag}_seed0.json").read_text(encoding="utf-8"))
    nq = z["weights"].shape[1]
    C.N_QUBITS = nq
    sp = build("sb", 0)
    assert np.array_equal(sp.y_dev.astype(np.int8), z["y_dev"])
    p = T.exact_probs_tscale(sp.x_dev, z["weights"], z["scales"], int(z["n_layers"]), str(z["readout"]))
    dp = float(np.abs(p - z["p_exact_dev"]).max())
    dn = abs(T.dev_nll(p, z["y_dev"]) - piece["train_info"]["selected_dev_nll"])
    return dp, dn, piece


def test_ix_round_trip_and_interior_selection(runs, monkeypatch):
    monkeypatch.setattr(C, "RESULTS", runs["res"])
    dp, dn, piece = _round_trip(runs["res"], E2E_TAG, RT.build_split)
    print(f"MEASURED (ix) natural run: max|dp_dev| {dp:.1e}, |dNLL| {dn:.1e}, selected "
          f"{piece['train_info']['selected_step']}/{piece['steps']}")
    assert dp <= 1e-12 and dn <= 1e-10

    dp, dn, piece = _round_trip(runs["res"], FLIP_TAG, runs["flipped_build"])
    hist = piece["history"]
    sel = piece["train_info"]["selected_step"]
    print(f"MEASURED (ix) constructed run: max|dp_dev| {dp:.1e}, |dNLL| {dn:.1e}, selected {sel}/{FLIP_STEPS}, "
          f"dev NLL by step {[(h['step'], round(h['dev_nll'], 4)) for h in hist]}")
    assert dp <= 1e-12 and dn <= 1e-10
    assert [h["step"] for h in hist] == [20, 40, 60]
    assert sel != FLIP_STEPS and sel in (20, 40)                  # interior: not the last step
    assert sel == R.select_from_history(hist, "nll")["step"]
    # the dump holds the checkpoint of the selected (interior) step, not the final weights
    assert piece["train_info"]["selected_dev_nll"] == min(h["dev_nll"] for h in hist)
    assert piece["train_info"]["selected_dev_nll"] < hist[-1]["dev_nll"]

    # --verify recomputes the same quantities; under the flipped split it passes too
    monkeypatch.setattr(RT, "build_split", runs["flipped_build"])
    ok, line = RT.verify_seed(FLIP_TAG, 0)
    assert ok, line


def test_ix_verify_mode(runs, monkeypatch, capsys):
    monkeypatch.setattr(C, "RESULTS", runs["res"])
    assert RT.main(["--verify", "--tag", E2E_TAG, "--seeds", "0", "1"]) == 0
    assert RT.main(["--verify", "--tag", PAR_TAG, "--seeds", "0"]) == 0
    out = capsys.readouterr().out
    assert out.count("OK") == 3 and out.strip().splitlines()[-1] == "PASS"
    assert out.count(f"threads {TEST_THREADS} ") == 3
    # the flipped run fails against the real split (labels differ): verify must say FAIL
    assert RT.main(["--verify", "--tag", FLIP_TAG, "--seeds", "0"]) == 1
    assert capsys.readouterr().out.strip().splitlines()[-1] == "FAIL"


# ----------------------------------------------------------------------------------
# (xi) end to end: the analysis functions read the runner's dumps without modification
# ----------------------------------------------------------------------------------
def test_xi_analysis_functions_read_dumps(runs, monkeypatch):
    import cc_e1_joint_grid as E1
    import cc_a1_fixed_sequence as A1
    import cc_a2_real_task_gain as A2

    res = runs["res"]
    merged = json.loads((res / f"cc_{E2E_TAG}.json").read_text(encoding="utf-8"))
    assert [r["seed"] for r in merged["runs"]] == [0, 1]
    files = [res / "instances" / f"cc_{E2E_TAG}_seed{s}.npz" for s in (0, 1)]

    # E1: its per-seed logic lives in main(); run it on the tmp folder (RESULTS redirected, tmp tag)
    monkeypatch.setattr(E1, "RESULTS", res)
    assert E1.RESULTS == res and REAL_RESULTS not in res.parents
    real_out = REAL_RESULTS / f"cc_e1_joint_grid_{E2E_TAG}.json"
    assert not real_out.exists()
    monkeypatch.setattr(sys, "argv", ["cc_e1_joint_grid.py", "--tag", E2E_TAG, "--seeds", "2"])
    E1.main()
    assert not real_out.exists()
    e1 = json.loads((res / f"cc_e1_joint_grid_{E2E_TAG}.json").read_text(encoding="utf-8"))
    assert [r["seed"] for r in e1["per_seed"]] == [0, 1]

    for f in files:
        d = np.load(f)
        a1 = A1.analyse_seed(d)
        assert a1["seed"] == int(d["seed"]) and set(a1["procedures"]) == {"primary", "bonferroni", "dev_order"}
        json.dumps(a1, default=float)
        a2 = A2.analyze_seed(d)
        assert a2["seed"] == int(d["seed"]) and np.isfinite(a2["g"])
        json.dumps(a2, default=float)
        # E1's per-seed building blocks on the same dump (calibration shots, seed-specific stream)
        rc = np.random.default_rng(1000 + int(d["seed"]))
        traj = E1.ladder_sim(d["p_exact_cal"], rc)
        acc, pred, sh = E1.ladder_decide(traj, float(E1.LAMBDA_GRID[0]), float(E1.DSHOT_GRID[0]))
        assert acc.shape == pred.shape == sh.shape == (len(d["y_cal"]),)
    assert not _real_test_files()
