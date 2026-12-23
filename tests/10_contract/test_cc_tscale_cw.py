# -*- coding: utf-8 -*-
"""Contract tests (i)-(iv) for the S39 class-weighted retraining code (plan v18b section 1), plus an end-to-end runner check.

Modules under test: scripts/10_experiments/cc_tscale_cw.py and run_cw_train.py.

  (i)   with the class weights forced to [1, 1], the weight trajectory, the scale trajectory, the history and the selected
        step equal cc_tscale.train_vqc_tscale(train_scales=True) bit for bit at the same torch thread count, on a small
        synthetic split (natural dev labels and flipped dev labels, the latter forcing an interior selection);
  (ii)  class_weights equals the formula of cc_readout.train_vqc_select(class_weight=True), read from that function;
  (iii) weighted_nll equals torch's weighted mean (nll_loss with weight=cw) and the explicit formula, and the training loss
        and the checkpoint criterion of train_vqc_tscale_cw are that weighted mean with the train-share weights;
  (iv)  the runner refuses other tags, seeds outside 0..19 and existing outputs, before writing anything.
  (e2e) the runner on a SYNTHETIC split (registered test tag) writes dumps with the keys and dtypes of the reference dump,
        --verify passes and detects tampering, --merge writes the merged file, the analysis functions read the dumps.

Data use. No task data row is used for training: every training here runs on synthetic splits. The real results/ folder is
only read (configuration fields of results/cc_{q12_ts,sb_ts,mg_ts}.json and the key list and dtypes of the reference dump
cc_sb_ts_seed0.npz); every write goes to pytest's tmp_path (C.RESULTS is monkeypatched and each test checks that nothing
of the new tags appears in results/).

Measured maxima are printed with the prefix "MEASURED" (run pytest with -s to see them).
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT / "scripts" / "10_experiments", ROOT / "scripts" / "20_analysis"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import cc_core as C                       # noqa: E402
import cc_readout as R                    # noqa: E402
import cc_tscale as T                     # noqa: E402
import cc_tscale_cw as CW                 # noqa: E402
import run_tscale as RT                   # noqa: E402
import run_cw_train as RW                 # noqa: E402

REAL_RESULTS = C.RESULTS
REF_DUMP = REAL_RESULTS / "instances" / "cc_sb_ts_seed0.npz"
TEST_THREADS = 2
TEST_TAG = "tst_tsw"
SYN_SIZES = {"train": 200, "dev": 100, "cal": 150, "test": 150}
SYN_NQ = 4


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


def _real_test_files() -> list:
    return [p for pat in ("cc_tst_tsw*", "cc_q12_tsw*", "cc_sb_tsw*", "cc_mg_tsw*") for p in REAL_RESULTS.rglob(pat)]


def _tree(p: Path) -> set:
    return {str(q.relative_to(p)).replace("\\", "/") for q in p.rglob("*")}


def _use_tmp_results(monkeypatch, base: Path) -> Path:
    res = base / "results"
    res.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(C, "RESULTS", res)
    assert C.RESULTS == res and REAL_RESULTS not in res.parents and res != REAL_RESULTS
    return res


def synthetic_split(seed: int, sizes=None, nq: int = SYN_NQ, pos: float = 0.25, flip_dev: bool = False) -> C.Split:
    """Imbalanced synthetic task: angles in [-pi, pi] with a class-dependent shift. Deterministic in `seed`."""
    sizes = sizes or SYN_SIZES
    rng = np.random.default_rng(10_000 + seed)
    mu = rng.normal(0.0, 1.0, nq)
    parts = {}
    for name in ("train", "dev", "cal", "test"):
        n = sizes[name]
        n_pos = max(1, int(round(pos * n)))
        y = np.r_[np.ones(n_pos, np.int64), np.zeros(n - n_pos, np.int64)]
        rng.shuffle(y)
        x = np.clip(rng.normal(0.0, 1.0, (n, nq)) + 1.2 * y[:, None] * mu[None, :], -np.pi, np.pi)
        parts[name] = (x.astype(np.float64), y)
    y_dev = parts["dev"][1]
    if flip_dev:
        y_dev = (1 - y_dev).astype(np.int64)
    meta = {"seed": seed, "n_components": nq, "dataset": "spambase_uci94", "sizes": dict(sizes),
            "pos_rate": {k: float(parts[k][1].mean()) for k in parts}, "evr": 0.5 + 0.001 * seed}
    return C.Split(x_tr=parts["train"][0], y_tr=parts["train"][1], x_dev=parts["dev"][0], y_dev=y_dev,
                   x_cal=parts["cal"][0], y_cal=parts["cal"][1], x_test=parts["test"][0], y_test=parts["test"][1],
                   meta=meta)


# ----------------------------------------------------------------------------------
# (i) weights forced to [1, 1] reproduce cc_tscale.train_vqc_tscale bit for bit
# ----------------------------------------------------------------------------------
_TRACES: list = []


class RecordingAdam(torch.optim.Adam):
    """Adam that records a copy of every parameter after each step (same update rule, nothing else changes)."""

    def __init__(self, params, *args, **kwargs):
        super().__init__(list(params), *args, **kwargs)
        self.trace = []
        _TRACES.append(self.trace)

    def step(self, closure=None):
        out = super().step(closure)
        self.trace.append([p.detach().clone() for g in self.param_groups for p in g["params"]])
        return out


I_KW = dict(n_layers=2, steps=60, lr=0.08, batch=64, readout="wire0")


def _run_pair(monkeypatch, split, force_unit: bool):
    """(existing run, new run), each (w, s, info, trace); both at TEST_THREADS threads."""
    C.N_QUBITS = SYN_NQ
    monkeypatch.setattr(torch.optim, "Adam", RecordingAdam)
    if force_unit:
        monkeypatch.setattr(CW, "class_weights", lambda y: torch.tensor([1.0, 1.0], dtype=torch.float64))
    _TRACES.clear()
    w0, s0, info0 = T.train_vqc_tscale(split, 7, train_scales=True, **I_KW)
    w1, s1, info1 = CW.train_vqc_tscale_cw(split, 7, **I_KW)
    assert len(_TRACES) == 2
    return (w0, s0, info0, _TRACES[0]), (w1, s1, info1, _TRACES[1])


@pytest.mark.parametrize("flip", [False, True], ids=["natural_dev", "flipped_dev"])
def test_i_unit_weights_reproduce_train_vqc_tscale(monkeypatch, flip):
    split = synthetic_split(3, flip_dev=flip)
    (w0, s0, info0, tr0), (w1, s1, info1, tr1) = _run_pair(monkeypatch, split, force_unit=True)
    assert len(tr0) == len(tr1) == I_KW["steps"]
    d_w = max(float((a[0] - b[0]).abs().max()) for a, b in zip(tr0, tr1))
    d_s = max(float((a[1] - b[1]).abs().max()) for a, b in zip(tr0, tr1))
    print(f"MEASURED (i) {'flipped' if flip else 'natural'}: max|dw| over trajectory {d_w:.1e}, max|ds| {d_s:.1e}, "
          f"selected {info1['selected_step']} (existing {info0['selected_step']})")
    for a, b in zip(tr0, tr1):                             # weight and scale trajectories, every step
        assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])
    assert torch.equal(w0, w1) and torch.equal(s0, s1)
    assert info1["selected_step"] == info0["selected_step"]
    assert info1["selected_dev_nll"] == info0["selected_dev_nll"]
    assert info1["selected_dev_bacc"] == info0["selected_dev_bacc"]
    assert [h["step"] for h in info1["history"]] == [h["step"] for h in info0["history"]] == [20, 40, 60]
    for h0, h1 in zip(info0["history"], info1["history"]):
        assert (h1["loss"], h1["dev_nll"], h1["dev_bacc"]) == (h0["loss"], h0["dev_nll"], h0["dev_bacc"])
        assert h1["dev_wnll"] == h1["dev_nll"]                   # unit weights: the written-out formula = main dev_nll
    assert info1["selected_step_by_dev_nll"] == info1["selected_step"] == info0["selected_step"]
    alt = info1["alt_checkpoint"]
    assert alt["step"] == info1["selected_step"] and torch.equal(alt["weights"], w1) and torch.equal(alt["scales"], s1)
    assert info1["class_weight"] == [1.0, 1.0] and info1["select"] == "wnll"
    assert info1["torch_threads"] == info0["torch_threads"] == TEST_THREADS
    assert not torch.equal(s1, torch.ones_like(s1))                 # the scales trained
    if flip:                                                          # constructed interior selection
        assert info1["selected_step"] in (20, 40)


def test_i_train_share_weights_change_the_trajectory(monkeypatch):
    """Sanity: with the real (train-share) weights the trajectory differs from the unweighted one."""
    split = synthetic_split(3)
    (w0, s0, info0, tr0), (w1, s1, info1, tr1) = _run_pair(monkeypatch, split, force_unit=False)
    cw = info1["class_weight"]
    print(f"MEASURED (i-b) class weights {cw}, max|dw| first step {float((tr0[0][0] - tr1[0][0]).abs().max()):.2e}")
    assert cw != [1.0, 1.0] and cw[1] > cw[0]
    assert not torch.equal(tr0[0][0], tr1[0][0])
    assert info1["history"][0]["loss"] != info0["history"][0]["loss"]


# ----------------------------------------------------------------------------------
# (ii) class_weights equals the cc_readout formula
# ----------------------------------------------------------------------------------
def _readout_formula(y_tr) -> torch.Tensor:
    """The three lines of cc_readout.train_vqc_select (class_weight=True), copied for comparison."""
    pos = float(np.asarray(y_tr).mean())
    cw = torch.tensor([1.0 / (1.0 - pos), 1.0 / pos], dtype=torch.float64)
    return cw / cw.sum() * 2.0


def test_ii_class_weights_equal_cc_readout_function():
    C.N_QUBITS = SYN_NQ
    R.set_readout("wire0")
    for seed, pos in ((1, 0.25), (2, 0.4), (4, 0.1)):
        split = synthetic_split(seed, pos=pos)
        _, info = R.train_vqc_select(split, seed, n_layers=1, steps=1, batch=32, select="nll", class_weight=True)
        mine = [float(c) for c in CW.class_weights(split.y_tr)]
        print(f"MEASURED (ii) pos {split.y_tr.mean():.4f}: cc_readout {info['class_weight']} cc_tscale_cw {mine}")
        assert info["class_weight"] == mine                          # exact, from the function itself


@pytest.mark.parametrize("n_pos,n", [(1328, 6000), (631, 1601), (1407, 4000), (1, 7), (500, 1000), (6, 7)])
def test_ii_class_weights_formula_and_properties(n_pos, n):
    y = np.r_[np.ones(n_pos, np.int64), np.zeros(n - n_pos, np.int64)]
    np.random.default_rng(n).shuffle(y)
    cw = CW.class_weights(y)
    assert cw.dtype == torch.float64 and tuple(cw.shape) == (2,)
    assert torch.equal(cw, _readout_formula(y))
    pi = n_pos / n
    assert abs(float(cw.sum()) - 2.0) <= 1e-14
    assert abs(float(cw[1] / cw[0]) - (1 - pi) / pi) <= 1e-12 * max(1.0, (1 - pi) / pi)
    assert abs(float(cw[0]) - 2 * pi) <= 1e-14 and abs(float(cw[1]) - 2 * (1 - pi)) <= 1e-14


@pytest.mark.parametrize("y", [np.zeros(5, np.int64), np.ones(5, np.int64), np.array([], np.int64),
                               np.array([0, 1, 2]), np.zeros((2, 2), np.int64)])
def test_ii_class_weights_refuse_degenerate_labels(y):
    with pytest.raises(ValueError):
        CW.class_weights(y)


# ----------------------------------------------------------------------------------
# (iii) weighted_nll equals torch's weighted mean; training loss and checkpoint use it
# ----------------------------------------------------------------------------------
def test_iii_weighted_nll_equals_torch_weighted_mean():
    rng = np.random.default_rng(5)
    n = 777
    p1 = rng.uniform(0.0, 1.0, n)
    p1[:5] = 0.0                                                  # floors at 1e-12 on both classes
    p1[5:10] = 1.0
    p = torch.tensor(np.c_[1.0 - p1, p1], dtype=torch.float64)
    y = torch.tensor(rng.integers(0, 2, n), dtype=torch.long)
    for cw in (torch.tensor([0.4426, 1.5574], dtype=torch.float64), CW.class_weights(y.numpy()),
               torch.tensor([1.0, 1.0], dtype=torch.float64)):
        got = CW.weighted_nll(p, y, cw)
        ref_torch = torch.nn.functional.nll_loss(p.clamp_min(1e-12).log(), y, weight=cw)
        yy = y.numpy()
        wv = cw.numpy()[yy]
        lp = np.log(np.maximum(p.numpy()[np.arange(n), yy], 1e-12))
        ref_formula = float(-(wv * lp).sum() / wv.sum())
        d_torch = abs(float(got) - float(ref_torch))
        rel = abs(float(got) - ref_formula) / abs(ref_formula)
        rel_np = abs(CW.weighted_nll_np(p.numpy(), yy, cw.numpy()) - ref_formula) / abs(ref_formula)
        print(f"MEASURED (iii) cw {[round(float(c), 4) for c in cw]}: |weighted_nll - nll_loss(weight=cw)| "
              f"{d_torch:.1e}, rel diff to explicit formula {rel:.1e}, numpy version {rel_np:.1e}")
        assert d_torch <= 1e-12                                    # audit R7: 1e-12, summation order may differ
        assert rel <= 1e-14 and rel_np <= 1e-14
    # unit weights: bit for bit the main model's dev_nll formula (cc_tscale: -log(clamp(p_true)).mean())
    unit = torch.tensor([1.0, 1.0], dtype=torch.float64)
    main_formula = -p.gather(1, y[:, None])[:, 0].clamp_min(1e-12).log().mean()
    assert torch.equal(CW.weighted_nll(p, y, unit), main_formula)
    # and the training loss line with unit weights equals the unweighted loss of cc_tscale bit for bit (value and gradient)
    q = p.clamp_min(1e-12).clone().requires_grad_(True)
    q2 = p.clamp_min(1e-12).clone().requires_grad_(True)
    la = torch.nn.functional.nll_loss(q.log(), y, weight=unit)
    lb = torch.nn.functional.nll_loss(q2.log(), y)
    la.backward()
    lb.backward()
    assert torch.equal(la, lb) and torch.equal(q.grad, q2.grad)


def test_iii_training_loss_and_checkpoint_are_the_weighted_mean():
    """One step: the recorded loss is the weighted NLL of the first minibatch at the initial weights, and the recorded
    dev_wnll is the weighted NLL of the dev rows at the updated weights, both with the train-share weights."""
    C.N_QUBITS = SYN_NQ
    split = synthetic_split(6)
    seed, L, batch = 11, 2, 64
    w, s, info = CW.train_vqc_tscale_cw(split, seed, n_layers=L, steps=1, batch=batch)
    cw = CW.class_weights(split.y_tr)
    # replay the seeding of the training function: weights first, then the minibatch draw
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    w0 = 0.1 * torch.randn(C.weight_shape(L), dtype=torch.float64)
    idx = rng.choice(len(split.y_tr), size=min(batch, len(split.y_tr)), replace=False)
    circ = T.make_qnode_tscale(L, "wire0")
    with torch.no_grad():
        pb = circ(torch.tensor(split.x_tr[idx]), w0, torch.ones(T.scale_shape(L), dtype=torch.float64)).numpy()
    loss_ref = CW.weighted_nll_np(pb, split.y_tr[idx], cw.numpy())
    rec = info["history"][0]
    p_dev = T.exact_probs_tscale(split.x_dev, w, s, L, "wire0")
    wnll_ref = CW.weighted_nll_np(p_dev, split.y_dev, cw.numpy())
    print(f"MEASURED (iii) loss diff {abs(rec['loss'] - loss_ref):.1e}, dev wNLL diff {abs(rec['dev_wnll'] - wnll_ref):.1e}")
    assert rec["step"] == 1 and info["selected_step"] == 1
    assert abs(rec["loss"] - loss_ref) <= 1e-12
    assert abs(rec["dev_wnll"] - wnll_ref) <= 1e-12 and info["selected_dev_wnll"] == rec["dev_wnll"]
    assert abs(rec["dev_nll"] - T.dev_nll(p_dev, split.y_dev)) <= 1e-12
    assert abs(rec["dev_wnll"] - rec["dev_nll"]) > 1e-6                # the weights do change the criterion here
    assert info["class_weight"] == [float(c) for c in cw]
    assert info["class_weight_pos_rate"] == float(split.y_tr.mean())


def test_iii_checkpoint_is_the_dev_wnll_argmin_with_earliest_ties():
    hist = [{"step": 20, "dev_wnll": 0.5, "dev_nll": 0.1}, {"step": 40, "dev_wnll": 0.4, "dev_nll": 0.9},
            {"step": 60, "dev_wnll": 0.4, "dev_nll": 0.05}, {"step": 80, "dev_wnll": 0.45, "dev_nll": 0.01}]
    assert CW.select_from_history(hist)["step"] == 40               # not the dev NLL argmin, and the earlier tie
    assert CW.select_from_history(hist, "dev_nll")["step"] == 80
    with pytest.raises(ValueError):
        CW.select_from_history([])
    with pytest.raises(ValueError):
        CW.select_from_history(hist, "dev_bacc")
    with pytest.raises(ValueError):                                 # audit trap 4: cc_readout knows "bacc" and "nll" only
        R._better("wnll", hist[0], None)


# ----------------------------------------------------------------------------------
# (iv) runner guards: tags, seeds, existing outputs (nothing is written)
# ----------------------------------------------------------------------------------
def test_iv_frozen_tags_equal_plan_table_and_stored_configuration():
    assert RW.TAGS == {"q12_tsw": {"key": "cc", "ref": "q12_ts", "n_qubits": 12, "steps": 220, "threads": 4},
                       "sb_tsw": {"key": "sb", "ref": "sb_ts", "n_qubits": 8, "steps": 440, "threads": 1},
                       "mg_tsw": {"key": "mg", "ref": "mg_ts", "n_qubits": 8, "steps": 440, "threads": 1}}
    assert (RW.N_LAYERS, RW.LR, RW.BATCH, RW.READOUT, RW.SELECT) == (3, 0.08, 1024, "wire0", "wnll")
    assert RW.SMOKE_SEED == 100 and RW.SMOKE_STEPS == 20 and list(RW.SEEDS) == list(range(20))
    for tag in RW.TAGS:                                             # reads configuration fields of the real files only
        RW.check_reference_config(tag)
    assert RW.SPLIT_SIZES["cc"] == {"train": 6000, "dev": 2000, "cal": 10000, "test": 12000}
    assert RW.SPLIT_SIZES["sb"] == {"train": 1601, "dev": 500, "cal": 1500, "test": 1000}
    assert RW.SPLIT_SIZES["mg"] == {"train": 4000, "dev": 1500, "cal": 6000, "test": 7520}


@pytest.mark.parametrize("field,value", [("steps", 440), ("threads", 1), ("n_qubits", 8)])
def test_iv_configuration_check_stops_on_a_changed_constant(monkeypatch, field, value):
    monkeypatch.setitem(RW.TAGS, "q12_tsw", dict(RW.TAGS["q12_tsw"], **{field: value}))
    with pytest.raises(SystemExit) as e:
        RW.check_reference_config("q12_tsw")
    assert "STOP" in str(e.value)


@pytest.mark.parametrize("args,needle", [
    (["--tag", "q12_ts", "--seeds", "0"], "is not one of"),
    (["--tag", "sb_ts", "--seeds", "0"], "is not one of"),
    (["--tag", "mg_tsx", "--seeds", "0"], "is not one of"),
    (["--tag", "../q12_tsw", "--seeds", "0"], "is not one of"),
    (["--verify", "--tag", "q12_ctl4"], "is not one of"),
    (["--smoke", "--tag", "ht_ts"], "is not one of"),
    (["--tag", "q12_tsw", "--seeds", "20"], "outside 0..19"),
    (["--tag", "q12_tsw", "--seeds", "19", "20"], "outside 0..19"),
    (["--tag", "sb_tsw", "--seeds", "100"], "outside 0..19"),
    (["--tag", "mg_tsw", "--seeds", "-1"], "outside 0..19"),
    (["--tag", "sb_tsw", "--seeds", "3", "3"], "duplicate"),
    (["--tag", "sb_tsw"], "explicit --seeds"),
    (["--verify", "--tag", "sb_tsw", "--seeds", "39"], "outside 0..19"),
    (["--merge", "--tag", "mg_tsw", "--seeds", "25"], "outside 0..19"),
    (["--merge", "--tag", "q12_tsw", "--seeds", "0", "1"], "needs all 20"),
    (["--smoke", "--tag", "q12_tsw", "--seeds", "100"], "--seeds is not accepted"),
])
def test_iv_guards_refuse_before_writing(tmp_path, monkeypatch, args, needle):
    res = _use_tmp_results(monkeypatch, tmp_path)
    with pytest.raises(SystemExit) as e:
        RW.main(args)
    assert needle in str(e.value), str(e.value)
    assert _tree(res) == set()
    assert not _real_test_files()


@pytest.mark.parametrize("tag", ["q12_tsw", "sb_tsw"])
def test_iv_refuses_existing_outputs_and_claimed_seeds(tmp_path, monkeypatch, tag):
    res = _use_tmp_results(monkeypatch, tmp_path)
    blockers = [RT.dump_path(tag, 0), RT.piece_path(tag, 0), RT.lock_path(tag, 0), RT.partial_path(tag, 0),
                RW.altckpt_path(tag, 0), RT.merged_path(tag)]
    for b in blockers:
        b.parent.mkdir(parents=True, exist_ok=True)
        b.write_bytes(b"sentinel")
        before = _tree(res)
        with pytest.raises(SystemExit) as e:
            RW.main(["--tag", tag, "--seeds", "0", "1"])
        assert "already exists" in str(e.value)
        assert _tree(res) == before and b.read_bytes() == b"sentinel"
        b.unlink()
    # merge refuses to overwrite an existing merged file
    RT.merged_path(tag).write_bytes(b"sentinel")
    with pytest.raises(SystemExit) as e:
        RW.main(["--merge", "--tag", tag])
    assert "overwrite" in str(e.value) and RT.merged_path(tag).read_bytes() == b"sentinel"
    RT.merged_path(tag).unlink()
    # merge refuses when pieces or dumps are missing
    with pytest.raises(SystemExit) as e:
        RW.main(["--merge", "--tag", tag])
    assert "missing" in str(e.value)
    # a second process claiming a seed between the existence check and training is refused too
    real_claim = RT._claim

    def racing_claim(path):
        if path.name.endswith("seed1.lock"):
            raise FileExistsError(path)
        real_claim(path)

    monkeypatch.setattr(RT, "_claim", racing_claim)
    with pytest.raises(SystemExit) as e:
        RW.main(["--tag", tag, "--seeds", "0", "1"])
    assert "claimed" in str(e.value)
    assert not RT.lock_path(tag, 0).exists()                       # its own partial claim was released
    assert {q for q in _tree(res) if not q.endswith("_pieces") and not q.endswith("instances")} == set()
    assert not _real_test_files()


# ----------------------------------------------------------------------------------
# end to end on a synthetic split (registered test tag)
# ----------------------------------------------------------------------------------
def _reference_layout_synthetic(tag, seed):
    """Keys and dtypes of the REAL reference dump, shapes of the synthetic split (read-only use of results/)."""
    with np.load(REF_DUMP) as z:
        ref = {k: (z[k].dtype, z[k].shape) for k in z.files}
    n = {"cal": SYN_SIZES["cal"], "test": SYN_SIZES["test"], "dev": SYN_SIZES["dev"]}
    out = {}
    for k, (dt, shape) in ref.items():
        if k.startswith("p_"):
            shape = (n[k.rsplit("_", 1)[1]], 2)
        elif k.startswith("y_"):
            shape = (n[k.split("_", 1)[1]],)
        elif k == "weights":
            shape = (RW.N_LAYERS, SYN_NQ, 3)
        elif k == "scales":
            shape = (RW.N_LAYERS, SYN_NQ)
        out[k] = (dt, shape)
    return out


_SYN_REF: dict = {}


def _synthetic_reference_arrays(tag, seed, keys=RW.LABEL_KEYS):
    """What the 'main dump' of the synthetic task would hold: its labels and its logistic baseline (class_weight=False)."""
    if seed not in _SYN_REF:
        sp = synthetic_split(seed)
        cls = C.classical_baselines(sp, seed, class_weight=False)
        _SYN_REF[seed] = {"y_dev": sp.y_dev.astype(np.int8), "y_cal": sp.y_cal.astype(np.int8),
                          "y_test": sp.y_test.astype(np.int8), "p_logreg_cal": cls["logreg"]["p_cal"],
                          "p_logreg_test": cls["logreg"]["p_test"]}
    return {k: _SYN_REF[seed][k] for k in keys}


def _e2e_env(mp, res: Path):
    mp.setattr(C, "RESULTS", res)
    mp.setitem(RW.TAGS, TEST_TAG, {"key": "sb", "ref": "sb_ts", "n_qubits": SYN_NQ, "steps": 3,
                                   "threads": TEST_THREADS})
    mp.setitem(RW.SPLIT_SIZES, "sb", dict(SYN_SIZES))
    mp.setattr(RW, "build_split", lambda tag, seed: synthetic_split(seed))
    mp.setattr(RW, "reference_config", lambda tag: RW.expected_reference_config(tag))
    mp.setattr(RW, "reference_arrays", _synthetic_reference_arrays)
    mp.setattr(RW, "reference_split_meta", lambda tag, seed: {"sizes": dict(SYN_SIZES),
                                                              "evr": synthetic_split(seed).meta["evr"]})
    mp.setattr(RW, "reference_layout", _reference_layout_synthetic)


@pytest.fixture(scope="module")
def e2e(tmp_path_factory):
    base = tmp_path_factory.mktemp("cw_runs")
    res = base / "results"
    res.mkdir()
    mp = pytest.MonkeyPatch()
    nq, thr = C.N_QUBITS, torch.get_num_threads()
    try:
        _e2e_env(mp, res)
        assert not _real_test_files()
        assert RW.main(["--tag", TEST_TAG, "--seeds", "1"]) == 0        # two "processes", seed 1 first
        assert RW.main(["--tag", TEST_TAG, "--seeds", "0"]) == 0
        assert not _real_test_files()
    finally:
        mp.undo()
        C.N_QUBITS = nq
        torch.set_num_threads(thr)
    return {"base": base, "res": res}


def test_e2e_dump_keys_and_dtypes_equal_reference(e2e):
    with np.load(REF_DUMP) as ref:
        ref_layout = {k: ref[k].dtype for k in ref.files}
    for sd in (0, 1):
        z = np.load(e2e["res"] / "instances" / f"cc_{TEST_TAG}_seed{sd}.npz")
        assert set(z.files) == set(ref_layout), sorted(set(z.files) ^ set(ref_layout))
        for k, dt in ref_layout.items():
            if k == "select":                                    # "wnll" (<U4) here, "nll" (<U3) there
                assert z[k].dtype.kind == dt.kind == "U"
            else:
                assert z[k].dtype == dt, (k, z[k].dtype, dt)
        assert str(z["select"]) == "wnll" and str(z["schema_version"]) == T.SCHEMA_VERSION
        assert int(z["seed"]) == sd and z["weights"].shape == (3, SYN_NQ, 3) and z["scales"].shape == (3, SYN_NQ)
        assert np.array_equal(z["y_dev"], synthetic_split(sd).y_dev.astype(np.int8))
        piece = json.loads((e2e["res"] / "_pieces" / f"cc_{TEST_TAG}_seed{sd}.json").read_text(encoding="utf-8"))
        ti = piece["train_info"]
        assert piece["class_weight"] is True and piece["select"] == "wnll" and piece["ref_tag"] == "sb_ts"
        assert ti["class_weight"] == [float(c) for c in CW.class_weights(synthetic_split(sd).y_tr)]
        assert ti["torch_threads"] == TEST_THREADS and piece["steps"] == 3 and piece["source_data"] is None
        assert [h["step"] for h in piece["history"]] == [3]
        assert set(piece["history"][0]) == {"step", "loss", "dev_wnll", "dev_nll", "dev_bacc"}
        assert set(piece["code_sha256"]) == {"run_cw_train", "cc_tscale_cw", "cc_tscale"}
    assert not any(p.name.endswith(".lock") for p in (e2e["res"] / "_pieces").iterdir())


def test_e2e_verify_passes_and_merge_writes(e2e, monkeypatch, capsys, tmp_path):
    _e2e_env(monkeypatch, e2e["res"])
    assert RW.main(["--verify", "--tag", TEST_TAG, "--seeds", "0", "1"]) == 0
    out = capsys.readouterr().out
    assert out.count(" OK") == 2 and out.strip().splitlines()[-1] == "PASS"
    assert out.count(f"threads {TEST_THREADS} ") == 2
    res2 = tmp_path / "results"
    shutil.copytree(e2e["res"], res2)
    _e2e_env(monkeypatch, res2)
    monkeypatch.setattr(RW, "ALL_SEEDS", [0, 1])
    assert RW.main(["--merge", "--tag", TEST_TAG]) == 0
    m = json.loads((res2 / f"cc_{TEST_TAG}.json").read_text(encoding="utf-8"))
    assert m["seeds"] == [0, 1] and [r["seed"] for r in m["runs"]] == [0, 1] and m["complete"] is True
    assert m["select"] == "wnll" and m["class_weight"] is True and set(m["class_weight_by_seed"]) == {"0", "1"}
    assert m["torch_threads"] == [TEST_THREADS] and m["ref_tag"] == "sb_ts"
    for k in ("provenance", "n_qubits", "dataset", "readout", "schema_version", "n_layers", "steps", "train_scales",
              "torch_threads_by_seed", "sha256", "runs"):
        assert k in m
    with pytest.raises(SystemExit):
        RW.main(["--merge", "--tag", TEST_TAG])                     # never overwrites


def _rewrite_npz(path: Path, **changes):
    with np.load(path) as z:
        d = {k: z[k] for k in z.files}
    d.update(changes)
    path.unlink()
    with open(path, "xb") as f:
        np.savez_compressed(f, **d)


def _rewrite_piece(path: Path, fn):
    piece = json.loads(path.read_text(encoding="utf-8"))
    fn(piece)
    path.write_text(json.dumps(piece, indent=2), encoding="utf-8")


@pytest.mark.parametrize("case,needle", [
    ("tamper_p_dev", "p_exact_dev diff"),
    ("scales_reset", "scales all 1"),
    ("class_weight", "!= weights from the train share"),
    ("selected_step", "selected_step"),
    ("threads", "torch_threads"),
    ("missing_key", "dump keys differ"),
])
def test_e2e_verify_fails_on_tampering(e2e, monkeypatch, capsys, tmp_path, case, needle):
    res2 = tmp_path / "results"
    shutil.copytree(e2e["res"], res2)
    _e2e_env(monkeypatch, res2)
    dump = res2 / "instances" / f"cc_{TEST_TAG}_seed0.npz"
    piece = res2 / "_pieces" / f"cc_{TEST_TAG}_seed0.json"
    z = dict(np.load(dump))
    if case == "tamper_p_dev":
        p = z["p_exact_dev"].copy()
        p[0] = p[0][::-1]
        _rewrite_npz(dump, p_exact_dev=p)
    elif case == "scales_reset":
        _rewrite_npz(dump, scales=np.ones_like(z["scales"]))
    elif case == "class_weight":
        _rewrite_piece(piece, lambda q: q["train_info"].__setitem__("class_weight", [1.0, 1.0]))
    elif case == "selected_step":
        _rewrite_piece(piece, lambda q: q["train_info"].__setitem__("selected_step", 999))
    elif case == "threads":
        _rewrite_piece(piece, lambda q: q["train_info"].__setitem__("torch_threads", TEST_THREADS + 1))
    else:
        with np.load(dump) as zz:
            d = {k: zz[k] for k in zz.files if k != "p_svm_test"}
        dump.unlink()
        with open(dump, "xb") as f:
            np.savez_compressed(f, **d)
    assert RW.main(["--verify", "--tag", TEST_TAG, "--seeds", "0"]) == 1
    out = capsys.readouterr().out
    assert needle in out and out.strip().splitlines()[-1] == "FAIL", out


def test_e2e_analysis_functions_read_the_new_dumps(e2e):
    import cc_a1_fixed_sequence as A1
    import cc_a2_real_task_gain as A2
    for sd in (0, 1):
        d = np.load(e2e["res"] / "instances" / f"cc_{TEST_TAG}_seed{sd}.npz")
        a1 = A1.analyse_seed(d)
        assert a1["seed"] == sd and set(a1["procedures"]) == {"primary", "bonferroni", "dev_order"}
        json.dumps(a1, default=float)
        a2 = A2.analyze_seed(d)
        assert a2["seed"] == sd and np.isfinite(a2["g"])
    assert not _real_test_files()
