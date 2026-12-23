# -*- coding: utf-8 -*-
"""Contract tests of the S40 device-noise simulator and dump script (plan v18c section 2).

(i)   simulator vs PennyLane default.mixed within 1e-10: 200 random (input, weight) cases on a 4-qubit reduced circuit with
      the same channel structure, and 20 cases on the full transpiled 8-qubit circuit (1 case by default, 20 with
      S40_SLOW=1; one 8-qubit default.mixed call takes 10-30 s);
(ii)  all errors zero: the simulator equals the dump p_exact within 1e-9 (plan, literal) and the Statevector of the
      transpiled circuit;
(iii) channel parameters agree with the average gate fidelity formulas (numerical comparison with Qiskit).
Plus clipping, T2 clipping, readout direction, idle channel placement, and the dump script (exclusive write, resume,
--verify, lock, tag names, --time-only writes nothing) on a synthetic results directory in pytest's tmp directory.
"""
from __future__ import annotations

import copy
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("qiskit")
pytest.importorskip("qiskit_ibm_runtime")
qml = pytest.importorskip("pennylane")

os.environ.setdefault("RAYON_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts" / "10_experiments"
sys.path.insert(0, str(SCRIPTS))

import qpu_circuit as Q                                   # noqa: E402
import qpu_snapshot as S                                  # noqa: E402
import device_noise_sim as D                              # noqa: E402
import run_device_noise_dump as R                         # noqa: E402

SLOW = os.environ.get("S40_SLOW") == "1"
DEVICE = "fake_fez"
TOL_I = 1e-10
TOL_II = 1e-9


@pytest.fixture(scope="module")
def snap_path(tmp_path_factory):
    return S.write_snapshot(S.snapshot_from_fake(), tmp_path_factory.mktemp("snap"))


@pytest.fixture(scope="module")
def view(snap_path):
    return {r["name"]: Q.device_view(r) for r in Q.load_snapshot(snap_path)["backends"]}[DEVICE]


@pytest.fixture(scope="module")
def q4(view):
    cands, _, adj, _ = Q.candidates(view, "mean2", k=4, n_max=1)
    return list(cands[0]), Q.reduced_coupling_map(view, list(cands[0]), adj)


@pytest.fixture(scope="module")
def q8(view):
    cands, _, adj, _ = Q.candidates(view, "mean2", k=8, n_max=1)
    return list(cands[0]), Q.reduced_coupling_map(view, list(cands[0]), adj)


# ----------------------------------------------------------------------------------
# (iii) channels
# ----------------------------------------------------------------------------------
@pytest.mark.parametrize("r", (1e-4, 3e-3, 2e-2))
@pytest.mark.parametrize("k", (1, 3))
def test_dep1_average_gate_infidelity(r, k):
    from qiskit.quantum_info import Kraus, average_gate_fidelity
    p, clipped = D.dep1_param(r, k)
    assert not clipped and abs(p - 1.5 * k * r) < 1e-15
    R1 = D.ptm_dep1(p)
    assert np.abs(D.ptm_from_kraus(D.kraus_dep1(p), 1) - R1).max() < 1e-14
    assert abs(D.avg_gate_infidelity_ptm(R1) - k * r) < 1e-14
    assert abs((1 - average_gate_fidelity(Kraus(D.kraus_dep1(p)))) - k * r) < 1e-14


@pytest.mark.parametrize("r", (2e-3, 1e-2, 4e-2))
@pytest.mark.parametrize("k", (1, 3))
def test_dep2_average_gate_infidelity_and_not_a_product(r, k):
    from qiskit.quantum_info import Kraus, average_gate_fidelity
    q, clipped = D.dep2_param(r, k)
    assert not clipped and abs(q - 1.25 * k * r) < 1e-15
    R2 = D.ptm_dep2(q)
    assert np.abs(D.ptm_from_kraus(D.kraus_dep2(q), 2) - R2).max() < 1e-14
    assert abs(D.avg_gate_infidelity_ptm(R2) - k * r) < 1e-14
    assert abs((1 - average_gate_fidelity(Kraus(D.kraus_dep2(q)))) - k * r) < 1e-14
    diag = np.diag(R2)[1:]
    assert np.ptp(diag) < 1e-15                          # all 15 Paulis damped alike: not dep1 x dep1


def test_gate_ptms_against_qiskit():
    from qiskit.quantum_info import Operator, PTM
    from qiskit.circuit.library import SXGate, XGate, CZGate
    for g, R_ in ((SXGate(), D.PTM_SX), (XGate(), D.PTM_X), (CZGate(), D.PTM_CZ)):
        ref = np.real(PTM(Operator(g)).data)
        n = g.num_qubits
        # Qiskit orders Pauli labels with qubit 0 least significant; ours has the first qubit most significant
        perm = _pauli_perm(n)
        assert np.abs(ref[np.ix_(perm, perm)] - R_).max() < 1e-12


def _pauli_perm(n):
    idx = []
    for j in range(4 ** n):
        digits = [(j // 4 ** (n - 1 - t)) % 4 for t in range(n)]          # ours: first qubit most significant
        idx.append(sum(d * 4 ** t for t, d in enumerate(digits)))        # qiskit: qubit 0 least significant
    return idx


def test_thermal_relaxation_ptm_against_pennylane():
    for t1, t2, tg in ((100e-6, 150e-6, 1e-6), (50e-6, 100e-6, 3e-6), (80e-6, 20e-6, 5e-7)):
        K = qml.ThermalRelaxationError(0.0, t1, t2, tg, wires=0).kraus_matrices()
        assert np.abs(D.ptm_from_kraus(K, 1) - D.ptm_tr(t1, t2, tg)).max() < 1e-10


def test_clip_values():
    assert D.dep1_param(0.6, 1) == (0.75, True)
    assert D.dep2_param(0.8, 1) == (15 / 16, True)
    assert D.readout_param(0.2, 3) == (0.5, True)
    assert D.readout_param(0.1, 3)[1] is False


def test_t2_clip():
    t1, t2, c = D.tr_param(100e-6, 250e-6, 1)
    assert c and t1 == 100e-6 and t2 == 200e-6
    t1, t2, c = D.tr_param(100e-6, 250e-6, 3)
    assert c and abs(t1 - 100e-6 / 3) < 1e-20 and t2 == 2 * t1
    t1, t2, c = D.tr_param(100e-6, 150e-6, 3)
    assert not c and abs(t2 - 50e-6) < 1e-20 and t2 <= 2 * t1


def test_readout_direction():
    e01, e10 = 0.02, 0.07
    R_ = D.ptm_from_kraus(D.readout_kraus(e01, e10), 1)
    p1 = lambda v: 0.5 * (1 - (R_ @ v)[3])            # noqa: E731
    assert abs(p1(np.array([1, 0, 0, 1.0])) - e01) < 1e-15            # prepared 0, read 1
    assert abs((1 - p1(np.array([1, 0, 0, -1.0]))) - e10) < 1e-15     # prepared 1, read 0


def _counts_view(view, edit):
    rec = copy.deepcopy(view.record)
    edit(rec)
    return Q.device_view(rec)


def test_noise_program_counts_clips_and_readout(view, q8):
    qs, cm = q8
    t8 = Q.transpile_on(Q.reduced_circuit(np.random.default_rng(0).normal(size=(3, 8, 3))), cm, 41)
    prog = D.noise_events(t8, view, qs, 3)
    cnt = Q.gate_counts(t8)
    assert prog.info["dep1"] == cnt["sx"] + cnt["x"] and prog.info["dep2"] == cnt["cz"]
    m = qs[Q.measured_qubit(t8)]
    rec = view.qubit[m]
    assert prog.readout == (min(0.5, 3 * rec["prob_meas1_prep0"]), min(0.5, 3 * rec["prob_meas0_prep1"]))
    ops = Q.circuit_ops(t8)
    gaps = Q.idle_intervals(ops, Q.schedule_ops(ops, Q.op_durations_ps(ops, view, qs)))
    assert prog.info["tr"] == len(gaps)

    def edit(r):
        for g in ("sx", "x"):
            for v in r["gates_1q"][g].values():
                v["error"] = 0.6
        for c in r["cz"]:
            c["error"] = 0.9
        for qr in r["qubits"]:
            qr["t2"] = 3 * qr["t1"]
    v2 = _counts_view(view, edit)
    p2 = D.noise_events(t8, v2, qs, 1)
    assert p2.info["clip_dep1"] == p2.info["dep1"] and p2.info["clip_dep2"] == p2.info["dep2"]
    assert p2.info["tr_t2_clipped"] == p2.info["tr"] and p2.info["t2_clipped_qubits_in_q8"] == sorted(qs)


def test_idle_channels_sit_right_before_the_ending_gate(view, q8):
    qs, cm = q8
    t8 = Q.transpile_on(Q.reduced_circuit(np.random.default_rng(1).normal(size=(3, 8, 3))), cm, 42)
    prog = D.noise_events(t8, view, qs, 1)
    ev = prog.events
    m = Q.measured_qubit(t8)
    n_tr, tg_sum = 0, 0.0
    for i, (kind, q, data) in enumerate(ev):
        if kind != "tr":
            continue
        n_tr += 1
        tg_sum += data[2]
        later = [e for e in ev[i + 1:] if e[0] != "tr"]
        if q[0] == m and all(m not in e[1] for e in later):
            continue                                       # the interval ended by the measurement of m
        assert later and q[0] in later[0][1], (i, ev[i], later[:1])
    assert n_tr == prog.info["tr"] and abs(tg_sum - prog.info["idle_total_s"]) < 1e-15


# ----------------------------------------------------------------------------------
# (i) simulator vs default.mixed
# ----------------------------------------------------------------------------------
def test_contract_i_4q_200_cases(view, q4):
    qs, cm = q4
    rng = np.random.default_rng(10)
    worst = 0.0
    for c in range(20):
        w = rng.normal(size=(3, 4, 3)) * 2
        t4 = Q.transpile_on(Q.reduced_circuit(w), cm, 41 + c % 4)
        Q.check_parameter_order(t4, 12)
        for k in ((1, 3)[c % 2],):
            prog = D.noise_events(t4, view, qs, k)
            cp = D.CompiledProgram(prog)
            A = rng.uniform(-np.pi, np.pi, size=(10, 12))
            mine = D.simulate(cp, A)
            ref = np.array([D.reference_p_obs(prog, a) for a in A])
            worst = max(worst, float(np.abs(mine - ref).max()))
    print(f"\ncontract (i) 4q, 200 cases: max |sim - default.mixed| = {worst:.3e}")
    assert worst <= TOL_I


def test_contract_i_8q_full_transpiled(view, q8):
    qs, cm = q8
    n_cases = 20 if SLOW else 1
    rng = np.random.default_rng(11)
    worst = 0.0
    for c in range(n_cases):
        w = rng.normal(size=(3, 8, 3)) * 2
        t8 = Q.transpile_on(Q.reduced_circuit(w), cm, 41 + c % 4)
        prog = D.noise_events(t8, view, qs, (1, 3)[c % 2])
        A = rng.uniform(-np.pi, np.pi, size=(1, 24))
        mine = D.simulate(D.CompiledProgram(prog), A)[0]
        worst = max(worst, abs(mine - D.reference_p_obs(prog, A[0])))
    print(f"\ncontract (i) 8q, {n_cases} cases: max |sim - default.mixed| = {worst:.3e}")
    assert worst <= TOL_I


# ----------------------------------------------------------------------------------
# (ii) zero noise
# ----------------------------------------------------------------------------------
def _sb0():
    p = Q.RESULTS / "instances" / "cc_sb_ts_seed0.npz"
    if not p.exists():
        pytest.skip("cc_sb_ts_seed0.npz missing")
    with np.load(p) as z:
        return {k: np.array(z[k]) for k in ("weights", "scales", "p_exact_dev", "p_exact_cal", "p_exact_test")}


def test_contract_ii_zero_noise_equals_dump_plan_tolerance(view, q8):
    """Zero errors reproduce the dump p_exact within 1e-9 (sb_ts seed 0, all inputs)."""
    qs, cm = q8
    d = _sb0()
    try:
        X = R.build_inputs("sb_ts", 0)
    except (FileNotFoundError, OSError) as e:
        pytest.skip(f"data not available: {e}")
    t8 = Q.transpile_on(Q.reduced_circuit(d["weights"]), cm, 41)
    cp0 = D.CompiledProgram(D.noise_events(t8, view, qs, 1, zero=True))
    worst = 0.0
    for sp in ("dev", "cal", "test"):
        A = Q.input_angles(X[sp], d["scales"])
        worst = max(worst, float(np.abs(D.probs2(D.simulate(cp0, A, readout=False)) - d[f"p_exact_{sp}"]).max()))
    print(f"\ncontract (ii) sb_ts seed 0 all inputs: max |zero-noise sim - dump p_exact| = {worst:.3e}")
    assert worst <= TOL_II, f"{worst:.3e} > {TOL_II}"


def test_contract_ii_zero_noise_equals_transpiled_statevector(view, q8):
    qs, cm = q8
    rng = np.random.default_rng(12)
    worst = 0.0
    for w in [rng.normal(size=(3, 8, 3)) for _ in range(2)] + ([_sb0()["weights"]] if
                                                             (Q.RESULTS / "instances" / "cc_sb_ts_seed0.npz").exists()
                                                             else []):
        t8 = Q.transpile_on(Q.reduced_circuit(w), cm, 43)
        cp0 = D.CompiledProgram(D.noise_events(t8, view, qs, 3, zero=True))
        A = rng.uniform(-np.pi, np.pi, size=(100, 24))
        worst = max(worst, float(np.abs(D.simulate(cp0, A, readout=False) - Q.statevector_p1(t8, A)).max()))
    print(f"\nzero-noise sim vs Statevector(transpiled): {worst:.3e}")
    assert worst <= 1e-12


def test_batch_size_invariance(view, q8):
    """The batch split of the inputs does not change the values (the light cone and fusion are covered by (i))."""
    qs, cm = q8
    w = np.random.default_rng(13).normal(size=(3, 8, 3))
    t8 = Q.transpile_on(Q.reduced_circuit(w), cm, 44)
    prog = D.noise_events(t8, view, qs, 3)
    cp = D.CompiledProgram(prog)
    assert cp.n_events_kept <= len(prog.events)
    A = np.random.default_rng(14).uniform(-np.pi, np.pi, size=(7, 24))
    a = D.simulate(cp, A, batch=3)
    b = D.simulate(cp, A, batch=64)
    assert np.abs(a - b).max() < 1e-14


# ----------------------------------------------------------------------------------
# dump script on a synthetic results directory
# ----------------------------------------------------------------------------------
SIZES = {"dev": 6, "cal": 9, "test": 7}


def _synthetic(tmp_path, snap_path, monkeypatch, base="sb_ts", seed=0):
    res = tmp_path / "results"
    (res / "instances").mkdir(parents=True)
    rng = np.random.default_rng(seed + 100)
    w, s = rng.normal(size=(3, 8, 3)), rng.uniform(0.5, 1.5, size=(3, 8))
    X = {sp: rng.uniform(-np.pi, np.pi, size=(n, 8)) for sp, n in SIZES.items()}
    lg = Q.logical_circuit(w)
    d = {}
    for sp in SIZES:
        d[f"p_exact_{sp}"] = D.probs2(Q.statevector_p1(lg, Q.input_angles(X[sp], s)))
        d[f"y_{sp}"] = rng.integers(0, 2, SIZES[sp]).astype(np.int8)
    for sp in ("cal", "test"):
        d[f"p_logreg_{sp}"] = rng.uniform(size=(SIZES[sp], 2))
        d[f"p_svm_{sp}"] = rng.uniform(size=(SIZES[sp], 2))
    d.update(weights=w, scales=s, seed=np.int64(seed), n_layers=np.int64(3), readout=np.array("wire0"),
             select=np.array("bacc"), schema_version=np.array("tscale-v1"))
    with open(res / "instances" / f"cc_{base}_seed{seed}.npz", "xb") as f:
        np.savez_compressed(f, **d)
    monkeypatch.setattr(R, "build_inputs", lambda b, sd: {k: v.copy() for k, v in X.items()})
    pl = Q.place(snap_path, base, seed, "mean2", n_max=2, devices=[DEVICE], results=res)
    plp = tmp_path / "placement.json"
    Q.write_json_new(plp, pl)
    return res, plp


def _args(res, snap, plp, tag="sb_ts_dn1", extra=()):
    return ["--tag", tag, "--seeds", "0", "--snapshot", str(snap), "--placement", str(plp),
            "--placement-reading", "reference", "--results-dir", str(res), "--min-headroom-gb", "0", *extra]


def test_dump_write_verify_resume_and_tamper(tmp_path, snap_path, monkeypatch, capsys):
    res, plp = _synthetic(tmp_path, snap_path, monkeypatch)
    assert R.main(_args(res, snap_path, plp)) == 0
    out = res / "instances" / "cc_sb_ts_dn1_seed0.npz"
    src = res / "instances" / "cc_sb_ts_seed0.npz"
    side = res / "device_noise" / "sb_ts_dn1" / "seed0.json"
    assert out.exists() and side.exists() and not (res / "device_noise" / "sb_ts_dn1" / "LOCK").exists()
    wd = res / "device_noise" / "sb_ts_dn1"
    assert len(list(wd.glob("run_*.log"))) == 1 and len(list(wd.glob("summary_*.json"))) == 1
    assert not list((wd / "parts").iterdir())
    a, b = R._load_npz(src), R._load_npz(out)
    assert set(a) == set(b)
    for key in a:
        assert a[key].dtype == b[key].dtype and a[key].shape == b[key].shape
        if key not in R.P_KEYS:
            assert np.array_equal(a[key], b[key])
    rec = json.loads(side.read_text(encoding="utf-8"))
    assert rec["output_dump"]["sha256"] == Q.sha256_file(out)
    assert rec["snapshot"]["sha256"] == Q.sha256_file(snap_path)
    assert rec["placement"]["sha256"] == Q.sha256_file(plp) and rec["placement"]["reading"] == "reference"
    assert rec["online_check"]["max_abs_logical_vs_dump"] <= 1e-9
    assert rec["online_check"]["tol_transpile_is_plan_value"] is True
    # verify passes
    assert R.main(_args(res, snap_path, plp, extra=("--verify",))) == 0
    # rerun: skipped, nothing rewritten
    sha = Q.sha256_file(out)
    mt = out.stat().st_mtime_ns
    assert R.main(_args(res, snap_path, plp)) == 0
    assert Q.sha256_file(out) == sha and out.stat().st_mtime_ns == mt
    # tamper with an unchanged key -> verify fails, rerun refuses
    t = dict(b)
    t["y_dev"] = (1 - t["y_dev"]).astype(np.int8)
    out.unlink()
    with open(out, "xb") as f:
        np.savez_compressed(f, **t)
    assert R.main(_args(res, snap_path, plp, extra=("--verify",))) == 1
    with pytest.raises(SystemExit):
        R.main(_args(res, snap_path, plp))


def test_dump_refuses_lock_foreign_snapshot_and_missing_source(tmp_path, snap_path, monkeypatch):
    res, plp = _synthetic(tmp_path, snap_path, monkeypatch)
    wd = res / "device_noise" / "sb_ts_dn3"
    wd.mkdir(parents=True)
    (wd / "LOCK").write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit):
        R.main(_args(res, snap_path, plp, tag="sb_ts_dn3"))
    (wd / "LOCK").unlink()
    other = tmp_path / "other_snapshot.json"
    other.write_text(snap_path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        R.main(_args(res, other, plp, tag="sb_ts_dn3"))
    with pytest.raises(SystemExit):
        R.main(_args(res, snap_path, plp, tag="mg_ts_dn1"))          # no mg_ts source dump
    assert not (res / "instances" / "cc_sb_ts_dn3_seed0.npz").exists()


def test_per_model_reading_requires_model_placements(tmp_path, snap_path, monkeypatch):
    res, plp = _synthetic(tmp_path, snap_path, monkeypatch)
    args = _args(res, snap_path, plp)
    args[args.index("reference")] = "per_model"
    with pytest.raises(SystemExit):
        R.main(args)


@pytest.mark.parametrize(("section", "field", "value", "error"), (
    ("rule", "optimization_level", 3, "optimization level"),
    ("rule", "readout_rule", "reported", "readout rule"),
    ("reference_model", "seed", 1, "reference model"),
))
def test_dump_refuses_placement_outside_plan(tmp_path, snap_path, monkeypatch, section, field, value, error):
    res, plp = _synthetic(tmp_path, snap_path, monkeypatch)
    record = json.loads(plp.read_text(encoding="utf-8"))
    record[section][field] = value
    plp.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(SystemExit, match=error):
        R.main(_args(res, snap_path, plp))
    assert not (res / "device_noise").exists()


def test_dump_refuses_wider_transpilation_tolerance(tmp_path, snap_path, monkeypatch):
    res, plp = _synthetic(tmp_path, snap_path, monkeypatch)
    with pytest.raises(SystemExit, match="transpilation tolerance"):
        R.main(_args(res, snap_path, plp, extra=("--transpile-tol", "1e-6")))
    assert not (res / "device_noise").exists()


def test_time_only_writes_nothing(tmp_path, snap_path, monkeypatch, capsys):
    res, plp = _synthetic(tmp_path, snap_path, monkeypatch)
    before = sorted(p.relative_to(tmp_path) for p in tmp_path.rglob("*"))
    assert R.main(_args(res, snap_path, plp, extra=("--time-only", "5"))) == 0
    after = sorted(p.relative_to(tmp_path) for p in tmp_path.rglob("*"))
    assert before == after
    out = capsys.readouterr().out
    assert "wall_s_per_input" in out and "p_exact" not in out


def test_pool_equals_in_process(view, q8):
    qs, cm = q8
    t8 = Q.transpile_on(Q.reduced_circuit(np.random.default_rng(15).normal(size=(3, 8, 3))), cm, 41)
    cp = D.CompiledProgram(D.noise_events(t8, view, qs, 1))
    A = np.random.default_rng(16).uniform(-np.pi, np.pi, size=(30, 24))
    p1, _ = R.run_sim(cp, A, None, 1)
    pool = R.make_pool(2)
    try:
        p2, _ = R.run_sim(cp, A, pool, 2)
    finally:
        pool.shutdown()
    assert np.array_equal(p1, p2)


@pytest.mark.parametrize("tag", ("sb_ts_dn1", "sb_ts_dn3", "mg_ts_dn1", "mg_ts_dn3", "sb_ts_dn1_s41"))
def test_tag_names_accepted(tag):
    ti = R.parse_tag(tag)
    assert ti["k"] in (1, 3) and ti["base"] in ("sb_ts", "mg_ts")


@pytest.mark.parametrize("tag", ("sb_ts_dn2", "sb_ts_dn1_seedx", "sb_ts_dn1_s41seed", "cc_ts_dn1", "sb_ts_dn1_",
                                 "sb_ts", "sb_ts_dn1_S41"))
def test_tag_names_refused(tag):
    with pytest.raises(ValueError):
        R.parse_tag(tag)


def test_glob_of_one_tag_never_matches_another(tmp_path):
    inst = tmp_path / "instances"
    inst.mkdir()
    names = ["cc_sb_ts_seed0.npz", "cc_sb_ts_dn1_seed0.npz", "cc_sb_ts_dn1_seed12.npz", "cc_sb_ts_dn1_s41_seed0.npz",
             "cc_sb_ts_dn3_seed0.npz"]
    for n in names:
        (inst / n).write_bytes(b"")
    m = lambda tag: sorted(p.name for p in inst.glob(f"cc_{tag}_seed*.npz"))      # noqa: E731
    assert m("sb_ts") == ["cc_sb_ts_seed0.npz"]
    assert m("sb_ts_dn1") == ["cc_sb_ts_dn1_seed0.npz", "cc_sb_ts_dn1_seed12.npz"]
    assert m("sb_ts_dn1_s41") == ["cc_sb_ts_dn1_s41_seed0.npz"]
    for tag in ("sb_ts_dn1", "sb_ts_dn1_s41", "sb_ts_dn3"):
        assert R.glob_problems(tmp_path, tag) == []
    (inst / "cc_sb_ts_dn1_seedx_seed0.npz").write_bytes(b"")
    assert R.glob_problems(tmp_path, "sb_ts_dn1") == ["cc_sb_ts_dn1_seedx_seed0.npz"]
