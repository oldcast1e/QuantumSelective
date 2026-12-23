# -*- coding: utf-8 -*-
"""Contract tests of qpu_circuit.py and qpu_snapshot.py (plan v18c section 1).

Offline only: snapshots come from the fake devices of qiskit_ibm_runtime.fake_provider and live in pytest's tmp directory,
never under results/. The main-tag dumps are read (weights, scales, p_exact_*), nothing is written next to them.
mg_ts all-input equivalence runs with S40_SLOW=1.
"""
from __future__ import annotations

import copy
import itertools
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("qiskit")
pytest.importorskip("qiskit_ibm_runtime")

os.environ.setdefault("RAYON_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts" / "10_experiments"
sys.path.insert(0, str(SCRIPTS))

import qpu_circuit as Q                                   # noqa: E402
import qpu_snapshot as S                                  # noqa: E402

SLOW = os.environ.get("S40_SLOW") == "1"
TOL = 1e-9
EQ_SEEDS = (0, 1, 2)          # target task sb_ts: seed 0 and two other seeds (plan 1)
DEVICE = "fake_fez"


def _dump(tag: str, seed: int) -> dict:
    p = Q.RESULTS / "instances" / f"cc_{tag}_seed{seed}.npz"
    if not p.exists():
        pytest.skip(f"{p.name} missing")
    with np.load(p) as z:
        return {k: np.array(z[k]) for k in ("weights", "scales", "p_exact_dev", "p_exact_cal", "p_exact_test")}


def _inputs(base: str, seed: int) -> dict:
    import run_device_noise_dump as R
    try:
        return R.build_inputs(base, seed)
    except (FileNotFoundError, OSError) as e:
        pytest.skip(f"data for {base} not available: {e}")


@pytest.fixture(scope="module")
def snap_path(tmp_path_factory):
    return S.write_snapshot(S.snapshot_from_fake(), tmp_path_factory.mktemp("snap"))


@pytest.fixture(scope="module")
def views(snap_path):
    return {r["name"]: Q.device_view(r) for r in Q.load_snapshot(snap_path)["backends"]}


@pytest.fixture(scope="module")
def placement(snap_path, tmp_path_factory):
    _dump("sb_ts", 0)
    rec = Q.place(snap_path, "sb_ts", 0, "mean2", n_max=4, devices=[DEVICE])
    p = tmp_path_factory.mktemp("pl") / "placement.json"
    Q.write_json_new(p, rec)
    return p, rec


@pytest.fixture(scope="module")
def t8_ref(placement, views):
    _, rec = placement
    sel = rec["selected"]
    w = _dump("sb_ts", 0)["weights"]
    v = views[sel["device"]]
    return Q.transpile_on(Q.reduced_circuit(w), Q.reduced_coupling_map(v, sel["q8"]), sel["transpile_seed"]), sel, v


# ----------------------------------------------------------------------------------
# parameter order and angles
# ----------------------------------------------------------------------------------
def test_parameter_order_logical_reduced_transpiled(t8_ref):
    rng = np.random.default_rng(0)
    w = rng.normal(size=(3, 8, 3))
    for c in (Q.logical_circuit(w), Q.reduced_circuit(w), t8_ref[0]):
        Q.check_parameter_order(c)
        assert [p.name for p in c.parameters] == [f"t[{j}]" for j in range(24)]
        assert c.name == "circuit" and c.metadata == {}


def test_positional_binding_equals_identity_binding(t8_ref):
    from qiskit.quantum_info import Statevector
    t8 = t8_ref[0]
    base = t8.remove_final_measurements(inplace=False)
    row = np.random.default_rng(1).uniform(-np.pi, np.pi, 24)
    a = Statevector(base.assign_parameters(list(row))).probabilities([Q.measured_qubit(t8)])[1]
    b = Q.statevector_p1(t8, row[None])[0]
    assert abs(a - b) < 1e-15


def test_parameter_order_rejects_foreign_or_missing_parameters():
    from qiskit import QuantumCircuit
    from qiskit.circuit import ParameterVector
    u = ParameterVector("u", 24)
    qc = QuantumCircuit(8, 1)
    for j in range(24):
        qc.ry(u[j], j % 8)
    with pytest.raises((AssertionError, ValueError)):
        Q.check_parameter_order(qc)
    t = ParameterVector("t", 24)
    qc2 = QuantumCircuit(8, 1)
    for j in range(23):
        qc2.ry(t[j], j % 8)
    with pytest.raises(AssertionError):
        Q.check_parameter_order(qc2)


def test_input_angles_columns():
    rng = np.random.default_rng(2)
    x, s = rng.normal(size=(5, 8)), rng.normal(size=(3, 8))
    A = Q.input_angles(x, s)
    for l, i in itertools.product(range(3), range(8)):
        assert np.array_equal(A[:, l * 8 + i], s[l, i] * x[:, i])


# ----------------------------------------------------------------------------------
# equivalence with the dumps (plan 1)
# ----------------------------------------------------------------------------------
def _equivalence(base: str, seed: int):
    d = _dump(base, seed)
    X = _inputs(base, seed)
    lg, rd = Q.logical_circuit(d["weights"]), Q.reduced_circuit(d["weights"])
    worst = {}
    for sp in ("dev", "cal", "test"):
        A = Q.input_angles(X[sp], d["scales"])
        ref = d[f"p_exact_{sp}"][:, 1]
        assert A.shape[0] == ref.shape[0]
        worst[f"logical_{sp}"] = float(np.abs(Q.statevector_p1(lg, A) - ref).max())
        worst[f"reduced_{sp}"] = float(np.abs(Q.statevector_p1(rd, A) - ref).max())
    print(f"\n{base} seed {seed} max |p1 - p_exact|: {worst}")
    assert max(worst.values()) <= TOL, worst


@pytest.mark.parametrize("seed", EQ_SEEDS)
def test_logical_and_reduced_equal_dump_all_inputs_sb_ts(seed):
    _equivalence("sb_ts", seed)


@pytest.mark.skipif(not SLOW, reason="mg_ts all inputs (15,020 x 2 Statevector runs): set S40_SLOW=1")
@pytest.mark.parametrize("seed", (0,))
def test_logical_and_reduced_equal_dump_all_inputs_mg_ts(seed):
    _equivalence("mg_ts", seed)


def test_transpiled_equals_dump_200_random_inputs_plan_tolerance(t8_ref):
    """The transpiled circuit gives the same p_1 (200 random inputs) within 1e-9."""
    t8, sel, _ = t8_ref
    d = _dump("sb_ts", 0)
    x = np.random.default_rng(3).uniform(-np.pi, np.pi, size=(200, 8))
    A = Q.input_angles(x, d["scales"])
    diff = float(np.abs(Q.statevector_p1(t8, A) - Q.statevector_p1(Q.logical_circuit(d["weights"]), A)).max())
    print(f"\ntranspiled vs logical (sb_ts seed 0, {sel['device']} q8 {sel['q8']} seed {sel['transpile_seed']}): "
          f"max |dp1| {diff:.3e}")
    assert diff <= TOL, f"max |p1(transpiled) - p1(logical)| = {diff:.3e} > {TOL}"


def test_transpiled_equals_logical_random_weights(placement, views):
    """Layout, routing, parameter binding and measured-qubit tracking are exact: untrained random weights agree to 1e-9."""
    _, rec = placement
    sel = rec["selected"]
    v = views[sel["device"]]
    rng = np.random.default_rng(4)
    cm = Q.reduced_coupling_map(v, sel["q8"])
    for _ in range(3):
        w = rng.normal(size=(3, 8, 3))
        t = Q.transpile_on(Q.reduced_circuit(w), cm, sel["transpile_seed"])
        A = rng.uniform(-np.pi, np.pi, size=(40, 24))
        diff = np.abs(Q.statevector_p1(t, A) - Q.statevector_p1(Q.logical_circuit(w), A)).max()
        assert diff <= TOL, diff


def test_reduced_equals_logical_random():
    rng = np.random.default_rng(5)
    for _ in range(3):
        w = rng.normal(size=(3, 8, 3))
        A = rng.uniform(-np.pi, np.pi, size=(20, 24))
        assert np.abs(Q.statevector_p1(Q.reduced_circuit(w), A) - Q.statevector_p1(Q.logical_circuit(w), A)).max() < 1e-12
        assert Q.gate_counts(Q.reduced_circuit(w, measure=True))["measure"] == 1
        assert Q.reduced_circuit(w).count_ops()["cx"] == 22


# ----------------------------------------------------------------------------------
# embedding (rule 5)
# ----------------------------------------------------------------------------------
def test_embedding_assertions(t8_ref):
    t8, sel, v = t8_ref
    full = Q.embed_for_device(t8, v.num_qubits, sel["q8"], v.coupling)
    info = Q.assert_embedding(full, sel["q8"], v.coupling)
    assert info["used_qubits"] == sorted(sel["q8"])
    assert info["measured_physical"] == sel["measured_physical"]
    assert full.num_qubits == v.num_qubits and full.num_clbits == 1
    used_edges = {tuple(sorted(full.find_bit(q).index for q in inst.qubits)) for inst in full.data
                  if inst.operation.name == "cz"}
    some = next(iter(used_edges))
    pruned = [e for e in v.coupling if tuple(sorted(e)) != some]
    with pytest.raises(AssertionError):
        Q.assert_embedding(full, sel["q8"], pruned)
    other = sorted(sel["q8"][:-1] + [max(sel["q8"]) + 1])
    with pytest.raises(AssertionError):
        Q.assert_embedding(full, other, v.coupling)
    bad = full.copy()
    bad.metadata = {"x": 1}
    with pytest.raises(AssertionError):
        Q.assert_embedding(bad, sel["q8"], v.coupling)


# ----------------------------------------------------------------------------------
# determinism
# ----------------------------------------------------------------------------------
def test_determinism(t8_ref, views):
    t8, sel, v = t8_ref
    w = _dump("sb_ts", 0)["weights"]
    t8b = Q.transpile_on(Q.reduced_circuit(w), Q.reduced_coupling_map(v, sel["q8"]), sel["transpile_seed"])
    assert Q.structure_sha256(t8) == Q.structure_sha256(t8b) == sel["structure_sha256"]
    A = np.random.default_rng(6).uniform(-np.pi, np.pi, size=(10, 24))
    assert np.array_equal(Q.statevector_p1(t8, A), Q.statevector_p1(t8b, A))
    r1 = Q.place_on_device(Q.reduced_circuit(w), v, "mean2", n_max=3)["best"]
    r2 = Q.place_on_device(Q.reduced_circuit(w), v, "mean2", n_max=3)["best"]
    assert (r1["q8"], r1["seed"], r1["key"]) == (r2["q8"], r2["seed"], r2["key"])
    assert Q.structure_sha256(r1["circuit"]) == Q.structure_sha256(r2["circuit"])


def test_sabre_all_threads_refused(monkeypatch):
    monkeypatch.setenv("QISKIT_SABRE_ALL_THREADS", "1")
    with pytest.raises(RuntimeError):
        Q.check_trial_count_fixed()


# ----------------------------------------------------------------------------------
# exclusion and candidates (rules 1 and 2)
# ----------------------------------------------------------------------------------
def _edited_view(view, edit):
    rec = copy.deepcopy(view.record)
    edit(rec)
    return Q.device_view(rec)


def test_exclusion_rules(views):
    v = views[DEVICE]
    und = sorted({tuple(sorted(e)) for e in v.coupling})
    e_bad, e_none = und[10], und[20]
    q_off, q_ro, q_t2 = 3, 5, 7

    def edit(rec):
        for qr in rec["qubits"]:
            if qr["index"] == q_off:
                qr["operational"] = False
            if qr["index"] == q_ro:
                qr["prob_meas1_prep0"], qr["prob_meas0_prep1"] = 0.12, 0.10
            if qr["index"] == q_t2:
                qr["t2"] = None
        for c in rec["cz"]:
            if tuple(sorted(c["qubits"])) == e_bad:
                c["error"] = 0.05
            if tuple(sorted(c["qubits"])) == e_none:
                c["error"] = None
    ve = _edited_view(v, edit)
    usable, adj, reasons = Q.usable_graph(ve, "mean2")
    for q in (q_off, q_ro, q_t2):
        assert q not in usable and str(q) in {str(k) for k in reasons["qubits"]}
    for a, b in (e_bad, e_none):
        if a in usable and b in usable:
            assert b not in adj[a]
    cands, sums, adj2, _ = Q.candidates(ve, "mean2", n_max=50)
    for c in cands:
        assert not {q_off, q_ro, q_t2} & set(c)
        for a, b in Q.internal_edges(adj2, c):
            assert (a, b) not in (e_bad, e_none)
    assert sums == sorted(sums)
    keyed = list(zip(sums, cands))
    assert keyed == sorted(keyed)


def test_readout_rule_has_no_default(views):
    rec = views[DEVICE].qubit[0]
    m = Q.readout_error(rec, "mean2")
    assert abs(m - 0.5 * (rec["prob_meas1_prep0"] + rec["prob_meas0_prep1"])) < 1e-15
    assert Q.readout_error(rec, "reported") == rec["readout_error"]
    for bad in (None, "", "mean"):
        with pytest.raises(ValueError):
            Q.check_readout_rule(bad)


def test_connected_subsets_match_brute_force():
    rng = np.random.default_rng(7)
    n = 11
    adj = {i: set() for i in range(n)}
    for a, b in itertools.combinations(range(n), 2):
        if rng.random() < 0.25:
            adj[a].add(b)
            adj[b].add(a)

    def connected(sub):
        s = set(sub)
        seen, stack = {sub[0]}, [sub[0]]
        while stack:
            u = stack.pop()
            for w in adj[u] & s:
                if w not in seen:
                    seen.add(w)
                    stack.append(w)
        return seen == s
    for k in (3, 4, 5):
        brute = sorted(c for c in itertools.combinations(range(n), k) if connected(c))
        assert Q.connected_subsets(adj, k) == brute


def test_excluded_edge_inside_set_raises_plan_gap():
    """A set held together by usable edges but containing an excluded edge cannot occur on heavy-hex (girth 12); on a
    4-ring it does, and the two readings of rule 3 (full or reduced map) would differ, so the code stops."""
    rec = {"name": "ring4", "num_qubits": 4, "status": {"operational": True},
           "coupling_map": [[0, 1], [1, 0], [1, 2], [2, 1], [2, 3], [3, 2], [3, 0], [0, 3]],
           "qubits": [{"index": q, "operational": True, "t1": 1e-4, "t2": 1e-4, "prob_meas1_prep0": 0.01,
                       "prob_meas0_prep1": 0.01, "readout_error": 0.01} for q in range(4)],
           "gates_1q": {}, "cz": [{"qubits": [a, b], "error": 0.06 if {a, b} == {0, 3} else 0.01, "duration": 6e-8,
                                  "operational": True} for a, b in ((0, 1), (1, 2), (2, 3), (3, 0))]}
    v = Q.device_view(rec)
    cands, _, adj, _ = Q.candidates(v, "mean2", k=4, n_max=5)
    assert cands == [(0, 1, 2, 3)]
    with pytest.raises(Q.PlanGapError):
        Q.reduced_coupling_map(v, [0, 1, 2, 3], adj)


# ----------------------------------------------------------------------------------
# schedule, idle intervals and score (rule 4)
# ----------------------------------------------------------------------------------
def test_idle_intervals_hand_case():
    ops = [("sx", (0,), []), ("sx", (1,), []), ("sx", (1,), []), ("rz", (0,), [0.3]),
           ("cz", (0, 1), []), ("sx", (0,), []), ("sx", (1,), []), ("sx", (1,), []), ("cz", (0, 1), []),
           ("measure", (1,), [])]
    dur = [10, 10, 10, 0, 50, 10, 10, 10, 50, 100]
    sch = Q.schedule_ops(ops, dur)
    assert sch["start"] == [0, 0, 10, 10, 20, 70, 70, 80, 90, 140]
    gaps = Q.idle_intervals(ops, sch)
    # qubit 0: idle 10..20 (rz has zero length and does not split), ended by the cz (op 4); 80..90 ended by the cz (op 8)
    # qubit 1 (measured): no gap before the first cz; none before the measurement (starts when the cz ends)
    assert gaps == [(0, 10, 20, 4), (0, 80, 90, 8)]
    al = Q.schedule_ops(ops, dur, "alap")
    assert al["t_end"] == sch["t_end"]


def test_score_terms_sum(t8_ref):
    t8, sel, v = t8_ref
    sc = Q.score_terms(t8, v, sel["q8"], "mean2")
    assert abs(sc["total"] - (sc["cz"] + sc["oneq"] + sc["readout"] + sc["idle"])) < 1e-15
    ops = Q.circuit_ops(t8)
    q8 = sel["q8"]
    cz = sum(v.cz_entry(q8[a], q8[b])["error"] for nm, (a, *rest), _ in ops if nm == "cz" for b in rest)
    oneq = sum(v.qubit[q8[qs[0]]][f"{nm}_error"] for nm, qs, _ in ops if nm in ("sx", "x"))
    gaps = Q.idle_intervals(ops, Q.schedule_ops(ops, Q.op_durations_ps(ops, v, q8)))
    idle = sum((b - a) * 1e-12 / (6 * v.qubit[q8[q]]["t1"]) + (b - a) * 1e-12 / (3 * v.qubit[q8[q]]["t2"])
               for q, a, b, _ in gaps)
    assert abs(sc["cz"] - cz) < 1e-14 and abs(sc["oneq"] - oneq) < 1e-14 and abs(sc["idle"] - idle) < 1e-14
    assert sc["readout"] == Q.readout_error(v.qubit[q8[Q.measured_qubit(t8)]], "mean2")
    assert abs(sel["score"]["total"] - sc["total"]) < 1e-15
    assert sel["n_idle_intervals"] == len(gaps)


def test_placement_record_fields(placement):
    _, rec = placement
    sel = rec["selected"]
    for key in ("device", "q8", "transpile_seed", "measured_physical", "cz_count", "oneq_pulses", "depth", "t_end_s",
                "score", "calibration", "calibration_id", "structure_sha256"):
        assert key in sel
    assert sel["q8"] == sorted(sel["q8"]) and len(sel["q8"]) == 8
    assert set(sel["scores_by_seed"]) == {str(s) for s in Q.TRANSPILE_SEEDS}
    assert sel["score"]["total"] == min(sel["scores_by_seed"].values())
    assert rec["rule"]["readout_rule"] == "mean2"


def test_check_models_smoke(snap_path, placement):
    p, rec = placement
    out = Q.check_models(snap_path, p, ["sb_ts"], [0], n_max=2, workers=1)
    row = out["models"][0]
    assert row["structure_equals_selected_record"]
    assert row["on_reference_placement"]["q8"] == rec["selected"]["q8"]
    assert out["summary"]["n_models"] == 1


# ----------------------------------------------------------------------------------
# snapshot (offline; the service query is never called here)
# ----------------------------------------------------------------------------------
def test_parse_key_text():
    assert S.parse_key_text("abcDEF123\n") == "abcDEF123"
    assert S.parse_key_text("IBM_API_KEY=abc123\n") == "abc123"
    assert S.parse_key_text('# comment\nIBM_API_KEY="abc123"\nOTHER_SETTING=1\n') == "abc123"
    with pytest.raises(Exception):
        S.parse_key_text("")


def test_sanitize_redacts_key_and_crn():
    key = "SuperSecretKey_123"
    msg = S.sanitize(f"bad token {key} for crn:v1:bluemix:public:quantum-computing:us-east:a/123::", (key,))
    assert key not in msg and "crn:v1" not in msg


def test_read_key_from_env_file(tmp_path, monkeypatch):
    kf = tmp_path / "k.env"
    kf.write_text("IBM_API_KEY=xyz789\n", encoding="utf-8")
    monkeypatch.setenv(S.KEY_ENV, str(kf))
    assert S.read_key() == "xyz789"


def test_fake_snapshot_content_and_no_results_write(snap_path, tmp_path):
    snap = Q.load_snapshot(snap_path)
    assert snap["source"].startswith("fake_provider:")
    for r in snap["backends"]:
        assert r["num_qubits"] > 100 and len(r["qubits"]) == r["num_qubits"]
        und = {tuple(sorted(e)) for e in r["coupling_map"]}
        assert {tuple(sorted(c["qubits"])) for c in r["cz"]} >= und
        for key in ("t1", "t2", "prob_meas1_prep0", "prob_meas0_prep1", "readout_error"):
            assert key in r["qubits"][0]
    text = json.dumps(snap)
    for word in ("token", "instance", "crn:", "api_key"):
        assert word not in text.lower()
    with pytest.raises(SystemExit):
        S.write_snapshot(S.snapshot_from_fake(("FakeFez",)), ROOT / "results" / "qpu" / "snapshots")
    p = S.write_snapshot(snap, tmp_path)
    with pytest.raises(FileExistsError):
        S.write_snapshot(snap, tmp_path)
    assert p.exists()
