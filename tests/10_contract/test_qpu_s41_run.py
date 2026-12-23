# -*- coding: utf-8 -*-
"""Contract tests of qpu_s41_run.py (plan v18c section 3).

Offline only. The device is the fake FakeFez, the snapshot, placement, dumps, gate report and side records are synthetic
files in pytest's tmp directory, and the network adapter IBMRuntime is replaced by StubRuntime. qpu_snapshot.read_key and
QiskitRuntimeService are replaced by functions that fail, so no test can read the key or reach IBM. Nothing under
results/ is read or written.

Covered: every branch of the budget rules (settle_charge, next_step, main_gate, pilot_gate, classify_attempt); the state
machine (pilot PASS, pilot STOP, second pilot, revision r2, six main jobs, zero-charge failure and the resubmission limit,
non-zero-charge stop, intent without job id, waiting and unsettled exits, refusals after finish and when a run exists);
the planned-executions assertion and the bit layout; whitelisted dump access (no y_* key is ever read); identifying
strings; the QPY round trip against the placement; the redaction of the key and of CRNs in records; the integration of
run_end.json with cc_s41_qpu.py hardware.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("qiskit")
pytest.importorskip("qiskit_ibm_runtime")

os.environ.setdefault("RAYON_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "10_experiments"))
sys.path.insert(0, str(ROOT / "scripts" / "20_analysis"))

import qpu_circuit as Q                                   # noqa: E402
import qpu_snapshot as S                                  # noqa: E402
import qpu_s41_run as R                                   # noqa: E402

DEVICE = "fake_fez"
SECRET = "stub-secret-key-0123456789abcdef"
CRN = "crn:v1:bluemix:public:quantum-computing:us-east:a/0123456789:abcdef::"


# ----------------------------------------------------------------------------------
# guards: no key, no service
# ----------------------------------------------------------------------------------
@pytest.fixture(autouse=True)
def _offline(monkeypatch, tmp_path):
    def no_key(*_a, **_k):
        raise AssertionError("a test tried to read the IBM key")

    class NoService:
        def __init__(self, *_a, **_k):
            raise AssertionError("a test tried to create QiskitRuntimeService")

    import qiskit_ibm_runtime
    monkeypatch.setattr(S, "read_key", no_key)
    monkeypatch.setattr(qiskit_ibm_runtime, "QiskitRuntimeService", NoService)
    monkeypatch.setenv(R.MIRROR_ENV, str(tmp_path / "mirror"))
    monkeypatch.setenv(R.WORKSPACE_ENV, str(tmp_path))


# ----------------------------------------------------------------------------------
# synthetic files and the prepared run (module scope: prepare runs once)
# ----------------------------------------------------------------------------------
def _npz_key_tracker():
    """Patch NpzFile.__getitem__ to record every key read; returns (keys, restore)."""
    import io
    buf = io.BytesIO()
    np.savez(buf, a=np.zeros(1))
    buf.seek(0)
    cls = type(np.load(buf))
    orig = cls.__getitem__
    keys = []

    def getitem(self, key):
        keys.append(key)
        return orig(self, key)

    cls.__getitem__ = getitem

    def restore():
        cls.__getitem__ = orig
    return keys, restore


def _x_splits():
    rng = np.random.default_rng(7)
    return {"dev": rng.uniform(-1, 1, (500, 8)), "cal": rng.uniform(-1, 1, (1500, 8)),
            "test": rng.uniform(-1, 1, (1000, 8))}


@pytest.fixture(scope="module")
def prepared(tmp_path_factory):
    base = tmp_path_factory.mktemp("s41")
    rng = np.random.default_rng(4141)
    w, s = rng.normal(0.0, 0.6, (3, 8, 3)), rng.uniform(0.8, 1.6, (3, 8))
    res = base / "results"
    (res / "instances").mkdir(parents=True)
    np.savez(res / "instances" / R.REFERENCE_NAME, weights=w, scales=s)
    snap = S.write_snapshot(S.snapshot_from_fake(("FakeFez",)), base / "snap")
    pl = Q.place(snap, "sb_ts", 0, "mean2", n_max=4, devices=[DEVICE], results=res)
    pl_path = base / "placement.json"
    Q.write_json_new(pl_path, pl)
    sel = pl["selected"]
    view = Q.device_view(Q.load_snapshot(snap)["backends"][0])
    _, adj, _ = Q.usable_graph(view, "mean2")
    t8 = Q.transpile_on(Q.reduced_circuit(w), Q.reduced_coupling_map(view, sel["q8"], adj), sel["transpile_seed"])
    X = _x_splits()
    ref_payload = {"seed": np.array(0), "weights": w, "scales": s}
    sim_payload = dict(ref_payload)
    lab_rng = np.random.default_rng(11)
    for sp in ("dev", "cal", "test"):
        p1 = Q.statevector_p1(t8, Q.input_angles(X[sp], s))
        ref_payload[f"p_exact_{sp}"] = np.column_stack([1 - p1, p1])
        q1 = 0.5 + 0.8 * (p1 - 0.5)
        sim_payload[f"p_exact_{sp}"] = np.column_stack([1 - q1, q1])
        y = (p1 >= 0.5).astype(np.int64)
        flip = lab_rng.random(len(y)) < 0.05
        y[flip] = 1 - y[flip]
        ref_payload[f"y_{sp}"] = y
        sim_payload[f"y_{sp}"] = y
    (base / "ref").mkdir()
    ref, sim = base / "ref" / R.REFERENCE_NAME, base / "ref" / R.SIM_NAME
    np.savez(ref, **ref_payload)
    np.savez(sim, **sim_payload)
    sim_record = {"schema": "device-noise-dump-v1", "tag": R.SIM_TAG, "k": 1, "seed": 0,
                  "output_dump": {"file": sim.name, "sha256": R.sha256_file(sim)},
                  "source_dump": {"file": ref.name, "sha256": R.sha256_file(ref)},
                  "snapshot": {"file": snap.name, "sha256": R.sha256_file(snap),
                               "query_time_utc": Q.load_snapshot(snap)["query_time_utc"]},
                  "placement": {"file": pl_path.name, "sha256": R.sha256_file(pl_path), "reading": "reference",
                                "device": DEVICE},
                  "transpiled": {"structure_sha256": sel["structure_sha256"]}}
    # same layout as results/device_noise/: both side records are named seed0.json
    (base / "dn" / R.SIM_TAG).mkdir(parents=True)
    (base / "dn" / "sb_ts_dn1").mkdir()
    sim_rec_path = base / "dn" / R.SIM_TAG / "seed0.json"
    sim_rec_path.write_text(json.dumps(sim_record), encoding="utf-8")
    gate = {"passed": True, "margin_retention": 0.8, "dev_error": 0.05, "status": "ok",
            "analyses": {"D0": {"primary": {"by_budget": {"256": {"test_coverage": 0.7}}}}},
            "inputs_sha256": {ref.name: R.sha256_file(ref), sim.name: R.sha256_file(sim)}}
    gate_path = base / "gate.json"
    gate_path.write_text(json.dumps(gate), encoding="utf-8")
    s40 = {"schema": "device-noise-dump-v1", "tag": "sb_ts_dn1",
           "snapshot": {"sha256": "0" * 64, "query_time_utc": "2026-12-10T00:00:00+00:00"}}
    s40_path = base / "dn" / "sb_ts_dn1" / "seed0.json"
    s40_path.write_text(json.dumps(s40), encoding="utf-8")

    keys, restore = _npz_key_tracker()
    try:
        run = R.prepare_run(snap, pl_path, gate_path, sim_rec_path, ref, qpu_dir=base / "qpu",
                            input_builder=lambda seed: X)
    finally:
        restore()
    prep, pdir = R.load_prepare(run)
    A = np.load(pdir / "angles.npy")
    p1_all = np.concatenate([ref_payload[f"p_exact_{sp}"][:, 1] for sp in ("dev", "cal", "test")])
    return {"base": base, "run": run, "snap": snap, "placement": pl_path, "sel": sel, "gate": gate_path,
            "sim_record": sim_rec_path, "ref": ref, "sim": sim, "s40": s40_path, "X": X, "A": A, "p1": p1_all,
            "prep": prep, "keys_read_at_prepare": list(keys), "view": view}


@pytest.fixture
def run(prepared, tmp_path):
    dst = tmp_path / "qpu" / prepared["run"].name
    shutil.copytree(prepared["run"], dst)
    return dst


# ----------------------------------------------------------------------------------
# stub runtime
# ----------------------------------------------------------------------------------
class World:
    def __init__(self, prepared, limit=600.0):
        self.A, self.p1 = prepared["A"], prepared["p1"]
        self.index = {self.A[i].tobytes(): i for i in range(len(self.A))}
        self.limit, self.consumed = float(limit), 0.0
        self.jobs, self.behaviors, self.submitted = {}, [], []
        self.run_error = None
        self.job_id_error = False
        self._backend = None

    def backend(self):
        if self._backend is None:
            from qiskit_ibm_runtime.fake_provider import FakeFez
            self._backend = FakeFez()
        return self._backend


class StubJob:
    """A job of the stub service. Behaviour keys: before (statuses before the final one), final, charge (default 4 s),
    pending_reads (metrics reads that report a pending usage), message, reason_code, invert (bits of 1 - p1),
    drop_row (one row fewer than submitted), consumed_after (instance consumption set when the job ends)."""

    def __init__(self, world, jid, ids, params, beh):
        self.world, self._id, self.ids, self._inputs = world, jid, ids, params
        self.beh = {"charge": 4.0, **beh}
        self.status_seq = list(self.beh.get("before", ["QUEUED", "RUNNING"])) + [self.beh.get("final", "DONE")]
        self.final_seen = False
        self.metric_reads = 0
        self._reason_code = self.beh.get("reason_code")
        self.creation_date = dt.datetime.now(dt.timezone.utc)
        self.usage_estimation = {"quantum_seconds": 3.5}

    def job_id(self):
        if self.world.job_id_error:
            raise RuntimeError("connection lost")
        return self._id

    def status(self):
        st = self.status_seq.pop(0) if len(self.status_seq) > 1 else self.status_seq[0]
        if st in R.FINAL_STATES and not self.final_seen:
            self.final_seen = True
            if "consumed_after" in self.beh:
                self.world.consumed = float(self.beh["consumed_after"])
            else:
                self.world.consumed += float(self.beh.get("charge", 0.0))
        return st

    def error_message(self):
        return self.beh.get("message")

    def _pending(self):
        return self.metric_reads <= self.beh.get("pending_reads", 1)

    def metrics(self):
        self.metric_reads += 1
        if self._pending():
            return {"usage": {"status": "pending"}, "timestamps": {"created": "2026-12-11T00:00:00Z"},
                    "caller": "someone", "instance": CRN}
        ch = float(self.beh.get("charge", 0.0))
        return {"usage": {"status": "completed", "quantum_seconds": ch, "seconds": ch, "qpu_charge_time_seconds": ch,
                          "value": ch * 2, "unit": "resource units"},
                "timestamps": {"created": "2026-12-11T00:00:00Z"}, "instance": CRN}

    def usage(self, partial=False, resource_units=False):
        if self._pending():
            return 0
        ch = float(self.beh.get("charge", 0.0))
        return ch * 2 if resource_units else ch

    @property
    def inputs(self):
        return self._inputs

    def backend(self, timeout=None):
        return self.world.backend()

    def cancel(self):
        raise AssertionError("cancel must never be called")

    def result(self, timeout=None):
        from qiskit.primitives.containers import BitArray, DataBin, PrimitiveResult, SamplerPubResult
        from qiskit_ibm_runtime.results.quantum_program import Metadata
        from samplomatic.quantum_program import ChunkPart, ChunkSpan
        p = self.world.p1[self.ids]
        if self.beh.get("invert"):
            p = 1 - p
        k = np.rint(p * R.SHOTS).astype(int)
        bits = (np.arange(R.SHOTS)[None, :] < k[:, None])[:, :, None]
        if self.beh.get("drop_row"):
            bits = bits[:-1]
        rows = bits.shape[0]
        ba = BitArray.from_bool_array(bits, order="little")
        t0 = dt.datetime(2026, 12, 11, 1, 0, 0, tzinfo=dt.timezone.utc)
        spans = [ChunkSpan(t0, t0 + dt.timedelta(seconds=3), [ChunkPart(0, rows)])]
        return PrimitiveResult([SamplerPubResult(data=DataBin(c=ba, shape=(rows,)), metadata={"circuit_metadata": {}})],
                               metadata={"executor": Metadata(chunk_timing=spans), "options": {}, "shots": R.SHOTS})


class StubSampler:
    def __init__(self, world):
        self.world = world
        self.options = R.new_sampler_options()

    def run(self, pubs, *, shots=None, dry_run=False):
        assert shots is None and not dry_run
        (circ, rows, n_shots), = pubs
        if self.world.run_error is not None:
            raise self.world.run_error
        preview = R.payload_preview(circ, rows, self.options)
        self.world.submitted.append({"text": preview["text"], "rows": np.array(rows), "shots": n_shots,
                                     "qpy": R.qpy_bytes(circ), "options": R.options_dict(self.options)})
        beh = self.world.behaviors.pop(0) if self.world.behaviors else {}
        ids = np.array([self.world.index[r.tobytes()] for r in np.asarray(rows)])
        jid = f"stubjob{len(self.world.jobs) + 1:03d}"
        job = StubJob(self.world, jid, ids, json.loads(preview["text"]), beh)
        self.world.jobs[jid] = job
        return job


class StubRuntime:
    def __init__(self, world):
        self.world = world
        self.secrets = (SECRET,)
        self.closed = False

    def call(self, fn, *a, **k):
        try:
            return fn(*a, **k)
        except (R.Refusal, AssertionError):
            raise
        except Exception as e:                             # noqa: BLE001
            raise R.NetworkError(f"network call failed: {type(e).__name__}: {R.sanitize(e, self.secrets)}") from None

    def backend(self, name):
        assert name == DEVICE
        return self.world.backend()

    def instance_usage(self):
        w = self.world
        return {"usage_consumed_seconds": w.consumed, "usage_limit_seconds": w.limit,
                "usage_limit_reached": w.consumed >= w.limit,
                "usage_remaining_seconds": max(w.limit - w.consumed, 0.0), "instance_id": CRN, "plan_id": "open"}

    def job(self, jid):
        return self.world.jobs[jid]

    def recent_jobs(self, backend_name, created_after, limit=20):
        return list(self.world.jobs.values())[::-1][:limit]

    def sampler(self, backend):
        return StubSampler(self.world)

    def close(self):
        self.closed = True


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.t += s


def collect(run, rt, prepared, wait=30.0):
    c = Clock()
    return R.collect(run, rt, wait, prepared["ref"], sleep=c.sleep, clock=c)


def pilot_pass(run, rt, prepared):
    assert R.submit(run, "pilot", rt) == R.EXIT_OK
    assert collect(run, rt, prepared) == R.EXIT_OK
    a = [x for x in R.load_attempts(run) if x["kind"] == "pilot"][-1]
    assert a["pilot_report"]["verdict"] == "PASS", a["pilot_report"]
    return a


def main_job(run, rt, prepared, expect=R.EXIT_OK):
    assert R.submit(run, "main", rt) == R.EXIT_OK
    assert collect(run, rt, prepared) == expect


def text_of_tree(path: Path) -> str:
    out = []
    for p in sorted(path.rglob("*")):
        if p.is_file() and p.suffix in (".json", ".log", ".txt"):
            out.append(p.read_text(encoding="utf-8"))
    return "\n".join(out)


# ----------------------------------------------------------------------------------
# pure rules: settle_charge
# ----------------------------------------------------------------------------------
def obs(status="completed", job=10.0, inst=110.0):
    return {"usage_status": status, "job_usage_seconds": job, "instance_consumed_seconds": inst}


def test_settle_charge_every_branch():
    assert not R.settle_charge([], 100.0)["settled"]
    assert not R.settle_charge([obs()], 100.0)["settled"]                                 # one reading
    s = R.settle_charge([obs("pending", 0.0), obs("pending", 0.0)], 100.0)
    assert not s["settled"] and not s["invalid"]                                           # pending is never zero
    assert not R.settle_charge([obs("Pending"), obs()], 100.0)["settled"]                  # case-insensitive pending
    assert not R.settle_charge([obs(None), obs()], 100.0)["settled"]                       # missing status
    assert not R.settle_charge([obs(job=9.0), obs(job=10.0)], 100.0)["settled"]            # unequal job usage
    assert not R.settle_charge([obs(job=None), obs(job=None)], 100.0)["settled"]           # missing job usage
    assert not R.settle_charge([obs(job=float("nan")), obs(job=float("nan"))], 100.0)["settled"]
    assert not R.settle_charge([obs(job=True), obs(job=True)], 100.0)["settled"]           # bool is not a number
    assert not R.settle_charge([obs(inst=109.0), obs(inst=110.0)], 100.0)["settled"]       # instance still moving
    assert not R.settle_charge([obs(inst=None), obs(inst=None)], 100.0)["settled"]
    inv = R.settle_charge([obs(), obs()], None)
    assert inv["invalid"] and not inv["settled"]                                           # before unknown
    neg = R.settle_charge([obs(inst=90.0), obs(inst=90.0)], 100.0)
    assert neg["invalid"] and "decreased" in neg["reason"]
    ok = R.settle_charge([obs("pending", 0.0), obs(), obs()], 100.0)
    assert ok["settled"] and ok["index"] == 2 and ok["charged_seconds"] == 10.0
    larger_instance = R.settle_charge([obs(job=10.0, inst=115.0), obs(job=10.0, inst=115.0)], 100.0)
    assert larger_instance["charged_seconds"] == 15.0 and larger_instance["instance_delta_seconds"] == 15.0
    larger_job = R.settle_charge([obs(job=12.0, inst=105.0), obs(job=12.0, inst=105.0)], 100.0)
    assert larger_job["charged_seconds"] == 12.0
    zero = R.settle_charge([obs(job=0.0, inst=100.0), obs(job=0.0, inst=100.0)], 100.0)
    assert zero["settled"] and zero["charged_seconds"] == 0.0                               # zero only when final


# ----------------------------------------------------------------------------------
# pure rules: classify_attempt, next_step
# ----------------------------------------------------------------------------------
def att(n, kind, cls, slot=None, **kw):
    a = {"n": n, "kind": kind, "slot": slot, "class": cls, "resubmission_of": None, "final": None, "charge": None,
         "pilot_report": None, "charge_invalid": None, "job_id": f"j{n}", "dir": Path(".")}
    a.update(kw)
    return a


def passed_pilot(n=1):
    return att(n, "pilot", "done", final={"status": "DONE"}, charge={"charged_seconds": 4.0},
               pilot_report={"verdict": "PASS"})


def done_main(n, slot, charge=40.0):
    return att(n, "main", "done", slot=slot, final={"status": "DONE"}, charge={"charged_seconds": charge})


def failed(n, kind, slot=None, status="ERROR", charge=0.0, cut=False, resub=None):
    return att(n, kind, "failed", slot=slot, final={"status": status, "max_execution_time_cut": cut},
               charge={"charged_seconds": charge}, resubmission_of=resub)


def test_classify_attempt_every_class():
    base = {"intent": {"x": 1}, "void": None, "job_id": "j", "final": {"status": "DONE"}, "result": {"shape_ok": True},
            "charge_invalid": None, "charge": {"charged_seconds": 1.0}, "pilot_report": {"verdict": "PASS"},
            "kind": "main"}
    C = lambda **kw: R.classify_attempt({**base, **kw})                                   # noqa: E731
    assert C(intent=None) == "pre_intent"
    assert C(void={"note": "x"}) == "void"
    assert C(job_id=None) == "unresolved"
    assert C(final=None) == "outstanding"
    assert C(final={"status": "RUNNING"}) == "outstanding"
    assert C(result=None) == "result_pending"
    assert C(charge_invalid={"reason": "x"}) == "charge_invalid"
    assert C(charge=None) == "unsettled"
    assert C() == "done"
    assert C(result={"shape_ok": False}) == "bad_result"
    assert C(kind="pilot", pilot_report=None) == "report_pending"
    assert C(kind="pilot", result={"shape_ok": False}) == "done"                          # STOP report via check 3
    assert C(final={"status": "ERROR"}, result=None) == "failed"
    assert C(final={"status": "CANCELLED"}, result=None) == "failed"


def test_next_step_every_branch():
    ns = R.next_step
    assert ns([], True)["action"] == "ended"
    assert ns([], False) == {"action": "pilot", "slot": None, "resubmission_of": None, "reason": "first pilot"}
    assert ns([att(1, "pilot", "pre_intent")], False)["action"] == "pilot"
    assert ns([att(1, "pilot", "unresolved", job_id=None)], False)["action"] == "reconcile"
    for cls in ("outstanding", "result_pending", "unsettled", "report_pending"):
        assert ns([att(1, "pilot", cls)], False)["action"] == "collect"
    assert ns([passed_pilot(), att(2, "main", "bad_result", slot=1)], False)["action"] == "stop"
    assert ns([att(1, "pilot", "charge_invalid", charge_invalid={"reason": "x"})], False)["action"] == "stop"
    voids = [att(i, "pilot", "void") for i in range(1, R.MAX_VOID + 2)]
    assert ns(voids, False)["action"] == "stop"
    assert ns([att(1, "pilot", "void")], False)["action"] == "pilot"                       # a void attempt is no pilot
    stop = {"verdict": "STOP"}
    three = [att(i, "pilot", "done", final={"status": "DONE"}, charge={"charged_seconds": 1.0}, pilot_report=stop)
             for i in (1, 2, 3)]
    assert ns(three, False)["action"] == "stop"
    resubs = [passed_pilot()] + [failed(i, "main", 1, resub=i - 1) for i in (2, 3, 4)]
    assert "resubmissions" in ns([passed_pilot()] + [failed(i, "main", 1, resub=1) for i in (2, 3, 4)],
                                 False)["reason"]
    assert ns(resubs, False)["action"] == "stop"
    assert "cancelled" in ns([passed_pilot(), failed(2, "main", 1, status="CANCELLED")], False)["reason"]
    assert "max_execution_time" in ns([passed_pilot(), failed(2, "main", 1, cut=True)], False)["reason"]
    assert "non-zero" in ns([passed_pilot(), failed(2, "main", 1, charge=12.0)], False)["reason"]
    assert "non-zero" in ns([passed_pilot(), failed(2, "main", 1, charge=None)], False)["reason"]
    r = ns([passed_pilot(), failed(2, "main", 1)], False)
    assert (r["action"], r["slot"], r["resubmission_of"]) == ("main", 1, 2)
    r = ns([failed(1, "pilot")], False)
    assert (r["action"], r["slot"], r["resubmission_of"]) == ("pilot", None, 1)
    two_resubs = [passed_pilot(), failed(2, "main", 1), failed(3, "main", 1, resub=2), failed(4, "main", 1, resub=3)]
    assert "two resubmissions" in ns(two_resubs, False)["reason"]
    pil_stop = att(1, "pilot", "done", final={"status": "DONE"}, charge={"charged_seconds": 1.0}, pilot_report=stop)
    assert "two pilots" in ns([pil_stop, failed(2, "pilot", resub=None)], False)["reason"]
    after = ns([pil_stop], False)
    assert after["action"] == "pilot" and after["after_stop"]
    pil_stop2 = dict(pil_stop, n=2)
    assert "both pilots" in ns([pil_stop, pil_stop2], False)["reason"]
    assert "no PASS" in ns([att(1, "pilot", "done", final={"status": "DONE"}, charge={"charged_seconds": 1.0},
                                pilot_report=None)], False)["reason"]
    assert "without a passed pilot" in ns([pil_stop, done_main(2, 1)], False)["reason"]
    assert "prefix" in ns([passed_pilot(), done_main(2, 2)], False)["reason"]
    six = [passed_pilot()] + [done_main(i + 1, i) for i in range(1, 7)]
    assert ns(six, False)["action"] == "finish"
    r = ns([passed_pilot(), done_main(2, 1), done_main(3, 2)], False)
    assert (r["action"], r["slot"]) == ("main", 3)
    resolved = [passed_pilot(), failed(2, "main", 1), done_main(3, 1, 40.0)]
    resolved[2]["resubmission_of"] = 2
    r = ns(resolved, False)
    assert (r["action"], r["slot"]) == ("main", 2)                                        # resubmitted failure is spent


# ----------------------------------------------------------------------------------
# pure rules: main_gate, pilot_gate, cumulative
# ----------------------------------------------------------------------------------
def test_main_gate_every_branch():
    g = R.main_gate
    pil = [passed_pilot()]
    assert "remaining" in g(pil, None, 4.0)["reason"]
    assert "remaining" in g(pil, True, 4.0)["reason"]                                     # bool is no number
    assert "remaining" in g(pil, float("nan"), 4.0)["reason"]
    assert "since" in g(pil, 596.0, None)["reason"]
    bad = [passed_pilot(), att(2, "main", "done", slot=1, final={"status": "DONE"}, charge={"charged_seconds": None})]
    assert "not a number" in g(bad, 500.0, 50.0)["reason"]
    first = g(pil, 500.0, 4.0)
    assert first["ok"] and first["rule"].startswith("first main")
    low = g(pil, 499.9, 4.0)
    assert low["stop"] and not low["ok"]
    zero_failed = [passed_pilot(), failed(2, "main", 1, charge=0.0)]
    assert g(zero_failed, 520.0, 4.0)["rule"].startswith("first main")                    # zero-charge failure only
    zero_done = [passed_pilot(), done_main(2, 1, 0.0)]
    assert "zero charge" in g(zero_done, 520.0, 4.0)["reason"]
    unreach = [passed_pilot(), done_main(2, 1, 150.0)]
    r = g(unreach, 446.0, 154.0)
    assert r["stop"] and r["rule"] == "J >= 4 unreachable"                                 # 154 + 3 x 150 > 400
    edge = [passed_pilot(), done_main(2, 1, 99.0)]
    assert g(edge, 497.0, 103.0)["ok"]                                                     # 103 + 3 x 99 = 400
    four = [passed_pilot()] + [done_main(i + 1, i, 90.0) for i in range(1, 5)]
    r = g(four, 600.0 - 364.0, 364.0)
    assert r["stop"] and r["rule"] == "cumulative cap"                                     # 364 + 90 > 400
    since_bigger = [passed_pilot()] + [done_main(i + 1, i, 40.0) for i in range(1, 5)]
    r = g(since_bigger, 600.0 - 380.0, 380.0)                                              # sum 164 < since 380
    assert r["stop"] and r["numbers"]["cumulative_seconds"] == 380.0
    r = g(since_bigger, 99.0, 164.0)
    assert r["stop"] and r["rule"] == "instance remaining"                                 # 99 < 40 + 60
    r = g(since_bigger, 100.0, 164.0)
    assert r["ok"] and r["rule"] == "next main job"
    assert not g(since_bigger, 400.0, 164.0, cap=200.0)["ok"]                              # a lower cap


def test_pilot_gate_every_branch():
    g = R.pilot_gate
    assert "unknown" in g([], None, 0.0)["reason"]
    assert "unknown" in g([], 600.0, None)["reason"]
    assert g([], 499.0, 0.0)["stop"]
    assert g([], 600.0, 371.0)["stop"]                                                     # 371 + 30 > 400
    assert g([], 600.0, 370.0)["ok"]


def test_consumed_since_start_and_cumulative(tmp_path):
    assert R.consumed_since_start([], 123.0) == 0.0
    d = tmp_path / "a01_pilot"
    d.mkdir()
    a = att(1, "pilot", "done", dir=d)
    assert R.consumed_since_start([a], 10.0) is None                                       # usage_pre missing
    (d / "usage_pre.json").write_text(json.dumps({"consumed_seconds": 4.0}), encoding="utf-8")
    assert R.consumed_since_start([a], 10.0) == 6.0
    assert R.consumed_since_start([a], None) is None
    c = R.cumulative([passed_pilot(), done_main(2, 1, 40.0)], 30.0)
    assert c["sum_settled_seconds"] == 44.0 and c["cumulative_seconds"] == 44.0
    assert R.cumulative([passed_pilot()], None)["cumulative_seconds"] is None


def test_instance_usage_record_and_safe_tree():
    u = R.instance_usage_record({"usage_consumed_seconds": 50, "usage_limit_seconds": 600, "usage_limit_reached": False,
                                 "usage_remaining_seconds": 550, "instance_id": CRN, "plan": "open"})
    assert u["valid"] and u["remaining_seconds"] == 550 and u["limit_key"] == "usage_limit_seconds"
    assert CRN not in json.dumps(u) and u["fields"]["instance_id"] == {"_withheld": "str"}
    alloc = R.instance_usage_record({"usage_consumed_seconds": 5, "usage_allocation_seconds": 600})
    assert alloc["valid"] and alloc["limit_key"] == "usage_allocation_seconds" and alloc["remaining_seconds"] == 595
    missing = R.instance_usage_record({"usage_limit_seconds": 600, "usage_remaining_seconds": 600})
    assert not missing["valid"] and missing["remaining_seconds"] is None                   # never 600 - 0
    assert not R.instance_usage_record(None)["valid"]
    t = R.safe_tree({"status": "Completed", "note": "free text", "created": "2026-12-11T01:02:03Z", "n": 3,
                     "user_email": "a@b", "nested": {"token": SECRET, "seconds": 1.5}})
    assert t["status"] == "Completed" and t["note"] == {"_type": "str", "_len": 9}
    assert t["created"] == "2026-12-11T01:02:03Z" and t["n"] == 3
    assert t["user_email"] == {"_withheld": "str"} and t["nested"] == {"token": {"_withheld": "str"}, "seconds": 1.5}


# ----------------------------------------------------------------------------------
# prepare, QPY, shapes, whitelist, identifying strings
# ----------------------------------------------------------------------------------
def test_prepare_reads_no_label_and_records_the_plan(prepared):
    keys = prepared["keys_read_at_prepare"]
    assert keys and not [k for k in keys if str(k).startswith("y_")]
    prep = prepared["prep"]
    assert prep["submission"]["slots"] == [s.tolist() for s in R.submission_slots()]
    assert prep["pilot"]["input_ids"] == R.pilot_inputs().tolist()
    assert all(0 <= i < 500 for i in prep["pilot"]["input_ids"])
    flat = sorted(i for s in prep["submission"]["slots"] for i in s)
    assert flat == list(range(3000)) and all(len(s) == 500 for s in prep["submission"]["slots"])
    assert prep["planned_executions"] == {"pilot": 4096, "main": 128000}
    assert prep["input_check"]["max_abs_transpiled_statevector_vs_dump"] <= R.TOL_INPUTS
    for kind, met in (("pilot", 30), ("main", 150)):
        d = json.loads((prepared["run"] / "prep" / "r1" / f"options_{kind}.json").read_text(encoding="utf-8"))
        assert R.check_options(d, met) == []
        assert d["environment"]["job_tags"] == [] and d["execution"]["rep_delay"] is None
        assert prep["payload_preview"][kind]["identifying_hits"] == 0


def test_load_dump_fields_is_a_whitelist(prepared):
    with pytest.raises(ValueError):
        R.load_dump_fields(prepared["ref"], ("y_dev",))
    with pytest.raises(ValueError):
        R.load_dump_fields(prepared["ref"], ("weights", "y_test"))
    got = R.load_dump_fields(prepared["ref"], ("weights", "p_exact_dev"))
    assert sorted(got) == ["p_exact_dev", "weights"]
    tmp = prepared["base"] / "nolabels.npz"
    if not tmp.exists():
        np.savez(tmp, weights=np.zeros((3, 8, 3)))
    with pytest.raises(R.Refusal):
        R.load_dump_fields(tmp, ("weights", "scales"))


def test_qpy_round_trip_against_the_placement(prepared, run):
    prep, pdir = R.load_prepare(run)
    sel = prepared["sel"]
    circ, raw = R.load_circuit(pdir / "circuit.qpy", prep["circuit"]["sha256"])
    assert R.qpy_bytes(circ) == raw
    emb = Q.assert_embedding(circ, sel["q8"], prepared["view"].coupling)
    assert emb["used_qubits"] == sorted(sel["q8"]) and emb["measured_physical"] == int(sel["measured_physical"])
    assert circ.name == "circuit" and not circ.metadata
    assert [p.name for p in circ.parameters] == [f"t[{j}]" for j in range(24)]
    assert R.identifying_hits(raw) == []
    A = np.load(pdir / "angles.npy")
    rows = A[R.submission_slots()[2]]
    preview = R.payload_preview(circ, rows, R.new_sampler_options())
    assert np.array_equal(preview["arguments"], rows) and preview["shots"] == R.SHOTS
    assert Q.assert_embedding(preview["circuit"], sel["q8"], prepared["view"].coupling) == emb
    bad = bytearray(raw)
    bad[len(bad) // 2] ^= 0xFF
    (pdir / "circuit.qpy").write_bytes(bytes(bad))
    with pytest.raises(R.Refusal):
        R.load_circuit(pdir / "circuit.qpy", prep["circuit"]["sha256"])


def test_identifying_words_are_detected(monkeypatch):
    monkeypatch.setenv("USERNAME", "someperson")
    words = R.forbidden_words()
    assert "someperson" in words and "spambase" in words and "sb_ts" in words
    assert R.identifying_hits(b"...Spambase...") == ["spambase"]
    assert "someperson" in R.identifying_hits("C:/Users/SomePerson/x")
    assert R.identifying_hits('{"name": "circuit"}') == []


def test_sanitize_removes_key_and_crns():
    text = f"failed for {SECRET} at {CRN} url=https://x/?instance=crn%3Av1%3Abluemix%3Aabc&y=1"
    out = R.sanitize(text, (SECRET,))
    assert SECRET not in out and "crn:v1" not in out and "crn%3Av1" not in out


def test_source_has_no_account_calls_and_no_key_option():
    src = (ROOT / "scripts" / "10_experiments" / "qpu_s41_run.py").read_text(encoding="utf-8")
    assert "save_account(" not in src and "active_account(" not in src
    assert "cancel(" not in src and "delete_job(" not in src
    opts = [s for act in R.build_parser()._actions for s in act.option_strings]
    assert not [o for o in opts if "key" in o or "token" in o]


def test_ibm_runtime_passes_the_key_only_to_the_service(monkeypatch):
    seen = {}

    class FakeService:
        def __init__(self, **kw):
            seen.update(kw)

    import qiskit_ibm_runtime
    monkeypatch.setattr(S, "read_key", lambda: SECRET)
    monkeypatch.setattr(qiskit_ibm_runtime, "QiskitRuntimeService", FakeService)
    rt = R.IBMRuntime()
    rt.close()
    assert seen == {"channel": "ibm_quantum_platform", "token": SECRET}

    class FailingService:
        def __init__(self, **kw):
            raise RuntimeError(f"bad token {kw['token']} for {CRN}")

    monkeypatch.setattr(qiskit_ibm_runtime, "QiskitRuntimeService", FailingService)
    with pytest.raises(R.NetworkError) as e:
        R.IBMRuntime()
    assert SECRET not in str(e.value) and "crn:v1" not in str(e.value) and e.value.__cause__ is None


# ----------------------------------------------------------------------------------
# state machine with the stub runtime
# ----------------------------------------------------------------------------------
def test_pilot_pass_six_main_jobs_finish_and_refusals(prepared, run, tmp_path):
    world = World(prepared)
    world.behaviors = [{"charge": 4.0}] + [{"charge": 40.0}] * 6
    rt = StubRuntime(world)
    keys, restore = _npz_key_tracker()
    try:
        pilot_pass(run, rt, prepared)
    finally:
        restore()
    assert keys and not [k for k in keys if str(k).startswith("y_")]
    for k in range(1, 7):
        main_job(run, rt, prepared)
    atts = R.load_attempts(run)
    assert [a["class"] for a in atts] == ["done"] * 7
    assert R.next_step(atts, False)["action"] == "finish"
    # what went to the server: rows x 256 equals the planned executions; nothing identifying
    assert [len(s["rows"]) * s["shots"] for s in world.submitted] == [4096] + [128000] * 6
    for s in world.submitted:
        assert s["shots"] == R.SHOTS and R.identifying_hits(s["text"]) == [] and R.identifying_hits(s["qpy"]) == []
        assert s["options"]["environment"]["job_tags"] == [] and R.identifying_hits(json.dumps(s["options"])) == []
    prep, pdir = R.load_prepare(run)
    raw = (pdir / "circuit.qpy").read_bytes()
    assert all(s["qpy"] == raw for s in world.submitted)
    # bits on disk, in received order, with SHA-256 and mirror copies
    for a, slot in zip(atts[1:], range(1, 7)):
        with np.load(a["dir"] / "bits.npz") as z:
            assert z["input_ids"].tolist() == prep["submission"]["slots"][slot - 1]
            assert z["bits"].shape == (500, 256, 1) and z["bits"].dtype == np.uint8
        sha = (a["dir"] / "bits.sha256").read_text(encoding="utf-8").split()[0]
        assert sha == R.sha256_file(a["dir"] / "bits.npz") == a["result"]["bits_sha256"]
        mirrored = tmp_path / "mirror" / a["dir"].relative_to(tmp_path) / "bits.npz"
        assert R.sha256_file(mirrored) == sha
        assert a["result"]["spans"]["recognized"] and a["charge"]["charged_seconds"] == 40.0
    assert R.finish(run) == R.EXIT_OK
    end = json.loads((run / "run_end.json").read_text(encoding="utf-8"))
    assert end["J"] == 6 and end["readable"] and end["included_counts"] == {"dev": 500, "cal": 1500, "test": 1000}
    assert [s["slot"] for s in end["slots"]] == list(range(1, 7))
    assert (tmp_path / "mirror" / run.relative_to(tmp_path) / "run_end.json").exists()
    # every submitting mode refuses after the end
    for mode in ("--pilot", "--main", "--collect", "--reconcile"):
        assert R.main([mode, "--run-dir", str(run)], runtime_factory=lambda: rt) == R.EXIT_STOP
    with pytest.raises(R.Refusal):
        R.finish(run)
    assert len(world.submitted) == 7
    # stored records hold neither the key nor a CRN
    blob = text_of_tree(run)
    assert SECRET not in blob and "crn:v1" not in blob and "someone" not in blob
    # run_end.json and the bits feed cc_s41_qpu.py hardware
    import cc_s41_qpu as A
    out = tmp_path / "analysis.json"
    assert A.main(["hardware", "--run-dir", str(run), "--reference", str(prepared["ref"]), "--simulation",
                   str(prepared["sim"]), "--sim-record", str(prepared["sim_record"]), "--gate-report",
                   str(prepared["gate"]), "--s40-record", str(prepared["s40"]), "--out", str(out)]) == 0
    an = json.loads(out.read_text(encoding="utf-8"))
    assert an["J"] == 6 and an["readable"] and not an["reduced"]
    assert an["job_ids_included"] == [s["job_id"] for s in end["slots"]]
    assert an["status"] in ("ok", "primary_undefined") and an["snapshots"]["differs"]
    assert an["analysis"]["analyses"]["D2"]["n_cal"] == 390 and an["comparison"]["n_inputs"] == 3000


def test_stub_charges_are_settled_by_rule_2(prepared, run):
    world = World(prepared)
    world.behaviors = [{"charge": 4.0, "pending_reads": 3}, {"charge": 41.0}]
    rt = StubRuntime(world)
    pilot_pass(run, rt, prepared)
    main_job(run, rt, prepared)
    pil, m1 = R.load_attempts(run)
    assert pil["charge"]["charged_seconds"] == 4.0 and m1["charge"]["charged_seconds"] == 41.0
    assert m1["charge"]["instance_delta_seconds"] == 41.0 and m1["charge"]["job_usage_ru"] == 82.0
    assert pil["charge"]["observations"][0]["usage_status"] == "pending"
    assert pil["pilot_report"]["checks"]["2_charge_and_sub_jobs"]["usage_entry_shape"]["status"] == "str"
    assert pil["pilot_report"]["checks"]["4_physical_qubits"]["server_copy"]["available"]


def test_pilot_stop_needs_a_decision_and_allows_one_revision(prepared, run):
    world = World(prepared)
    world.behaviors = [{"charge": 4.0, "invert": True}]
    rt = StubRuntime(world)
    assert R.submit(run, "pilot", rt) == R.EXIT_OK
    assert collect(run, rt, prepared) == R.EXIT_STOP
    (pil,) = R.load_attempts(run)
    rep = pil["pilot_report"]
    assert rep["verdict"] == "STOP" and not rep["checks"]["5_bit_direction_correlation"]["ok"]
    assert rep["checks"]["5_bit_direction_correlation"]["pearson_r"] < 0
    step = R.next_step(R.load_attempts(run), False)
    assert step["action"] == "pilot" and step["after_stop"]
    with pytest.raises(R.Refusal, match="--decision"):
        R.submit(run, "pilot", rt)
    with pytest.raises(R.Refusal, match="allow 'pilot'"):
        R.submit(run, "main", rt)
    run2 = R.prepare_run(prepared["snap"], prepared["placement"], prepared["gate"], prepared["sim_record"],
                         prepared["ref"], run_dir=run, revise_decision="D78 (test)", input_builder=lambda s: prepared["X"])
    assert run2 == run and R.prepare_revisions(run) == [1, 2]
    with pytest.raises(R.Refusal, match="at most one revision|exactly one completed pilot"):
        R._check_revision_allowed(run, prepared["prep"]["snapshot"]["sha256"], DEVICE)
    assert R.submit(run, "pilot", rt, decision="D78 (test)") == R.EXIT_OK
    assert collect(run, rt, prepared) == R.EXIT_OK
    atts = R.load_attempts(run)
    assert atts[1]["intent"]["revision"] == 2 and atts[1]["intent"]["after_stop"]
    assert atts[1]["pilot_report"]["verdict"] == "PASS"
    assert R.next_step(atts, False) == {"action": "main", "slot": 1, "resubmission_of": None, "reason": "main slot 1"}


def test_second_pilot_stop_ends_the_pilots(prepared, run):
    world = World(prepared)
    world.behaviors = [{"charge": 4.0, "invert": True}, {"charge": 4.0, "invert": True}]
    rt = StubRuntime(world)
    R.submit(run, "pilot", rt)
    assert collect(run, rt, prepared) == R.EXIT_STOP
    R.submit(run, "pilot", rt, decision="D78 (test)")
    assert collect(run, rt, prepared) == R.EXIT_STOP
    step = R.next_step(R.load_attempts(run), False)
    assert step["action"] == "stop" and "both pilots" in step["reason"]
    with pytest.raises(R.Refusal):
        R.submit(run, "pilot", rt, decision="again")
    assert R.finish(run) == R.EXIT_OK
    assert json.loads((run / "run_end.json").read_text(encoding="utf-8"))["J"] == 0


def test_pilot_with_a_wrong_layout_gets_a_stop_report(prepared, run):
    world = World(prepared)
    world.behaviors = [{"charge": 4.0, "drop_row": True}]
    rt = StubRuntime(world)
    R.submit(run, "pilot", rt)
    assert collect(run, rt, prepared) == R.EXIT_STOP
    (pil,) = R.load_attempts(run)
    assert not pil["result"]["shape_ok"]
    with np.load(pil["dir"] / "bits.npz") as z:                                            # kept as received
        assert z["bits"].shape == (15, 256, 1)
    assert pil["charge"] is not None                                                       # settled before the report
    assert not pil["pilot_report"]["checks"]["3_shape_and_spans"]["ok"]


def test_main_with_a_wrong_layout_stops(prepared, run):
    world = World(prepared)
    world.behaviors = [{"charge": 4.0}, {"charge": 40.0, "drop_row": True}]
    rt = StubRuntime(world)
    pilot_pass(run, rt, prepared)
    main_job(run, rt, prepared, expect=R.EXIT_STOP)
    assert R.load_attempts(run)[1]["class"] == "bad_result"
    assert R.next_step(R.load_attempts(run), False)["action"] == "stop"


def test_zero_charge_failures_are_resubmitted_at_most_twice(prepared, run):
    world = World(prepared)
    err = {"final": "ERROR", "charge": 0.0, "message": f"internal error {CRN}"}
    world.behaviors = [{"charge": 4.0}, err, err, err]
    rt = StubRuntime(world)
    pilot_pass(run, rt, prepared)
    main_job(run, rt, prepared)
    step = R.next_step(R.load_attempts(run), False)
    assert (step["action"], step["slot"], step["resubmission_of"]) == ("main", 1, 2)
    main_job(run, rt, prepared)
    main_job(run, rt, prepared, expect=R.EXIT_STOP)
    atts = R.load_attempts(run)
    assert [a["resubmission_of"] for a in atts] == [None, None, 2, 3]
    assert atts[2]["intent"]["input_ids"] == atts[1]["intent"]["input_ids"] == atts[3]["intent"]["input_ids"]
    assert "crn:v1" not in json.dumps(atts[1]["final"]) and atts[1]["final"]["error_message"]
    step = R.next_step(atts, False)
    assert step["action"] == "stop" and "two resubmissions" in step["reason"]
    with pytest.raises(R.Refusal):
        R.submit(run, "main", rt)
    assert len(world.submitted) == 4


def test_failure_with_charge_stops_and_finish_records_the_rule(prepared, run):
    world = World(prepared)
    world.behaviors = [{"charge": 4.0}, {"final": "ERROR", "charge": 12.0}]
    rt = StubRuntime(world)
    pilot_pass(run, rt, prepared)
    main_job(run, rt, prepared, expect=R.EXIT_STOP)
    with pytest.raises(R.Refusal, match="allow 'stop'"):
        R.submit(run, "main", rt)
    assert R.finish(run) == R.EXIT_OK
    end = json.loads((run / "run_end.json").read_text(encoding="utf-8"))
    assert end["J"] == 0 and not end["readable"] and end["reason"].startswith("rule stop")


def test_cut_by_max_execution_time_stops(prepared, run):
    world = World(prepared)
    world.behaviors = [{"charge": 4.0}, {"final": "ERROR", "charge": 0.0, "reason_code": R.MAX_EXEC_REASON_CODE}]
    rt = StubRuntime(world)
    pilot_pass(run, rt, prepared)
    main_job(run, rt, prepared, expect=R.EXIT_STOP)
    assert R.load_attempts(run)[1]["final"]["max_execution_time_cut"]


def test_rule_3_stop_is_recorded_and_needs_a_decision(prepared, run):
    world = World(prepared)
    world.behaviors = [{"charge": 4.0}, {"charge": 150.0}]
    rt = StubRuntime(world)
    pilot_pass(run, rt, prepared)
    main_job(run, rt, prepared)
    with pytest.raises(R.Refusal, match="rule 3"):
        R.submit(run, "main", rt)
    assert len(world.submitted) == 2 and (run / "stops" / "stop_01.json").exists()
    assert len(R.load_attempts(run)) == 2                                                  # nothing half-submitted
    with pytest.raises(R.Refusal, match="--decision"):
        R.submit(run, "main", rt)
    with pytest.raises(R.Refusal, match="rule 3"):
        R.submit(run, "main", rt, decision="D79 (test)")
    assert R.finish(run) == R.EXIT_OK
    end = json.loads((run / "run_end.json").read_text(encoding="utf-8"))
    assert end["J"] == 1 and not end["readable"] and "fourth job cannot be submitted" in end["reason"]


def test_first_main_needs_500_seconds(prepared, run):
    world = World(prepared, limit=530.0)
    world.behaviors = [{"charge": 31.0}]
    rt = StubRuntime(world)
    pilot_pass(run, rt, prepared)
    with pytest.raises(R.Refusal, match="rule 3"):
        R.submit(run, "main", rt)


def test_pilot_needs_500_seconds_and_a_valid_usage(prepared, run):
    rt = StubRuntime(World(prepared, limit=499.0))
    with pytest.raises(R.Refusal, match="rule 3"):
        R.submit(run, "pilot", rt)
    rt2 = StubRuntime(World(prepared))
    with pytest.raises(R.Refusal, match="--decision"):                                     # the stop is on record
        R.submit(run, "pilot", rt2)
    rt2.instance_usage = lambda: {"usage_limit_seconds": 600}
    with pytest.raises(R.Refusal, match="instance usage"):
        R.submit(run, "pilot", rt2, decision="D79 (test)")
    assert R.load_attempts(run) == []


def test_planned_executions_assertion(prepared, run, monkeypatch):
    world = World(prepared)
    rt = StubRuntime(world)
    monkeypatch.setattr(R, "PLANNED_EXECUTIONS", {"pilot": 4096 + 256, "main": 128000})
    with pytest.raises(R.Refusal, match="planned executions"):
        R.submit(run, "pilot", rt)
    assert world.submitted == [] and R.load_attempts(run) == []


def test_tampered_circuit_is_not_submitted(prepared, run):
    world = World(prepared)
    rt = StubRuntime(world)
    p = run / "prep" / "r1" / "circuit.qpy"
    raw = bytearray(p.read_bytes())
    raw[-10] ^= 0x01
    p.write_bytes(bytes(raw))
    with pytest.raises(R.Refusal):
        R.submit(run, "pilot", rt)
    assert world.submitted == [] and R.load_attempts(run) == []


def test_intent_without_job_id_blocks_until_reconciled(prepared, run):
    world = World(prepared)
    world.run_error = RuntimeError(f"connection reset for {SECRET} at {CRN}")
    rt = StubRuntime(world)
    with pytest.raises(R.Refusal) as e:
        R.submit(run, "pilot", rt)
    assert e.value.code == R.EXIT_RECONCILE
    (a,) = R.load_attempts(run)
    assert a["class"] == "unresolved"
    err = (a["dir"] / "submit_error.json").read_text(encoding="utf-8")
    assert SECRET not in err and "crn:v1" not in err
    for fn in (lambda: R.submit(run, "pilot", rt), lambda: R.submit(run, "main", rt),
               lambda: collect(run, rt, prepared), lambda: R.finish(run)):
        with pytest.raises(R.Refusal) as e:
            fn()
        assert e.value.code == R.EXIT_RECONCILE
    assert R.main(["--pilot", "--run-dir", str(run)], runtime_factory=lambda: rt) == R.EXIT_RECONCILE
    assert R.reconcile(run, rt, declare="no job in the listing") == R.EXIT_OK
    assert R.load_attempts(run)[0]["class"] == "void"
    world.run_error = None
    pilot_pass(run, rt, prepared)
    assert [a["class"] for a in R.load_attempts(run)] == ["void", "done"]


def test_lost_job_id_is_attached_by_reconcile(prepared, run):
    world = World(prepared)
    world.job_id_error = True
    rt = StubRuntime(world)
    with pytest.raises(R.Refusal) as e:
        R.submit(run, "pilot", rt)
    assert e.value.code == R.EXIT_RECONCILE
    world.job_id_error = False
    (jid,) = world.jobs
    with pytest.raises(R.Refusal, match="another device|older"):
        bad = world.jobs[jid]
        old = bad.creation_date
        bad.creation_date = old - dt.timedelta(days=1)
        try:
            R.reconcile(run, rt, attach=jid)
        finally:
            bad.creation_date = old
    assert R.reconcile(run, rt, attach=jid) == R.EXIT_OK
    assert collect(run, rt, prepared) == R.EXIT_OK
    (a,) = R.load_attempts(run)
    assert a["job_id"] == jid and a["pilot_report"]["verdict"] == "PASS"


def test_waiting_and_unsettled_charge_have_their_own_exit_codes(prepared, run):
    world = World(prepared)
    world.behaviors = [{"charge": 4.0, "before": ["QUEUED"] * 1000, "pending_reads": 10_000}]
    rt = StubRuntime(world)
    R.submit(run, "pilot", rt)
    assert collect(run, rt, prepared, wait=1.0) == R.EXIT_WAITING
    (a,) = R.load_attempts(run)
    assert a["class"] == "outstanding" and (a["dir"] / "status.log").exists()
    job = world.jobs[a["job_id"]]
    job.status_seq = ["DONE"]
    assert collect(run, rt, prepared) == R.EXIT_UNSETTLED
    (a,) = R.load_attempts(run)
    assert a["class"] == "unsettled" and (a["dir"] / "charge_obs_01.json").exists()
    assert (a["dir"] / "bits.npz").exists()
    with pytest.raises(R.Refusal, match="allow 'collect'"):
        R.submit(run, "main", rt)
    job.beh["pending_reads"] = 0
    assert collect(run, rt, prepared) == R.EXIT_OK
    (a,) = R.load_attempts(run)
    assert a["class"] == "done" and a["pilot_report"]["verdict"] == "PASS"


def test_charge_with_decreasing_instance_consumption_is_invalid(prepared, run):
    world = World(prepared)
    world.behaviors = [{"charge": 4.0}, {"charge": 40.0, "consumed_after": 1.0}]
    rt = StubRuntime(world)
    pilot_pass(run, rt, prepared)
    R.submit(run, "main", rt)
    with pytest.raises(R.Refusal, match="charge invalid"):
        collect(run, rt, prepared)
    a = R.load_attempts(run)[1]
    assert a["class"] == "charge_invalid"
    assert R.next_step(R.load_attempts(run), False)["action"] == "stop"


def test_finish_before_the_rules_end_needs_a_reason(prepared, run):
    world = World(prepared)
    rt = StubRuntime(world)
    pilot_pass(run, rt, prepared)
    with pytest.raises(R.Refusal, match="--early-reason"):
        R.finish(run)
    assert R.finish(run, early_reason="device retired") == R.EXIT_OK
    end = json.loads((run / "run_end.json").read_text(encoding="utf-8"))
    assert end["J"] == 0 and end["reason"] == "chair: device retired"
    assert R.status(run) == R.EXIT_OK


def test_prepare_refuses_when_a_run_exists_or_under_results_for_a_fake_device(prepared, tmp_path, monkeypatch):
    qpu = tmp_path / "qpu_existing"
    (qpu / "s41_fake_fez_20261201").mkdir(parents=True)
    args = (prepared["snap"], prepared["placement"], prepared["gate"], prepared["sim_record"], prepared["ref"])
    with pytest.raises(R.Refusal, match="exists already"):
        R.prepare_run(*args, qpu_dir=qpu)
    fake_root = tmp_path / "root"
    monkeypatch.setattr(R, "ROOT", fake_root)
    with pytest.raises(R.Refusal, match="fake-device"):
        R.prepare_run(*args, qpu_dir=fake_root / "results" / "qpu")
    assert not (fake_root / "results" / "qpu").exists()


def test_revision_is_refused_without_a_stopped_pilot(prepared, run):
    with pytest.raises(R.Refusal, match="exactly one completed pilot"):
        R._check_revision_allowed(run, prepared["prep"]["snapshot"]["sha256"], DEVICE)
    with pytest.raises(R.Refusal, match="snapshot and device"):
        R._check_revision_allowed(run, "0" * 64, DEVICE)


def test_extract_bits_layout_checks(prepared):
    world = World(prepared)
    ids = np.arange(16)
    job = StubJob(world, "x", ids, {}, {})
    bits, info = R.extract_bits(job.result(), 16)
    assert bits.shape == (16, 256, 1) and info["shape_ok"] and info["databin_fields"] == ["c"]
    assert info["spans"]["recognized"] and info["spans"]["spans"][0]["parts"] == [{"idx_item": 0, "size": 16}]
    _, info = R.extract_bits(job.result(), 17)
    assert not info["shape_ok"]
    from qiskit.primitives.containers import PrimitiveResult
    res = job.result()
    two = PrimitiveResult([res[0], res[0]], metadata=res.metadata)
    assert R.extract_bits(two, 16) == (None, {"n_pub_results": 2, "shape_ok": False, "reason": "expected one pub result"})
    assert not R.span_records({"options": {}})["recognized"]
