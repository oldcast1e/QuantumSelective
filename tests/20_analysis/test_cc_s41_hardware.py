"""Offline tests of `cc_s41_qpu.py hardware` on synthetic run directories (plan v18c section 3).

The run directories, dumps, side records and gate reports are synthetic files in pytest's tmp directory, laid out as
qpu_s41_run.py writes them (prep/r1/prepare.json, attempts/aNN_main_sK/bits.npz with bits.sha256, run_end.json). Covered:
J = 6 (full analysis), J = 5 (reduced analysis with the D2 rule on the included inputs), J = 3 (jobs and reason only),
the SHA-256 and provenance refusals and the exclusive output.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "20_analysis"))

import cc_s41_qpu as S41  # noqa: E402

DEVICE = "fake_fez"
SPLITS = (("dev", 0, 500), ("cal", 500, 2000), ("test", 2000, 3000))


def _sha(p):
    return S41._sha256(p)


def _write_json(p, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=1), encoding="utf-8")
    return p


def slots():
    perm = np.random.default_rng([41, 0]).permutation(3000)
    return [perm[j * 500:(j + 1) * 500] for j in range(6)]


def make_inputs(base: Path, invert=False):
    """Reference and S41 model dumps, side record, gate report (made by the gate command itself) and an S40 record."""
    rng = np.random.default_rng(2026)
    y = rng.integers(0, 2, 3000)
    p1 = np.where(y == 1, 0.85, 0.15)
    flip = rng.random(3000) < 0.07
    p1[flip] = 1 - p1[flip]
    q1 = 0.5 + 0.7 * (p1 - 0.5)
    base.mkdir(parents=True, exist_ok=True)
    ref, sim = base / "cc_sb_ts_seed0.npz", base / "cc_sb_ts_dn1_s41_seed0.npz"
    common = {"seed": np.array(0), "weights": np.zeros((3, 8, 3)), "scales": np.ones((3, 8))}
    for path, p in ((ref, p1), (sim, q1)):
        payload = dict(common)
        for s, a, b in SPLITS:
            payload[f"y_{s}"] = y[a:b]
            payload[f"p_exact_{s}"] = np.column_stack((1 - p[a:b], p[a:b]))
        np.savez(path, **payload)
    snap_sha = "a" * 64
    sim_record = _write_json(base / "device_noise" / "sb_ts_dn1_s41" / "seed0.json", {
        "schema": "device-noise-dump-v1", "tag": "sb_ts_dn1_s41", "k": 1, "seed": 0,
        "output_dump": {"file": sim.name, "sha256": _sha(sim)}, "source_dump": {"file": ref.name, "sha256": _sha(ref)},
        "snapshot": {"file": "snapshot_s41.json", "sha256": snap_sha, "query_time_utc": "2026-12-12T00:00:00+00:00"}})
    gate = base / "gate.json"
    S41.main(["--reference", str(ref), "--simulation", str(sim), "--out", str(gate)])
    bits_p = 1 - p1 if invert else p1
    records = (np.random.default_rng(77).random((3000, 256)) < bits_p[:, None]).astype(np.uint8)
    return {"base": base, "ref": ref, "sim": sim, "sim_record": sim_record, "gate": gate, "labels": y, "p1": p1,
            "records": records, "snap_sha": snap_sha}


def make_run(files, J, s40_same=False, name="s41_fake_fez_20261212"):
    """A run directory as qpu_s41_run.py leaves it after --finish, with the first J main slots completed."""
    base = files["base"]
    run = base / "qpu" / name
    sl = slots()
    prep = {"schema": "qpu-s41-run-v1", "revision": 1, "device": DEVICE, "q8": [3, 4, 5, 6, 7, 16, 23, 22],
            "measured_physical": 22, "num_qubits": 156,
            "submission": {"seed": [41, 0], "rows_per_job": 500, "slots": [s.tolist() for s in sl]},
            "snapshot": {"file": "snapshot_s41.json", "sha256": files["snap_sha"],
                         "query_time_utc": "2026-12-12T00:00:00+00:00"},
            "gate_report": {"file": files["gate"].name, "sha256": _sha(files["gate"])},
            "sim_record": {"file": files["sim_record"].name, "sha256": _sha(files["sim_record"])},
            "reference": {"file": files["ref"].name, "sha256": _sha(files["ref"])},
            "code": {"qpu_s41_run.py": "b" * 64, "qpu_circuit.py": "c" * 64}}
    _write_json(run / "prep" / "r1" / "prepare.json", prep)
    attempts = [{"attempt": 1, "kind": "pilot", "slot": None, "class": "done", "job_id": "job_pilot_01",
                 "status": "DONE", "resubmission_of": None, "charged_seconds": 3.0, "pilot_verdict": "PASS"}]
    out_slots = []
    for k in range(1, J + 1):
        d = run / "attempts" / f"a{k + 1:02d}_main_s{k}"
        d.mkdir(parents=True)
        ids = sl[k - 1]
        np.savez(d / "bits.npz", input_ids=ids.astype(np.int64), bits=files["records"][ids][:, :, None])
        sha = _sha(d / "bits.npz")
        (d / "bits.sha256").write_text(f"{sha}  bits.npz\n", encoding="utf-8")
        out_slots.append({"slot": k, "attempt": k + 1, "job_id": f"job_main_{k:02d}", "revision": 1,
                          "bits_file": f"attempts/{d.name}/bits.npz", "bits_sha256": sha, "n_inputs": 500,
                          "charged_seconds": 40.0})
        attempts.append({"attempt": k + 1, "kind": "main", "slot": k, "class": "done", "job_id": f"job_main_{k:02d}",
                         "status": "DONE", "resubmission_of": None, "charged_seconds": 40.0, "pilot_verdict": None})
    ids = np.concatenate(sl[:J]) if J else np.array([], dtype=int)
    counts = {s: int(((ids >= a) & (ids < b)).sum()) for s, a, b in SPLITS}
    _write_json(run / "run_end.json", {
        "schema": "qpu-s41-run-end-v1", "J": J, "readable": J >= 4,
        "reason": "all six main jobs completed" if J == 6 else "rule stop: 154.0 + 3 x 150.0 > 400.0",
        "slots": out_slots, "included_counts": counts, "attempts": attempts,
        "sum_settled_charge_seconds": 3.0 + 40.0 * J, "stops": [], "code": prep["code"]})
    s40 = _write_json(base / "device_noise" / "sb_ts_dn1" / "seed0.json", {
        "schema": "device-noise-dump-v1", "tag": "sb_ts_dn1",
        "snapshot": {"sha256": files["snap_sha"] if s40_same else "d" * 64,
                     "query_time_utc": "2026-12-09T00:00:00+00:00"}})
    return run, s40


def hw_args(files, run, s40, out):
    return ["hardware", "--run-dir", str(run), "--reference", str(files["ref"]), "--simulation", str(files["sim"]),
            "--sim-record", str(files["sim_record"]), "--gate-report", str(files["gate"]), "--s40-record", str(s40),
            "--out", str(out)]


def run_hw(files, J, tmp_path, **kw):
    run, s40 = make_run(files, J, **kw)
    out = tmp_path / f"analysis_J{J}.json"
    assert S41.main(hw_args(files, run, s40, out)) == 0
    return json.loads(out.read_text(encoding="utf-8")), run, s40, out


@pytest.fixture
def files(tmp_path):
    return make_inputs(tmp_path / "in")


def test_j6_full_analysis_matches_the_direct_computation(files, tmp_path):
    an, run, _s40, _out = run_hw(files, 6, tmp_path)
    assert (an["J"], an["readable"], an["reduced"], an["status"]) == (6, True, False, "ok")
    assert an["included_counts"] == {"dev": 500, "cal": 1500, "test": 1000}
    assert an["job_ids_included"] == [f"job_main_{k:02d}" for k in range(1, 7)]
    assert [j["job_id"] for j in an["jobs"]][0] == "job_pilot_01"
    direct = S41.analyze_records(files["records"].astype(np.int64), files["labels"], an["auxiliary_alpha"])
    assert an["analysis"] == json.loads(json.dumps(direct))
    assert an["analysis"]["analyses"]["D2"]["n_cal"] == 390
    assert an["d2_input_ids"] == (500 + np.random.default_rng([41, 1]).permutation(1500)[:390]).tolist()
    assert set(an["analysis"]["analyses"]) == {"D0", "D1", "D2"}
    for d in ("D0", "D1", "D2"):
        for t in ("primary", "auxiliary"):
            assert set(an["analysis"]["analyses"][d][t]["by_budget"]) == {"64", "128", "256"}
    shuffled = S41.analyze_records(S41.shuffled_records(files["records"].astype(np.int64), np.arange(3000)),
                                   files["labels"], an["auxiliary_alpha"], designs=("D0",))
    assert an["shuffled_d0"]["D0"] == json.loads(json.dumps(shuffled["analyses"]["D0"]))
    cmp_ = an["comparison"]
    assert cmp_["n_inputs"] == 3000 and cmp_["dev_error"]["hardware"] == an["analysis"]["dev_error"]
    assert cmp_["d0_primary_b256_test_coverage"]["model_simulation"] == S41._coverage_b256(
        json.loads(files["gate"].read_text(encoding="utf-8")))
    assert an["snapshots"]["differs"] and an["gate"]["passed"] is not None
    roles = {"reference", "simulation", "sim_record", "gate_report", "s40_record", "run_end"} | \
        {f"bits_slot{k}" for k in range(1, 7)}
    assert set(an["inputs_sha256"]) == set(an["inputs_files"]) == roles
    assert an["inputs_files"]["sim_record"] == "sb_ts_dn1_s41/seed0.json"
    assert an["inputs_files"]["s40_record"] == "sb_ts_dn1/seed0.json"
    assert an["inputs_sha256"]["sim_record"] != an["inputs_sha256"]["s40_record"]
    assert an["inputs_sha256"]["gate_report"] == S41._sha256(files["gate"])


def test_j5_reduced_analysis_uses_the_included_inputs(files, tmp_path):
    an, *_ = run_hw(files, 5, tmp_path)
    ids = np.sort(np.concatenate(slots()[:5]))
    assert (an["J"], an["readable"], an["reduced"]) == (5, True, True)
    assert sum(an["included_counts"].values()) == 2500
    d0 = an["analysis"]["analyses"]["D0"]
    assert (d0["n_dev"], d0["n_cal"], d0["n_test"]) == (int((ids < 500).sum()), int(((ids >= 500) & (ids < 2000)).sum()),
                                                        int((ids >= 2000).sum()))
    order = 500 + np.random.default_rng([41, 1]).permutation(1500)
    present = [int(i) for i in order if i in set(ids.tolist())]
    assert an["d2_input_ids"] == present[:390] and an["analysis"]["analyses"]["D2"]["n_cal"] == 390
    direct = S41.analyze_records(files["records"][ids].astype(np.int64), files["labels"], an["auxiliary_alpha"],
                                 input_ids=ids)
    assert an["analysis"] == json.loads(json.dumps(direct))
    assert an["comparison"]["n_inputs"] == 2500


def test_j3_writes_jobs_and_reason_only(files, tmp_path):
    an, *_ = run_hw(files, 3, tmp_path)
    assert (an["J"], an["readable"], an["status"]) == (3, False, "not_read")
    assert "analysis" not in an and "comparison" not in an and "shuffled_d0" not in an
    assert an["run_end_reason"].startswith("rule stop") and len(an["jobs"]) == 4


def test_snapshot_equality_is_reported(files, tmp_path):
    an, *_ = run_hw(files, 3, tmp_path, s40_same=True)
    assert an["snapshots"]["differs"] is False


def test_refusals(files, tmp_path):
    run, s40 = make_run(files, 6)
    out = tmp_path / "a.json"
    # existing output
    out.write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit):
        S41.main(hw_args(files, run, s40, out))
    out.unlink()
    # bits that differ from their SHA-256
    bits = run / "attempts" / "a03_main_s2" / "bits.npz"
    raw = bits.read_bytes()
    bits.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
    with pytest.raises(SystemExit, match="SHA-256"):
        S41.main(hw_args(files, run, s40, out))
    bits.write_bytes(raw)
    # a gate report other than the one the run was prepared from
    other_gate = tmp_path / "gate.json"
    other_gate.write_text(files["gate"].read_text(encoding="utf-8") + " ", encoding="utf-8")
    args = hw_args(files, run, s40, out)
    args[args.index("--gate-report") + 1] = str(other_gate)
    with pytest.raises(SystemExit, match="gate report"):
        S41.main(args)
    # not an S40 record of sb_ts_dn1
    bad_s40 = _write_json(tmp_path / "s40.json", {"schema": "device-noise-dump-v1", "tag": "sb_ts_dn1_s41",
                                                  "snapshot": {"sha256": "e" * 64}})
    with pytest.raises(SystemExit, match="S40"):
        S41.main(hw_args(files, run, bad_s40, out))
    # slots that are not the prefix 1..J
    end = json.loads((run / "run_end.json").read_text(encoding="utf-8"))
    end["slots"] = end["slots"][1:]
    end["J"] = 5
    (run / "run_end.json").write_text(json.dumps(end), encoding="utf-8")
    with pytest.raises(SystemExit, match="prefix"):
        S41.main(hw_args(files, run, s40, out))
    # no run_end.json
    (run / "run_end.json").unlink()
    with pytest.raises(SystemExit, match="run_end"):
        S41.main(hw_args(files, run, s40, out))
    assert not out.exists()


def test_slot_with_other_inputs_is_refused(files, tmp_path):
    run, s40 = make_run(files, 4)
    d = run / "attempts" / "a02_main_s1"
    ids = slots()[1]
    np.savez(d / "bits.npz", input_ids=ids.astype(np.int64), bits=files["records"][ids][:, :, None])
    sha = _sha(d / "bits.npz")
    (d / "bits.sha256").write_text(f"{sha}  bits.npz\n", encoding="utf-8")
    end = json.loads((run / "run_end.json").read_text(encoding="utf-8"))
    end["slots"][0]["bits_sha256"] = sha
    (run / "run_end.json").write_text(json.dumps(end), encoding="utf-8")
    with pytest.raises(SystemExit, match="permutation"):
        S41.main(hw_args(files, run, s40, tmp_path / "a.json"))
