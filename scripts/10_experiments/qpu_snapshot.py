# -*- coding: utf-8 -*-
"""Read-only calibration snapshot of the IBM Quantum devices for S40 and S41 (plan v18c, sections 1 and 3).

One read-only query: for each device in DEVICE_NAMES that the account can see, the snapshot stores the name, the number of
qubits, the basis gates, the coupling map (directed edges), per qubit T1, T2, both readout error directions
(prob_meas1_prep0 = Pr(read 1 | prepared 0), prob_meas0_prep1 = Pr(read 0 | prepared 1)), the reported readout_error and
readout_length, error and length of sx and x per qubit, error and length of cz per reported pair, the operational flags of
qubits and gates, the device status (operational, status message, pending jobs), calibration_id and the date of the
properties when available, default_rep_delay (recorded as missing when the configuration has none), and the query times
(UTC). The JSON is written with exclusive create (default folder results/qpu/snapshots/, file snapshot_<UTC time>.json).

Security (plan 3, "security and external transfer"):
  * the key is read at run time from the file named by the environment variable QS_IBM_KEY_FILE (default: the project
    relative path .env/IBM/AIMLAB.env). The file may hold the bare key on one line or NAME=value lines;
  * the key is handed to QiskitRuntimeService(channel="ibm_quantum_platform", token=...) and nowhere else: it never appears
    on the command line, in output, logs, exception messages or files. save_account is not called; active_account() is
    neither printed nor stored; no instance identifier or account information is stored;
  * messages of exceptions, warnings and library log records are filtered (the key and any "crn:..." string are replaced)
    and re-raised without the original exception chain; the key file path is never printed.

The extraction (extract_backend, build_snapshot) works on any BackendV2 with properties(): tests use the offline fake devices
of qiskit_ibm_runtime.fake_provider. Snapshots made from fake devices are for tests and development only and must not be
written under results/.

Usage (the chair runs this once; it is the only network access of the S40 preparation):
  C:/Users/<user>/.venvs/qs_ibm/Scripts/python.exe scripts/10_experiments/qpu_snapshot.py [--out-dir results/qpu/snapshots]
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import logging
import os
import re
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
KEY_ENV = "QS_IBM_KEY_FILE"
DEFAULT_KEY_FILE = ROOT / ".env" / "IBM" / "AIMLAB.env"
DEFAULT_OUT = ROOT / "results" / "qpu" / "snapshots"
DEVICE_NAMES = ("ibm_fez", "ibm_kingston", "ibm_marrakesh")
CHANNEL = "ibm_quantum_platform"
SCHEMA = "qpu-snapshot-v1"
GATES_1Q = ("sx", "x")

_CRN = re.compile(r"crn:[^\s'\",)\]}]+")


# ----------------------------------------------------------------------------------
# redaction
# ----------------------------------------------------------------------------------
def sanitize(text, secrets=()) -> str:
    s = str(text)
    for sec in secrets:
        if sec:
            s = s.replace(sec, "***")
    return _CRN.sub("crn:***", s)


class _RedactFilter(logging.Filter):
    def __init__(self, secrets):
        super().__init__()
        self._secrets = tuple(secrets)

    def filter(self, record: logging.LogRecord) -> bool:
        record.msg = sanitize(record.getMessage(), self._secrets)
        record.args = ()
        record.exc_info = None
        record.exc_text = None
        return True


def _install_log_redaction(secrets) -> logging.Handler:
    lg = logging.getLogger("qiskit_ibm_runtime")
    h = logging.StreamHandler(sys.stderr)
    h.setLevel(logging.WARNING)
    h.addFilter(_RedactFilter(secrets))
    h.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))
    lg.addHandler(h)
    lg.setLevel(logging.WARNING)
    lg.propagate = False
    return h


# ----------------------------------------------------------------------------------
# key
# ----------------------------------------------------------------------------------
def _unquote(v: str) -> str:
    v = v.strip()
    if len(v) >= 2 and v[0] == v[-1] and v[0] in "'\"":
        v = v[1:-1].strip()
    return v


def parse_key_text(text: str) -> str:
    """The key from the text of a key file: a bare value on one line, or NAME=value lines (comments '#' ignored)."""
    lines = [ln.strip() for ln in text.splitlines()]
    lines = [ln for ln in lines if ln and not ln.startswith("#")]
    if not lines:
        raise ValueError("the key file is empty")
    entries = []
    for ln in lines:
        if "=" in ln:
            name, val = ln.split("=", 1)
            name = name.strip()
            if name.lower().startswith("export "):
                name = name[7:].strip()
            entries.append((name, _unquote(val)))
        else:
            entries.append((None, _unquote(ln)))
    if len(entries) == 1:
        key = entries[0][1]
    else:
        pick = [v for n, v in entries if n is not None and re.search(r"(API_?KEY|TOKEN|KEY)", n.upper())]
        if len(pick) != 1:
            raise ValueError(f"the key file has {len(entries)} entries and {len(pick)} of them are named like a key")
        key = pick[0]
    if not key or any(c.isspace() for c in key):
        raise ValueError("the key value is empty or contains white space")
    return key


def read_key(path=None) -> str:
    p = Path(path) if path is not None else Path(os.environ.get(KEY_ENV) or DEFAULT_KEY_FILE)
    if not p.is_file():
        raise SystemExit(f"STOP: key file not found (set {KEY_ENV}; the path is not printed)")
    try:
        return parse_key_text(p.read_text(encoding="utf-8-sig"))
    except ValueError as e:
        raise SystemExit(f"STOP: {e}") from None


# ----------------------------------------------------------------------------------
# extraction (works for IBMBackend and the offline fake devices)
# ----------------------------------------------------------------------------------
def _num(v):
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if f == f else None                          # NaN -> None


def _qprop(props, q: int, name: str):
    if props is None:
        return None
    try:
        return _num(props.qubit_property(q, name)[0])
    except Exception:                                     # noqa: BLE001  (missing property)
        return None


def _gprop(props, gate: str, qubits, name: str):
    if props is None:
        return None
    try:
        return _num(props.gate_property(gate, qubits, name)[0])
    except Exception:                                     # noqa: BLE001
        return None


def _q_operational(props, q: int):
    if props is None:
        return None
    try:
        return bool(props.is_qubit_operational(q))
    except Exception:                                     # noqa: BLE001
        return None


def _g_operational(props, gate: str, qubits):
    if props is None:
        return None
    try:
        return bool(props.is_gate_operational(gate, qubits))
    except Exception:                                     # noqa: BLE001
        return None


def _iso(v):
    if v is None:
        return None
    try:
        return v.isoformat()
    except AttributeError:
        return str(v)


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


def extract_backend(backend, secrets=()) -> dict:
    """Calibration record of one backend (BackendV2 with properties()). Values in SI units (seconds) as reported."""
    rec = {"name": str(backend.name), "available": True, "queried_utc": _now()}
    st = backend.status()
    rec["status"] = {"operational": bool(st.operational), "status_msg": sanitize(getattr(st, "status_msg", ""), secrets),
                     "pending_jobs": None if getattr(st, "pending_jobs", None) is None else int(st.pending_jobs)}
    props = backend.properties()
    target = backend.target
    n = int(backend.num_qubits)
    rec["num_qubits"] = n
    try:
        rec["basis_gates"] = sorted(backend.configuration().basis_gates)
    except Exception:                                     # noqa: BLE001
        rec["basis_gates"] = sorted(g for g in target.operation_names if g in ("cz", "ecr", "rz", "sx", "x", "id"))
    rec["operation_names"] = sorted(target.operation_names)
    rec["dt"] = _num(getattr(target, "dt", None))
    try:
        rec["calibration_id"] = backend.calibration_id
    except AttributeError:
        rec["calibration_id"] = None
    rec["properties_available"] = props is not None
    rec["properties_last_update"] = None if props is None else _iso(getattr(props, "last_update_date", None))
    rec["backend_version"] = None if props is None else str(getattr(props, "backend_version", ""))
    try:
        rec["default_rep_delay"] = _num(backend.default_rep_delay)
        rec["default_rep_delay_found"] = True
    except AttributeError:
        rec["default_rep_delay"] = None
        rec["default_rep_delay_found"] = False
    rec["coupling_map"] = sorted([int(a), int(b)] for a, b in backend.coupling_map.get_edges())

    qprops = getattr(target, "qubit_properties", None) or [None] * n
    qubits = []
    for q in range(n):
        t1 = _qprop(props, q, "T1")
        t2 = _qprop(props, q, "T2")
        tq = qprops[q] if q < len(qprops) else None
        if props is None and tq is not None:
            t1, t2 = _num(getattr(tq, "t1", None)), _num(getattr(tq, "t2", None))
        meas = target["measure"].get((q,)) if "measure" in target.operation_names else None
        qubits.append({
            "index": q, "t1": t1, "t2": t2,
            "prob_meas1_prep0": _qprop(props, q, "prob_meas1_prep0"),
            "prob_meas0_prep1": _qprop(props, q, "prob_meas0_prep1"),
            "readout_error": _qprop(props, q, "readout_error") if props is not None
            else (None if meas is None else _num(meas.error)),
            "readout_length": _qprop(props, q, "readout_length") if props is not None
            else (None if meas is None else _num(meas.duration)),
            "operational": _q_operational(props, q) if props is not None else (tq is not None),
        })
    rec["qubits"] = qubits

    rec["gates_1q"] = {g: {str(q): _gate_entry(props, target, g, (q,)) for q in range(n)} for g in GATES_1Q}

    pairs = set()
    if props is not None:
        pairs |= {tuple(int(v) for v in g.qubits) for g in props.gates if g.gate == "cz"}
    if "cz" in target.operation_names:
        pairs |= {tuple(int(v) for v in k) for k in target["cz"]}
    rec["cz"] = [{"qubits": [a, b], **_gate_entry(props, target, "cz", (a, b))} for a, b in sorted(pairs)]
    return rec


def _gate_entry(props, target, gate: str, qargs: tuple) -> dict:
    """Error, length and operational flag of one gate: properties first, the target as fallback."""
    ip = target[gate].get(qargs) if gate in target.operation_names else None
    err = _gprop(props, gate, qargs, "gate_error")
    dur = _gprop(props, gate, qargs, "gate_length")
    op = _g_operational(props, gate, qargs)
    if err is None and ip is not None:
        err = _num(ip.error)
    if dur is None and ip is not None:
        dur = _num(ip.duration)
    if op is None and props is None:
        op = ip is not None
    return {"error": err, "duration": dur, "operational": op, "in_target": ip is not None}


def build_snapshot(records: list, source: str, query_start: str, devices_requested) -> dict:
    import qiskit
    try:
        import qiskit_ibm_runtime
        rt = qiskit_ibm_runtime.__version__
    except Exception:                                     # noqa: BLE001
        rt = None
    return {"schema": SCHEMA, "source": source, "query_time_utc": query_start, "query_end_utc": _now(),
            "devices_requested": list(devices_requested),
            "client": {"python": sys.version.split()[0], "qiskit": qiskit.__version__, "qiskit_ibm_runtime": rt},
            "backends": records}


def write_snapshot(snap: dict, out_dir, refuse_results_for_fake: bool = True) -> Path:
    out_dir = Path(out_dir)
    if refuse_results_for_fake and not str(snap.get("source", "")).startswith(CHANNEL):
        res = (ROOT / "results").resolve()
        if out_dir.resolve() == res or res in out_dir.resolve().parents:
            raise SystemExit("refusing: snapshots of fake devices are not written under results/")
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = snap["query_time_utc"].replace("-", "").replace(":", "").replace("+0000", "Z").replace("+00:00", "Z")
    path = out_dir / f"snapshot_{stamp}.json"
    with open(path, "x", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(snap, indent=1, ensure_ascii=True))
    return path


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def snapshot_from_fake(names=("FakeFez", "FakeKingston", "FakeMarrakesh")) -> dict:
    """Offline snapshot of fake devices (tests and development only)."""
    import qiskit_ibm_runtime.fake_provider as fp
    start = _now()
    recs = [extract_backend(getattr(fp, nm)()) for nm in names]
    return build_snapshot(recs, "fake_provider:" + ",".join(names), start, [r["name"] for r in recs])


# ----------------------------------------------------------------------------------
# service query
# ----------------------------------------------------------------------------------
def query_service(devices=DEVICE_NAMES) -> dict:
    key = read_key()
    secrets = (key,)
    handler = _install_log_redaction(secrets)
    start = _now()
    records = []
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                from qiskit_ibm_runtime import QiskitRuntimeService
                service = QiskitRuntimeService(channel=CHANNEL, token=key)
            except Exception as e:                        # noqa: BLE001
                raise RuntimeError(f"service creation failed: {type(e).__name__}: {sanitize(e, secrets)}") from None
            for nm in devices:
                try:
                    be = service.backend(nm)
                except Exception as e:                    # noqa: BLE001
                    records.append({"name": nm, "available": False, "queried_utc": _now(),
                                    "error_type": type(e).__name__, "error": sanitize(e, secrets)[:300],
                                    "status": {"operational": False}})
                    continue
                try:
                    records.append(extract_backend(be, secrets))
                except Exception as e:                    # noqa: BLE001
                    raise RuntimeError(f"query of {nm} failed: {type(e).__name__}: {sanitize(e, secrets)}") from None
        for w in caught:
            print(f"warning ({w.category.__name__}): {sanitize(w.message, secrets)[:300]}", file=sys.stderr, flush=True)
    finally:
        logging.getLogger("qiskit_ibm_runtime").removeHandler(handler)
        del key
    return build_snapshot(records, CHANNEL, start, devices)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="read-only calibration snapshot (plan v18c sections 1 and 3)")
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    ap.add_argument("--devices", nargs="+", default=list(DEVICE_NAMES))
    a = ap.parse_args(argv)
    snap = query_service(a.devices)
    path = write_snapshot(snap, a.out_dir)
    print(f"query {snap['query_time_utc']} .. {snap['query_end_utc']}", flush=True)
    for r in snap["backends"]:
        if not r.get("available"):
            print(f"  {r['name']}: not available ({r.get('error_type')})", flush=True)
            continue
        st = r["status"]
        print(f"  {r['name']}: {r['num_qubits']} qubits, operational {st['operational']}, pending {st['pending_jobs']}, "
              f"calibration_id {r['calibration_id']}, properties {r['properties_last_update']}, "
              f"default_rep_delay {r['default_rep_delay'] if r['default_rep_delay_found'] else 'missing'}", flush=True)
    print(f"wrote {path} sha256 {sha256_file(path)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
