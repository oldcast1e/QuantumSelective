# -*- coding: utf-8 -*-
"""S41: small run on one IBM Quantum device (plan v18c section 3).

Plan: docs/03_protocols/06_audit_response_plan_v18c.md section 3 ("고정 사항", "장치와 스냅숏", "제출", "예산 규칙",
"저장", "보안과 외부 전송", "중간 열람 차단"). Audit notes: docs/05_review/41b_fable_reaudit_plan_v18c.md sections 5, 6.

One mode per invocation. Every state lives on disk in the run directory results/qpu/s41_<device>_<UTC date>/ and every
record is written with exclusive create (temporary name plus rename where a record must appear atomically):

  --prepare    offline. Inputs: the S41 snapshot (qpu_snapshot.py), the placement made from it (qpu_circuit.py place),
               the passed gate report (cc_s41_qpu.py), the side record of the S40 model dump for S41
               (results/device_noise/sb_ts_dn1_s41/seed0.json) and the main dump cc_sb_ts_seed0.npz. Fixes the device,
               the placement, the transpiled and embedded circuit (QPY), the canonical angle array of the 3,000 inputs
               (dev, cal, test in dump order), the submission permutation default_rng([41, 0]) (six jobs of 500), the
               pilot inputs default_rng([41, 2]).choice(500, 16, replace=False) and the Sampler options; writes
               prep/r1/ and a SHA-256 list. Refuses if any results/qpu/s41_* run directory exists. With --revise (after a
               pilot STOP for an implementation error, plan rule 1) it writes prep/r2/ from the same snapshot and device.
  --pilot      submits the pilot job (16 dev inputs x 256 shots, max_execution_time 30) when the rules allow it.
  --main       submits exactly one main job (the next slot, 500 inputs x 256 shots, max_execution_time 150) when the
               rules 3 and 4 allow it.
  --collect    waits for or polls the one outstanding job (bounded by --wait-minutes; never cancels), saves the bits
               (npz plus SHA-256, mirror copy), settles the charge by rule 2 and, for the pilot, writes the pilot report
               (the five checks of rule 1). Never submits.
  --status     offline summary of the run and of the next step the rules allow (--online adds the instance usage).
  --reconcile  online and read-only by default: lists recent jobs on the device so the chair can attach the job id of
               an intent that has none (--attach-job-id ID) or declare that no job was created (--declare-no-job NOTE).
  --finish     writes run_end.json with J (rule 5, from the job states only), the SHA-256 list and the mirror copies;
               afterwards every submitting mode refuses.
  --mirror     copies the bit arrays and SHA-256 lists that are missing in the mirror root (D: by default).

Budget rules (pure functions over the recorded state, unit tested): settle_charge (rule 2), next_step (rules 1, 4, 5 and
the order of jobs), main_gate (rule 3) and pilot_gate. A missing or oddly shaped value never counts as zero: it stops or
waits. The cumulative charge is the larger of the sum of the settled per-job charges and the instance consumption since
the first submission.

Security (plan "보안과 외부 전송"): the key is read by qpu_snapshot.read_key (path from QS_IBM_KEY_FILE) and handed only to
QiskitRuntimeService(channel="ibm_quantum_platform", token=...) inside IBMRuntime, the single network adapter. It is never
a command-line argument, never printed, never stored. save_account is not called and the active account is neither
printed nor stored. Exceptions, warnings and library log records are redacted (the key, "crn:..." and URL-encoded
"crn%3A..." strings) and re-raised without their chain. Stored records keep only numbers, dates, job ids and short
status words; instance identifiers and account fields are never written. Nothing identifying goes to the server: the
circuit is named "circuit" with registers "q" and "c", parameters t[0]..t[23] and empty metadata; job_tags is empty and
no job name or description exists in this client. Labels (y_*) are never read: dumps are opened through the whitelist
load_dump_fields. Main-job bits are stored and hashed, never summarised.

Exit codes: 0 done, 2 refused or stopped by a rule, 3 job still queued or running, 4 charge not settled within the
rule-2 window, 5 an intent without job id (run --reconcile).

Chair (Python of the qs_ibm venv, see docs/03_protocols; the key path comes from QS_IBM_KEY_FILE):
  python -B scripts/10_experiments/qpu_s41_run.py --prepare --snapshot S --placement P --gate-report G \
      --sim-record results/device_noise/sb_ts_dn1_s41/seed0.json --reference results/instances/cc_sb_ts_seed0.npz
  python -B scripts/10_experiments/qpu_s41_run.py --pilot --run-dir R
  python -B scripts/10_experiments/qpu_s41_run.py --collect --run-dir R --wait-minutes 60
  python -B scripts/10_experiments/qpu_s41_run.py --main --run-dir R        (then --collect; six times)
  python -B scripts/10_experiments/qpu_s41_run.py --finish --run-dir R
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse                                                     # noqa: E402
import contextlib                                                   # noqa: E402
import datetime as _dt                                              # noqa: E402
import getpass                                                      # noqa: E402
import hashlib                                                      # noqa: E402
import io                                                           # noqa: E402
import json                                                         # noqa: E402
import logging                                                      # noqa: E402
import math                                                         # noqa: E402
import re                                                           # noqa: E402
import shutil                                                       # noqa: E402
import sys                                                          # noqa: E402
import time                                                         # noqa: E402
import traceback                                                    # noqa: E402
import warnings                                                     # noqa: E402
from pathlib import Path                                            # noqa: E402

import numpy as np                                                  # noqa: E402

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import qpu_circuit as Q                                             # noqa: E402
import qpu_snapshot as S                                            # noqa: E402

ROOT = Q.ROOT
PLAN = "docs/03_protocols/06_audit_response_plan_v18c.md section 3"
SCHEMA = "qpu-s41-run-v1"

# ---------------------------------------------------------------------------------- fixed by the plan
N_DEV, N_CAL, N_TEST = 500, 1500, 1000
N_INPUTS = N_DEV + N_CAL + N_TEST
SPLITS = (("dev", 0, N_DEV), ("cal", N_DEV, N_DEV + N_CAL), ("test", N_DEV + N_CAL, N_INPUTS))
SHOTS = 256
N_MAIN = 6
MAIN_ROWS = N_INPUTS // N_MAIN
PILOT_ROWS = 16
PLANNED_EXECUTIONS = {"pilot": 4_096, "main": 128_000}
MAX_EXECUTION_TIME = {"pilot": 30, "main": 150}
SUBMISSION_SEED = (41, 0)
PILOT_SEED = (41, 2)
CAP_SECONDS = 400.0
FIRST_MAIN_MIN_REMAINING = 500.0
NEXT_MAIN_MARGIN = 60.0
J_READ_MIN = 4
MAX_PILOTS = 2
MAX_RESUBMISSIONS = 2
MAX_VOID = 2                 # intents declared by the chair as "no job created" (safety limit, not a plan rule)
SETTLE_POLL_SECONDS = 60
SETTLE_WINDOW_SECONDS = 600
STATUS_POLL_SECONDS = 30
QUEUE_NOTICE_HOURS = 24
PILOT_MIN_CORRELATION = 0.5
TOL_INPUTS = 1e-9            # transpiled circuit Statevector vs dump p_exact for every input
REFERENCE_NAME = "cc_sb_ts_seed0.npz"
SIM_NAME = "cc_sb_ts_dn1_s41_seed0.npz"
SIM_TAG = "sb_ts_dn1_s41"
DUMP_KEYS_ALLOWED = ("weights", "scales", "seed", "p_exact_dev", "p_exact_cal", "p_exact_test")
FINAL_STATES = ("DONE", "ERROR", "CANCELLED")
MAX_EXEC_REASON_CODE = 1305
RUN_DIR_RE = re.compile(r"^s41_[a-z0-9_]+_\d{8}$")

# ---------------------------------------------------------------------------------- environment (defaults defined once)
MIRROR_ENV = "QS_MIRROR_ROOT"
MIRROR_DEFAULT = "D:/AIMLAB"
WORKSPACE_ENV = "QS_WORKSPACE_ROOT"

EXIT_OK, EXIT_STOP, EXIT_WAITING, EXIT_UNSETTLED, EXIT_RECONCILE = 0, 2, 3, 4, 5


class Refusal(Exception):
    """A refusal or a rule stop; the message is printed (redacted) and the code is the exit code."""

    def __init__(self, message: str, code: int = EXIT_STOP):
        super().__init__(message)
        self.code = code


class NetworkError(Refusal):
    pass


# ----------------------------------------------------------------------------------
# small helpers
# ----------------------------------------------------------------------------------
def utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


def parse_utc(text):
    if not text:
        return None
    try:
        t = _dt.datetime.fromisoformat(str(text).replace("Z", "+00:00"))
    except ValueError:
        return None
    return t if t.tzinfo else t.replace(tzinfo=_dt.timezone.utc)


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(path) -> str:
    return Q.sha256_file(path)


def write_json_x(path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(obj, indent=2, ensure_ascii=True, allow_nan=False) + "\n"
    with open(path, "x", encoding="utf-8", newline="\n") as f:
        f.write(text)


def write_json_atomic(path, obj) -> None:
    """Exclusive create through a temporary name and a rename (the record appears complete or not at all)."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    write_json_x(tmp, obj)
    rename_exclusive(tmp, path)


def rename_exclusive(src, dst) -> None:
    src, dst = Path(src), Path(dst)
    if dst.exists():
        raise FileExistsError(f"{dst.name} exists (records are never overwritten)")
    os.rename(src, dst)                     # Windows refuses an existing destination as well


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _num(v):
    """A finite non-negative number as float, else None (bool is not a number here)."""
    if isinstance(v, bool) or not isinstance(v, (int, float, np.integer, np.floating)):
        return None
    f = float(v)
    return f if math.isfinite(f) and f >= 0 else None


def rel_to_root(path) -> str:
    p = Path(path).resolve()
    try:
        return p.relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return str(p)


def resolve_recorded(text) -> Path:
    p = Path(text)
    return p if p.is_absolute() else ROOT / p


def code_hashes() -> dict:
    out = {"qpu_s41_run.py": sha256_file(Path(__file__)), "qpu_circuit.py": sha256_file(HERE / "qpu_circuit.py"),
           "qpu_snapshot.py": sha256_file(HERE / "qpu_snapshot.py")}
    sp = HERE / "run_spambase.py"
    if sp.exists():
        out["run_spambase.py"] = sha256_file(sp)
    return out


# ----------------------------------------------------------------------------------
# redaction and whitelisted records
# ----------------------------------------------------------------------------------
_CRN_ENCODED = re.compile(r"crn%3[aA][^\s'\",)\]}&]+")


def sanitize(text, secrets=()) -> str:
    """qpu_snapshot.sanitize plus URL-encoded CRNs (crn%3A...) as they appear in the client's usage warning URL."""
    return _CRN_ENCODED.sub("crn%3A***", S.sanitize(text, secrets))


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


def install_log_redaction(secrets) -> logging.Handler:
    lg = logging.getLogger("qiskit_ibm_runtime")
    h = logging.StreamHandler(sys.stderr)
    h.setLevel(logging.WARNING)
    h.addFilter(_RedactFilter(secrets))
    h.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))
    lg.addHandler(h)
    lg.setLevel(logging.WARNING)
    lg.propagate = False
    return h


_SAFE_KEY = re.compile(r"^[A-Za-z][A-Za-z0-9_]{0,63}$")
_BLOCKED_TOKENS = {"id", "ids", "crn", "instance", "account", "token", "user", "userid", "email", "name", "hub",
                   "group", "project", "key", "secret", "url", "caller", "tag", "tags", "owner", "plan"}
_BLOCKED_PARTS = ("crn", "token", "account", "instance", "secret", "email", "apikey", "api_key")
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}([T ]\d{2}:\d{2}(:\d{2}(\.\d+)?)?(Z|[+-]\d{2}:?\d{2})?)?$")
_WORD_RE = re.compile(r"^[A-Za-z][A-Za-z_ ]{0,31}$")
_STRING_KEYS = ("status", "unit")


def key_allowed(key) -> bool:
    if not isinstance(key, str) or not _SAFE_KEY.match(key):
        return False
    k = key.lower()
    return not (set(k.split("_")) & _BLOCKED_TOKENS) and not any(p in k for p in _BLOCKED_PARTS)


def safe_tree(obj, key=None, depth=0):
    """Numbers, booleans, dates and short status words under allowed keys; everything else becomes its type only."""
    if depth > 6:
        return {"_type": type(obj).__name__}
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, (int, float, np.integer, np.floating)):
        f = float(obj)
        return (int(obj) if isinstance(obj, (int, np.integer)) else f) if math.isfinite(f) else {"_type": "nonfinite"}
    if isinstance(obj, (_dt.datetime, _dt.date)):
        return obj.isoformat()
    if isinstance(obj, str):
        if _DATE_RE.match(obj):
            return obj
        if key in _STRING_KEYS and _WORD_RE.match(obj):
            return obj
        return {"_type": "str", "_len": len(obj)}
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if key_allowed(k):
                out[k] = safe_tree(v, k, depth + 1)
            elif isinstance(k, str) and _SAFE_KEY.match(k):
                out[k] = {"_withheld": type(v).__name__}
        return out
    if isinstance(obj, (list, tuple)):
        return [safe_tree(v, key, depth + 1) for v in list(obj)[:64]]
    return {"_type": type(obj).__name__}


def shape_of(obj, depth=0):
    """Key names (when they look like field names) and value types, without values."""
    if depth > 6:
        return type(obj).__name__
    if isinstance(obj, dict):
        return {k: shape_of(v, depth + 1) for k, v in obj.items() if isinstance(k, str) and _SAFE_KEY.match(k)}
    if isinstance(obj, (list, tuple)):
        return [shape_of(obj[0], depth + 1)] if obj else []
    return type(obj).__name__


def instance_usage_record(raw) -> dict:
    """Whitelisted view of service.usage(); remaining = limit - consumed computed here (missing values stay missing)."""
    if not isinstance(raw, dict):
        return {"valid": False, "type": type(raw).__name__}
    consumed = _num(raw.get("usage_consumed_seconds"))
    limit_key = "usage_limit_seconds" if raw.get("usage_limit_seconds") is not None else "usage_allocation_seconds"
    limit = _num(raw.get(limit_key))
    reached = raw.get("usage_limit_reached")
    return {"valid": consumed is not None and limit is not None,
            "consumed_seconds": consumed, "limit_seconds": limit, "limit_key": limit_key,
            "remaining_seconds": None if consumed is None or limit is None else limit - consumed,
            "client_remaining_seconds": _num(raw.get("usage_remaining_seconds")),
            "limit_reached": reached if isinstance(reached, bool) else None,
            "fields": safe_tree(raw), "shape": shape_of(raw)}


def forbidden_words() -> tuple:
    """Strings that must not reach the server: dataset, tags, project, workspace and the local user name."""
    words = ["spambase", "sb_ts", SIM_TAG, "quantumselective", "aimlab"]
    cands = [os.environ.get("USERNAME"), os.environ.get("USER"), Path.home().name]
    try:
        cands.append(getpass.getuser())
    except Exception:                                              # noqa: BLE001
        pass
    for u in cands:
        if u and len(u) >= 3:
            words.append(u.lower())
    return tuple(dict.fromkeys(words))


def identifying_hits(blob) -> list:
    text = (blob.decode("latin-1") if isinstance(blob, (bytes, bytearray)) else str(blob)).lower()
    return [w for w in forbidden_words() if w in text]


# ----------------------------------------------------------------------------------
# dumps, inputs, permutations
# ----------------------------------------------------------------------------------
def load_dump_fields(path, keys) -> dict:
    """The only way this script opens a dump: whitelisted keys only, labels (y_*) are never accessed."""
    keys = tuple(keys)
    bad = [k for k in keys if k not in DUMP_KEYS_ALLOWED]
    if bad:
        raise ValueError(f"keys {bad} are not on the whitelist {DUMP_KEYS_ALLOWED}")
    with np.load(path, allow_pickle=False) as z:
        missing = [k for k in keys if k not in z.files]
        if missing:
            raise Refusal(f"STOP: dump {Path(path).name} lacks {missing}")
        return {k: np.array(z[k]) for k in keys}


def rebuild_inputs(seed: int) -> dict:
    """x arrays of the Spambase split of the main model (run_spambase.build_split_sb(seed, 8)); labels are not returned."""
    from run_spambase import build_split_sb
    sp = build_split_sb(int(seed), Q.N_QUBITS)
    return {s: np.asarray(getattr(sp, f"x_{s}"), dtype=np.float64) for s, _a, _b in SPLITS}


def submission_slots() -> list:
    perm = np.random.default_rng(list(SUBMISSION_SEED)).permutation(N_INPUTS)
    return [perm[j * MAIN_ROWS:(j + 1) * MAIN_ROWS].astype(np.int64) for j in range(N_MAIN)]


def pilot_inputs() -> np.ndarray:
    return np.random.default_rng(list(PILOT_SEED)).choice(N_DEV, PILOT_ROWS, replace=False).astype(np.int64)


def split_counts(ids) -> dict:
    ids = np.asarray(ids)
    return {s: int(((ids >= a) & (ids < b)).sum()) for s, a, b in SPLITS}


# ----------------------------------------------------------------------------------
# Sampler options and payload
# ----------------------------------------------------------------------------------
def configure_options(options, max_execution_time: int) -> None:
    """Plan section 3: the only fields set; rep_delay is left unset."""
    options.default_shots = SHOTS
    options.twirling.enable_gates = False
    options.twirling.enable_measure = False
    options.dynamical_decoupling.enable = False
    options.execution.init_qubits = True
    options.max_execution_time = int(max_execution_time)
    options.environment.job_tags = []
    options.environment.private = False


def options_dict(options) -> dict:
    return json.loads(json.dumps(options.model_dump(mode="json"), allow_nan=False))


def check_options(d: dict, max_execution_time: int) -> list:
    want = {("default_shots",): SHOTS, ("twirling", "enable_gates"): False, ("twirling", "enable_measure"): False,
            ("dynamical_decoupling", "enable"): False, ("execution", "init_qubits"): True,
            ("execution", "rep_delay"): None, ("execution", "scheduler_timing"): False,
            ("execution", "meas_type"): "classified", ("max_execution_time",): int(max_execution_time),
            ("environment", "job_tags"): [], ("environment", "private"): False,
            ("environment", "max_execution_time"): None}
    fails = []
    for path, v in want.items():
        cur = d
        for p in path:
            cur = cur.get(p, "<missing>") if isinstance(cur, dict) else "<missing>"
        if cur != v:
            fails.append(f"{'.'.join(path)} = {cur!r}, expected {v!r}")
    if d.get("experimental"):
        fails.append("experimental options are set")
    return fails


def new_sampler_options():
    from qiskit_ibm_runtime.options_models.sampler import SamplerOptions
    return SamplerOptions()


def payload_preview(circuit, angles, options) -> dict:
    """Offline: the job parameters the installed client would send (prepare + the v2.0 encoder), decoded back."""
    from qiskit_ibm_runtime.executor import Executor
    from qiskit_ibm_runtime.executor_sampler.prepare import prepare
    from qiskit_ibm_runtime.quantum_program.params_converters import QUANTUM_PROGRAM_PARAMS_CONVERTERS
    program, eopts = prepare([(circuit, np.asarray(angles), SHOTS)], options, None, add_tags=False, backend=None)
    program._semantic_role = "sampler_v2"
    conv = QUANTUM_PROGRAM_PARAMS_CONVERTERS[Executor._SCHEMA_VERSION]
    params = conv.encoder(program, eopts).model_dump(mode="json")
    decoded = decode_params(params)
    return {"schema_version": Executor._SCHEMA_VERSION, "text": json.dumps(params), "executor_options":
            eopts.model_dump(mode="json"), **decoded}


def decode_params(params: dict) -> dict:
    from qiskit_ibm_runtime.quantum_program.params_converters import QUANTUM_PROGRAM_PARAMS_CONVERTERS
    conv = QUANTUM_PROGRAM_PARAMS_CONVERTERS[params["schema_version"]]
    program, _opts = conv.decoder(conv.model.model_validate(params))
    if len(program.items) != 1:
        raise AssertionError(f"expected one program item, found {len(program.items)}")
    item = program.items[0]
    return {"circuit": item.circuit, "arguments": np.asarray(item.circuit_arguments, dtype=np.float64),
            "shots": int(program.shots)}


def check_payload(preview: dict, rows: np.ndarray, q8, coupling, measured: int) -> dict:
    hits = identifying_hits(preview["text"])
    emb = Q.assert_embedding(preview["circuit"], q8, coupling)
    args_equal = bool(preview["arguments"].shape == rows.shape and np.array_equal(preview["arguments"], rows))
    out = {"identifying_hits": len(hits), "decoded_used_qubits": emb["used_qubits"],
           "decoded_measured_physical": emb["measured_physical"], "decoded_arguments_equal_rows": args_equal,
           "decoded_shots": preview["shots"], "payload_sha256": sha256_bytes(preview["text"].encode())}
    if hits or not args_equal or preview["shots"] != SHOTS or emb["measured_physical"] != measured \
            or emb["used_qubits"] != sorted(q8):
        raise Refusal(f"STOP: payload preview differs from the plan: {out}")
    return out


# ----------------------------------------------------------------------------------
# circuit (QPY)
# ----------------------------------------------------------------------------------
def qpy_bytes(circuit) -> bytes:
    from qiskit import qpy
    buf = io.BytesIO()
    qpy.dump(circuit, buf)
    return buf.getvalue()


def load_circuit(path, expected_sha: str):
    """The stored QPY, checked by hash and by a byte-identical re-serialisation of the loaded circuit."""
    from qiskit import qpy
    raw = Path(path).read_bytes()
    if sha256_bytes(raw) != expected_sha:
        raise Refusal(f"STOP: {Path(path).name} does not match its recorded SHA-256")
    circs = qpy.load(io.BytesIO(raw))
    if len(circs) != 1:
        raise Refusal(f"STOP: {Path(path).name} holds {len(circs)} circuits")
    if qpy_bytes(circs[0]) != raw:
        raise Refusal("STOP: the loaded circuit does not serialise back to the stored QPY bytes")
    return circs[0], raw


def circuit_summary(full) -> dict:
    cz = sorted({tuple(sorted(full.find_bit(q).index for q in inst.qubits))
                 for inst in full.data if inst.operation.name == "cz"})
    return {"name": full.name, "num_qubits": int(full.num_qubits), "qregs": [r.name for r in full.qregs],
            "cregs": [r.name for r in full.cregs], "metadata": dict(full.metadata or {}),
            "parameters": [p.name for p in full.parameters], "counts": Q.gate_counts(full),
            "cz_pairs": [list(p) for p in cz]}


# ----------------------------------------------------------------------------------
# prepare
# ----------------------------------------------------------------------------------
def _check_placement(pl: dict, snap_sha: str) -> dict:
    if pl.get("schema") != Q.SCHEMA_PLACEMENT:
        raise Refusal("STOP: the placement file is not a qpu_circuit.py placement")
    rule = pl.get("rule", {})
    if rule.get("optimization_level") != Q.OPT_LEVEL or rule.get("readout_rule") != Q.PLAN_READOUT_RULE:
        raise Refusal("STOP: placement optimization level or readout rule differs from the plan")
    ref = pl.get("reference_model", {})
    if (ref.get("tag"), ref.get("seed")) != (Q.PLAN_REFERENCE_TAG, Q.PLAN_REFERENCE_SEED):
        raise Refusal("STOP: placement reference model must be sb_ts seed 0")
    if pl.get("snapshot", {}).get("sha256") != snap_sha:
        raise Refusal("STOP: the placement was not made from this snapshot (SHA-256 differs)")
    return pl["selected"]


def _check_side_records(gate: dict, sim: dict, ref_sha: str, snap_sha: str, pl_sha: str, sel: dict) -> dict:
    if gate.get("passed") is not True:
        raise Refusal("STOP: the gate report did not pass (plan: no pilot and no main run)")
    ins = gate.get("inputs_sha256", {})
    if ins.get(REFERENCE_NAME) != ref_sha:
        raise Refusal("STOP: the gate report was made from another main dump")
    if sim.get("schema") != "device-noise-dump-v1" or sim.get("tag") != SIM_TAG or sim.get("k") != 1 \
            or int(sim.get("seed", -1)) != 0:
        raise Refusal(f"STOP: the simulation record is not {SIM_TAG} seed 0 k 1")
    if ins.get(SIM_NAME) != sim.get("output_dump", {}).get("sha256"):
        raise Refusal("STOP: the gate report was made from another S41 simulation dump")
    if sim.get("source_dump", {}).get("sha256") != ref_sha:
        raise Refusal("STOP: the S41 simulation dump was made from another main dump")
    sp = sim.get("placement", {})
    if sim.get("snapshot", {}).get("sha256") != snap_sha or sp.get("sha256") != pl_sha \
            or sp.get("reading") != "reference" or sp.get("device") != sel["device"]:
        raise Refusal("STOP: the S41 simulation dump was not made from this snapshot and placement")
    if sim.get("transpiled", {}).get("structure_sha256") != sel["structure_sha256"]:
        raise Refusal("STOP: the S41 simulation used another transpiled structure")
    d0 = (gate.get("analyses", {}).get("D0") or {}).get("primary") or {}
    b256 = (d0.get("by_budget") or {}).get("256") or {}
    return {"margin_retention": gate.get("margin_retention"), "d0_primary_b256_test_coverage": b256.get("test_coverage")}


def prepare_run(snapshot, placement, gate_report, sim_record, reference, qpu_dir=None, run_dir=None,
                revise_decision=None, input_builder=None) -> Path:
    """Offline. Writes <run>/prep/r<k>/ (exclusive) and returns the run directory."""
    input_builder = input_builder or rebuild_inputs
    snapshot, placement, gate_report = Path(snapshot), Path(placement), Path(gate_report)
    sim_record, reference = Path(sim_record), Path(reference)
    if reference.name != REFERENCE_NAME:
        raise Refusal(f"STOP: the reference dump must be {REFERENCE_NAME}")
    snap_sha, pl_sha, ref_sha = sha256_file(snapshot), sha256_file(placement), sha256_file(reference)
    snap = Q.load_snapshot(snapshot)
    pl = read_json(placement)
    sel = _check_placement(pl, snap_sha)
    gate_vals = _check_side_records(read_json(gate_report), read_json(sim_record), ref_sha, snap_sha, pl_sha, sel)
    recs = [r for r in snap["backends"] if r.get("name") == sel["device"]]
    if len(recs) != 1:
        raise Refusal(f"STOP: device {sel['device']} not (uniquely) in the snapshot")
    fake = not str(snap.get("source", "")).startswith(S.CHANNEL)

    if revise_decision is None:
        qpu_dir = Path(qpu_dir) if qpu_dir is not None else Q.RESULTS / "qpu"
        existing = sorted(p.name for p in qpu_dir.glob("s41_*") if p.is_dir() and RUN_DIR_RE.match(p.name)) \
            if qpu_dir.exists() else []
        if existing:
            raise Refusal(f"REFUSED: an S41 run directory exists already ({existing}); the plan has one run")
        run_dir = qpu_dir / f"s41_{sel['device']}_{_dt.datetime.now(_dt.timezone.utc).strftime('%Y%m%d')}"
        revision = 1
        if run_dir.exists():
            raise Refusal(f"REFUSED: {run_dir} exists")
    else:
        run_dir = Path(run_dir)
        revision = _check_revision_allowed(run_dir, snap_sha, sel["device"])
    if fake:
        res = (ROOT / "results").resolve()
        if run_dir.resolve() == res or res in run_dir.resolve().parents:
            raise Refusal("REFUSED: a run prepared from a fake-device snapshot is never written under results/")

    view = Q.device_view(recs[0])
    dump = load_dump_fields(reference, DUMP_KEYS_ALLOWED)
    if int(dump["seed"]) != 0:
        raise Refusal("STOP: the reference dump is not seed 0")
    w, s = dump["weights"].astype(np.float64), dump["scales"].astype(np.float64)
    rule = pl["rule"]["readout_rule"]
    q8, tseed = [int(q) for q in sel["q8"]], int(sel["transpile_seed"])
    _, adj, _ = Q.usable_graph(view, rule)
    t8 = Q.transpile_on(Q.reduced_circuit(w), Q.reduced_coupling_map(view, q8, adj), tseed)
    Q.check_parameter_order(t8)
    if Q.structure_sha256(t8) != sel["structure_sha256"]:
        raise Refusal("STOP: the reference model does not reproduce the placement's transpiled structure")
    full = Q.embed_for_device(t8, view.num_qubits, q8, view.coupling)
    emb = Q.assert_embedding(full, q8, view.coupling)
    if emb["measured_physical"] != int(sel["measured_physical"]) or emb["used_qubits"] != sorted(q8):
        raise Refusal("STOP: the embedded circuit does not use the placement's qubits")

    X = input_builder(0)
    blocks, max_dev = [], 0.0
    for sp, a, b in SPLITS:
        if X[sp].shape != (b - a, Q.N_QUBITS):
            raise Refusal(f"STOP: rebuilt {sp} split has shape {X[sp].shape}, expected {(b - a, Q.N_QUBITS)}")
        ang = Q.input_angles(X[sp], s)
        p = dump[f"p_exact_{sp}"]
        if p.shape != (b - a, 2):
            raise Refusal(f"STOP: dump p_exact_{sp} has shape {p.shape}")
        dv = float(np.abs(Q.statevector_p1(t8, ang) - p[:, 1]).max())
        max_dev = max(max_dev, dv)
        blocks.append(ang)
    if max_dev > TOL_INPUTS:
        raise Refusal(f"STOP: rebuilt inputs on the transpiled circuit differ from the dump by {max_dev:.3e}")
    A = np.ascontiguousarray(np.concatenate(blocks, axis=0), dtype=np.float64)
    if A.shape != (N_INPUTS, Q.N_ANGLES) or not np.isfinite(A).all():
        raise Refusal(f"STOP: canonical angle array has shape {A.shape} or non-finite values")

    raw = qpy_bytes(full)
    hits = identifying_hits(raw)
    if hits:
        raise Refusal(f"STOP: the circuit QPY contains {len(hits)} identifying string(s)")
    slots, pil = submission_slots(), pilot_inputs()
    opts = {}
    previews = {}
    for kind, rows in (("pilot", A[pil]), ("main", A[slots[0]])):
        o = new_sampler_options()
        configure_options(o, MAX_EXECUTION_TIME[kind])
        d = options_dict(o)
        fails = check_options(d, MAX_EXECUTION_TIME[kind])
        if fails or identifying_hits(json.dumps(d)):
            raise Refusal(f"STOP: {kind} options differ from the plan: {fails}")
        opts[kind] = d
        if rows.shape[0] * SHOTS != PLANNED_EXECUTIONS[kind]:
            raise Refusal(f"STOP: {kind} rows x shots differs from the planned executions")
        previews[kind] = check_payload(payload_preview(full, rows, o), rows, q8, view.coupling, emb["measured_physical"])

    run_dir.mkdir(parents=True, exist_ok=True)
    pdir = run_dir / "prep" / f"r{revision}"
    pdir.mkdir(parents=True, exist_ok=False)
    with open(pdir / "circuit.qpy", "xb") as f:
        f.write(raw)
    loaded, _ = load_circuit(pdir / "circuit.qpy", sha256_bytes(raw))
    emb2 = Q.assert_embedding(loaded, q8, view.coupling)
    if emb2 != emb or circuit_summary(loaded) != circuit_summary(full):
        raise Refusal("STOP: the circuit read back from QPY differs from the prepared circuit")
    with open(pdir / "angles.npy", "xb") as f:
        np.save(f, A)
    for kind in ("pilot", "main"):
        write_json_x(pdir / f"options_{kind}.json", opts[kind])
    cs = circuit_summary(full)
    if cs["name"] != Q.CIRCUIT_NAME or cs["qregs"] != ["q"] or cs["cregs"] != ["c"] or cs["metadata"] \
            or cs["parameters"] != [f"t[{j}]" for j in range(Q.N_ANGLES)]:
        raise Refusal(f"STOP: circuit names differ from the plan: {cs}")
    rec = {
        "schema": SCHEMA, "plan": PLAN, "revision": revision, "created_utc": utc_now(),
        "decision": revise_decision,
        "device": sel["device"], "num_qubits": int(view.num_qubits), "q8": q8, "transpile_seed": tseed,
        "measured_physical": int(emb["measured_physical"]), "used_qubits": emb["used_qubits"],
        "coupling_q8": sorted([int(x), int(y)] for x, y in view.coupling if x in q8 and y in q8),
        "structure_sha256": sel["structure_sha256"],
        "circuit": {"file": "circuit.qpy", "sha256": sha256_bytes(raw), "bytes": len(raw), "depth": int(full.depth()),
                    **cs},
        "angles": {"file": "angles.npy", "sha256": sha256_file(pdir / "angles.npy"), "shape": list(A.shape),
                   "dtype": "float64", "order": "dev 0..499, cal 500..1999, test 2000..2999 (dump order)"},
        "input_check": {"max_abs_transpiled_statevector_vs_dump": max_dev, "tolerance": TOL_INPUTS,
                        "n_inputs": N_INPUTS},
        "submission": {"seed": list(SUBMISSION_SEED), "rows_per_job": MAIN_ROWS,
                       "slots": [sl.tolist() for sl in slots]},
        "pilot": {"seed": list(PILOT_SEED), "input_ids": pil.tolist(), "rows": PILOT_ROWS},
        "planned_executions": PLANNED_EXECUTIONS, "shots": SHOTS,
        "options": {k: {"file": f"options_{k}.json", "sha256": sha256_file(pdir / f"options_{k}.json"),
                        "max_execution_time": MAX_EXECUTION_TIME[k]} for k in ("pilot", "main")},
        "payload_preview": previews,
        "identifying_scan": {"n_words": len(forbidden_words()), "qpy_hits": 0, "options_hits": 0},
        "snapshot": {"file": snapshot.name, "path": rel_to_root(snapshot), "sha256": snap_sha,
                     "query_time_utc": snap.get("query_time_utc"), "source": snap.get("source"),
                     "fake_device": fake, "calibration_id": view.calibration_id,
                     "properties_last_update": view.properties_last_update,
                     "default_rep_delay": recs[0].get("default_rep_delay"),
                     "default_rep_delay_found": recs[0].get("default_rep_delay_found")},
        "placement": {"file": placement.name, "path": rel_to_root(placement), "sha256": pl_sha,
                      "score": sel.get("score"), "pending_jobs": sel.get("pending_jobs")},
        "gate_report": {"file": gate_report.name, "path": rel_to_root(gate_report),
                        "sha256": sha256_file(gate_report), "passed": True, **gate_vals},
        "sim_record": {"file": sim_record.name, "path": rel_to_root(sim_record), "sha256": sha256_file(sim_record)},
        "reference": {"file": reference.name, "path": rel_to_root(reference), "sha256": ref_sha,
                      "keys_read": list(DUMP_KEYS_ALLOWED)},
        "code": code_hashes(), "versions": Q._versions(),
    }
    write_json_x(pdir / "prepare.json", rec)
    write_sha_list(pdir, pdir / "SHA256SUMS.txt")
    return run_dir


def _check_revision_allowed(run_dir: Path, snap_sha: str, device: str) -> int:
    revs = prepare_revisions(run_dir)
    if not revs:
        raise Refusal("REFUSED: --revise needs an existing run directory")
    first = read_json(run_dir / "prep" / "r1" / "prepare.json")
    if first["snapshot"]["sha256"] != snap_sha or first["device"] != device:
        raise Refusal("REFUSED: a revision keeps the snapshot and device of the first pilot (plan rule 1)")
    if (run_dir / "run_end.json").exists():
        raise Refusal("REFUSED: the run has ended")
    atts = load_attempts(run_dir)
    real = [a for a in atts if a["class"] not in ("pre_intent", "void")]
    if any(a["kind"] == "main" for a in real):
        raise Refusal("REFUSED: main jobs exist; the circuit is fixed until the end")
    pil = [a for a in real if a["kind"] == "pilot"]
    if len(pil) != 1 or pil[0]["class"] != "done" or (pil[0]["pilot_report"] or {}).get("verdict") != "STOP":
        raise Refusal("REFUSED: a revision is allowed only after exactly one completed pilot with a STOP report")
    if len(revs) != 1:
        raise Refusal("REFUSED: at most one revision")
    return 2


def prepare_revisions(run_dir) -> list:
    d = Path(run_dir) / "prep"
    if not d.exists():
        return []
    return sorted(int(p.name[1:]) for p in d.iterdir() if re.fullmatch(r"r\d+", p.name)
                  and (p / "prepare.json").exists())


def load_prepare(run_dir, revision=None) -> tuple:
    revs = prepare_revisions(run_dir)
    if not revs:
        raise Refusal(f"REFUSED: {run_dir} has no prepare record")
    r = revs[-1] if revision is None else int(revision)
    pdir = Path(run_dir) / "prep" / f"r{r}"
    rec = read_json(pdir / "prepare.json")
    if rec.get("schema") != SCHEMA or rec.get("revision") != r:
        raise Refusal("STOP: the prepare record is not of this script")
    slots = submission_slots()
    if rec["submission"]["slots"] != [sl.tolist() for sl in slots] or rec["pilot"]["input_ids"] != \
            pilot_inputs().tolist():
        raise Refusal("STOP: the recorded permutation or pilot inputs differ from the plan's generators")
    return rec, pdir


def write_sha_list(base: Path, out: Path) -> None:
    lines = []
    for p in sorted(base.rglob("*")):
        if p.is_file() and p != out and not p.name.endswith((".tmp", ".part")) and p.name != "LOCK":
            lines.append(f"{sha256_file(p)}  {p.relative_to(base).as_posix()}")
    with open(out, "x", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")


# ----------------------------------------------------------------------------------
# attempts on disk
# ----------------------------------------------------------------------------------
ATTEMPT_RE = re.compile(r"^a(\d{2})_(pilot|main)(?:_s([1-6]))?$")


def attempts_dir(run_dir) -> Path:
    return Path(run_dir) / "attempts"


def read_attempt(d: Path) -> dict:
    m = ATTEMPT_RE.match(d.name)
    a = {"n": int(m.group(1)), "dir": d, "kind": m.group(2), "slot": int(m.group(3)) if m.group(3) else None,
         "intent": None, "resubmission_of": None, "job_id": None, "void": None, "submit_error": None,
         "final": None, "result": None, "charge": None, "charge_invalid": None, "n_charge_obs": 0,
         "pilot_report": None}
    if (d / "intent.json").exists():
        a["intent"] = read_json(d / "intent.json")
        a["resubmission_of"] = a["intent"].get("resubmission_of")
    if (d / "job.json").exists():
        a["job_id"] = read_json(d / "job.json").get("job_id")
    for key, name in (("void", "void.json"), ("submit_error", "submit_error.json"), ("final", "final.json"),
                      ("result", "result.json"), ("charge", "charge.json"), ("charge_invalid", "charge_invalid.json"),
                      ("pilot_report", "pilot_report.json")):
        if (d / name).exists():
            a[key] = read_json(d / name)
    a["n_charge_obs"] = len(list(d.glob("charge_obs_*.json")))
    a["class"] = classify_attempt(a)
    return a


def load_attempts(run_dir) -> list:
    d = attempts_dir(run_dir)
    if not d.exists():
        return []
    out = [read_attempt(p) for p in sorted(d.iterdir()) if p.is_dir() and ATTEMPT_RE.match(p.name)]
    ns = [a["n"] for a in out]
    if ns != sorted(set(ns)):
        raise Refusal("STOP: attempt numbers are not unique")
    return out


def classify_attempt(a: dict) -> str:
    """pre_intent, void, unresolved, outstanding, result_pending, bad_result, unsettled, charge_invalid,
    report_pending, done, failed."""
    if a["intent"] is None:
        return "pre_intent"
    if a["void"] is not None:
        return "void"
    if not a["job_id"]:
        return "unresolved"
    if a["final"] is None:
        return "outstanding"
    status = a["final"].get("status")
    if status not in FINAL_STATES:
        return "outstanding"
    if status == "DONE" and a["result"] is None:
        return "result_pending"
    if a["charge_invalid"] is not None:
        return "charge_invalid"
    if a["charge"] is None:
        return "unsettled"
    if status == "DONE":
        if a["kind"] == "pilot":
            # a pilot with an unexpected layout gets a STOP report (check 3), which allows the fix of rule 1
            return "report_pending" if a["pilot_report"] is None else "done"
        return "done" if a["result"].get("shape_ok") else "bad_result"
    return "failed"


# ----------------------------------------------------------------------------------
# budget rules (pure)
# ----------------------------------------------------------------------------------
def _nonpending(o: dict) -> bool:
    st = o.get("usage_status")
    return isinstance(st, str) and st.lower() != "pending"


def settle_charge(observations: list, consumed_before) -> dict:
    """Rule 2: settled at the first pair of consecutive readings whose metrics usage status is not pending in both, whose
    job.usage() seconds are equal finite non-negative numbers and whose instance consumption is equal too. The charge is
    the larger of the job usage and the instance consumption difference since the reading before submission. Anything
    missing or odd leaves the charge unsettled (never zero); a negative difference is invalid."""
    for i in range(1, len(observations)):
        p, c = observations[i - 1], observations[i]
        if not (_nonpending(p) and _nonpending(c)):
            continue
        a, b = _num(p.get("job_usage_seconds")), _num(c.get("job_usage_seconds"))
        if a is None or b is None or a != b:
            continue
        ia, ib = p.get("instance_consumed_seconds"), c.get("instance_consumed_seconds")
        ia, ib = _num(ia), _num(ib)
        if ia is None or ib is None or ia != ib:
            continue
        before = _num(consumed_before)
        if before is None:
            return {"settled": False, "invalid": True, "reason": "instance consumption before submission unknown"}
        delta = ib - before
        if delta < 0:
            return {"settled": False, "invalid": True, "reason": f"instance consumption decreased by {-delta}"}
        return {"settled": True, "invalid": False, "index": i, "job_usage_seconds": b, "instance_delta_seconds": delta,
                "charged_seconds": max(b, delta), "job_usage_ru": c.get("job_usage_ru"),
                "usage_status": c.get("usage_status")}
    return {"settled": False, "invalid": False, "reason": "no two consecutive equal non-pending readings"}


def _stop(reason: str, **kw) -> dict:
    return {"action": "stop", "reason": reason, **kw}


def next_step(attempts: list, run_ended: bool) -> dict:
    """Rules 1, 4 and 5 and the order of jobs, from the recorded attempts only (no measured bits)."""
    if run_ended:
        return {"action": "ended", "reason": "run_end.json exists"}
    live = [a for a in attempts if a["class"] != "pre_intent"]
    for a in live:
        if a["class"] == "unresolved":
            return {"action": "reconcile", "attempt": a["n"],
                    "reason": f"attempt {a['n']} has an intent without job id"}
    for a in live:
        if a["class"] in ("outstanding", "result_pending", "unsettled", "report_pending"):
            return {"action": "collect", "attempt": a["n"], "reason": f"attempt {a['n']} is {a['class']}"}
    for a in live:
        if a["class"] == "bad_result":
            return _stop(f"attempt {a['n']}: the returned bit array differs from the planned shape")
        if a["class"] == "charge_invalid":
            return _stop(f"attempt {a['n']}: charge invalid ({a['charge_invalid'].get('reason')})")
    real = [a for a in live if a["class"] != "void"]
    if len([a for a in live if a["class"] == "void"]) > MAX_VOID:
        return _stop("more intents declared without job than allowed")
    pilots = [a for a in real if a["kind"] == "pilot"]
    mains = [a for a in real if a["kind"] == "main"]
    if len(pilots) > MAX_PILOTS:
        return _stop("more pilot jobs than the plan allows")
    resubs = [a for a in real if a["resubmission_of"] is not None]
    if len(resubs) > MAX_RESUBMISSIONS:
        return _stop("more resubmissions than the plan allows")
    resubmitted = {a["resubmission_of"] for a in resubs}
    for a in real:
        if a["class"] != "failed":
            continue
        st, ch = a["final"].get("status"), _num(a["charge"].get("charged_seconds"))
        if st == "CANCELLED":
            return _stop(f"attempt {a['n']}: job cancelled (never by this script); plan rule 4 has no resubmission")
        if a["final"].get("max_execution_time_cut"):
            return _stop(f"attempt {a['n']}: cut by max_execution_time (rule 4)")
        if ch is None or ch > 0:
            return _stop(f"attempt {a['n']}: failure with non-zero charge {ch} (rule 4)")
        if a["n"] in resubmitted:
            continue
        if len(resubs) >= MAX_RESUBMISSIONS:
            return _stop(f"attempt {a['n']}: failed with zero charge but the two resubmissions are used (rule 4)")
        if a["kind"] == "pilot" and len(pilots) >= MAX_PILOTS:
            return _stop(f"attempt {a['n']}: failed pilot with zero charge but two pilots are used (rule 1)")
        return {"action": a["kind"], "slot": a["slot"], "resubmission_of": a["n"],
                "reason": f"attempt {a['n']} failed with zero charge: same inputs again (rule 4)"}
    if not pilots:
        return {"action": "pilot", "slot": None, "resubmission_of": None, "reason": "first pilot"}
    passed = [p for p in pilots if p["class"] == "done" and (p["pilot_report"] or {}).get("verdict") == "PASS"]
    if not mains:
        last = pilots[-1]
        verdict = (last["pilot_report"] or {}).get("verdict")
        if last["class"] == "done" and verdict == "STOP":
            if len(pilots) >= MAX_PILOTS:
                return _stop("pilot STOP and both pilots are used (rule 1)")
            return {"action": "pilot", "slot": None, "resubmission_of": None, "after_stop": True,
                    "reason": "second pilot after a STOP (rule 1: only after a fixed implementation error)"}
        if not (last["class"] == "done" and verdict == "PASS"):
            return _stop(f"pilot attempt {last['n']} has no PASS report")
    elif not passed:
        return _stop("main attempts exist without a passed pilot")
    done = sorted(a["slot"] for a in mains if a["class"] == "done")
    if done != list(range(1, len(done) + 1)):
        return _stop(f"completed main slots {done} do not form the prefix of the permutation order")
    nxt = len(done) + 1
    if nxt > N_MAIN:
        return {"action": "finish", "reason": "all six main jobs completed"}
    return {"action": "main", "slot": nxt, "resubmission_of": None, "reason": f"main slot {nxt}"}


def _settled_charges(attempts: list) -> list:
    return [a for a in attempts if a["class"] in ("done", "failed") and a["charge"] is not None]


def cumulative(attempts: list, consumed_since_start) -> dict:
    total = sum(_num(a["charge"]["charged_seconds"]) or 0.0 for a in _settled_charges(attempts))
    since = _num(consumed_since_start)
    return {"sum_settled_seconds": total, "instance_since_start_seconds": since,
            "cumulative_seconds": None if since is None else max(total, since)}


def main_gate(attempts: list, remaining, consumed_since_start, cap: float = CAP_SECONDS) -> dict:
    """Rule 3 for the next main job. Missing values stop; nothing counts as zero."""
    rem = None if isinstance(remaining, bool) or not isinstance(remaining, (int, float)) else float(remaining)
    cum = cumulative(attempts, consumed_since_start)
    mains = [a for a in _settled_charges(attempts) if a["kind"] == "main"]
    m_charges = [_num(a["charge"]["charged_seconds"]) for a in mains]
    n_done = sum(1 for a in mains if a["class"] == "done")
    nums = {"remaining_seconds": rem, **cum, "max_main_charge_seconds": max(m_charges) if m_charges else None,
            "n_main_done": n_done, "cap_seconds": float(cap)}
    if rem is None or not math.isfinite(rem):
        return {"ok": False, "stop": True, "reason": "instance remaining seconds unknown", "numbers": nums}
    if cum["cumulative_seconds"] is None:
        return {"ok": False, "stop": True, "reason": "instance consumption since the first submission unknown",
                "numbers": nums}
    if any(c is None for c in m_charges):
        return {"ok": False, "stop": True, "reason": "a main job charge is not a number", "numbers": nums}
    m = max(m_charges) if m_charges else None
    if n_done == 0 and (m is None or m == 0):
        ok = rem >= FIRST_MAIN_MIN_REMAINING
        return {"ok": ok, "stop": not ok, "rule": "first main job: remaining >= 500 s",
                "reason": None if ok else f"instance remaining {rem} s < {FIRST_MAIN_MIN_REMAINING} s", "numbers": nums}
    if m is None or m <= 0:
        return {"ok": False, "stop": True, "reason": "a completed main job reported zero charge (no rule)",
                "numbers": nums}
    c = cum["cumulative_seconds"]
    if 1 <= n_done <= 3 and c + (J_READ_MIN - n_done) * m > cap:
        return {"ok": False, "stop": True, "rule": "J >= 4 unreachable",
                "reason": f"{c} + {J_READ_MIN - n_done} x {m} > {cap}: the fourth job cannot be submitted",
                "numbers": nums}
    if c + m > cap:
        return {"ok": False, "stop": True, "rule": "cumulative cap", "reason": f"{c} + {m} > {cap}", "numbers": nums}
    if rem < m + NEXT_MAIN_MARGIN:
        return {"ok": False, "stop": True, "rule": "instance remaining",
                "reason": f"remaining {rem} < {m} + {NEXT_MAIN_MARGIN}", "numbers": nums}
    return {"ok": True, "stop": False, "rule": "next main job", "reason": None, "numbers": nums}


def pilot_gate(attempts: list, remaining, consumed_since_start, cap: float = CAP_SECONDS) -> dict:
    """A pilot is submitted only if the first main job could still follow (remaining >= 500 s) and the pilot's time
    limit fits under the cap (conservative reading; the plan states no separate pilot rule)."""
    rem = None if isinstance(remaining, bool) or not isinstance(remaining, (int, float)) else float(remaining)
    cum = cumulative(attempts, consumed_since_start)
    nums = {"remaining_seconds": rem, **cum, "cap_seconds": float(cap)}
    if rem is None or not math.isfinite(rem) or cum["cumulative_seconds"] is None:
        return {"ok": False, "stop": True, "reason": "instance usage unknown", "numbers": nums}
    if rem < FIRST_MAIN_MIN_REMAINING:
        return {"ok": False, "stop": True, "reason": f"remaining {rem} s < {FIRST_MAIN_MIN_REMAINING} s",
                "numbers": nums}
    if cum["cumulative_seconds"] + MAX_EXECUTION_TIME["pilot"] > cap:
        return {"ok": False, "stop": True, "reason": "cumulative cap", "numbers": nums}
    return {"ok": True, "stop": False, "reason": None, "numbers": nums}


def completed_prefix(attempts: list) -> list:
    """Rule 5: main attempts of slots 1..J, all done, in slot order."""
    by_slot = {a["slot"]: a for a in attempts if a["kind"] == "main" and a["class"] == "done"}
    out = []
    for k in range(1, N_MAIN + 1):
        if k not in by_slot:
            break
        out.append(by_slot[k])
    return out


# ----------------------------------------------------------------------------------
# network adapter
# ----------------------------------------------------------------------------------
class IBMRuntime:
    """The only network access of this script. Tests replace it with a stub of the same interface."""

    def __init__(self):
        key = S.read_key()
        self.secrets = (key,)
        self._handler = install_log_redaction(self.secrets)
        self._warn = warnings.catch_warnings(record=True)
        self._caught = self._warn.__enter__()
        warnings.simplefilter("always")
        try:
            from qiskit_ibm_runtime import QiskitRuntimeService
            self._service = QiskitRuntimeService(channel=S.CHANNEL, token=key)
        except Exception as e:                                     # noqa: BLE001
            msg = f"service creation failed: {type(e).__name__}: {sanitize(e, self.secrets)}"
            self.close()
            raise NetworkError(msg) from None
        del key

    def call(self, fn, *args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except Refusal:
            raise
        except Exception as e:                                     # noqa: BLE001
            raise NetworkError(f"network call failed: {type(e).__name__}: {sanitize(e, self.secrets)[:400]}") from None

    def backend(self, name):
        return self.call(self._service.backend, name)

    def instance_usage(self):
        return self.call(self._service.usage)

    def job(self, job_id):
        return self.call(self._service.job, job_id)

    def recent_jobs(self, backend_name, created_after, limit=20):
        return self.call(self._service.jobs, limit=limit, backend_name=backend_name, created_after=created_after,
                         descending=True)

    def sampler(self, backend):
        from qiskit_ibm_runtime import SamplerV2
        return self.call(SamplerV2, mode=backend)

    def close(self):
        for w in getattr(self, "_caught", []) or []:
            print(f"warning ({w.category.__name__}): {sanitize(w.message, self.secrets)[:300]}", file=sys.stderr)
        with contextlib.suppress(Exception):
            self._warn.__exit__(None, None, None)
        with contextlib.suppress(Exception):
            logging.getLogger("qiskit_ibm_runtime").removeHandler(self._handler)


# ----------------------------------------------------------------------------------
# job reading (through the adapter)
# ----------------------------------------------------------------------------------
def job_status(rt, job) -> str:
    st = rt.call(job.status)
    return str(getattr(st, "name", st)).upper()


def final_record(rt, job, status: str) -> dict:
    rec = {"status": status, "observed_utc": utc_now()}
    msg = None
    if status != "DONE":
        try:
            msg = rt.call(job.error_message)
        except NetworkError as e:
            msg = f"<error_message unavailable: {e}>"
    msg = None if msg is None else sanitize(msg, rt.secrets)[:500]
    code = getattr(job, "_reason_code", None)
    code = int(code) if isinstance(code, (int, np.integer)) and not isinstance(code, bool) else None
    cut = bool(code == MAX_EXEC_REASON_CODE or (msg and "maximum execution time" in msg.lower()))
    rec.update({"error_message": msg, "reason_code": code, "max_execution_time_cut": cut})
    try:
        rec["metrics"] = safe_tree(rt.call(job.metrics))
    except NetworkError as e:
        rec["metrics"] = {"_unavailable": str(e)[:200]}
    for attr in ("creation_date", "usage_estimation"):
        try:
            rec[attr] = safe_tree(rt.call(getattr, job, attr))
        except NetworkError as e:
            rec[attr] = {"_unavailable": str(e)[:200]}
    return rec


def span_records(metadata) -> dict:
    """chunk_timing spans of result.metadata['executor'] (start, stop, item index, size)."""
    ex = metadata.get("executor") if isinstance(metadata, dict) else None
    spans = getattr(ex, "chunk_timing", None)
    if not isinstance(spans, list) or not spans:
        return {"recognized": False, "metadata_keys": sorted(k for k in (metadata or {}) if isinstance(k, str)),
                "executor_type": type(ex).__name__}
    out = []
    for sp in spans:
        start, stop, parts = getattr(sp, "start", None), getattr(sp, "stop", None), getattr(sp, "parts", None)
        if not isinstance(start, _dt.datetime) or not isinstance(stop, _dt.datetime) or not isinstance(parts, list):
            return {"recognized": False, "executor_type": type(ex).__name__, "span_type": type(sp).__name__}
        out.append({"start": start.isoformat(), "stop": stop.isoformat(), "seconds": (stop - start).total_seconds(),
                    "parts": [{"idx_item": int(p.idx_item), "size": int(p.size)} for p in parts]})
    return {"recognized": True, "n_spans": len(out), "spans": out}


def extract_bits(result, rows: int) -> tuple:
    """(bits uint8 (rows, 256, 1) in received order, info). Only the layout is checked; no statistic is computed."""
    info = {"n_pub_results": len(result)}
    if len(result) != 1:
        return None, {**info, "shape_ok": False, "reason": "expected one pub result"}
    data = result[0].data
    try:
        info["databin_fields"] = [str(k) for k in data.keys()]
    except Exception:                                              # noqa: BLE001
        info["databin_fields"] = None
    ba = getattr(data, "c", None)
    if ba is None or not hasattr(ba, "to_bool_array"):
        return None, {**info, "shape_ok": False, "reason": "no bit array named 'c'"}
    info.update({"bitarray_shape": list(ba.shape), "num_shots": int(ba.num_shots), "num_bits": int(ba.num_bits)})
    arr = np.asarray(ba.to_bool_array(order="little"))
    info["array_shape"] = list(arr.shape)
    ok = arr.shape == (rows, SHOTS, 1) and ba.num_bits == 1 and ba.num_shots == SHOTS
    info["shape_ok"] = bool(ok)
    meta = getattr(result, "metadata", {}) or {}
    info["spans"] = span_records(meta)
    info["result_metadata_keys"] = sorted(k for k in meta if isinstance(k, str))
    info["shots_metadata"] = safe_tree(meta.get("shots")) if isinstance(meta, dict) else None
    pm = getattr(result[0], "metadata", {}) or {}
    info["pub_metadata_keys"] = sorted(k for k in pm if isinstance(k, str))
    return arr.astype(np.uint8), info


def observe_charge(rt, job) -> dict:
    o = {"t_utc": utc_now(), "errors": []}
    try:
        met = rt.call(job.metrics)
        entry = met.get("usage") if isinstance(met, dict) else None
        o["metrics_keys"] = sorted(k for k in met if isinstance(k, str) and _SAFE_KEY.match(k)) \
            if isinstance(met, dict) else None
        o["usage_entry"] = safe_tree(entry)
        o["usage_entry_shape"] = shape_of(entry)
        st = entry.get("status") if isinstance(entry, dict) else None
        o["usage_status"] = st if isinstance(st, str) and _WORD_RE.match(st) else None
    except NetworkError as e:
        o["errors"].append(str(e)[:200])
        o["usage_status"] = None
    for key, kw in (("job_usage_seconds", {}), ("job_usage_ru", {"resource_units": True})):
        try:
            v = rt.call(job.usage, **kw)
            o[key] = _num(v)
            o[key + "_type"] = type(v).__name__
        except NetworkError as e:
            o[key] = None
            o["errors"].append(f"{key}: {str(e)[:200]}")
    try:
        u = instance_usage_record(rt.instance_usage())
        o["instance_consumed_seconds"] = u.get("consumed_seconds")
        o["instance"] = {k: u.get(k) for k in ("valid", "consumed_seconds", "limit_seconds", "remaining_seconds",
                                               "limit_reached")}
    except NetworkError as e:
        o["instance_consumed_seconds"] = None
        o["errors"].append(f"instance usage: {str(e)[:200]}")
    return o


def server_copy_check(rt, job, prep: dict, rows: np.ndarray, coupling) -> dict:
    """Pilot check 4 on the server's copy of the job parameters (job.inputs, decoded offline)."""
    try:
        params = rt.call(getattr, job, "inputs")
        dec = decode_params(params)
        emb = Q.assert_embedding(dec["circuit"], prep["q8"], coupling)
        return {"available": True, "used_qubits": emb["used_qubits"], "measured_physical": emb["measured_physical"],
                "arguments_equal_rows": bool(dec["arguments"].shape == rows.shape
                                             and np.array_equal(dec["arguments"], rows)),
                "shots": dec["shots"]}
    except Exception as e:                                         # noqa: BLE001
        return {"available": False, "error": f"{type(e).__name__}: {sanitize(e, rt.secrets)[:300]}"}


def pilot_checks(prep: dict, intent: dict, final: dict, result: dict, bits, charge: dict, p1, local_emb: dict,
                 server: dict) -> dict:
    """The five checks of plan rule 1; PASS only if all hold."""
    cap = intent["max_execution_time"]
    c1 = {"ok": final.get("status") == "DONE" and not final.get("max_execution_time_cut"),
          "status": final.get("status"), "max_execution_time": cap,
          "max_execution_time_cut": final.get("max_execution_time_cut")}
    spans = result.get("spans", {})
    c2 = {"ok": bool(charge and charge.get("settled") and _num(charge.get("job_usage_seconds")) is not None
                     and _num(charge.get("instance_delta_seconds")) is not None and spans.get("recognized")),
          "job_usage_seconds": charge.get("job_usage_seconds") if charge else None,
          "job_usage_ru": charge.get("job_usage_ru") if charge else None,
          "instance_delta_seconds": charge.get("instance_delta_seconds") if charge else None,
          "charged_seconds": charge.get("charged_seconds") if charge else None,
          "n_sub_jobs_chunk_spans": spans.get("n_spans"),
          "usage_entry_shape": (charge or {}).get("usage_entry_shape")}
    sizes = sum(p["size"] for sp in spans.get("spans", []) for p in sp["parts"]) if spans.get("recognized") else None
    items = sorted({p["idx_item"] for sp in spans.get("spans", []) for p in sp["parts"]}) \
        if spans.get("recognized") else None
    c3 = {"ok": bool(bits is not None and tuple(bits.shape) == (PILOT_ROWS, SHOTS, 1) and spans.get("recognized")
                     and sizes == PILOT_ROWS and items == [0]),
          "shape": None if bits is None else list(bits.shape), "span_sizes_sum": sizes, "span_items": items}
    srv_ok = server.get("available") is not True or (
        server.get("used_qubits") == sorted(prep["q8"]) and server.get("measured_physical") == prep["measured_physical"]
        and server.get("arguments_equal_rows") and server.get("shots") == SHOTS)
    c4 = {"ok": bool(local_emb["used_qubits"] == sorted(prep["q8"])
                     and local_emb["measured_physical"] == prep["measured_physical"] and srv_ok),
          "local": local_emb, "server_copy": server, "placement_q8": sorted(prep["q8"]),
          "placement_measured_physical": prep["measured_physical"]}
    r = None
    if bits is not None and tuple(bits.shape) == (PILOT_ROWS, SHOTS, 1):
        freq = bits[:, :, 0].mean(axis=1)
        if np.std(freq) > 0 and np.std(p1) > 0:
            r = float(np.corrcoef(freq, p1)[0, 1])
    c5 = {"ok": r is not None and r >= PILOT_MIN_CORRELATION, "pearson_r": r, "threshold": PILOT_MIN_CORRELATION}
    checks = {"1_within_time_limit": c1, "2_charge_and_sub_jobs": c2, "3_shape_and_spans": c3,
              "4_physical_qubits": c4, "5_bit_direction_correlation": c5}
    return {"verdict": "PASS" if all(c["ok"] for c in checks.values()) else "STOP", "checks": checks}


# ----------------------------------------------------------------------------------
# mirror
# ----------------------------------------------------------------------------------
def mirror_root() -> Path:
    return Path(os.environ.get(MIRROR_ENV) or MIRROR_DEFAULT)


def workspace_root() -> Path:
    return Path(os.environ.get(WORKSPACE_ENV) or ROOT.parents[1])


def mirror_file(path) -> dict:
    p = Path(path).resolve()
    ws, mr = workspace_root().resolve(), mirror_root().resolve()
    if mr == ws:
        return {"file": p.name, "status": "refused", "reason": "mirror root equals the workspace root"}
    try:
        rel = p.relative_to(ws)
    except ValueError:
        return {"file": p.name, "status": "refused", "reason": "file outside the workspace root"}
    dst = mr / rel
    sha = sha256_file(p)
    try:
        if dst.exists():
            return {"file": rel.as_posix(), "status": "present" if sha256_file(dst) == sha else "conflict"}
        dst.parent.mkdir(parents=True, exist_ok=True)
        part = dst.with_name(dst.name + ".part")
        with open(p, "rb") as src, open(part, "xb") as out:
            shutil.copyfileobj(src, out)
        rename_exclusive(part, dst)
        ok = sha256_file(dst) == sha
        return {"file": rel.as_posix(), "status": "copied" if ok else "copy_differs"}
    except OSError as e:
        return {"file": rel.as_posix(), "status": "failed", "reason": f"{type(e).__name__}: {e}"[:200]}


# ----------------------------------------------------------------------------------
# lock
# ----------------------------------------------------------------------------------
@contextlib.contextmanager
def run_lock(run_dir):
    lock = Path(run_dir) / "LOCK"
    try:
        with open(lock, "x", encoding="utf-8") as f:
            f.write(f"pid {os.getpid()} {utc_now()}\n")
    except FileExistsError:
        raise Refusal(f"REFUSED: {lock} exists (another invocation runs, or remove it after checking)") from None
    try:
        yield
    finally:
        with contextlib.suppress(OSError):
            lock.unlink()


# ----------------------------------------------------------------------------------
# modes
# ----------------------------------------------------------------------------------
def consumed_since_start(attempts: list, consumed_now):
    """Instance consumption since the reading before the first real submission (0 before any submission; None if a
    value is missing; a negative difference is returned as is and treated as unknown by the gates)."""
    now = _num(consumed_now)
    for a in attempts:
        if a["class"] in ("pre_intent", "void"):
            continue
        p = a["dir"] / "usage_pre.json"
        start = _num(read_json(p).get("consumed_seconds")) if p.exists() else None
        return None if start is None or now is None else now - start
    return 0.0


def _stops(run_dir) -> list:
    d = Path(run_dir) / "stops"
    return [read_json(p) for p in sorted(d.glob("stop_*.json"))] if d.exists() else []


def _record_stop(run_dir, kind: str, gate: dict) -> Path:
    d = Path(run_dir) / "stops"
    d.mkdir(parents=True, exist_ok=True)
    n = len(list(d.glob("stop_*.json"))) + 1
    p = d / f"stop_{n:02d}.json"
    write_json_x(p, {"kind": kind, "created_utc": utc_now(), "after_attempt": len(load_attempts(run_dir)), **gate})
    return p


def submit(run_dir, kind: str, rt, decision=None, cap=CAP_SECONDS, server_min_met=None) -> int:
    run_dir = Path(run_dir)
    attempts = load_attempts(run_dir)
    step = next_step(attempts, (run_dir / "run_end.json").exists())
    if step["action"] == "reconcile":
        raise Refusal(f"REFUSED: {step['reason']}; run --reconcile", EXIT_RECONCILE)
    if step["action"] != kind:
        raise Refusal(f"REFUSED: the rules allow '{step['action']}' now ({step['reason']}), not '{kind}'")
    if step.get("after_stop") and not decision:
        raise Refusal("REFUSED: a second pilot after a STOP needs --decision (the decision-log entry of the fix)")
    stops = _stops(run_dir)
    if stops and stops[-1]["after_attempt"] == len(attempts) and not decision:
        raise Refusal(f"REFUSED: the last invocation stopped by a rule ({stops[-1].get('reason')}); "
                      "continuing needs --decision")
    if float(cap) != CAP_SECONDS and not decision:
        raise Refusal("REFUSED: a cap other than 400 s needs --decision")
    prep, pdir = load_prepare(run_dir)
    circ, raw = load_circuit(pdir / "circuit.qpy", prep["circuit"]["sha256"])
    A = np.load(pdir / "angles.npy", allow_pickle=False)
    if sha256_file(pdir / "angles.npy") != prep["angles"]["sha256"] or A.shape != (N_INPUTS, Q.N_ANGLES):
        raise Refusal("STOP: angles.npy does not match its record")
    ids = np.asarray(prep["pilot"]["input_ids"] if kind == "pilot" else prep["submission"]["slots"][step["slot"] - 1],
                     dtype=np.int64)
    if step["resubmission_of"] is not None:
        prev = next(a for a in attempts if a["n"] == step["resubmission_of"])
        if prev["intent"]["input_ids"] != ids.tolist():
            raise Refusal("STOP: a resubmission must use the same inputs")
    rows = np.ascontiguousarray(A[ids])
    max_exec = MAX_EXECUTION_TIME[kind]
    if server_min_met is not None:
        if int(server_min_met) <= max_exec:
            raise Refusal("REFUSED: --server-minimum-max-execution-time must exceed the plan value")
        max_exec = int(server_min_met)

    backend = rt.backend(prep["device"])
    rec = rt.call(S.extract_backend, backend, rt.secrets)
    if rec["name"] != prep["device"] or int(rec["num_qubits"]) != int(prep["num_qubits"]):
        raise Refusal("STOP: the backend differs from the prepared device")
    if not rec["status"]["operational"]:
        raise Refusal("REFUSED: the device reports not operational; nothing submitted")
    cur_emb = Q.assert_embedding(circ, prep["q8"], [tuple(e) for e in rec["coupling_map"]])
    if cur_emb["used_qubits"] != prep["used_qubits"] or cur_emb["measured_physical"] != prep["measured_physical"]:
        raise Refusal("STOP: the stored circuit does not match the placement on the current coupling map")
    usage = instance_usage_record(rt.instance_usage())
    if not usage["valid"] or usage["limit_reached"] is True:
        raise Refusal(f"STOP: instance usage unusable or limit reached: {usage.get('shape')}")
    since = consumed_since_start(attempts, usage["consumed_seconds"])
    gate = (pilot_gate if kind == "pilot" else main_gate)(attempts, usage["remaining_seconds"], since, cap)
    if not gate["ok"]:
        p = _record_stop(run_dir, kind, gate)
        raise Refusal(f"STOP (rule 3): {gate['reason']}; nothing submitted; recorded {p.name}")

    sampler = rt.sampler(backend)
    configure_options(sampler.options, max_exec)
    opts = options_dict(sampler.options)
    expected = read_json(pdir / f"options_{kind}.json")
    expected = {**expected, "max_execution_time": max_exec}
    fails = check_options(opts, max_exec)
    if fails or opts != expected or identifying_hits(json.dumps(opts)):
        raise Refusal(f"STOP: Sampler options differ from the prepared options: {fails}")
    preview = check_payload(payload_preview(circ, rows, sampler.options), rows, prep["q8"],
                            [tuple(e) for e in rec["coupling_map"]], prep["measured_physical"])
    # plan: rows x 256 equals the planned executions and the circuit is the stored QPY (checked before the intent, so a
    # failure leaves no attempt behind; nothing below can change either value before sampler.run)
    if rows.shape != (PLANNED_EXECUTIONS[kind] // SHOTS, Q.N_ANGLES) or rows.shape[0] * SHOTS != \
            PLANNED_EXECUTIONS[kind]:
        raise Refusal("STOP: rows x shots differs from the planned executions; nothing submitted")
    if sha256_file(pdir / "circuit.qpy") != prep["circuit"]["sha256"] or qpy_bytes(circ) != raw:
        raise Refusal("STOP: the circuit to submit is not the stored QPY; nothing submitted")

    n = max([a["n"] for a in attempts], default=0) + 1
    adir = attempts_dir(run_dir) / (f"a{n:02d}_pilot" if kind == "pilot" else f"a{n:02d}_main_s{step['slot']}")
    adir.mkdir(parents=True, exist_ok=False)
    write_json_x(adir / "usage_pre.json", {"queried_utc": utc_now(), **{k: usage[k] for k in (
        "valid", "consumed_seconds", "limit_seconds", "limit_key", "remaining_seconds", "client_remaining_seconds",
        "limit_reached", "fields", "shape")}})
    write_json_x(adir / "calibration_pre.json", calibration_record(rec, prep))
    write_json_x(adir / "options.json", opts)
    intent = {"schema": "qpu-s41-intent-v1", "attempt": n, "kind": kind, "slot": step.get("slot"),
              "resubmission_of": step["resubmission_of"], "after_stop": bool(step.get("after_stop")),
              "revision": prep["revision"], "device": prep["device"], "circuit_qpy_sha256": prep["circuit"]["sha256"],
              "angles_sha256": prep["angles"]["sha256"], "input_ids": ids.tolist(), "rows": int(rows.shape[0]),
              "shots": SHOTS, "planned_executions": PLANNED_EXECUTIONS[kind], "max_execution_time": max_exec,
              "max_execution_time_source": "plan" if server_min_met is None else "server minimum (chair flag)",
              "options_sha256": sha256_file(adir / "options.json"), "payload_preview": preview,
              "default_rep_delay": rec.get("default_rep_delay"),
              "default_rep_delay_found": rec.get("default_rep_delay_found"),
              "gate": gate, "decision": decision, "cap_seconds": float(cap), "code": code_hashes(),
              "created_utc": utc_now()}
    write_json_x(adir / "intent.json", intent)
    try:
        job = sampler.run([(circ, rows, SHOTS)])
    except Exception as e:                                         # noqa: BLE001
        write_json_x(adir / "submit_error.json", {"utc": utc_now(), "type": type(e).__name__,
                                                  "message": sanitize(e, rt.secrets)[:500]})
        raise Refusal(f"STOP: sampler.run raised {type(e).__name__}; whether a job exists is unknown; "
                      "run --reconcile", EXIT_RECONCILE) from None
    try:
        job_id = str(job.job_id())
        print(f"submitted job {job_id} (attempt {n}, {kind}{'' if kind == 'pilot' else ' slot ' + str(step['slot'])})",
              flush=True)
        write_json_atomic(adir / "job.json", {"job_id": job_id, "written_utc": utc_now()})
    except Exception as e:                                         # noqa: BLE001
        raise Refusal(f"STOP: job id not recorded ({type(e).__name__}: {sanitize(e, rt.secrets)[:200]}); "
                      "run --reconcile", EXIT_RECONCILE) from None
    extra = {"utc": utc_now()}
    for attr in ("creation_date", "usage_estimation"):
        try:
            extra[attr] = safe_tree(rt.call(getattr, job, attr))
        except NetworkError as e:
            extra[attr] = {"_unavailable": str(e)[:200]}
    write_json_x(adir / "submitted.json", extra)
    return EXIT_OK


def calibration_record(rec: dict, prep: dict) -> dict:
    q8 = [int(q) for q in prep["q8"]]
    keys = ("t1", "t2", "prob_meas1_prep0", "prob_meas0_prep1", "readout_error", "readout_length", "operational")
    pairs = {tuple(sorted(p)) for p in prep["circuit"]["cz_pairs"]}
    return {"queried_utc": rec.get("queried_utc"), "device": rec["name"], "calibration_id": rec.get("calibration_id"),
            "properties_last_update": rec.get("properties_last_update"), "backend_version": rec.get("backend_version"),
            "default_rep_delay": rec.get("default_rep_delay"),
            "default_rep_delay_found": rec.get("default_rep_delay_found"),
            "status": {"operational": rec["status"]["operational"], "pending_jobs": rec["status"]["pending_jobs"]},
            "qubits": {str(q): {k: rec["qubits"][q].get(k) for k in keys} for q in q8},
            "gates_1q": {g: {str(q): rec["gates_1q"][g][str(q)] for q in q8} for g in rec["gates_1q"]},
            "cz": [e for e in rec["cz"] if tuple(sorted(e["qubits"])) in pairs],
            "changed_since_prepare": {
                "calibration_id": rec.get("calibration_id") != prep["snapshot"]["calibration_id"],
                "properties_last_update": rec.get("properties_last_update") != prep["snapshot"]["properties_last_update"]}}


def collect(run_dir, rt, wait_minutes: float = 30.0, reference=None, sleep=time.sleep, clock=time.monotonic) -> int:
    run_dir = Path(run_dir)
    attempts = load_attempts(run_dir)
    step = next_step(attempts, (run_dir / "run_end.json").exists())
    if step["action"] == "reconcile":
        raise Refusal(f"REFUSED: {step['reason']}; run --reconcile", EXIT_RECONCILE)
    if step["action"] != "collect":
        print(f"nothing to collect; next step: {step['action']} ({step['reason']})", flush=True)
        return EXIT_OK
    a = next(x for x in attempts if x["n"] == step["attempt"])
    adir = a["dir"]
    prep, pdir = load_prepare(run_dir, a["intent"]["revision"])
    job = rt.job(a["job_id"])
    log = open(adir / "status.log", "a", encoding="utf-8", newline="\n")
    try:
        if a["final"] is None:
            t0 = clock()
            while True:
                st = job_status(rt, job)
                log.write(f"{utc_now()} {st}\n")
                log.flush()
                if st in FINAL_STATES:
                    break
                if clock() - t0 >= wait_minutes * 60:
                    created = parse_utc((read_json(adir / "submitted.json") if (adir / "submitted.json").exists()
                                         else {}).get("creation_date")) or parse_utc(a["intent"]["created_utc"])
                    age_h = None if created is None else \
                        (_dt.datetime.now(_dt.timezone.utc) - created).total_seconds() / 3600
                    note = "" if age_h is None or age_h < QUEUE_NOTICE_HOURS else \
                        f"; {age_h:.1f} h since submission: plan rule 4 leaves the next step to the chair (never cancel)"
                    print(f"job {a['job_id']} still {st}{note}", flush=True)
                    return EXIT_WAITING
                sleep(STATUS_POLL_SECONDS)
            write_json_x(adir / "final.json", final_record(rt, job, st))
            a = read_attempt(adir)
        status = a["final"]["status"]
        if status == "DONE" and a["result"] is None:
            res = rt.call(job.result)
            rows = int(a["intent"]["rows"])
            bits, info = extract_bits(res, rows)
            if bits is not None:
                part = adir / "bits.npz.part"
                with open(part, "xb") as f:
                    np.savez(f, input_ids=np.asarray(a["intent"]["input_ids"], dtype=np.int64), bits=bits)
                rename_exclusive(part, adir / "bits.npz")
                sha = sha256_file(adir / "bits.npz")
                with open(adir / "bits.sha256", "x", encoding="utf-8", newline="\n") as f:
                    f.write(f"{sha}  bits.npz\n")
                info["bits_file"] = "bits.npz"
                info["bits_sha256"] = sha
                info["mirror"] = [mirror_file(adir / "bits.npz"), mirror_file(adir / "bits.sha256")]
            info["saved_utc"] = utc_now()
            write_json_x(adir / "result.json", info)
            a = read_attempt(adir)
            if not info["shape_ok"]:
                print(f"attempt {a['n']}: returned layout differs from the plan: "
                      f"{info.get('array_shape') or info.get('reason')} (the charge is settled next)", flush=True)
        if a["charge"] is None and a["charge_invalid"] is None:
            pre = read_json(adir / "usage_pre.json")
            obs, t0 = [], clock()
            while True:
                obs.append(observe_charge(rt, job))
                s = settle_charge(obs, pre.get("consumed_seconds"))
                if s["settled"] or s["invalid"] or clock() - t0 >= SETTLE_WINDOW_SECONDS:
                    break
                sleep(SETTLE_POLL_SECONDS)
            body = {"utc": utc_now(), "consumed_before_seconds": pre.get("consumed_seconds"), **s,
                    "usage_entry_shape": obs[-1].get("usage_entry_shape"), "observations": obs}
            if s["settled"]:
                write_json_x(adir / "charge.json", body)
            elif s["invalid"]:
                write_json_x(adir / "charge_invalid.json", body)
                raise Refusal(f"STOP: attempt {a['n']}: charge invalid: {s['reason']}")
            else:
                k = a["n_charge_obs"] + 1
                write_json_x(adir / f"charge_obs_{k:02d}.json", body)
                print(f"charge of attempt {a['n']} not settled within {SETTLE_WINDOW_SECONDS // 60} min; "
                      "nothing is submitted until it is (rerun --collect)", flush=True)
                return EXIT_UNSETTLED
            a = read_attempt(adir)
        if a["kind"] == "pilot" and status == "DONE" and a["pilot_report"] is None:
            ref = Path(reference) if reference else resolve_recorded(prep["reference"]["path"])
            if sha256_file(ref) != prep["reference"]["sha256"]:
                raise Refusal("STOP: the reference dump differs from the prepared one")
            ids = np.asarray(a["intent"]["input_ids"], dtype=np.int64)
            p1 = load_dump_fields(ref, ("p_exact_dev",))["p_exact_dev"][ids, 1]
            bits = None
            if (adir / "bits.npz").exists():
                if sha256_file(adir / "bits.npz") != a["result"].get("bits_sha256"):
                    raise Refusal("STOP: pilot bits differ from their SHA-256")
                with np.load(adir / "bits.npz", allow_pickle=False) as z:
                    bits = np.array(z["bits"])
            circ, _ = load_circuit(pdir / "circuit.qpy", prep["circuit"]["sha256"])
            cal = read_json(adir / "calibration_pre.json")
            coupling = [tuple(e) for e in prep["coupling_q8"]]
            local = Q.assert_embedding(circ, prep["q8"], coupling)
            rows = np.load(pdir / "angles.npy", allow_pickle=False)[ids]
            server = server_copy_check(rt, job, prep, rows, coupling)
            rep = pilot_checks(prep, a["intent"], a["final"], a["result"], bits, a["charge"], p1, local, server)
            rep.update({"utc": utc_now(), "attempt": a["n"], "job_id": a["job_id"],
                        "calibration_id_changed_since_prepare": cal["changed_since_prepare"]})
            write_json_x(adir / "pilot_report.json", rep)
            print(f"pilot report: {rep['verdict']} " + ", ".join(f"{k} {'ok' if v['ok'] else 'FAILED'}"
                                                                for k, v in rep["checks"].items()), flush=True)
            return EXIT_OK if rep["verdict"] == "PASS" else EXIT_STOP
    finally:
        log.close()
    a = read_attempt(adir)
    print(f"attempt {a['n']} ({a['kind']}{'' if a['slot'] is None else ' slot ' + str(a['slot'])}): {a['class']}, "
          f"status {a['final']['status']}, charged {(a['charge'] or {}).get('charged_seconds')} s", flush=True)
    nxt = next_step(load_attempts(run_dir), False)
    if nxt["action"] == "stop":
        print(f"STOP: {nxt['reason']}", flush=True)
        return EXIT_STOP
    return EXIT_OK


def reconcile(run_dir, rt, attach=None, declare=None) -> int:
    run_dir = Path(run_dir)
    attempts = load_attempts(run_dir)
    open_ = [a for a in attempts if a["class"] == "unresolved"]
    if not open_:
        print("no intent without job id", flush=True)
        return EXIT_OK
    a = open_[0]
    prep, _ = load_prepare(run_dir, a["intent"]["revision"])
    created = parse_utc(a["intent"]["created_utc"])
    after = created - _dt.timedelta(minutes=10)
    rows = []
    for j in rt.recent_jobs(prep["device"], after, limit=20):
        try:
            cd = rt.call(getattr, j, "creation_date")
            be = rt.call(j.backend)
            rows.append({"job_id": str(rt.call(j.job_id)), "status": job_status(rt, j),
                         "creation_date": cd.isoformat() if hasattr(cd, "isoformat") else str(cd),
                         "backend": str(getattr(be, "name", be))})
        except NetworkError as e:
            rows.append({"error": str(e)[:200]})
    print(f"attempt {a['n']} intent at {a['intent']['created_utc']}; jobs on {prep['device']} created after "
          f"{after.isoformat(timespec='seconds')}:", flush=True)
    for r in rows:
        print("  " + "  ".join(f"{k}={v}" for k, v in r.items()), flush=True)
    known = {x["job_id"] for x in attempts if x["job_id"]}
    if attach:
        job = rt.job(attach)
        cd = rt.call(getattr, job, "creation_date")
        be = str(getattr(rt.call(job.backend), "name", ""))
        cdt = cd if isinstance(cd, _dt.datetime) else parse_utc(cd)
        if attach in known:
            raise Refusal("REFUSED: this job id belongs to another attempt")
        if be != prep["device"] or cdt is None or cdt < created - _dt.timedelta(minutes=2):
            raise Refusal("REFUSED: the job is on another device or older than the intent")
        write_json_atomic(a["dir"] / "job.json", {"job_id": str(attach), "written_utc": utc_now(),
                                                  "attached_by_reconcile": True})
        print(f"attached job {attach} to attempt {a['n']}", flush=True)
    elif declare:
        if any(r.get("job_id") and r["job_id"] not in known for r in rows):
            print("note: the listing shows job ids not attached to any attempt", flush=True)
        write_json_x(a["dir"] / "void.json", {"utc": utc_now(), "note": str(declare)[:500],
                                              "listing": [{k: r.get(k) for k in ("job_id", "status", "creation_date")}
                                                          for r in rows]})
        print(f"attempt {a['n']} declared without job", flush=True)
    return EXIT_OK


def finish(run_dir, early_reason=None, allow_unsettled=False) -> int:
    run_dir = Path(run_dir)
    if (run_dir / "run_end.json").exists():
        raise Refusal("REFUSED: run_end.json exists")
    attempts = load_attempts(run_dir)
    step = next_step(attempts, False)
    if step["action"] == "reconcile":
        raise Refusal(f"REFUSED: {step['reason']}", EXIT_RECONCILE)
    if step["action"] == "collect":
        cls = next(a for a in attempts if a["n"] == step["attempt"])["class"]
        if not (cls == "unsettled" and allow_unsettled):
            raise Refusal(f"REFUSED: {step['reason']}; collect first")
    stops = _stops(run_dir)
    if step["action"] == "finish":
        reason = step["reason"]
    elif step["action"] == "stop":
        reason = f"rule stop: {step['reason']}"
    elif stops and stops[-1]["after_attempt"] == len(attempts):
        reason = f"rule stop: {stops[-1].get('reason')}"
    elif early_reason:
        reason = f"chair: {early_reason}"
    else:
        raise Refusal(f"REFUSED: the rules still allow '{step['action']}'; finishing early needs --early-reason")
    prefix = completed_prefix(attempts)
    slots = []
    for a in prefix:
        sha = sha256_file(a["dir"] / "bits.npz")
        listed = (a["dir"] / "bits.sha256").read_text(encoding="utf-8").split()[0]
        if sha != listed or sha != a["result"]["bits_sha256"]:
            raise Refusal(f"STOP: bits of attempt {a['n']} differ from their SHA-256")
        slots.append({"slot": a["slot"], "attempt": a["n"], "job_id": a["job_id"], "revision": a["intent"]["revision"],
                      "bits_file": (a["dir"] / "bits.npz").relative_to(run_dir).as_posix(), "bits_sha256": sha,
                      "n_inputs": len(a["intent"]["input_ids"]), "charged_seconds": a["charge"]["charged_seconds"]})
    ids = [i for a in prefix for i in a["intent"]["input_ids"]]
    cum = sum(_num((a["charge"] or {}).get("charged_seconds")) or 0.0 for a in attempts
              if a["class"] in ("done", "failed"))
    J = len(prefix)
    rec = {"schema": "qpu-s41-run-end-v1", "plan": PLAN, "created_utc": utc_now(), "J": J,
           "readable": J >= J_READ_MIN, "reason": reason, "slots": slots, "included_counts": split_counts(ids),
           "attempts": [{"attempt": a["n"], "kind": a["kind"], "slot": a["slot"], "class": a["class"],
                         "job_id": a["job_id"], "status": (a["final"] or {}).get("status"),
                         "resubmission_of": a["resubmission_of"],
                         "charged_seconds": (a["charge"] or {}).get("charged_seconds"),
                         "pilot_verdict": (a["pilot_report"] or {}).get("verdict")}
                        for a in attempts if a["class"] != "pre_intent"],
           "sum_settled_charge_seconds": cum, "stops": stops, "code": code_hashes()}
    write_json_x(run_dir / "run_end.json", rec)
    write_sha_list(run_dir, run_dir / "SHA256SUMS.txt")
    mir = mirror_all(run_dir)
    print(f"run end: J = {J} ({reason}); included {rec['included_counts']}", flush=True)
    bad = [m for m in mir if m["status"] not in ("copied", "present")]
    if bad:
        print(f"mirror incomplete: {bad}; rerun --mirror", flush=True)
        return EXIT_STOP
    return EXIT_OK


def mirror_all(run_dir) -> list:
    run_dir = Path(run_dir)
    files = sorted(run_dir.glob("attempts/*/bits.npz")) + sorted(run_dir.glob("attempts/*/bits.sha256"))
    for name in ("SHA256SUMS.txt", "run_end.json"):
        if (run_dir / name).exists():
            files.append(run_dir / name)
    return [mirror_file(p) for p in files]


def status(run_dir, rt=None) -> int:
    run_dir = Path(run_dir)
    prep, _ = load_prepare(run_dir)
    attempts = load_attempts(run_dir)
    step = next_step(attempts, (run_dir / "run_end.json").exists())
    print(f"run {run_dir.name}: device {prep['device']}, q8 {prep['q8']}, revision {prep['revision']}", flush=True)
    for a in attempts:
        print(f"  a{a['n']:02d} {a['kind']:5s} slot {a['slot']} {a['class']:14s} job {a['job_id']} "
              f"status {(a['final'] or {}).get('status')} charged {(a['charge'] or {}).get('charged_seconds')} "
              f"pilot {(a['pilot_report'] or {}).get('verdict')}", flush=True)
    cum = cumulative(attempts, None)
    print(f"  settled charge sum {cum['sum_settled_seconds']} s; prefix J {len(completed_prefix(attempts))}; "
          f"next: {step['action']} ({step.get('reason')})", flush=True)
    if rt is not None:
        u = instance_usage_record(rt.instance_usage())
        since = consumed_since_start(attempts, u["consumed_seconds"])
        print(f"  instance remaining {u['remaining_seconds']} s, consumed since the first submission {since} s",
              flush=True)
        if step["action"] == "main":
            print(f"  rule 3 now: {main_gate(attempts, u['remaining_seconds'], since)}", flush=True)
    return EXIT_OK


# ----------------------------------------------------------------------------------
# command line
# ----------------------------------------------------------------------------------
def build_parser():
    ap = argparse.ArgumentParser(description="S41 hardware run (plan v18c section 3)")
    g = ap.add_mutually_exclusive_group(required=True)
    for m in ("prepare", "pilot", "main", "collect", "status", "reconcile", "finish", "mirror"):
        g.add_argument(f"--{m}", action="store_true")
    ap.add_argument("--run-dir")
    ap.add_argument("--qpu-dir", help="parent of the run directory for --prepare (default results/qpu)")
    ap.add_argument("--snapshot")
    ap.add_argument("--placement")
    ap.add_argument("--gate-report")
    ap.add_argument("--sim-record")
    ap.add_argument("--reference")
    ap.add_argument("--revise", action="store_true", help="--prepare: revision after a pilot STOP (rule 1)")
    ap.add_argument("--decision", help="decision-log entry that allows a second pilot, a revision or a resumption")
    ap.add_argument("--cap-seconds", type=float, default=CAP_SECONDS)
    ap.add_argument("--server-minimum-max-execution-time", type=int, default=None)
    ap.add_argument("--wait-minutes", type=float, default=30.0)
    ap.add_argument("--online", action="store_true", help="--status: read the instance usage")
    ap.add_argument("--attach-job-id")
    ap.add_argument("--declare-no-job")
    ap.add_argument("--early-reason")
    ap.add_argument("--allow-unsettled-charge", action="store_true")
    return ap


def _need(a, *names):
    miss = [n for n in names if getattr(a, n.replace("-", "_")) in (None, "")]
    if miss:
        raise Refusal("REFUSED: missing " + ", ".join(f"--{n}" for n in miss))


def main(argv=None, runtime_factory=None) -> int:
    a = build_parser().parse_args(argv)
    factory = runtime_factory or IBMRuntime
    rt = None
    secrets = ()
    try:
        if a.prepare:
            _need(a, "snapshot", "placement", "gate-report", "sim-record", "reference")
            if a.revise:
                _need(a, "run-dir", "decision")
                with run_lock(a.run_dir):
                    run = prepare_run(a.snapshot, a.placement, a.gate_report, a.sim_record, a.reference,
                                      run_dir=a.run_dir, revise_decision=a.decision)
            else:
                run = prepare_run(a.snapshot, a.placement, a.gate_report, a.sim_record, a.reference, qpu_dir=a.qpu_dir)
            prep, pdir = load_prepare(run)
            print(f"prepared {run} revision {prep['revision']}: device {prep['device']} q8 {prep['q8']} measured "
                  f"{prep['measured_physical']} circuit sha256 {prep['circuit']['sha256']}", flush=True)
            return EXIT_OK
        _need(a, "run-dir")
        run_dir = Path(a.run_dir)
        if not run_dir.is_dir():
            raise Refusal(f"REFUSED: {run_dir} is not a run directory")
        if a.status:
            if a.online:
                rt = factory()
                secrets = rt.secrets
            return status(run_dir, rt)
        if a.mirror:
            mir = mirror_all(run_dir)
            print(json.dumps(mir, indent=1), flush=True)
            return EXIT_OK if all(m["status"] in ("copied", "present") for m in mir) else EXIT_STOP
        if a.finish:
            with run_lock(run_dir):
                return finish(run_dir, a.early_reason, a.allow_unsettled_charge)
        with run_lock(run_dir):
            if (run_dir / "run_end.json").exists():
                raise Refusal("REFUSED: the run has ended (run_end.json); nothing is submitted or collected")
            rt = factory()
            secrets = rt.secrets
            if a.pilot or a.main:
                return submit(run_dir, "pilot" if a.pilot else "main", rt, a.decision, a.cap_seconds,
                              a.server_minimum_max_execution_time)
            if a.collect:
                return collect(run_dir, rt, a.wait_minutes, a.reference)
            if a.reconcile:
                if a.attach_job_id and a.declare_no_job:
                    raise Refusal("REFUSED: give either --attach-job-id or --declare-no-job")
                return reconcile(run_dir, rt, a.attach_job_id, a.declare_no_job)
        raise Refusal("REFUSED: no mode")
    except Refusal as e:
        print(sanitize(e, secrets), file=sys.stderr, flush=True)
        return e.code
    except Exception as e:                                         # noqa: BLE001
        print(sanitize(traceback.format_exc(), secrets), file=sys.stderr, flush=True)
        print(f"ERROR {type(e).__name__}: {sanitize(e, secrets)}", file=sys.stderr, flush=True)
        return 1
    finally:
        if rt is not None and hasattr(rt, "close"):
            rt.close()


if __name__ == "__main__":
    sys.exit(main())
