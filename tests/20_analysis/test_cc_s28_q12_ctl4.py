# -*- coding: utf-8 -*-
"""Tests for scripts/20_analysis/cc_s28_q12_ctl4.py (plan v14c section 4, "analysis" item).

No dump is opened and no analysis runs: the pre-checks only look at file names, so they are exercised on empty placeholder files
in a temporary results folder. The steps (E1, A1, S13) are replaced by recorders; cc_s13_common_target is imported but its
main() is replaced, and its PAIRS, PLAN and RESULTS are restored after each test. Nothing is written under the real results/.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import ast
import hashlib
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts" / "20_analysis"
sys.path.insert(0, str(SCRIPTS))

import cc_s13_common_target as S13  # noqa: E402
import cc_s28_q12_ctl4 as W  # noqa: E402

S13_FILE = SCRIPTS / "cc_s13_common_target.py"
REAL_RESULTS = ROOT / "results"


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _real_ctl4_snapshot() -> list:
    return sorted((str(p.relative_to(REAL_RESULTS)), p.stat().st_mtime_ns, p.stat().st_size)
                  for p in REAL_RESULTS.rglob("*q12_ctl4*") if p.is_file())


@pytest.fixture(autouse=True, scope="module")
def _real_results_untouched():
    before = _real_ctl4_snapshot()
    yield
    assert _real_ctl4_snapshot() == before


@pytest.fixture
def ready(tmp_path, monkeypatch):
    """A temp results folder that passes every pre-check; W.RESULTS and S13 point at it."""
    res = tmp_path / "results"
    (res / "instances").mkdir(parents=True)
    (res / "_pieces").mkdir()
    for s in range(20):
        (res / "instances" / f"cc_q12_ctl4_seed{s}.npz").write_bytes(b"")
        (res / "instances" / f"cc_q12_ts_seed{s}.npz").write_bytes(b"")
    (res / "cc_a1_fixed_sequence_q12_ts.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(W, "RESULTS", res)
    monkeypatch.setattr(S13, "PAIRS", list(S13.PAIRS))
    monkeypatch.setattr(S13, "PLAN", S13.PLAN)
    monkeypatch.setattr(S13, "RESULTS", res)
    assert res != REAL_RESULTS
    return res


# ------------------------------------------------------------------------------------------ hash guard
def test_hash_guard_passes_on_current_module_and_stops_otherwise(tmp_path):
    assert W.check_module_hash().startswith("fcfde9b8e330cb4f") and W.EXPECTED_SHA256_PREFIX == "fcfde9b8e330cb4f"
    with pytest.raises(SystemExit, match="REFUSED: SHA-256 of cc_s13_common_target.py"):
        W.check_module_hash(prefix="0000000000000000")
    copy = tmp_path / "cc_s13_common_target.py"
    copy.write_bytes(S13_FILE.read_bytes() + b"\n# one extra line\n")
    with pytest.raises(SystemExit, match="REFUSED: SHA-256"):
        W.check_module_hash(path=copy)


# ------------------------------------------------------------------------------------------ pre-checks
def test_prechecks_pass_on_a_complete_folder(ready):
    assert W.problems() == []
    W.prechecks()


@pytest.mark.parametrize("case,needle", [
    ("lock", "may still run or was killed"),
    ("partial", "may still run or was killed"),
    ("missing_dump", "found seeds"),
    ("extra_dump", "found seeds"),
    ("stray_file", "other files"),
    ("missing_reference_dump", "reference tag q12_ts"),
    ("missing_reference_a1", "stored A1 result of the reference tag is missing"),
    ("e1_output", "cc_e1_joint_grid_q12_ctl4.json"),
    ("a1_output", "cc_a1_fixed_sequence_q12_ctl4.json"),
    ("a1_log", "log_a1_fixed_sequence_q12_ctl4.txt"),
    ("s13_output", "cc_s13_common_target_q12_ctl4_vs_q12_ts.json"),
])
def test_prechecks_refuse_and_nothing_is_run(ready, monkeypatch, case, needle):
    inst, pieces = ready / "instances", ready / "_pieces"
    if case == "lock":
        (pieces / "cc_q12_ctl4_seed7.lock").write_text("pid 1\n", encoding="utf-8")
    elif case == "partial":
        (pieces / "cc_q12_ctl4_seed7.npz.part").write_bytes(b"")
    elif case == "missing_dump":
        (inst / "cc_q12_ctl4_seed19.npz").unlink()
    elif case == "extra_dump":
        (inst / "cc_q12_ctl4_seed20.npz").write_bytes(b"")
    elif case == "stray_file":
        (inst / "cc_q12_ctl4_seed3.npz.bak").write_bytes(b"")
    elif case == "missing_reference_dump":
        (inst / "cc_q12_ts_seed4.npz").unlink()
    elif case == "missing_reference_a1":
        (ready / "cc_a1_fixed_sequence_q12_ts.json").unlink()
    else:
        name = {"e1_output": W.OUT_E1, "a1_output": W.OUT_A1, "a1_log": W.OUT_A1_LOG, "s13_output": W.OUT_S13}[case]
        (ready / name).write_bytes(b"SENTINEL")
    monkeypatch.setattr(W, "run_step", lambda argv: pytest.fail("no step may run after a failed pre-check"))
    monkeypatch.setattr(S13, "main", lambda argv=None: pytest.fail("S13 must not run"))
    with pytest.raises(SystemExit, match="REFUSED: pre-checks failed") as e:
        W.main([])
    assert needle in str(e.value)
    with pytest.raises(SystemExit, match="REFUSED: pre-checks failed"):
        W.main(["--check"])
    assert W.PAIR not in S13.PAIRS


def test_the_lock_of_any_seed_blocks_the_run_even_with_all_dumps_present(ready, monkeypatch):
    for s in (0, 19):
        lock = ready / "_pieces" / f"cc_q12_ctl4_seed{s}.lock"
        lock.write_text("pid 1\n", encoding="utf-8")
        monkeypatch.setattr(W, "run_step", lambda argv: pytest.fail("must not run"))
        with pytest.raises(SystemExit, match=rf"cc_q12_ctl4_seed{s}\.lock"):
            W.main([])
        lock.unlink()


def test_prechecks_do_not_confuse_q12_ctl_and_q12_ctl4(ready):
    for s in range(20):                                           # the older 3-layer control has the same stem
        (ready / "instances" / f"cc_q12_ctl_seed{s}.npz").write_bytes(b"")
    (ready / "_pieces" / "cc_q12_ctl_seed3.lock").write_text("pid 1\n", encoding="utf-8")
    assert W.problems() == []


# ------------------------------------------------------------------------------------------ the run
def test_check_runs_nothing(ready, monkeypatch, capsys):
    monkeypatch.setattr(W, "run_step", lambda argv: pytest.fail("--check must not run a step"))
    monkeypatch.setattr(S13, "main", lambda argv=None: pytest.fail("--check must not run S13"))
    assert W.main(["--check"]) is None
    assert "pre-checks PASS" in capsys.readouterr().out and W.PAIR not in S13.PAIRS


def test_order_commands_and_s13_pair(ready, monkeypatch):
    calls = []

    def fake_step(argv):
        calls.append([str(a) for a in argv])
        name = Path(str(argv[0])).name
        out = {"cc_e1_joint_grid.py": W.OUT_E1, "cc_a1_fixed_sequence.py": W.OUT_A1}[name]
        (ready / out).write_text("{}", encoding="utf-8")
        return 0

    monkeypatch.setattr(W, "run_step", fake_step)
    s13_calls = []
    monkeypatch.setattr(S13, "main", lambda argv=None: s13_calls.append((list(argv), list(S13.PAIRS), S13.PLAN)) or "ok")
    before = _sha(S13_FILE)
    assert W.main([]) == "ok"
    assert [Path(c[0]).name for c in calls] == ["cc_e1_joint_grid.py", "cc_a1_fixed_sequence.py"]
    assert calls[0][1:] == ["--tag", "q12_ctl4"]
    assert calls[1][1:] == ["--mode", "main", "--tag", "q12_ctl4", "--log", str(ready / "log_a1_fixed_sequence_q12_ctl4.txt")]
    argv, pairs, plan = s13_calls[0]
    assert argv == ["--pair", "q12_ctl4", "q12_ts"] and ("q12_ctl4", "q12_ts") in pairs
    assert "06_audit_response_plan_v14c.md section 4" in plan and plan == W.PLAN_LABEL
    assert _sha(S13_FILE) == before and before.startswith("fcfde9b8e330cb4f")     # the module file is never edited
    assert (SCRIPTS / "cc_e1_joint_grid.py").exists() and (SCRIPTS / "cc_a1_fixed_sequence.py").exists()


def test_a_failing_step_stops_the_chain(ready, monkeypatch):
    calls = []

    def e1_fails(argv):
        calls.append(Path(str(argv[0])).name)
        return 3

    monkeypatch.setattr(W, "run_step", e1_fails)
    monkeypatch.setattr(S13, "main", lambda argv=None: pytest.fail("S13 must not run"))
    with pytest.raises(SystemExit, match="exited with code 3"):
        W.main([])
    assert calls == ["cc_e1_joint_grid.py"] and W.PAIR not in S13.PAIRS
    calls.clear()

    def a1_fails(argv):
        calls.append(Path(str(argv[0])).name)
        if "cc_e1_joint_grid.py" in str(argv[0]):
            (ready / W.OUT_E1).write_text("{}", encoding="utf-8")
            return 0
        return 1

    (ready / W.OUT_E1).unlink(missing_ok=True)
    monkeypatch.setattr(W, "run_step", a1_fails)
    with pytest.raises(SystemExit, match="exited with code 1"):
        W.main([])
    assert calls == ["cc_e1_joint_grid.py", "cc_a1_fixed_sequence.py"]


def test_a_step_that_writes_no_output_stops_the_chain(ready, monkeypatch):
    monkeypatch.setattr(W, "run_step", lambda argv: 0)
    monkeypatch.setattr(S13, "main", lambda argv=None: pytest.fail("S13 must not run"))
    with pytest.raises(SystemExit, match="finished without writing"):
        W.main([])


def test_arguments_are_refused(ready, monkeypatch):
    monkeypatch.setattr(W, "run_step", lambda argv: pytest.fail("must not run"))
    for extra in (["--dry-run"], ["--tag", "q12_ts"], ["--check", "--check"], ["x"]):
        with pytest.raises(SystemExit, match="REFUSED: this wrapper takes no arguments"):
            W.main(extra)


def test_the_hash_guard_runs_before_any_step(ready, monkeypatch):
    monkeypatch.setattr(W, "EXPECTED_SHA256_PREFIX", "0123456789abcdef")
    monkeypatch.setattr(W, "run_step", lambda argv: pytest.fail("no step may run after a failed hash guard"))
    with pytest.raises(SystemExit, match="REFUSED: SHA-256"):
        W.main([])
    assert W.PAIR not in S13.PAIRS


def test_wrapper_contains_no_analysis_code():
    tree = ast.parse((SCRIPTS / "cc_s28_q12_ctl4.py").read_text(encoding="utf-8"))
    imported = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    imported |= {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
    assert not imported & {"numpy", "scipy", "torch", "pennylane", "sklearn", "json"}, imported
