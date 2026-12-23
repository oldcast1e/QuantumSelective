# -*- coding: utf-8 -*-
"""Tests for scripts/20_analysis/cc_s13_q12_ctl.py (plan v12 section 2.3 item 2, audit change G1).

No q12_ctl data is read or written. Every call that reaches cc_s13_common_target.main() has its results directory
redirected to a temporary folder first, where the output already exists, so main() refuses before opening any dump.

  * hash guard: passes on the current file, stops on a wrong prefix and on a modified copy, and a failed guard
    appends nothing and never reaches cc_s13_common_target.main()
  * the pair is appended only in the wrapper's process; the module file on disk is byte-identical before and after
    (SHA-256), and a fresh process still refuses the pair
  * the appended pair is accepted by cc_s13_common_target.main() (it gets as far as the overwrite refusal)
  * the wrapper refuses to overwrite an existing output and refuses extra arguments
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import ast
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts" / "20_analysis"
sys.path.insert(0, str(SCRIPTS))

import cc_s13_common_target as S13  # noqa: E402
import cc_s13_q12_ctl as W  # noqa: E402

S13_FILE = SCRIPTS / "cc_s13_common_target.py"
REAL_OUTPUT = ROOT / "results" / W.OUTPUT_NAME


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _real_output_state():
    """None while the real output does not exist, else its mtime. Only metadata is read, never the content."""
    return REAL_OUTPUT.stat().st_mtime_ns if REAL_OUTPUT.exists() else None


@pytest.fixture
def isolated_s13(tmp_path, monkeypatch):
    """cc_s13_common_target with PAIRS/PLAN restored afterwards and RESULTS pointing at an empty temp folder."""
    res = tmp_path / "results"
    res.mkdir()
    monkeypatch.setattr(S13, "PAIRS", list(S13.PAIRS))
    monkeypatch.setattr(S13, "PLAN", S13.PLAN)
    monkeypatch.setattr(S13, "RESULTS", res)
    assert Path(S13.RESULTS) == res and res != ROOT / "results"
    return res


# ------------------------------------------------------------------------------------------ hash guard
def test_hash_guard_passes_on_current_module():
    digest = W.check_module_hash()
    assert digest.startswith("fcfde9b8e330cb4f") and digest == _sha(S13_FILE)


def test_hash_guard_stops_on_wrong_prefix():
    with pytest.raises(SystemExit, match="REFUSED: SHA-256 of cc_s13_common_target.py"):
        W.check_module_hash(prefix="0000000000000000")


def test_hash_guard_stops_on_modified_copy(tmp_path):
    copy = tmp_path / "cc_s13_common_target.py"
    copy.write_bytes(S13_FILE.read_bytes() + b"\n# one extra line\n")
    with pytest.raises(SystemExit, match="REFUSED: SHA-256"):
        W.check_module_hash(path=copy)
    ok = tmp_path / "same.py"
    ok.write_bytes(S13_FILE.read_bytes())
    assert W.check_module_hash(path=ok).startswith(W.EXPECTED_SHA256_PREFIX)


def test_failed_guard_appends_nothing_and_never_calls_main(isolated_s13, monkeypatch):
    def _must_not_run(argv=None):
        raise AssertionError("cc_s13_common_target.main must not be called after a failed hash guard")

    monkeypatch.setattr(S13, "main", _must_not_run)
    monkeypatch.setattr(W, "EXPECTED_SHA256_PREFIX", "0123456789abcdef")
    plan_before, pairs_before = S13.PLAN, list(S13.PAIRS)
    with pytest.raises(SystemExit, match="REFUSED: SHA-256"):
        W.main([])
    assert S13.PAIRS == pairs_before and W.PAIR not in S13.PAIRS and S13.PLAN == plan_before


# ------------------------------------------------------------------------ pair added in the wrapper's process only
_CHILD = r"""
import hashlib, json, sys
from pathlib import Path
scripts = Path(sys.argv[2])
sys.path.insert(0, str(scripts))
mode = sys.argv[1]
import cc_s13_common_target as S13
out = {"mode": mode, "plan_at_import": S13.PLAN, "pairs_at_import": [list(p) for p in S13.PAIRS]}
if mode == "wrapper":
    import cc_s13_q12_ctl as W
    out["pairs_after_importing_wrapper"] = [list(p) for p in S13.PAIRS]
    W.prepare()
    out["pairs_after_prepare"] = [list(p) for p in S13.PAIRS]
    out["plan_after_prepare"] = S13.PLAN
    out["wrapper_plan_label"] = W.PLAN_LABEL
else:
    try:
        S13.main(["--pair", "q12_ctl", "q12_ts"])
        out["refusal"] = None
    except SystemExit as e:
        out["refusal"] = str(e)
out["module_file"] = str(Path(S13.__file__).resolve())
out["sha256"] = hashlib.sha256(Path(S13.__file__).read_bytes()).hexdigest()
print("JSON>" + json.dumps(out))
"""


def _run_child(tmp_path: Path, mode: str) -> dict:
    script = tmp_path / "child.py"
    script.write_text(_CHILD, encoding="utf-8")
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONDONTWRITEBYTECODE": "1"}
    r = subprocess.run([sys.executable, str(script), mode, str(SCRIPTS)], capture_output=True, text=True,
                       encoding="utf-8", timeout=300, env=env, cwd=str(tmp_path))
    assert r.returncode == 0, r.stderr[-2000:]
    line = next(l for l in r.stdout.splitlines() if l.startswith("JSON>"))
    return json.loads(line[len("JSON>"):])


def test_pair_added_only_in_wrapper_process_and_module_file_unchanged(tmp_path):
    before = _sha(S13_FILE)
    assert before.startswith("fcfde9b8e330cb4f")
    planned = [["sb", "sb_ts"], ["q12", "q12_ts"], ["sb_ctl", "sb_ts"], ["sb_ctl4", "sb_ts"]]
    wrapped = _run_child(tmp_path, "wrapper")
    # importing the wrapper changes nothing; prepare() adds the pair and the plan label in that process
    assert wrapped["pairs_at_import"] == planned and wrapped["pairs_after_importing_wrapper"] == planned
    assert wrapped["pairs_after_prepare"] == planned + [["q12_ctl", "q12_ts"]]
    assert wrapped["plan_after_prepare"] == wrapped["wrapper_plan_label"]
    assert "06_audit_response_plan_v12.md section 2.3" in wrapped["plan_after_prepare"]
    assert wrapped["plan_after_prepare"] != wrapped["plan_at_import"]
    assert wrapped["sha256"] == before
    # a fresh process afterwards sees the original module: four pairs, v11 label, and the new pair is refused
    plain = _run_child(tmp_path, "plain")
    assert plain["pairs_at_import"] == planned and plain["plan_at_import"] == wrapped["plan_at_import"]
    assert "06_audit_response_plan_v11.md" in plain["plan_at_import"]
    assert plain["refusal"] is not None and plain["refusal"].startswith("REFUSED: pair (q12_ctl, q12_ts)")
    assert Path(plain["module_file"]) == S13_FILE.resolve() == Path(wrapped["module_file"])
    # the file on disk is byte-identical, and so is this process's copy of the pair list
    assert _sha(S13_FILE) == before == plain["sha256"]
    assert W.PAIR not in S13.PAIRS


def test_wrapper_contains_no_analysis_code():
    tree = ast.parse((SCRIPTS / "cc_s13_q12_ctl.py").read_text(encoding="utf-8"))
    imported = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    imported |= {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
    assert not imported & {"numpy", "scipy", "torch", "pennylane", "sklearn"}


# ------------------------------------------------------------------ the pair is accepted; overwrite and arguments refused
def test_appended_pair_is_accepted_by_s13_and_reaches_the_overwrite_refusal(isolated_s13):
    out = isolated_s13 / W.OUTPUT_NAME
    out.write_bytes(b"SENTINEL")
    real_before = _real_output_state()
    with pytest.raises(SystemExit, match="REFUSED: pair"):          # before the wrapper: pair not planned
        S13.main(list(W.S13_ARGV))
    W.prepare()
    with pytest.raises(SystemExit, match="REFUSED: output .* already exists") as e:
        S13.main(list(W.S13_ARGV))                                  # now: pair accepted, stops at the output check
    assert "REFUSED: pair" not in str(e.value)
    assert out.read_bytes() == b"SENTINEL" and _real_output_state() == real_before


def test_wrapper_refuses_to_overwrite_existing_output(isolated_s13, monkeypatch):
    out = isolated_s13 / W.OUTPUT_NAME
    out.write_bytes(b"SENTINEL")
    real_before = _real_output_state()
    calls = []
    monkeypatch.setattr(S13, "main", lambda argv=None: calls.append(argv))
    with pytest.raises(SystemExit, match="REFUSED: output .* already exists"):
        W.main([])
    assert calls == [] and out.read_bytes() == b"SENTINEL"
    assert W.PAIR in S13.PAIRS                                      # the hash guard and prepare() ran first
    out.unlink()                                                    # without the output, the wrapper calls main once
    W.main([])
    assert calls == [["--pair", "q12_ctl", "q12_ts"]] and not out.exists() and _real_output_state() == real_before
    assert W.OUTPUT_NAME == "cc_s13_common_target_q12_ctl_vs_q12_ts.json"


def test_wrapper_refuses_arguments(isolated_s13, monkeypatch):
    monkeypatch.setattr(S13, "main", lambda argv=None: pytest.fail("main must not run"))
    for extra in (["--dry-run"], ["--out-dir", "somewhere"], ["--pair", "sb", "sb_ts"]):
        with pytest.raises(SystemExit, match="REFUSED: this wrapper takes no arguments"):
            W.main(extra)
    assert W.PAIR not in S13.PAIRS
