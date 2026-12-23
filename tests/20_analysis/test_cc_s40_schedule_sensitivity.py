# -*- coding: utf-8 -*-
"""Tests for scripts/20_analysis/cc_s40_schedule_sensitivity.py (S40 schedule sensitivity, plan v18c section 2).

Synthetic results folder in the test's temporary directory (fake-device snapshot, a synthetic sb_ts seed 0 dump, a
placement made from them, and the sb_ts_dn1 seed 0 dump written by the existing run_device_noise_dump.py), as in
tests/10_contract/test_device_noise.py. Needs the Qiskit environment (qs_ibm).
  * output written once; ASAP recomputation equals the dn1 dump; ASAP values equal a direct computation from the dumps;
    ALAP values present; the instances folder is unchanged
  * a dn1 dump that differs from the ASAP program stops without output; an output path under instances/ is refused
"""
from __future__ import annotations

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
import device_noise_sim as D                              # noqa: E402
import run_device_noise_dump as R                         # noqa: E402
import cc_s40_schedule_sensitivity as CS                  # noqa: E402

DEVICE = "fake_fez"
SIZES = {"dev": 6, "cal": 9, "test": 7}


@pytest.fixture(scope="module")
def snap_path(tmp_path_factory):
    return S.write_snapshot(S.snapshot_from_fake(), tmp_path_factory.mktemp("snap"))


def _synthetic(tmp_path, snap_path, monkeypatch):
    res = tmp_path / "results"
    (res / "instances").mkdir(parents=True)
    rng = np.random.default_rng(100)
    w, s = rng.normal(size=(3, 8, 3)), rng.uniform(0.5, 1.5, size=(3, 8))
    X = {sp: rng.uniform(-np.pi, np.pi, size=(n, 8)) for sp, n in SIZES.items()}
    lg = Q.logical_circuit(w)
    d = {}
    for sp in SIZES:
        d[f"p_exact_{sp}"] = D.probs2(Q.statevector_p1(lg, Q.input_angles(X[sp], s)))
        d[f"y_{sp}"] = rng.integers(0, 2, SIZES[sp]).astype(np.int8)
    d.update(weights=w, scales=s, seed=np.int64(0), n_layers=np.int64(3), readout=np.array("wire0"),
             select=np.array("bacc"), schema_version=np.array("tscale-v1"))
    with open(res / "instances" / "cc_sb_ts_seed0.npz", "xb") as f:
        np.savez_compressed(f, **d)
    monkeypatch.setattr(R, "build_inputs", lambda b, sd: {k: v.copy() for k, v in X.items()})
    pl = Q.place(snap_path, "sb_ts", 0, "mean2", n_max=2, devices=[DEVICE], results=res)
    plp = tmp_path / "placement.json"
    Q.write_json_new(plp, pl)
    assert R.main(["--tag", "sb_ts_dn1", "--seeds", "0", "--snapshot", str(snap_path), "--placement", str(plp),
                   "--placement-reading", "reference", "--results-dir", str(res), "--min-headroom-gb", "0"]) == 0
    return res, plp


def _listing(folder):
    return {p.name: (p.stat().st_size, p.stat().st_mtime_ns) for p in folder.iterdir()}


def test_sensitivity_written_once_and_asap_equals_dump(tmp_path, snap_path, monkeypatch):
    res, plp = _synthetic(tmp_path, snap_path, monkeypatch)
    before = _listing(res / "instances")
    out = tmp_path / "out" / "sens.json"
    args = ["--snapshot", str(snap_path), "--placement", str(plp), "--results-dir", str(res), "--out", str(out)]
    assert CS.main(args) == 0
    assert _listing(res / "instances") == before
    r = json.loads(out.read_text(encoding="utf-8"))
    assert r["checks"]["asap_equals_dump"]["pass"] and max(r["checks"]["asap_equals_dump"]["max_abs_diff_by_split"].values()) <= 1e-12
    assert r["noise_program"]["asap"] != r["noise_program"]["alap"] or r["noise_program"]["alap"]["n_idle_intervals"] >= 0
    with np.load(res / "instances" / "cc_sb_ts_dn1_seed0.npz") as dn, np.load(res / "instances" / "cc_sb_ts_seed0.npz") as src:
        y = np.asarray(src["y_dev"]).astype(int)
        assert r["asap"]["dev_error_rate"] == float((np.asarray(dn["p_exact_dev"]).argmax(1) != y).mean())
        x = 2 * np.asarray(src["p_exact_test"])[:, 1] - 1
        yy = 2 * np.asarray(dn["p_exact_test"])[:, 1] - 1
        assert abs(r["asap"]["margin_slope"]["test"] - float(x @ yy / (x @ x))) < 1e-12
    for key in ("dev", "cal", "test", "pooled"):
        assert isinstance(r["alap"]["margin_slope"][key], float)
        assert r["difference_alap_minus_asap"]["margin_slope"][key] == pytest.approx(
            r["alap"]["margin_slope"][key] - r["asap"]["margin_slope"][key], abs=0)
    assert r["config"]["schedules"] == ["asap", "alap"] and r["config"]["k"] == 1 and r["config"]["seed"] == 0
    with pytest.raises(SystemExit, match="already exists"):
        CS.main(args)


def test_mismatching_dump_stops_and_instances_output_refused(tmp_path, snap_path, monkeypatch):
    res, plp = _synthetic(tmp_path, snap_path, monkeypatch)
    res2 = tmp_path / "results2"
    (res2 / "instances").mkdir(parents=True)
    shutil.copy2(res / "instances" / "cc_sb_ts_seed0.npz", res2 / "instances" / "cc_sb_ts_seed0.npz")
    with np.load(res / "instances" / "cc_sb_ts_dn1_seed0.npz") as z:
        dd = {k: np.array(z[k]) for k in z.files}
    p = dd["p_exact_cal"].copy()
    p[0] = p[0] + np.array([-1e-6, 1e-6])
    dd["p_exact_cal"] = p
    with open(res2 / "instances" / "cc_sb_ts_dn1_seed0.npz", "xb") as f:
        np.savez_compressed(f, **dd)
    out = tmp_path / "o2.json"
    with pytest.raises(SystemExit, match="recomputed ASAP differs"):
        CS.main(["--snapshot", str(snap_path), "--placement", str(plp), "--results-dir", str(res2), "--out", str(out)])
    assert not out.exists()
    with pytest.raises(SystemExit, match="must not be under"):
        CS.main(["--snapshot", str(snap_path), "--placement", str(plp), "--results-dir", str(res),
                 "--out", str(res / "instances" / "x.json")])
