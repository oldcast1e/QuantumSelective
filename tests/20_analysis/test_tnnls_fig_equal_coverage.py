# -*- coding: utf-8 -*-
"""Tests for scripts/30_figures/tnnls_fig_equal_coverage.py (new figure 3, plan v14 sections 2.5 and 4.1).

Synthetic S25 / S18 style stored files only:
  * the page is 3.45 x 1.6 in, vector PDF, two panels, legend entries "Fixed read" and "CP ladder"
  * the annotated numbers equal the stored mean B and mean M_eq rounded once; inconsistent stored files stop the script
  * existing figure files with another name are never overwritten; the default output follows AIMLAB_TNNLS_FIG_DIR
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import t as tdist

ROOT = Path(__file__).resolve().parents[2]
FIGS = ROOT / "scripts" / "30_figures"
sys.path.insert(0, str(FIGS))

import tnnls_fig_equal_coverage as F  # noqa: E402

M_LIST = F.M_LIST


def _summ(x):
    x = np.asarray(x, float)
    n = len(x)
    m, sd = float(x.mean()), float(x.std(ddof=1))
    h = float(tdist.ppf(0.975, n - 1)) * sd / math.sqrt(n)
    return {"n": n, "mean": m, "sd": sd, "ci95_t": [m - h, m + h], "df": n - 1}


def _write(rd: Path, tag: str, c0, B0, M0, lo0, seed=1):
    rng = np.random.default_rng(seed)
    per25, per18 = [], []
    for s in range(20):
        c = c0 + rng.normal(0, 0.04)
        B = B0 + rng.normal(0, 30)
        cov = {str(M): float(c * (1 - (1 - lo0 / c) * np.exp(-(M - 32) / 180.0))) for M in M_LIST}
        per25.append({"seed": s, "lambda": 0.3, "dshot": 0.05, "c_lad": float(c), "B": float(B), "cov_fixed_by_M": cov})
        per18.append({"seed": s, "lambda": 0.3, "dshot": 0.05, "c_lad": float(c), "B": float(B), "reached": True,
                      "M_eq": int(M0 + rng.integers(-40, 40))})
    per_M = {str(M): _summ([r["cov_fixed_by_M"][str(M)] for r in per25]) for M in M_LIST}
    s25 = {"config": {"tag": tag, "seeds": list(range(20)), "M_list": M_LIST}, "summary": {"per_M": per_M}, "per_seed": per25}
    s18 = {"config": {"tag": tag, "seeds": list(range(20))},
           "summary": {"B": {"mean": float(np.mean([r["B"] for r in per18]))},
                       "c_lad_mean": float(np.mean([r["c_lad"] for r in per18])),
                       "M_eq": {"mean": float(np.mean([r["M_eq"] for r in per18]))}}, "per_seed": per18}
    (rd / f"cc_s25_fixed_curve_{tag}.json").write_text(json.dumps(s25), encoding="utf-8")
    (rd / f"cc_s18_equal_coverage_shots_{tag}.json").write_text(json.dumps(s18), encoding="utf-8")
    return s25, s18


@pytest.fixture()
def stored(tmp_path):
    rd = tmp_path / "res"
    rd.mkdir()
    _write(rd, "q12_ts", 0.80, 265.0, 697.0, 0.30)
    _write(rd, "sb_ts", 0.77, 247.0, 668.0, 0.25, seed=2)
    return rd


def test_figure_size_pdf_and_annotations(stored, tmp_path):
    out, png = tmp_path / "fig3_equal_coverage.pdf", tmp_path / "preview.png"
    assert F.main(["--results-dir", str(stored), "--out", str(out), "--preview", str(png)]) == 0
    assert out.exists() and png.exists() and out.read_bytes()[:4] == b"%PDF"
    import re
    box = re.search(rb"/MediaBox\s*\[\s*0\s+0\s+([0-9.]+)\s+([0-9.]+)\s*\]", out.read_bytes())
    w, h = float(box.group(1)) / 72, float(box.group(2)) / 72
    assert abs(w - 3.45) < 0.01 and abs(h - 1.6) < 0.01
    data = {t: F.load(t, stored) for t, _ in F.TAGS}
    for tag, _ in F.TAGS:
        sB, sM = F.annotation_strings(data[tag])
        assert sB == f"{data[tag]['stored']['B_mean']:.0f}" and sM == f"{data[tag]['stored']['M_eq_mean']:.0f}"


def test_load_recomputes_means_and_band_from_per_seed_values(stored):
    d = F.load("q12_ts", stored)
    s25 = json.loads((stored / "cc_s25_fixed_curve_q12_ts.json").read_text(encoding="utf-8"))
    x = np.array([[r["cov_fixed_by_M"][str(M)] for M in M_LIST] for r in s25["per_seed"]])
    assert np.allclose(d["mean"], x.mean(axis=0), atol=1e-12)
    assert d["B"][1] < d["B"][0] < d["B"][2] and d["c_lad"][1] < d["c_lad"][0] < d["c_lad"][2]
    assert all(lo <= m <= hi for lo, m, hi in zip(d["lo"], d["mean"], d["hi"]))


@pytest.mark.parametrize("what", ["c_lad", "seeds", "stored_mean_B", "stored_mean_Meq", "per_M_mean", "not_reached", "M_list"])
def test_inconsistent_stored_files_stop_the_script(stored, tmp_path, what):
    p25, p18 = stored / "cc_s25_fixed_curve_q12_ts.json", stored / "cc_s18_equal_coverage_shots_q12_ts.json"
    s25, s18 = json.loads(p25.read_text(encoding="utf-8")), json.loads(p18.read_text(encoding="utf-8"))
    if what == "c_lad":
        s18["per_seed"][3]["c_lad"] += 1e-6
    elif what == "seeds":
        s25["per_seed"][3]["seed"] = 33
    elif what == "stored_mean_B":
        s18["summary"]["B"]["mean"] += 0.5
    elif what == "stored_mean_Meq":
        s18["summary"]["M_eq"]["mean"] += 1.0
    elif what == "per_M_mean":
        s25["summary"]["per_M"]["256"]["mean"] += 1e-6
    elif what == "not_reached":
        s18["per_seed"][0]["reached"] = False
    else:
        s25["config"]["M_list"] = M_LIST[:-1]
    p25.write_text(json.dumps(s25), encoding="utf-8")
    p18.write_text(json.dumps(s18), encoding="utf-8")
    out = tmp_path / "fig3_equal_coverage.pdf"
    with pytest.raises(AssertionError):
        F.main(["--results-dir", str(stored), "--out", str(out), "--preview", "none"])
    assert not out.exists()


def test_annotation_would_fail_if_it_were_not_the_stored_mean(stored, tmp_path, monkeypatch):
    monkeypatch.setattr(F, "annotation_strings", lambda d: ("265", "697"))      # hard-coded numbers that are not the stored means
    data = {t: F.load(t, stored) for t, _ in F.TAGS}
    real = {t: (f"{data[t]['stored']['B_mean']:.0f}", f"{data[t]['stored']['M_eq_mean']:.0f}") for t, _ in F.TAGS}
    if any(v != ("265", "697") for v in real.values()):
        with pytest.raises(AssertionError, match="annotated numbers"):
            F.draw(data, tmp_path / "x.pdf", None)


def test_other_named_existing_file_is_never_overwritten_and_env_default(stored, tmp_path, monkeypatch):
    existing = tmp_path / "fig3_mixtures.pdf"
    existing.write_bytes(b"keep")
    with pytest.raises(SystemExit, match="REFUSED"):
        F.main(["--results-dir", str(stored), "--out", str(existing), "--preview", "none"])
    assert existing.read_bytes() == b"keep"
    assert F.OUT_NAME == "fig3_equal_coverage.pdf" and F.DEFAULT_PREVIEW.parent.name == "candidates"
    import importlib
    monkeypatch.setenv("AIMLAB_TNNLS_FIG_DIR", str(tmp_path / "figdir"))
    mod = importlib.reload(F)
    assert mod.FIG_DIR == tmp_path / "figdir"
    monkeypatch.delenv("AIMLAB_TNNLS_FIG_DIR")
    mod = importlib.reload(F)
    assert mod.FIG_DIR.name == "Figure" and mod.FIG_DIR.parent.name.startswith("TNNLS_INIT_2027")
