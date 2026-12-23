# -*- coding: utf-8 -*-
"""Tests for scripts/20_analysis/cc_s10_vq_ladder.py (S10, plan v11 section 3.3).

Synthetic inputs, plus regression against STORED values only (no new quantity is computed on a real dump):
  * the validation-quantile rule by hand: accept, defer, escalate then accept, escalate then defer,
    unresolved at the last stage, strict inequalities, the 64-shot count is never read
  * widths: the 128/256/512 widths equal cc_a4_baselines.asvqc_margins exactly; the 1024 width continues the
    same generator with a 512-shot increment; real-dump widths equal the stored A4 widths
  * (ga) CP ladder on 128..1024 at level delta_shot/4 equals a hand loop and never reads the 64 count
  * faithfulness (i), (ii), (iii) by hand; the wording-rule branches
  * (na) on real dumps equals analyze_seed(d)["ladder"] and the stored A2 / S6 records within 1e-12
  * the driver: output written through a temporary file, refusal to overwrite, --label, aborts on a stored
    mismatch, the confirmation tags read the stored S6 file
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "20_analysis"))

import cc_a2_real_task_gain as A2  # noqa: E402
import cc_a4_baselines as A4  # noqa: E402
import cc_e2_heterogeneity as E2  # noqa: E402
import cc_s10_vq_ladder as S10  # noqa: E402
from cc_risk_control import cp_bounds, margin_interval  # noqa: E402

RESULTS = ROOT / "results"


def _one(counts):
    """A one-input trajectory: cumulative counts at 64, 128, 256, 512, 1024."""
    return [np.array([float(c)]) for c in counts]


def _m(m128, m256=None, m512=None, m1024=None):
    m256 = m128 if m256 is None else m256
    m512 = m256 if m512 is None else m512
    m1024 = m512 if m1024 is None else m1024
    return {128: m128, 256: m256, 512: m512, 1024: m1024}


# ----------------------------------------------------------------------------------- the rule by hand
def test_vq_accept_at_first_stage_and_64_not_read():
    # k128 = 120: p_hat = 0.9375, lower margin 2 (0.4375 - 0.05) = 0.775 > 0.5 -> accept at 128, label 1
    for k64 in (0, 32, 64):
        a, p, s = S10.vq_decide(_one([k64, 120, 240, 480, 960]), 0.5, _m(0.05))
        assert a[0] and p[0] == 1 and s[0] == 128
    # label 0 side: k128 = 8, p_hat = 0.0625
    a, p, s = S10.vq_decide(_one([64, 8, 16, 32, 64]), 0.5, _m(0.05))
    assert a[0] and p[0] == 0 and s[0] == 128


def test_vq_defer_at_first_stage():
    # k128 = 66: p_hat = 0.515625, upper margin 2 (0.015625 + 0.05) = 0.13125 < 0.5 -> defer at 128
    a, p, s = S10.vq_decide(_one([32, 66, 132, 264, 528]), 0.5, _m(0.05))
    assert (not a[0]) and s[0] == 128


def test_vq_escalate_then_accept():
    # 128: p_hat 0.703125, lower 0.20625 <= 0.3 < upper 0.60625 -> continue; 256: lower 0.30625 > 0.3 -> accept
    a, p, s = S10.vq_decide(_one([45, 90, 180, 360, 720]), 0.3, _m(0.10, 0.05))
    assert a[0] and p[0] == 1 and s[0] == 256


def test_vq_escalate_then_defer():
    # 128: p_hat 0.6015625, lower 0, upper 0.603125 > 0.6 -> continue; 256: upper 0.403125 < 0.6 -> defer
    a, p, s = S10.vq_decide(_one([38, 77, 154, 308, 616]), 0.6, _m(0.20, 0.10, 0.02, 0.01))
    assert (not a[0]) and s[0] == 256


def test_vq_unresolved_at_last_stage():
    # p_hat 0.6484375 at every stage, width 0.06, lambda 0.3: lower 0.176875 < 0.3 < upper 0.416875
    a, p, s = S10.vq_decide(_one([41, 83, 166, 332, 664]), 0.3, _m(0.06))
    assert (not a[0]) and s[0] == 1024


def test_vq_strict_inequalities():
    # lower margin exactly equal to lambda (2 (0.25 - 0.125) = 0.25) does not accept; continues
    a, p, s = S10.vq_decide(_one([48, 96, 192, 384, 768]), 0.25, _m(0.125, 0.0625))
    assert a[0] and s[0] == 256                      # accepted only at 256 (lower 0.375)
    a, p, s = S10.vq_decide(_one([48, 96, 192, 384, 768]), 0.25, _m(0.125))
    assert (not a[0]) and s[0] == 1024               # equality at every stage: never accepted
    # upper margin exactly equal to lambda (2 (0.0625 + 0.0625) = 0.25) does not defer
    a, p, s = S10.vq_decide(_one([36, 72, 144, 288, 576]), 0.25, _m(0.0625))
    assert (not a[0]) and s[0] == 1024


def test_vq_vectorised_equals_one_by_one():
    rng = np.random.default_rng(31)
    p1 = 0.5 + 0.5 * rng.beta(1.2, 0.8, 500) * rng.choice([-1, 1], 500)
    traj = E2.ladder_sim(np.stack([1 - p1, p1], 1), np.random.default_rng(32))
    m = _m(0.08, 0.05, 0.035, 0.025)
    for lam in (0.05, 0.3, 0.7):
        A, P, S = S10.vq_decide(traj, lam, m)
        for i in range(0, 500, 37):
            a, p, s = S10.vq_decide([t[i:i + 1] for t in traj], lam, m)
            assert a[0] == A[i] and s[0] == S[i] and (not a[0] or p[0] == P[i])


# ----------------------------------------------------------------------------------- widths
@pytest.mark.parametrize("seed", [0, 7])
def test_widths_first_three_equal_asvqc_margins(seed):
    rng = np.random.default_rng(100 + seed)
    p1 = rng.uniform(0, 1, 300)
    mine = S10.vq_margins(p1, 20, np.random.default_rng(4000 + seed))
    a4 = A4.asvqc_margins(p1, 20, np.random.default_rng(4000 + seed))
    for b in S10.BETAS:
        for S in (128, 256, 512):
            assert mine[float(b)][S] == a4[float(b)][S]
    # the 1024 width: fourth increment of 512 shots from the same generator, numpy default quantile
    g = np.random.default_rng(4000 + seed)
    k = np.zeros((20, 300))
    for inc in (128, 128, 256, 512):
        k = k + g.binomial(inc, np.broadcast_to(p1, (20, 300)))
    err = np.abs(k / 1024 - p1[None, :]).ravel()
    for b in S10.BETAS:
        assert mine[float(b)][1024] == float(np.quantile(err, b))
    # widths shrink with the stage on average and grow with beta
    for b in S10.BETAS:
        assert mine[float(b)][1024] < mine[float(b)][128]
    for S in S10.VQ_STAGES:
        assert mine[0.90][S] <= mine[0.95][S] <= mine[0.99][S]


@pytest.mark.parametrize("tag,seed", [("sb_ts", 0), ("q12_ts", 3)])
def test_widths_equal_stored_a4_on_real_dev(tag, seed):
    stored = RESULTS / f"cc_a4_baselines_{tag}.json"
    if not stored.exists():
        pytest.skip("stored A4 result missing")
    rows = {int(r["seed"]): r for r in json.loads(stored.read_text(encoding="utf-8"))["per_seed"]}
    d = np.load(RESULTS / "instances" / f"cc_{tag}_seed{seed}.npz")
    mine = S10.vq_margins(d["p_exact_dev"][:, 1], 20, np.random.default_rng(4000 + seed))
    for b, mm in rows[seed]["asvqc_margins"].items():
        for S, v in mm.items():
            assert abs(mine[float(b)][int(S)] - v) <= 1e-15


# ----------------------------------------------------------------------------------- (ga) CP ladder
def test_cp4_equals_hand_loop_and_ignores_64():
    rng = np.random.default_rng(41)
    p1 = 0.5 + 0.5 * rng.beta(1.2, 0.8, 800) * rng.choice([-1, 1], 800)
    traj = E2.ladder_sim(np.stack([1 - p1, p1], 1), np.random.default_rng(42))
    traj2 = [np.zeros_like(traj[0])] + traj[1:]
    for lam, dsh in ((0.1, 0.05), (0.4, 0.01), (0.7, 0.10)):
        a, p, s = S10.cp4_decide(A4.ShotStream(traj), lam, dsh)
        a2, p2, s2 = S10.cp4_decide(A4.ShotStream(traj2), lam, dsh)
        assert np.array_equal(a, a2) and np.array_equal(s, s2) and np.array_equal(p[a], p2[a2])
        acc = np.zeros(800, bool)
        done = np.zeros(800, bool)
        sh = np.full(800, 1024.0)
        lab = np.zeros(800, np.int8)
        for M, k in zip((128, 256, 512, 1024), traj[1:]):
            lo, hi = cp_bounds(k, M, dsh / 4)
            und, ove = margin_interval(lo, hi)
            aa = (~done) & (und > lam)
            dd = (~done) & (ove < lam) & (~aa)
            acc |= aa
            lab[aa] = (k[aa] / M >= 0.5)
            sh[aa | dd] = M
            done |= aa | dd
        assert np.array_equal(a, acc) and np.array_equal(s, sh) and np.array_equal(p[a], lab[acc])


# ----------------------------------------------------------------------------------- measures
def test_faithfulness_hand_example():
    p1 = np.array([0.9, 0.55, 0.45, 0.2, 0.6, 0.5])
    acc = np.array([True, True, True, True, False, True])
    pred = np.array([1, 1, 1, 0, 1, 0])
    # lam = 0.3: |2p-1| = 0.8, 0.1, 0.1, 0.6, 0.2, 0.0 -> (i) inputs 1, 2, 5 (accepted ones)
    # (ii) label vs 1{p >= 1/2} = 1, 1, 0, 0, 1, 1: input 2 (pred 1 vs 0) and input 5 (pred 0 vs 1)
    f = S10.faithfulness(acc, pred, p1, 0.3)
    assert f["n_accepted"] == 5 and f["n_i"] == 3 and f["n_ii"] == 2 and f["n_iii"] == 3
    assert f["rate_iii"] == 3 / 5
    f0 = S10.faithfulness(np.zeros(6, bool), pred, p1, 0.3)
    assert f0["n_accepted"] == 0 and f0["rate_i"] is None


@pytest.mark.parametrize("cov,sh,expect", [
    ((0.01, 0.03), (-20.0, -5.0), "VQ_better"),
    ((-0.03, -0.01), (5.0, 20.0), "CP_better"),
    ((0.01, 0.03), (-5.0, 20.0), "trade_off (only one"),
    ((-0.01, 0.03), (5.0, 20.0), "trade_off (only one"),
    ((0.01, 0.03), (5.0, 20.0), "trade_off (both intervals exclude 0, directions mixed)"),
    ((-0.03, -0.01), (-20.0, -5.0), "trade_off (both intervals exclude 0, directions mixed)"),
    ((-0.01, 0.01), (-5.0, 5.0), "not_covered_by_plan"),
])
def test_wording_branch(cov, sh, expect):
    assert S10.wording_branch(cov, sh).startswith(expect)
    assert S10.wording_branch(None, sh).startswith("no_interval")


# ----------------------------------------------------------------------------------- (na) on real dumps
@pytest.mark.parametrize("tag,seeds,kind", [("sb_ts", [0, 1], "a2"), ("sb_ts_cf", [20], "s6")])
def test_manuscript_family_reproduces_stored(tag, seeds, kind):
    stored = RESULTS / (f"cc_a2_real_task_gain_{tag}.json" if kind == "a2" else f"cc_s6_early_deferral_{tag}.json")
    if not stored.exists():
        pytest.skip("stored result missing")
    st = {int(r["seed"]): (r["ladder"] if kind == "a2" else r["policies"]["E"])
          for r in json.loads(stored.read_text(encoding="utf-8"))["per_seed"]}
    for s in seeds:
        d = np.load(RESULTS / "instances" / f"cc_{tag}_seed{s}.npz")
        alpha = A2.ALPHA_SCALE * float((d["p_exact_dev"].argmax(1) != d["y_dev"].astype(int)).mean())
        trc = E2.ladder_sim(d["p_exact_cal"], np.random.default_rng(1000 + s))
        trt = E2.ladder_sim(d["p_exact_test"], np.random.default_rng(2000 + s))
        rec = S10.manuscript_family(d, trc, trt, alpha)
        mine = {k: rec[k] for k in S10.LADDER_KEYS if k in rec}
        if kind == "a2":
            assert mine == A2.analyze_seed(d)["ladder"]
        for k in S10.LADDER_KEYS:
            if k not in st[s]:
                continue
            if isinstance(st[s][k], bool) or k == "cal_accepted":
                assert mine[k] == st[s][k]
            else:
                assert abs(float(mine[k]) - float(st[s][k])) <= 1e-12


# ----------------------------------------------------------------------------------- driver
def _make_dumps(rd: Path, tag: str, seeds, n=(200, 500, 400), stored="a2"):
    inst = rd / "instances"
    inst.mkdir(parents=True, exist_ok=True)
    per_seed = []
    for s in seeds:
        rng = np.random.default_rng(900 + s)
        arrays = {"seed": np.array(s)}
        for name, m in zip(("dev", "cal", "test"), n):
            p1 = 0.5 + 0.5 * rng.beta(1.6, 0.6, m) * rng.choice([-1, 1], m)
            y = (rng.random(m) < p1).astype(int)
            arrays[f"p_exact_{name}"] = np.stack([1 - p1, p1], 1)
            arrays[f"y_{name}"] = y
        np.savez(inst / f"cc_{tag}_seed{s}.npz", **arrays)
        lad = A2.analyze_seed(np.load(inst / f"cc_{tag}_seed{s}.npz"))
        per_seed.append({"seed": s, "ladder": lad["ladder"]} if stored == "a2"
                        else {"seed": s, "policies": {"E": lad["ladder"]}})
    name = f"cc_a2_real_task_gain_{tag}.json" if stored == "a2" else f"cc_s6_early_deferral_{tag}.json"
    (rd / name).write_text(json.dumps({"per_seed": per_seed}), encoding="utf-8")


def test_driver_tempfile_refusal_label(tmp_path, monkeypatch):
    monkeypatch.setitem(S10.TAG_SEEDS, "sb_ts", [0, 1])
    rd = tmp_path / "res"
    _make_dumps(rd, "sb_ts", [0, 1])
    od = tmp_path / "out"
    od.mkdir()
    writes, renames = [], []
    orig_write, orig_replace = Path.write_text, Path.replace

    def rec_write(self, *a, **k):
        writes.append(self.name)
        return orig_write(self, *a, **k)

    def rec_replace(self, target):
        renames.append((self.name, Path(target).name))
        return orig_replace(self, target)

    monkeypatch.setattr(Path, "write_text", rec_write)
    monkeypatch.setattr(Path, "replace", rec_replace)
    out = S10.main(["--tag", "sb_ts", "--results-dir", str(rd), "--out-dir", str(od)])
    monkeypatch.setattr(Path, "write_text", orig_write)
    monkeypatch.setattr(Path, "replace", orig_replace)
    assert writes == ["cc_s10_vq_ladder_sb_ts.json.tmp"]
    assert renames == [("cc_s10_vq_ladder_sb_ts.json.tmp", "cc_s10_vq_ladder_sb_ts.json")]
    f = od / "cc_s10_vq_ladder_sb_ts.json"
    b1 = f.read_bytes()
    js = json.loads(b1)
    assert set(js["provenance"]["script_and_modules_sha256"]) == set(S10.MODULES)
    assert set(js["summary"]["families"]) == {"VQ", "CP4", "CPM"}
    assert js["checks"]["CPM_vs_stored"]["max_abs_diff"] <= 1e-12
    for r in out["per_seed"]:
        assert set(r["widths"]) == {"0.9", "0.95", "0.99"}
    with pytest.raises(SystemExit, match="REFUSED: output .* already exists"):
        S10.main(["--tag", "sb_ts", "--results-dir", str(rd), "--out-dir", str(od)])
    assert f.read_bytes() == b1
    S10.main(["--tag", "sb_ts", "--label", "rerun1", "--results-dir", str(rd), "--out-dir", str(od)])
    assert (od / "cc_s10_vq_ladder_sb_ts_rerun1.json").read_bytes() == b1
    with pytest.raises(SystemExit, match="--label must be"):
        S10.main(["--tag", "sb_ts", "--label", "a-b", "--results-dir", str(rd), "--out-dir", str(od)])


def test_driver_aborts_on_stored_mismatch(tmp_path, monkeypatch):
    monkeypatch.setitem(S10.TAG_SEEDS, "sb_ts", [0, 1])
    rd = tmp_path / "res"
    _make_dumps(rd, "sb_ts", [0, 1])
    p = rd / "cc_a2_real_task_gain_sb_ts.json"
    st = json.loads(p.read_text(encoding="utf-8"))
    lad = next(r["ladder"] for r in st["per_seed"] if r["ladder"]["certified"])
    lad["test_cov"] += 1e-9
    p.write_text(json.dumps(st), encoding="utf-8")
    with pytest.raises(SystemExit, match="CPM differs from"):
        S10.main(["--tag", "sb_ts", "--results-dir", str(rd), "--out-dir", str(tmp_path / "o")])
    assert not (tmp_path / "o" / "cc_s10_vq_ladder_sb_ts.json").exists()


def test_driver_confirmation_tag_reads_stored_s6(tmp_path, monkeypatch):
    monkeypatch.setitem(S10.TAG_SEEDS, "sb_ts_cf", [20])
    rd = tmp_path / "res"
    _make_dumps(rd, "sb_ts_cf", [20], stored="s6")
    od = tmp_path / "out"
    od.mkdir()
    out = S10.main(["--tag", "sb_ts_cf", "--results-dir", str(rd), "--out-dir", str(od)])
    assert out["checks"]["CPM_vs_stored"]["file"] == "cc_s6_early_deferral_sb_ts_cf.json"
    assert out["checks"]["CPM_vs_stored"]["kind"] == "per_seed[].policies.E"


def test_seed_table_and_refusals(tmp_path, monkeypatch):
    assert S10.TAG_SEEDS == {"q12_ts": list(range(20)), "sb_ts": list(range(20)),
                             "q12_ts_cf": list(range(20, 30)), "sb_ts_cf": list(range(20, 40))}
    with pytest.raises(SystemExit, match="REFUSED: dump seeds"):
        S10.main(["--tag", "sb_ts", "--results-dir", str(tmp_path), "--out-dir", str(tmp_path)])
    od = tmp_path / "o"
    od.mkdir()
    (od / "cc_s10_vq_ladder_q12_ts.json").write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit, match="REFUSED: output"):
        S10.main(["--tag", "q12_ts", "--results-dir", str(tmp_path), "--out-dir", str(od)])
    assert (od / "cc_s10_vq_ladder_q12_ts.json").read_text(encoding="utf-8") == "{}"
