# -*- coding: utf-8 -*-
"""S40 independent verification (read-only).

Recomputes selected numbers of docs/02_evidence/53_s40_device_noise_results_v01.md from the per-seed
dumps results/instances/cc_<tag>_seed<k>.npz, and compares them with (a) the document text and
(b) the stored JSON outputs.

Independence rules (task statement):
  * Does not import or copy results/summary code of run_s40_chain.py or cc_s40_doc.py.
  * The certification and deployment procedures (CP bounds, margin interval, fixed read, ladder read,
    binomial p-value, lambda-descending fixed sequence, Bonferroni, budget selection, test deployment)
    are re-implemented here from the definitions in cc_risk_control.py, cc_e1_joint_grid.py and
    cc_a1_fixed_sequence.py (definitions read, code not imported for the main computation).
  * cc_a1_fixed_sequence (module A1) is imported ONLY in `helper_crosscheck()` to confirm that this
    re-implementation equals the main-line helpers on two dumps (grid counts, p-values, certification,
    deployment). Nothing else is imported from the project.

Output goes to --out-dir (outside results/). Nothing under results/ is written.
CPU only.
"""
from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import argparse
import datetime as dt
import hashlib
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import beta, binom
from scipy.stats import t as tdist

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
INST = RESULTS / "instances"
DOC = ROOT / "docs" / "02_evidence" / "53_s40_device_noise_results_v01.md"
PLAN = ROOT / "docs" / "03_protocols" / "06_audit_response_plan_v18c.md"

# ------------------------------------------------------------------------------------------ constants
STAGES = [64, 128, 256, 512, 1024]
INCR = [64, 64, 128, 256, 512]
MMAX = 1024
LAMS = np.round(np.linspace(0.02, 0.60, 20), 4)
DSH = [0.01, 0.05, 0.10]
FIXED = [64, 128, 256, 512, 1024]
POL = [f"M{M}" for M in FIXED] + ["ladder"]
BUDGETS = [64, 128, 256, 512, 1024]
DELTA = 0.10
N_CH, N_LAM = 18, 20
LEVEL = {"fs_d54": DELTA / 54, "bonf_d360": DELTA / 360}
CHAIN_LABELS = [f"{p}|dshot={d}" for p in POL for d in DSH]
NOISE_TAGS = ["sb_ts_dn1", "sb_ts_dn3", "mg_ts_dn1", "mg_ts_dn3"]
BASE_OF = {"sb_ts_dn1": "sb_ts", "sb_ts_dn3": "sb_ts", "mg_ts_dn1": "mg_ts", "mg_ts_dn3": "mg_ts"}
BASE_TAGS = ["sb_ts", "mg_ts"]
ALL_TAGS = NOISE_TAGS + BASE_TAGS
LOW_MARGIN = 0.2
SEEDS = list(range(20))


# ------------------------------------------------------------------------------------------ reporting
class Tally:
    def __init__(self):
        self.c = defaultdict(Counter)
        self.mismatch = []
        self.notation = []
        self.unverified = []

    def ok(self, check, item, stored, recomputed, same, note=""):
        if same:
            self.c[check]["match"] += 1
        else:
            self.c[check]["mismatch"] += 1
            self.mismatch.append({"check": check, "item": item, "stored": stored, "recomputed": recomputed,
                                  "note": note})
        return same

    def notation_diff(self, check, item, stored, recomputed, note=""):
        self.c[check]["notation"] += 1
        self.notation.append({"check": check, "item": item, "stored": stored, "recomputed": recomputed,
                              "note": note})

    def unver(self, check, item, reason):
        self.c[check]["unverified"] += 1
        self.unverified.append({"check": check, "item": item, "reason": reason})


T = Tally()
LOG: list[str] = []


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.append(s)


def md_table(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for r in rows:
        out.append("| " + " | ".join(str(c).replace("|", " / ") for c in r) + " |")
    return "\n".join(out)


def f4(x):
    return f"{x:.4f}"


def s4(x):
    return f"{x:+.4f}"


def yn(b):
    return "일치" if b else "불일치"


def disp(label):
    """Chain label for markdown tables (the raw label contains a pipe character)."""
    return label.replace("|dshot=", ", delta_shot ")


def sha256_file(p):
    READ_FILES.add(Path(p).resolve())
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


READ_FILES: set = set()


def load_json(p):
    READ_FILES.add(Path(p).resolve())
    return json.loads(Path(p).read_text(encoding="utf-8"))


# ------------------------------------------------------------------------------------------ re-implementation
_MT: dict = {}


def margin_tab(M, eta):
    """For every possible k = 0..M: lower and upper end of the margin interval |2p-1| built from the
    two-sided Clopper-Pearson interval at level eta (definition of cc_risk_control.cp_bounds /
    margin_interval)."""
    key = (M, eta)
    if key not in _MT:
        k = np.arange(M + 1, dtype=float)
        lo = np.zeros(M + 1)
        hi = np.ones(M + 1)
        pos = k > 0
        lo[pos] = beta.ppf(eta / 2, k[pos], M - k[pos] + 1)
        neg = k < M
        hi[neg] = beta.ppf(1 - eta / 2, k[neg] + 1, M - k[neg])
        a = np.abs(2 * lo - 1)
        b = np.abs(2 * hi - 1)
        strad = (lo <= 0.5) & (hi >= 0.5)
        und = np.where(strad, 0.0, np.minimum(a, b))
        ove = np.maximum(a, b)
        _MT[key] = (und, ove)
    return _MT[key]


def ladder_traj(p1, rng):
    cum = np.zeros(len(p1), dtype=np.int64)
    traj = []
    for inc in INCR:
        cum = cum + rng.binomial(inc, p1)
        traj.append(cum.copy())
    return traj


def ladder_decide(traj, lam, dsh):
    n = len(traj[0])
    acc = np.zeros(n, bool)
    pred = np.zeros(n, np.int64)
    shots = np.full(n, float(MMAX))
    done = np.zeros(n, bool)
    eta = dsh / len(STAGES)
    for M, k in zip(STAGES, traj):
        und, ove = margin_tab(M, eta)
        a = (~done) & (und[k] > lam)
        d = (~done) & (ove[k] < lam) & (~a)
        if a.any():
            acc[a] = True
            pred[a] = (k[a] / M >= 0.5).astype(np.int64)
        stop = a | d
        shots[stop] = M
        done |= stop
    return acc, pred, shots


def grid_stats(p, y, seed, base_seed):
    """Accepted count m, error count ke and cost for the 18 chains x 20 thresholds."""
    p1 = np.ascontiguousarray(p[:, 1])
    y = np.asarray(y).astype(int)
    m = np.zeros((N_CH, N_LAM), dtype=np.int64)
    ke = np.zeros((N_CH, N_LAM), dtype=np.int64)
    cost = np.zeros((N_CH, N_LAM))
    for pi, M in enumerate(FIXED):
        rng = np.random.default_rng(base_seed + seed)
        k = rng.binomial(M, p1)
        wrong = ((k / M) >= 0.5).astype(int) != y
        for j, dsh in enumerate(DSH):
            und, _ = margin_tab(M, dsh)
            u = und[k]
            c = pi * 3 + j
            for h, lam in enumerate(LAMS):
                a = u > lam
                m[c, h] = int(a.sum())
                ke[c, h] = int((a & wrong).sum())
                cost[c, h] = float(M)
    traj = ladder_traj(p1, np.random.default_rng(base_seed + seed))
    for j, dsh in enumerate(DSH):
        c = 5 * 3 + j
        for h, lam in enumerate(LAMS):
            a, pred, sh = ladder_decide(traj, lam, dsh)
            m[c, h] = int(a.sum())
            ke[c, h] = int((a & (pred != y)).sum())
            cost[c, h] = float(sh.mean())
    return m, ke, cost


def pvalues(ke, m, alpha):
    p = np.ones(m.shape)
    pos = m > 0
    p[pos] = binom.cdf(ke[pos], m[pos], alpha)
    return p


def alpha_from_dev(p_dev, y_dev):
    return 0.8 * float((np.asarray(p_dev).argmax(1) != np.asarray(y_dev).astype(int)).mean())


def certify_fs(p, level):
    """lambda-descending fixed sequence in every chain; returns rejected prefix mask and prefix lengths."""
    ok = (p[:, ::-1] <= level)
    pref = np.logical_and.accumulate(ok, axis=1)
    return pref[:, ::-1], pref.sum(axis=1)


def certify_bonf(p, level):
    return p <= level


class TestCtx:
    def __init__(self, p, y, seed):
        self.p1 = np.ascontiguousarray(p[:, 1])
        self.y = np.asarray(y).astype(int)
        self.seed = seed
        self.fk = {}
        self.traj = None
        self.cache = {}

    def evaluate(self, pol, h, j):
        key = (pol, h, j)
        if key in self.cache:
            return self.cache[key]
        lam, dsh = LAMS[h], DSH[j]
        if pol == "ladder":
            if self.traj is None:
                self.traj = ladder_traj(self.p1, np.random.default_rng(2000 + self.seed))
            acc, pred, sh = ladder_decide(self.traj, lam, dsh)
            tcost = float(sh.mean())
        else:
            M = int(pol[1:])
            if M not in self.fk:
                self.fk[M] = np.random.default_rng(2000 + self.seed).binomial(M, self.p1)
            k = self.fk[M]
            und, _ = margin_tab(M, dsh)
            acc = und[k] > lam
            pred = (k / M >= 0.5).astype(np.int64)
            tcost = float(M)
        tcov = float(acc.mean())
        trisk = float((pred[acc] != self.y[acc]).mean()) if acc.any() else float("nan")
        self.cache[key] = (tcov, trisk, tcost)
        return self.cache[key]


def deploy(cert, m, cost, n_cal, ctx, alpha):
    certified = []
    for c in range(N_CH):
        for h in range(N_LAM):
            if cert[c, h]:
                certified.append((c, h, POL[c // 3], float(LAMS[h]), float(DSH[c % 3]),
                                  int(m[c, h]) / n_cal, float(cost[c, h])))
    out = {}
    for B in BUDGETS:
        cands = [x for x in certified if x[6] <= B + 1e-9]
        if not cands:
            out[B] = None
            continue
        c, h, pol, lam, dsh, ccov, ccost = max(cands, key=lambda x: x[5])
        tcov, trisk, tcost = ctx.evaluate(pol, h, c % 3)
        out[B] = {"policy": pol, "lambda": lam, "dshot": dsh, "cal_cov": ccov, "cal_cost": ccost,
                  "test_cov": tcov, "test_risk": (None if math.isnan(trisk) else trisk),
                  "test_cost": tcost, "held": bool(trisk <= alpha)}
    return len(certified), out


def mean_ci(vals):
    v = np.asarray(vals, dtype=float)
    n = len(v)
    if n == 0:
        return None
    mean = float(v.mean())
    if n < 2:
        return {"n": n, "mean": mean, "lo": None, "hi": None, "sd": None}
    sd = float(v.std(ddof=1))
    half = float(tdist.ppf(0.975, n - 1)) * sd / math.sqrt(n)
    return {"n": n, "mean": mean, "lo": mean - half, "hi": mean + half, "sd": sd}


def paired(new, base):
    """new, base: dict seed -> value or None. Pairs = seeds where both are defined."""
    seeds = [s for s in sorted(new) if new[s] is not None and base.get(s) is not None]
    n = np.array([new[s] for s in seeds], dtype=float)
    b = np.array([base[s] for s in seeds], dtype=float)
    return {"n": len(seeds), "seeds": seeds,
            "new": float(n.mean()) if len(seeds) else None,
            "base": float(b.mean()) if len(seeds) else None,
            "diff": mean_ci(n - b) if len(seeds) else None}


# ------------------------------------------------------------------------------------------ data building
def load_dump(tag, seed):
    READ_FILES.add((INST / f"cc_{tag}_seed{seed}.npz").resolve())
    return np.load(INST / f"cc_{tag}_seed{seed}.npz")


def build_tag(tag):
    """Per-seed independent recomputation for one tag. Returns dict seed -> record."""
    base = BASE_OF.get(tag)
    recs = {}
    for seed in SEEDS:
        d = load_dump(tag, seed)
        assert int(d["seed"]) == seed
        pc, yc = d["p_exact_cal"], d["y_cal"].astype(int)
        n_cal = len(yc)
        alpha_main = alpha_from_dev(d["p_exact_dev"], d["y_dev"])
        alpha_aux = None
        if base:
            db = load_dump(base, seed)
            alpha_aux = alpha_from_dev(db["p_exact_dev"], db["y_dev"])
        m, ke, cost = grid_stats(pc, yc, seed, 1000)
        ctx = TestCtx(d["p_exact_test"], d["y_test"], seed)
        r = {"seed": seed, "alpha": {"main": alpha_main, "aux": alpha_aux}, "n_cal": n_cal,
             "m": m, "ke": ke, "cost": cost, "dep": {}, "ncert": {}, "prefix": {}}
        targets = [("main", alpha_main)] + ([("aux", alpha_aux)] if base else [])
        for tg, al in targets:
            p = pvalues(ke, m, al)
            r.setdefault("p", {})[tg] = p
            for proc in ("fs_d54", "bonf_d360"):
                if proc == "fs_d54":
                    cert, plen = certify_fs(p, LEVEL[proc])
                    r["prefix"][(proc, tg)] = plen
                else:
                    cert = certify_bonf(p, LEVEL[proc])
                nc, dep = deploy(cert, m, cost, n_cal, ctx, al)
                r["ncert"][(proc, tg)] = nc
                r["dep"][(proc, tg)] = dep
        # simple quantities from the exact probabilities (dumps only)
        fce, lmf = {}, {}
        for sp in ("dev", "cal", "test"):
            pp = d[f"p_exact_{sp}"]
            yy = d[f"y_{sp}"].astype(int)
            fce[sp] = float((pp.argmax(1) != yy).mean())
            lmf[sp] = float((np.abs(2 * pp[:, 1] - 1) < LOW_MARGIN).mean())
        r["fce"], r["lmf"] = fce, lmf
        mg = np.abs(2 * pc[:, 1] - 1)
        r["cal_margin_max"] = float(mg.max())
        r["cal_n_margin_ge_06"] = int((mg >= 0.6).sum())
        recs[seed] = r
    return recs


def stored_s8(tag, target):
    if target == "aux":
        p = RESULTS / "s40_aux" / tag / f"cc_s8_fs_levels_{tag}.json"
    else:
        p = RESULTS / f"cc_s8_fs_levels_{tag}.json"
    return load_json(p), p


def dep_diff(mine, stored):
    """Differences between my deployment dict (by_budget) and the stored S8 by_budget dict."""
    bad = []
    for B in BUDGETS:
        a, b = mine[B], stored.get(str(B))
        if (a is None) != (b is None):
            bad.append(f"B={B}: deployed {a is not None} vs stored {b is not None}")
            continue
        if a is None:
            continue
        for key in ("policy", "lambda", "dshot", "held"):
            if a[key] != b[key]:
                bad.append(f"B={B} {key}: {a[key]} vs {b[key]}")
        for key in ("cal_cov", "cal_cost", "test_cov", "test_cost"):
            if abs(a[key] - b[key]) > 1e-12:
                bad.append(f"B={B} {key}: {a[key]} vs {b[key]}")
        ta, tb = a["test_risk"], b["test_risk"]
        if (ta is None) != (tb is None) or (ta is not None and abs(ta - tb) > 1e-12):
            bad.append(f"B={B} test_risk: {ta} vs {tb}")
    return bad


# ------------------------------------------------------------------------------------------ document parsing
def parse_doc(text):
    lines = text.splitlines()
    h2 = h3 = ""
    tables = {}
    for ln in lines:
        if ln.startswith("## "):
            h2, h3 = ln[3:].strip(), ""
        elif ln.startswith("### "):
            h3 = ln[4:].strip()
        elif ln.startswith("|"):
            cells = [c.strip() for c in ln.strip().strip("|").split("|")]
            if cells and set(cells[0]) <= set("- "):
                continue
            if cells[0] in ("행", "값", "파일"):
                continue
            tables.setdefault((h2, h3), []).append(cells)
    return lines, tables


def clean_label(s):
    return s.replace("`", "").strip()


def to_float(s):
    s = s.strip()
    if s in ("없음", ""):
        return None
    return float(s)


def parse_interval(s):
    mm = re.match(r"\[\s*([+-]?[\d.]+)\s*,\s*([+-]?[\d.]+)\s*\]", s.strip())
    if not mm:
        return None
    return float(mm.group(1)), float(mm.group(2))


def find_table(tables, h2_prefix, h3_prefix=None):
    for (a, b), rows in tables.items():
        if a.startswith(h2_prefix) and (h3_prefix is None or b.startswith(h3_prefix)):
            return rows
    raise KeyError((h2_prefix, h3_prefix))


# ------------------------------------------------------------------------------------------ helper cross-check
def helper_crosscheck(recs_by_tag):
    """Import the main-line module A1 ONLY here, to confirm the re-implementation on two dumps."""
    sys.path.insert(0, str(ROOT / "scripts" / "20_analysis"))
    import cc_a1_fixed_sequence as A1  # noqa: E402  (read-only helper module)
    rows = []
    T.ok("H", "LAMBDA_GRID equals", str(A1.LAMBDA_GRID.tolist()[:3]), str(LAMS.tolist()[:3]),
         bool(np.array_equal(A1.LAMBDA_GRID, LAMS)))
    T.ok("H", "DSHOT_GRID equals", str(A1.DSHOT_GRID), str(DSH), list(A1.DSHOT_GRID) == DSH)
    for tag, seed in (("sb_ts_dn3", 0), ("mg_ts_dn1", 3)):
        d = load_dump(tag, seed)
        yc = d["y_cal"].astype(int)
        acc, err, cost = A1.config_decisions(np.asarray(d["p_exact_cal"]), yc, A1.SEED_CAL, seed)
        mm, kk = acc.sum(-1), err.sum(-1)
        r = recs_by_tag[tag][seed]
        same_m = bool(np.array_equal(mm, r["m"]))
        same_k = bool(np.array_equal(kk, r["ke"]))
        same_c = bool(np.array_equal(cost, r["cost"]))
        alpha = A1.alpha_from_dev(d)
        same_a = alpha == r["alpha"]["main"]
        p_a1 = A1.binom_pvalues(kk, mm, alpha)
        same_p = bool(np.array_equal(p_a1, r["p"]["main"]))
        cert_a1 = A1.fixed_sequence_reject(p_a1, A1.primary_order(A1.LAMBDA_GRID), A1.DELTA_FWER / 54)
        cert_me, _ = certify_fs(r["p"]["main"], LEVEL["fs_d54"])
        same_cert = bool(np.array_equal(cert_a1, cert_me))
        _, by_a1 = A1.select_and_deploy(cert_a1, mm, len(yc), cost, np.asarray(d["p_exact_test"]),
                                        d["y_test"], seed, alpha)
        by_me = r["dep"][("fs_d54", "main")]
        bad = dep_diff(by_me, by_a1)
        bonf_a1 = A1.single_config_reject(p_a1, A1.DELTA_FWER / 360)
        _, by_b_a1 = A1.select_and_deploy(bonf_a1, mm, len(yc), cost, np.asarray(d["p_exact_test"]),
                                          d["y_test"], seed, alpha)
        bad_b = dep_diff(r["dep"][("bonf_d360", "main")], by_b_a1)
        for item, same in (("m", same_m), ("errors", same_k), ("cost", same_c), ("alpha", same_a),
                           ("p-values", same_p), ("fs_d54 certification", same_cert),
                           ("fs_d54 deployment", not bad), ("bonf_d360 deployment", not bad_b)):
            T.ok("H", f"{tag} seed {seed} {item}", "A1 helper", "re-implementation", same)
            rows.append((tag, seed, item, yn(same)))
    return rows


# ------------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--detail-seeds", default="0,7,13,19")
    ap.add_argument("--negative-control", action="store_true",
                    help="alter ten numbers in the in-memory copy of the document before parsing; every alteration "
                         "must show up as a mismatch (checks that this script can detect errors)")
    a = ap.parse_args()
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    detail_seeds = [int(x) for x in a.detail_seeds.split(",")]
    now = dt.datetime.now().astimezone().isoformat(timespec="seconds")
    log("verification start", now)

    # ---------------------------------------------------------------- build
    recs = {}
    for tag in ALL_TAGS:
        log("building", tag)
        recs[tag] = build_tag(tag)
    doc_text = DOC.read_text(encoding="utf-8")
    if a.negative_control:
        planted = [
            ("- 시드 0: 인증된 구성 없음. 18개 사슬 가운데 첫 마디에서 멈춘 사슬 18개(수락 수가 0인 사슬 15개, p값이 수준보다 큰 사슬 3개).",
             "- 시드 0: 인증된 구성 없음. 18개 사슬 가운데 첫 마디에서 멈춘 사슬 18개(수락 수가 0인 사슬 14개, p값이 수준보다 큰 사슬 4개)."),
            ("| `sb_ts_dn1` | 18/20, 0 | 20/20, 0 |", "| `sb_ts_dn1` | 18/20, 0 | 19/20, 0 |"),
            ("+0.0245 | [+0.0222, +0.0268]", "+0.0255 | [+0.0222, +0.0268]"),
            ("평균 0.4269, 95% t 구간", "평균 0.4369, 95% t 구간"),
            ("-0.0083, 95% t 구간 [-0.0191, +0.0025], 양수 시드 6/20", "-0.0083, 95% t 구간 [-0.0191, +0.0025], 양수 시드 7/20"),
            ("`2248279e", "`3248279e"),
            ("| `sb_ts_dn1` 주 목표 | 18, 0, 18, 18 |", "| `sb_ts_dn1` 주 목표 | 18, 0, 18, 17 |"),
            ("| 개발 오류율 | 0.1300 | 0.1300 |", "| 개발 오류율 | 0.1301 | 0.1300 |"),
            ("| `fs_d54` 주 목표 B = 128 시험 평균 샷 | 20 | 108.8000 | 121.6000 | +12.8000 |",
             "| `fs_d54` 주 목표 B = 128 시험 평균 샷 | 20 | 108.8000 | 121.6000 | +12.9000 |"),
            ("잡음 모형 아래에서도 사다리의 평균 샷이 더 적다.", "구간이 1을 포함한다."),
        ]
        for old, new in planted:
            assert old in doc_text, f"negative control text not found: {old[:40]}"
            doc_text = doc_text.replace(old, new, 1)
        log("NEGATIVE CONTROL: planted", len(planted), "alterations in the in-memory document")
    doc_lines, doc_tables = parse_doc(doc_text)
    S40 = {tag: load_json(RESULTS / f"cc_s40_device_noise_{tag}.json") for tag in NOISE_TAGS}
    md = []

    # ---------------------------------------------------------------- H: helper cross-check
    log("helper cross-check")
    hrows = helper_crosscheck(recs)
    md.append("## H. 재구현과 주 계통 보조 함수의 대조\n")
    md.append("재구현(이 스크립트)의 격자 계수, p값, 인증, 배포를 `cc_a1_fixed_sequence.py`의 함수로 계산한 값과 두 덤프에서 "
              "대조했다. 이 대조에서만 해당 모듈을 가져왔다.\n")
    md.append(md_table(["덤프", "시드", "항목", "결과"], hrows) + "\n")

    # ---------------------------------------------------------------- regression against stored S8
    reg_rows = []
    stored_cache = {}
    for tag in ALL_TAGS:
        targets = ["main"] + (["aux"] if tag in NOISE_TAGS else [])
        for tg in targets:
            s8, path = stored_s8(tag, tg)
            stored_cache[(tag, tg)] = s8
            n_cells, n_bad = 0, 0
            nc_bad = 0
            alpha_bad = 0
            for seed in SEEDS:
                row = s8["per_seed"][seed]
                assert row["seed"] == seed
                if abs(row["alpha"] - recs[tag][seed]["alpha"][tg]) > 0:
                    alpha_bad += 1
                st_fs = row["procedures"]["fs_d54"]["chain_prefix_len"]
                my_pref = recs[tag][seed]["prefix"][("fs_d54", tg)]
                pref_same = all(st_fs[CHAIN_LABELS[c]] == int(my_pref[c]) for c in range(N_CH))
                T.ok("R", f"{tag} {tg} seed {seed} fs_d54 chain_prefix_len (18 chains)", "stored S8", "recomputed", pref_same)
                for proc in ("fs_d54", "bonf_d360"):
                    st = row["procedures"][proc]
                    if st["n_certified"] != recs[tag][seed]["ncert"][(proc, tg)]:
                        nc_bad += 1
                    bad = dep_diff(recs[tag][seed]["dep"][(proc, tg)], st["by_budget"])
                    n_cells += len(BUDGETS)
                    if bad:
                        n_bad += 1
                        T.ok("R", f"{tag} {tg} {proc} seed {seed}", "stored S8", "recomputed", False, "; ".join(bad[:3]))
                    else:
                        T.ok("R", f"{tag} {tg} {proc} seed {seed}", "stored S8", "recomputed", True)
            reg_rows.append((tag, tg, str(path.relative_to(ROOT)).replace("\\", "/"),
                             f"{2 * 20 - n_bad}/{2 * 20}", alpha_bad, nc_bad))
            T.ok("R", f"{tag} {tg} n_certified", "stored", "recomputed", nc_bad == 0)
            T.ok("R", f"{tag} {tg} alpha", "stored", "recomputed", alpha_bad == 0)
    md.append("## R. 재구현과 저장된 S8 산출의 시드별 대조(전 시드, 전 예산)\n")
    md.append("`fs_d54`와 `bonf_d360`의 시드별 배포(정책, 임계값, delta_shot, 교정 커버리지, 시험 커버리지, 시험 위험, 시험 비용, held)와 "
              "인증 수, 목표 알파를 저장된 `cc_s8_fs_levels_*.json`의 `per_seed`와 대조했다. 칸은 (시드, 절차) 40개 가운데 "
              "다섯 예산 전체가 일치한 수다.\n")
    md.append(md_table(["태그", "목표", "저장 파일", "일치한 (시드, 절차)", "알파 불일치 시드 수", "인증 수 불일치"], reg_rows) + "\n")
    md.append("같은 대조에 `fs_d54`의 18개 사슬별 거부된 접두 길이(`chain_prefix_len`)도 포함했다(시드 20개 x 10개 태그와 목표 조합 x 사슬 18개).\n")

    # ---------------------------------------------------------------- S: stored_fs_d54 block of S32
    log("check S32 stored_fs_d54")
    s_rows = []
    for tag in ALL_TAGS:
        targets = ["main"] + (["aux"] if tag in NOISE_TAGS else [])
        for tg in targets:
            p32 = (RESULTS / "s40_aux" / tag / f"cc_s32_budget_certificate_{tag}.json") if tg == "aux" else (RESULTS / f"cc_s32_budget_certificate_{tag}.json")
            s32 = load_json(p32)
            n_ok = 0
            n_tot = 0
            n_cert_ok = True
            s32_by_seed = {r_["seed"]: r_ for r_ in s32["per_seed"]}
            for seed in SEEDS:
                if s32_by_seed[seed]["n_certified"] != recs[tag][seed]["ncert"][("fs_d54", tg)]:
                    n_cert_ok = False
                sp = s32_by_seed[seed]["chain_prefix_len"]
                if any(sp[CHAIN_LABELS[c]] != int(recs[tag][seed]["prefix"][("fs_d54", tg)][c]) for c in range(N_CH)):
                    n_cert_ok = False
            T.ok("S", f"{tag} {tg} S32 per-seed n_certified and chain_prefix_len", "S32", "recomputed", n_cert_ok)
            for B in BUDGETS:
                st = s32["summary"]["stored_fs_d54"]["by_budget"][str(B)]
                deps = [recs[tag][s]["dep"][("fs_d54", tg)][B] for s in SEEDS]
                al = [recs[tag][s]["alpha"][tg] for s in SEEDS]
                dd = [(x, a_) for x, a_ in zip(deps, al) if x is not None]
                mine = {"deployed_seeds": len(dd),
                        "n_ladder": sum(1 for x, _ in dd if x["policy"] == "ladder"),
                        "n_test_risk_at_or_below_alpha": sum(1 for x, a_ in dd if x["test_risk"] is not None and x["test_risk"] <= a_),
                        "n_test_mean_shots_at_or_below_B": sum(1 for x, _ in dd if x["test_cost"] <= B + 1e-9)}
                for key, mv in mine.items():
                    same = st[key] == mv
                    n_tot += 1
                    n_ok += same
                    T.ok("S", f"{tag} {tg} B={B} {key}", str(st[key]), str(mv), same)
                for key, mv in (("mean_test_cov_deployed", float(np.mean([x["test_cov"] for x, _ in dd])) if dd else None),
                                ("mean_test_mean_shots", float(np.mean([x["test_cost"] for x, _ in dd])) if dd else None)):
                    sv = st[key]
                    same = (sv is None and mv is None) or (sv is not None and mv is not None and abs(sv - mv) <= 1e-12)
                    n_tot += 1
                    n_ok += same
                    T.ok("S", f"{tag} {tg} B={B} {key}", str(sv), str(mv), same)
                cnt = Counter(x["policy"] for x, _ in dd)
                same = dict(cnt) == st["selection_counts"]
                n_tot += 1
                n_ok += same
                T.ok("S", f"{tag} {tg} B={B} selection_counts", str(st["selection_counts"]), str(dict(cnt)), same)
            s_rows.append((tag, tg, str(p32.relative_to(ROOT)).replace("\\", "/"), yn(n_cert_ok), f"{n_ok}/{n_tot}"))
    md.append("## S. S32 산출의 `stored_fs_d54` 블록 대조\n")
    md.append("S32 산출의 `summary.stored_fs_d54`(예산별 배포 시드 수, 사다리 선택 수, 시험 위험이 알파 이하인 시드 수, 시험 평균 샷이 B 이하인 시드 수, "
              "평균 시험 커버리지, 평균 시험 샷, 선택 정책 분포)와 시드별 `n_certified`, `chain_prefix_len`을 재계산한 `fs_d54` 배포와 대조했다. "
              "문서의 S32 표(δ_B 칸)는 이 블록이 아니라 사다리 구성을 다시 인증한 값이어서, 이 대조는 표의 칸을 직접 재계산한 것이 아니다.\n")
    md.append(md_table(["태그", "목표", "S32 산출", "시드별 인증 수와 접두 길이", "예산별 요약 항목 일치(5예산 x 7항목)"], s_rows) + "\n")

    # ---------------------------------------------------------------- Z: dump integrity relative to the base tag
    log("check Z")
    z_rows = []
    for tag in NOISE_TAGS:
        base = BASE_OF[tag]
        n_keys = n_same_other = n_changed = 0
        max_sum_dev = 0.0
        pmin, pmax = 1.0, 0.0
        mean_dp = []
        for seed in SEEDS:
            d, b = load_dump(tag, seed), load_dump(base, seed)
            same_keys = list(d.files) == list(b.files) and all(d[k].dtype == b[k].dtype and d[k].shape == b[k].shape for k in d.files)
            n_keys += same_keys
            others = all(np.array_equal(d[k], b[k]) for k in d.files if not k.startswith("p_exact"))
            n_same_other += others
            changed, dps = True, []
            for sp in ("dev", "cal", "test"):
                pn, pb = d[f"p_exact_{sp}"], b[f"p_exact_{sp}"]
                max_sum_dev = max(max_sum_dev, float(np.abs(pn.sum(1) - 1).max()))
                pmin, pmax = min(pmin, float(pn.min())), max(pmax, float(pn.max()))
                dps.append(float(np.abs(pn[:, 1] - pb[:, 1]).max()))
                changed &= not np.array_equal(pn, pb)
            n_changed += changed
            mean_dp.append(max(dps))
            T.ok("Z", f"{tag} seed {seed} keys/dtypes/shapes equal base", "same", str(same_keys), same_keys)
            T.ok("Z", f"{tag} seed {seed} non-p_exact arrays equal base", "same", str(others), others)
        z_rows.append((tag, f"{n_keys}/20", f"{n_same_other}/20", f"{n_changed}/20", f"{pmin:.4f} 에서 {pmax:.4f}", f"{max_sum_dev:.1e}",
                       f"{np.mean(mean_dp):.4f} (최대 {max(mean_dp):.4f})"))
    md.append("## Z. 덤프의 구조 점검(잡음 모형 덤프 대 같은 시드의 잡음 없는 덤프)\n")
    md.append("계획 2절은 \"덤프는 주 태그 덤프와 키와 자료형이 같고 `p_exact_dev`, `p_exact_cal`, `p_exact_test`만 잡음 모형의 확률로 바꾼다\"고 적는다. "
              "이 문장을 80개 덤프(태그 4개 x 시드 20개)에서 확인했다. 마지막 열은 세 분할에서 |p1(잡음 모형) - p1(잡음 없음)|의 최댓값을 "
              "시드별로 구한 뒤 시드에 걸쳐 평균한 값이다.\n")
    md.append(md_table(["태그", "키, 자료형, 모양이 같은 시드", "`p_exact_*`를 뺀 모든 배열이 같은 시드", "세 분할의 `p_exact_*`가 모두 달라진 시드",
                        "p 값의 범위", "p0 + p1 - 1의 절댓값의 최댓값", "p1 변화량(시드별 최댓값의 평균, 최대)"], z_rows) + "\n")

    # ---------------------------------------------------------------- A
    log("check A")
    md.append("## A. k = 3에서 `fs_d54`의 첫 마디 정지\n")
    md.append("첫 마디는 모든 사슬에서 임계값 0.60이다(람다 내림차순). 수준은 delta/54 = 0.1/54 = "
              f"{LEVEL['fs_d54']:.6e}이다. 정지 사슬은 첫 마디의 p값이 수준보다 큰 사슬이고, 수락 수 0인 사슬은 "
              "그 가운데 첫 마디의 수락 수가 0인 사슬이다.\n")
    RE_CTX = re.compile(r"^`(\w+)` (주|보조) 목표의 배포가 없는 시드")
    RE_K3 = re.compile(r"^- 시드 (\d+): 인증된 구성 없음\. 18개 사슬 가운데 첫 마디에서 멈춘 사슬 (\d+)개\(수락 수가 0인 사슬 (\d+)개, p값이 수준보다 큰 사슬 (\d+)개\)")
    RE_K1 = re.compile(r"^- 시드 (\d+), B = (\d+): 그 예산 안에 인증된 구성 없음\. 18개 사슬 가운데 첫 마디에서 멈춘 사슬 (\d+)개\(수락 수가 0인 사슬 (\d+)개, p값이 수준보다 큰 사슬 (\d+)개\)")
    doc_k3 = {}
    doc_k1 = {}
    ctx = None
    for ln in doc_lines:
        mm = RE_CTX.match(ln)
        if mm:
            ctx = (mm.group(1), "main" if mm.group(2) == "주" else "aux")
            continue
        if ctx is None:
            continue
        mm = RE_K3.match(ln)
        if mm:
            doc_k3[(ctx[0], ctx[1], int(mm.group(1)))] = tuple(int(mm.group(i)) for i in (2, 3, 4))
            continue
        mm = RE_K1.match(ln)
        if mm:
            doc_k1[(ctx[0], ctx[1], int(mm.group(1)), int(mm.group(2)))] = tuple(int(mm.group(i)) for i in (3, 4, 5))

    def first_node(tag, seed, tg):
        r = recs[tag][seed]
        m19 = r["m"][:, 19]
        k19 = r["ke"][:, 19]
        p19 = r["p"][tg][:, 19]
        lvl = LEVEL["fs_d54"]
        stopped = ~(p19 <= lvl)
        zero = stopped & (m19 == 0)
        above = stopped & (m19 > 0)
        return m19, k19, p19, stopped, zero, above

    # A1: all 20 seeds of k = 3 tags, both targets, vs doc counts, vs JSON, vs 0 deployment
    a_rows_all = []
    for tag in ("sb_ts_dn3", "mg_ts_dn3"):
        for tg in ("main", "aux"):
            n_ok = 0
            for seed in SEEDS:
                m19, k19, p19, stopped, zero, above = first_node(tag, seed, tg)
                mine = (int(stopped.sum()), int(zero.sum()), int(above.sum()))
                docv = doc_k3.get((tag, tg, seed))
                same = docv == mine
                T.ok("A", f"{tag} {tg} seed {seed} first-node counts", str(docv), str(mine), same)
                n_ok += same
                nc = recs[tag][seed]["ncert"][("fs_d54", tg)]
                T.ok("A", f"{tag} {tg} seed {seed} n_certified = 0", "0 (document: no configuration)", str(nc), nc == 0)
                dep_any = any(recs[tag][seed]["dep"][("fs_d54", tg)][B] is not None for B in BUDGETS)
                T.ok("A", f"{tag} {tg} seed {seed} no deployment at any budget", "none", "none" if not dep_any else "deployed",
                     not dep_any)
            a_rows_all.append((tag, tg, f"{n_ok}/20", "0/20 인증 구성 0개"))
    md.append("### A-1. k = 3, 전 시드(20개)의 첫 마디 계수와 인증 수\n")
    md.append("문서의 시드별 줄(정지 사슬 수, 수락 수 0인 사슬 수, p값 초과 사슬 수)을 재계산과 대조했다. 인증 수는 `fs_d54`의 "
              "18개 사슬 전체의 거부된 접두 길이 합이며 0이면 어떤 예산에서도 배포가 없다.\n")
    md.append(md_table(["태그", "목표", "문서 줄과 일치한 시드", "재계산 인증 구성 수 0인 시드"],
                       [(t, g, c, "20/20" if all(recs[t][s]['ncert'][('fs_d54', g)] == 0 for s in SEEDS) else "아님")
                        for t, g, c, _ in a_rows_all]) + "\n")

    # A-2: detail seeds
    md.append("### A-2. 지정 시드의 문서 대조\n")
    det_rows = []
    chain_tables = []
    json_first = {}
    for tag in ("sb_ts_dn3", "mg_ts_dn3"):
        und = {u["seed"]: u for u in S40[tag]["N1"]["main"]["fs_d54"]["by_budget"]["64"]["undeployed"]}
        json_first[tag] = und
    for tag in ("sb_ts_dn3", "mg_ts_dn3"):
        for seed in detail_seeds:
            r = recs[tag][seed]
            m19, k19, p19, stopped, zero, above = first_node(tag, seed, "main")
            mine = (int(stopped.sum()), int(zero.sum()), int(above.sum()))
            docv = doc_k3[(tag, "main", seed)]
            ju = json_first[tag][seed]
            jv = (ju["chains_stopped_at_first_node"], ju["stopped_accept_count_zero"], ju["stopped_p_above_level"])
            alpha = r["alpha"]["main"]
            mmin = math.ceil(math.log(LEVEL["fs_d54"]) / math.log(1 - alpha))
            det_rows.append((tag, seed, f"{alpha:.4f}", f"{docv[0]}/{docv[1]}/{docv[2]}", f"{jv[0]}/{jv[1]}/{jv[2]}",
                             f"{mine[0]}/{mine[1]}/{mine[2]}", int(m19.max()), mmin, r["cal_n_margin_ge_06"],
                             f"{r['cal_margin_max']:.4f}", r["ncert"][("fs_d54", "main")],
                             yn(docv == mine and jv == mine)))
            T.ok("A", f"{tag} seed {seed} JSON first-node counts", str(jv), str(mine), jv == mine)
            # per chain
            crow = []
            fn = {e["chain"]: e for e in ju["first_node"]}
            n_chain_same = 0
            for c in range(N_CH):
                lab = CHAIN_LABELS[c]
                e = fn[lab]
                same = (e["accepted"] == int(m19[c]) and e["errors"] == int(k19[c])
                        and abs(e["p"] - float(p19[c])) <= 1e-12 * max(1.0, abs(e["p"])))
                n_chain_same += same
                T.ok("A", f"{tag} seed {seed} chain {lab} first node (accepted, errors, p)",
                     f"{e['accepted']}, {e['errors']}, {e['p']:.6g}", f"{int(m19[c])}, {int(k19[c])}, {float(p19[c]):.6g}", same)
                nz = np.nonzero(r["m"][c] >= 1)[0]
                lam_max = f"{LAMS[nz.max()]:.2f}" if len(nz) else "없음"
                crow.append((disp(lab), int(m19[c]), int(k19[c]), f"{float(p19[c]):.4g}", "예" if p19[c] > LEVEL["fs_d54"] else "아니오",
                             f"{e['accepted']}, {e['errors']}, {e['p']:.4g}", lam_max, yn(same)))
            chain_tables.append((tag, seed, alpha, mmin, crow, n_chain_same))
    md.append(md_table(["태그", "시드", "목표 알파", "문서 (정지/수락0/p초과)", "저장 JSON (정지/수락0/p초과)", "재계산 (정지/수락0/p초과)",
                        "첫 마디 최대 수락 수", "p가 수준 이하가 되려면 필요한 최소 수락 수(오류 0)", "교정 입력 중 정확한 마진 0.6 이상 수",
                        "교정 정확 마진 최대", "재계산 인증 구성 수", "일치"], det_rows) + "\n")
    md.append("정확한 마진은 덤프의 `p_exact_cal`에서 계산한 |2 p1 - 1|이다. 최소 수락 수는 오류가 없을 때 (1 - alpha)^m이 수준 이하가 되는 가장 작은 m이다.\n")
    md.append("지정 시드별 18개 사슬의 첫 마디 값이다. \"수락 수가 1 이상인 가장 큰 임계값\"은 그 사슬의 교정 분할에서 "
              "수락 수가 1 이상인 격자의 가장 큰 임계값이다.\n")
    for tag, seed, alpha, mmin, crow, nsame in chain_tables:
        md.append(f"**{tag} 시드 {seed}** (알파 {alpha:.4f}, 오류 0일 때 필요한 최소 수락 수 {mmin}, 저장 JSON과 일치한 사슬 {nsame}/18)\n")
        md.append(md_table(["사슬", "수락 수", "오류 수", "p값", "p가 수준 초과", "저장 JSON (수락, 오류, p)", "수락 1 이상인 가장 큰 임계값", "결과"],
                           crow) + "\n")

    # A-3: dn1 contrast
    md.append("### A-3. 대조: `sb_ts_dn1` 시드 1과 5, B = 64\n")
    c_rows = []
    for seed in (1, 5):
        r = recs["sb_ts_dn1"][seed]
        for tg in ("main", "aux"):
            m19, k19, p19, stopped, zero, above = first_node("sb_ts_dn1", seed, tg)
            mine = (int(stopped.sum()), int(zero.sum()), int(above.sum()))
            docv = doc_k1.get(("sb_ts_dn1", tg, seed, 64))
            dep64 = r["dep"][("fs_d54", tg)][64]
            nc = r["ncert"][("fs_d54", tg)]
            cond = (dep64 is None) and nc > 0
            T.ok("A", f"sb_ts_dn1 {tg} seed {seed} B=64 counts", str(docv), str(mine), docv == mine)
            T.ok("A", f"sb_ts_dn1 {tg} seed {seed} B=64 no certified configuration within budget (n_certified > 0, none cost <= 64)",
                 "no configuration within the budget", f"n_certified {nc}, deployed {dep64 is not None}", cond)
            # cheapest certified configuration cost
            cert, _ = certify_fs(r["p"][tg], LEVEL["fs_d54"])
            costs = sorted(set(float(r["cost"][c, h]) for c in range(N_CH) for h in range(N_LAM) if cert[c, h]))
            c_rows.append(("sb_ts_dn1", tg, seed, f"{docv[0]}/{docv[1]}/{docv[2]}" if docv else "없음",
                           f"{mine[0]}/{mine[1]}/{mine[2]}", nc, f"{costs[0]:.4g}" if costs else "없음",
                           "예" if dep64 is None else "아니오", yn(docv == mine and cond)))
            if tg == "main":
                cn = []
                fnj = {u["seed"]: u for u in S40["sb_ts_dn1"]["N1"]["main"]["fs_d54"]["by_budget"]["64"]["undeployed"]}[seed]
                for c in range(N_CH):
                    e = {x["chain"]: x for x in fnj["first_node"]}[CHAIN_LABELS[c]]
                    same = (e["accepted"] == int(m19[c]) and e["errors"] == int(k19[c])
                            and abs(e["p"] - float(p19[c])) <= 1e-12 * max(1.0, abs(e["p"])))
                    T.ok("A", f"sb_ts_dn1 seed {seed} chain {CHAIN_LABELS[c]} first node vs JSON", "JSON", "recomputed", same)
                    cn.append((disp(CHAIN_LABELS[c]), int(m19[c]), int(k19[c]), f"{float(p19[c]):.4g}",
                               "예" if p19[c] > LEVEL["fs_d54"] else "아니오", yn(same)))
                chain_tables.append(("sb_ts_dn1", seed, r["alpha"]["main"], None, cn, None))
    md.append(md_table(["태그", "목표", "시드", "문서 (정지/수락0/p초과)", "재계산 (정지/수락0/p초과)", "재계산 인증 구성 수",
                        "인증 구성의 가장 낮은 비용", "B = 64 배포 없음", "결과"], c_rows) + "\n")
    for tag, seed, alpha, mmin, crow, nsame in chain_tables:
        if tag == "sb_ts_dn1":
            md.append(f"**sb_ts_dn1 시드 {seed}** 첫 마디(주 목표, 알파 {alpha:.4f})\n")
            md.append(md_table(["사슬", "수락 수", "오류 수", "p값", "p가 수준 초과", "저장 JSON과 비교"], crow) + "\n")

    # A-4: where the first node sits relative to the exact margins of the calibration split
    md.append("### A-4. 교정 분할의 정확한 마진과 첫 마디의 수락 수(태그별, 시드 20개)\n")
    md.append("정확한 마진은 |2 p1 - 1|(덤프의 `p_exact_cal`)이다. 첫 마디의 수락 수는 임계값 0.60에서 18개 사슬이 각각 받아들인 교정 입력 수다. "
              "마지막 열은 18개 사슬 x 20개 시드 = 360개 (시드, 사슬) 가운데 주 목표 알파에서 첫 마디의 p값이 delta/54 이하인 수다.\n")
    a4 = []
    for tag in ALL_TAGS:
        n_ge = [recs[tag][s]["cal_n_margin_ge_06"] for s in SEEDS]
        mx = [recs[tag][s]["cal_margin_max"] for s in SEEDS]
        acc_max = [int(recs[tag][s]["m"][:, 19].max()) for s in SEEDS]
        n_pass = sum(int((recs[tag][s]["p"]["main"][:, 19] <= LEVEL["fs_d54"]).sum()) for s in SEEDS)
        mmins = [math.ceil(math.log(LEVEL["fs_d54"]) / math.log(1 - recs[tag][s]["alpha"]["main"])) for s in SEEDS]
        a4.append((tag, f"{sum(1 for x in n_ge if x == 0)}/20", f"{np.mean(n_ge):.1f} ({min(n_ge)} 에서 {max(n_ge)})",
                   f"{min(mx):.4f} 에서 {max(mx):.4f}", f"{np.mean(acc_max):.1f} ({min(acc_max)} 에서 {max(acc_max)})",
                   f"{min(mmins)} 에서 {max(mmins)}", f"{n_pass}/360"))
    md.append(md_table(["태그", "정확 마진 0.6 이상 교정 입력이 0개인 시드", "정확 마진 0.6 이상 교정 입력 수 평균(범위)",
                        "교정 정확 마진 최댓값(시드 범위)", "첫 마디 최대 수락 수 평균(범위)",
                        "오류 0일 때 p값이 delta/54 이하가 되는 최소 수락 수(시드 범위)", "첫 마디 p값 <= delta/54인 (시드, 사슬)"], a4) + "\n")

    # ---------------------------------------------------------------- B: N1
    log("check B")
    md.append("## B. N1: 배포 시드 수와 목표 초과 시드 수\n")
    # B-1 per seed B=256 for k=1 tags
    md.append("### B-1. k = 1, 주 목표, B = 256, 시드별(`fs_d54`)\n")
    for tag in ("sb_ts_dn1", "mg_ts_dn1"):
        s8 = stored_cache[(tag, "main")]
        rows = []
        nd, nx = 0, 0
        for seed in SEEDS:
            r = recs[tag][seed]
            dep = r["dep"][("fs_d54", "main")][256]
            al = r["alpha"]["main"]
            st = s8["per_seed"][seed]["procedures"]["fs_d54"]["by_budget"]["256"]
            deployed = dep is not None
            exceed = deployed and dep["test_risk"] is not None and dep["test_risk"] > al
            sd_dep = st is not None
            sd_ex = sd_dep and st["test_risk"] is not None and st["test_risk"] > s8["per_seed"][seed]["alpha"]
            same = (deployed == sd_dep) and (bool(exceed) == bool(sd_ex))
            T.ok("B", f"{tag} seed {seed} B=256 deployed/exceed", f"{sd_dep}/{bool(sd_ex)}", f"{deployed}/{bool(exceed)}", same)
            nd += deployed
            nx += bool(exceed)
            rows.append((seed, f"{al:.4f}", "예" if deployed else "아니오",
                         f"{dep['policy']}, 람다 {dep['lambda']}, delta_shot {dep['dshot']}" if deployed else "없음",
                         f"{dep['test_risk']:.4f}" if deployed and dep["test_risk"] is not None else "없음",
                         "예" if exceed else "아니오", f"{'예' if sd_dep else '아니오'}/{'예' if sd_ex else '아니오'}", yn(same)))
        docrow = [r_ for r_ in find_table(doc_tables, "N1", "주 목표") if clean_label(r_[0]) == tag][0]
        m_ = re.match(r"(\d+)/(\d+), (\d+)", docrow[3])
        doc_dep, doc_ex = int(m_.group(1)), int(m_.group(3))
        T.ok("B", f"{tag} B=256 document cell", f"{doc_dep}/20, {doc_ex}", f"{nd}/20, {nx}", (doc_dep, doc_ex) == (nd, nx))
        md.append(f"**{tag}** 문서 칸 {doc_dep}/20, 초과 {doc_ex}. 재계산 {nd}/20, 초과 {nx}.\n")
        md.append(md_table(["시드", "목표 알파", "재계산 배포", "선택 구성", "시험 위험", "재계산 초과", "저장 S8 (배포/초과)", "결과"], rows) + "\n")

    # B-2 all N1 cells
    md.append("### B-2. N1 표 전체 칸의 재계산 대조\n")
    md.append("문서 표의 각 칸(배포 시드 수 / 20, 목표 초과 시드 수)을 재계산한 값과 대조했다.\n")
    n1_rows = []

    def n1_cell_mine(tag, tg, proc):
        out = {}
        for B in BUDGETS:
            dep_n, ex_n = 0, 0
            for seed in SEEDS:
                dd = recs[tag][seed]["dep"][(proc, tg)][B]
                al = recs[tag][seed]["alpha"][tg]
                if dd is not None:
                    dep_n += 1
                    if dd["test_risk"] is not None and dd["test_risk"] > al:
                        ex_n += 1
            out[B] = (dep_n, ex_n)
        return out

    def parse_n1(cell):
        mm = re.match(r"(\d+)/(\d+), (\d+)", cell)
        return int(mm.group(1)), int(mm.group(3))

    n1_defs = []
    main_rows = {clean_label(r_[0]): r_ for r_ in find_table(doc_tables, "N1", "주 목표")}
    aux_rows = {clean_label(r_[0]): r_ for r_ in find_table(doc_tables, "N1", "보조 목표")}
    bonf_rows = {clean_label(r_[0]): r_ for r_ in find_table(doc_tables, "N1", "`bonf_d360`")}
    for tag in NOISE_TAGS:
        n1_defs.append(("fs_d54 주", main_rows[tag], tag, "main", "fs_d54"))
        n1_defs.append(("fs_d54 보조", aux_rows[tag], tag, "aux", "fs_d54"))
        n1_defs.append(("bonf_d360 주", bonf_rows[f"{tag} 주 목표"], tag, "main", "bonf_d360"))
        n1_defs.append(("bonf_d360 보조", bonf_rows[f"{tag} 보조 목표"], tag, "aux", "bonf_d360"))
    for tag in BASE_TAGS:
        n1_defs.append(("fs_d54 잡음 없음", main_rows[f"잡음 없음 {tag}"], tag, "main", "fs_d54"))
        n1_defs.append(("fs_d54 잡음 없음(보조표)", aux_rows[f"잡음 없음 {tag}"], tag, "main", "fs_d54"))
        n1_defs.append(("bonf_d360 잡음 없음", bonf_rows[f"잡음 없음 {tag}"], tag, "main", "bonf_d360"))
    for label, drow, tag, tg, proc in n1_defs:
        mine = n1_cell_mine(tag, tg, proc)
        cells = []
        allok = True
        for i, B in enumerate(BUDGETS):
            dv = parse_n1(drow[1 + i])
            same = dv == mine[B]
            allok &= same
            T.ok("B", f"N1 {label} {tag} B={B}", f"{dv[0]}/20, {dv[1]}", f"{mine[B][0]}/20, {mine[B][1]}", same)
            cells.append(f"{dv[0]}/20, {dv[1]} 대 {mine[B][0]}/20, {mine[B][1]}")
        n1_rows.append((label, tag, *cells, yn(allok)))
    md.append("칸은 \"문서 대 재계산\"이다.\n")
    md.append(md_table(["표", "태그", "B = 64", "B = 128", "B = 256", "B = 512", "B = 1024", "행 전체"], n1_rows) + "\n")

    # B-3 reading sentences consistency with table
    RE_READ_CTX = re.compile(r"^`(\w+)`의 판독 문장")
    RE_READ = re.compile(r"^- B = (\d+): 20개 시드 가운데 (\d+)개에서 배포, 목표 초과 (\d+)개 \(잡음 없는 값: 20개 시드 가운데 (\d+)개에서 배포, 목표 초과 (\d+)개\)")
    ctx = None
    n_read, n_read_ok = 0, 0
    for ln in doc_lines:
        mm = RE_READ_CTX.match(ln)
        if mm:
            ctx = mm.group(1)
            continue
        mm = RE_READ.match(ln)
        if mm and ctx:
            B = int(mm.group(1))
            mine = n1_cell_mine(ctx, "main", "fs_d54")[B]
            base_mine = n1_cell_mine(BASE_OF[ctx], "main", "fs_d54")[B]
            same = (int(mm.group(2)), int(mm.group(3))) == mine and (int(mm.group(4)), int(mm.group(5))) == base_mine
            T.ok("B", f"N1 reading sentence {ctx} B={B}", f"{mm.group(2)}, {mm.group(3)} | {mm.group(4)}, {mm.group(5)}",
                 f"{mine[0]}, {mine[1]} | {base_mine[0]}, {base_mine[1]}", same)
            n_read += 1
            n_read_ok += same
    md.append(f"N1 판독 문장 {n_read}개(태그 4개 x 예산 5개)를 재계산한 배포 수, 목표 초과 수(잡음 모형과 잡음 없음)와 대조했다. 일치 {n_read_ok}/{n_read}.\n")

    # ---------------------------------------------------------------- C: targets
    log("check C")
    md.append("## C. 목표 알파\n")
    c_rows = []
    c_seeds = [0, 5, 10, 15, 19]
    for tag in NOISE_TAGS:
        # A1 per_seed lists are in file-name order (seed 0, 1, 10, 11, ...), so index by the seed field
        a1 = load_json(RESULTS / f"cc_a1_fixed_sequence_{tag}.json")
        a1_base = load_json(RESULTS / f"cc_a1_fixed_sequence_{BASE_OF[tag]}.json")
        a1_alpha = {r_["seed"]: r_["alpha"] for r_ in a1["per_seed"]}
        a1_base_alpha = {r_["seed"]: r_["alpha"] for r_ in a1_base["per_seed"]}
        assert sorted(a1_alpha) == SEEDS and sorted(a1_base_alpha) == SEEDS
        inj = load_json(RESULTS / "s40_aux" / tag / f"cc_s40_injected_alpha_{tag}.json")
        n_main_ok = n_aux_ok = n_inj_ok = 0
        for seed in SEEDS:
            mine_main = recs[tag][seed]["alpha"]["main"]
            mine_aux = recs[tag][seed]["alpha"]["aux"]
            j_main = S40[tag]["alpha"]["main"][str(seed)]
            a1_main = a1_alpha[seed]
            j_aux = S40[tag]["alpha"]["aux"][str(seed)]
            inj_a = inj["alpha_by_seed"][str(seed)]
            base_a = a1_base_alpha[seed]
            s_main = (mine_main == j_main == a1_main)
            s_aux = (mine_aux == inj_a == base_a == j_aux)
            T.ok("C", f"{tag} seed {seed} primary alpha", f"{j_main!r} (summary), {a1_main!r} (A1)", repr(mine_main), s_main)
            T.ok("C", f"{tag} seed {seed} auxiliary alpha", f"{inj_a!r} (injected), {base_a!r} (stored noise-free A1)", repr(mine_aux), s_aux)
            n_main_ok += s_main
            n_aux_ok += s_aux
            if seed in c_seeds:
                c_rows.append((tag, seed, f"{mine_main:.6f}", f"{j_main:.6f}", f"{a1_main:.6f}", f"{mine_aux:.6f}", f"{inj_a:.6f}",
                               f"{base_a:.6f}", yn(s_main and s_aux)))
        T.ok("C", f"{tag} injected alpha file source hash", inj["source_sha256"], sha256_file(RESULTS / f"cc_a1_fixed_sequence_{BASE_OF[tag]}.json"),
             inj["source_sha256"] == sha256_file(RESULTS / f"cc_a1_fixed_sequence_{BASE_OF[tag]}.json"))
        # the auxiliary outputs must carry the injected alpha (and not 0.8 x dev error of the noisy dump)
        aux_a1 = load_json(RESULTS / "s40_aux" / tag / f"cc_a1_fixed_sequence_{tag}.json")
        aux_s8 = load_json(RESULTS / "s40_aux" / tag / f"cc_s8_fs_levels_{tag}.json")
        aux_a1_alpha = {r_["seed"]: r_["alpha"] for r_ in aux_a1["per_seed"]}
        aux_s8_alpha = {r_["seed"]: r_["alpha"] for r_ in aux_s8["per_seed"]}
        T.ok("C", f"{tag} auxiliary A1 per-seed alpha equals injected alpha (20 seeds)", "injected", "A1 aux",
             all(aux_a1_alpha[s] == inj["alpha_by_seed"][str(s)] for s in SEEDS))
        T.ok("C", f"{tag} auxiliary S8 per-seed alpha equals injected alpha (20 seeds)", "injected", "S8 aux",
             all(aux_s8_alpha[s] == inj["alpha_by_seed"][str(s)] for s in SEEDS))
        T.ok("C", f"{tag} auxiliary A1 config still states alpha_scale 0.8 (document statement)", "0.8",
             str(aux_a1["config"].get("alpha_scale")), aux_a1["config"].get("alpha_scale") == 0.8)
        n_diff_alpha = sum(1 for s in SEEDS if abs(inj["alpha_by_seed"][str(s)] - recs[tag][s]["alpha"]["main"]) > 0)
        c_rows.append((tag, "보조 알파가 주 알파와 다른 시드 수", str(n_diff_alpha) + "/20", "", "", "", "", "", ""))
        c_rows.append((tag, "전 시드 20개", f"{n_main_ok}/20", "", "", f"{n_aux_ok}/20", "", "", ""))
    md.append("주 목표 알파는 0.8 x 잡음 모형 덤프의 개발 분할 오류율(argmax p_exact_dev != y_dev)로, 보조 목표 알파는 잡음 없는 태그 "
              "덤프의 같은 식으로 재계산했다. 저장값은 요약 JSON의 `alpha`, A1 산출의 `per_seed[].alpha`, 주입 파일 "
              "`cc_s40_injected_alpha_<태그>.json`, 잡음 없는 A1 산출이다. 비교는 부동소수점 값의 완전 일치다.\n")
    md.append(md_table(["태그", "시드", "재계산 주", "요약 JSON 주", "A1 산출 주", "재계산 보조", "주입 파일 보조", "잡음 없는 A1 알파", "결과"], c_rows) + "\n")

    # ---------------------------------------------------------------- D: N4 simple quantities
    log("check D")
    md.append("## D. N4: 전체 커버리지 오류율과 저마진 입력 비율\n")
    d_rows = []
    n4_doc = {}
    for tag in NOISE_TAGS:
        rows_ = find_table(doc_tables, "N4", f"`{tag}`")
        n4_doc[tag] = {clean_label(r_[0]): r_ for r_ in rows_}
    kind_map = [("전체 커버리지 오류율", "fce"), ("저마진 입력 비율", "lmf")]
    sp_map = [("개발", "dev"), ("교정", "cal"), ("시험", "test")]
    d_recomputed = {}
    for tag in NOISE_TAGS:
        for kname, key in kind_map:
            for spk, sp in sp_map:
                new = {s: recs[tag][s][key][sp] for s in SEEDS}
                base = {s: recs[BASE_OF[tag]][s][key][sp] for s in SEEDS}
                pr = paired(new, base)
                label = f"{kname}({spk})"
                d_recomputed[(tag, label)] = pr
                drow = n4_doc[tag][label]
                docn = int(drow[1])
                dbase, dnew, ddiff = to_float(drow[2]), to_float(drow[3]), to_float(drow[4])
                dci = parse_interval(drow[5])
                df = pr["diff"]
                checks = [("n", docn, pr["n"], docn == pr["n"]),
                          ("noise-free mean", f4(pr["base"]), drow[2], f4(pr["base"]) == drow[2]),
                          ("noise mean", f4(pr["new"]), drow[3], f4(pr["new"]) == drow[3]),
                          ("diff mean", s4(df["mean"]), drow[4], s4(df["mean"]) == drow[4]),
                          ("diff CI", f"[{s4(df['lo'])}, {s4(df['hi'])}]", drow[5], f"[{s4(df['lo'])}, {s4(df['hi'])}]" == drow[5])]
                allok = True
                for nm, mine_v, doc_v, same in checks:
                    if not same:
                        # numeric tolerance for rounding boundaries
                        T.ok("D", f"{tag} {label} {nm}", str(doc_v), str(mine_v), False)
                        allok = False
                    else:
                        T.ok("D", f"{tag} {label} {nm}", str(doc_v), str(mine_v), True)
                d_rows.append((tag, label, pr["n"], drow[2], f4(pr["base"]), drow[3], f4(pr["new"]), drow[4], s4(df["mean"]),
                               drow[5], f"[{s4(df['lo'])}, {s4(df['hi'])}]", yn(allok)))
    md.append("각 시드에서 모든 입력을 받아들일 때의 오류율(argmax(p_exact) != y의 평균)과 저마진 비율(|2 p1 - 1| < 0.2인 입력의 비율)을 "
              "덤프에서 계산하고, 같은 시드의 잡음 없는 태그와 짝지어 차이의 평균과 95% t 구간(자유도 n - 1)을 구했다. "
              "칸은 \"문서 대 재계산\"이다.\n")
    md.append(md_table(["태그", "값", "짝 n", "잡음 없음 평균 (문서)", "(재계산)", "잡음 모형 평균 (문서)", "(재계산)", "차이 평균 (문서)", "(재계산)",
                        "차이 구간 (문서)", "(재계산)", "결과"], d_rows) + "\n")

    # D-2: fs_d54 coverage and mean shots rows of N4 from recomputed deployments
    md.append("### D-2. N4의 `fs_d54` 시험 커버리지와 시험 평균 샷 행(재계산)\n")
    fs_rows = []
    for tag in NOISE_TAGS:
        for tgname, tg in (("주", "main"), ("보조", "aux")):
            for B in BUDGETS:
                for qname, qkey in (("시험 커버리지", "test_cov"), ("시험 평균 샷", "test_cost")):
                    new = {s: (recs[tag][s]["dep"][("fs_d54", tg)][B][qkey] if recs[tag][s]["dep"][("fs_d54", tg)][B] else None) for s in SEEDS}
                    base = {s: (recs[BASE_OF[tag]][s]["dep"][("fs_d54", "main")][B][qkey]
                                if recs[BASE_OF[tag]][s]["dep"][("fs_d54", "main")][B] else None) for s in SEEDS}
                    pr = paired(new, base)
                    label = f"`fs_d54` {tgname} 목표 B = {B} {qname}"
                    drow = n4_doc[tag][clean_label(label)]
                    if pr["n"] == 0:
                        same = (drow[1] == "0" and all(c == "없음" for c in drow[2:]))
                        T.ok("D2", f"{tag} {label}", " ; ".join(drow[1:]), "n = 0", same)
                        fs_rows.append((tag, clean_label(label), 0, "없음", "없음", "없음", "없음", yn(same)))
                        continue
                    df = pr["diff"]
                    ci_s = f"[{s4(df['lo'])}, {s4(df['hi'])}]" if df["lo"] is not None else "없음"
                    checks = [drow[1] == str(pr["n"]), drow[2] == f4(pr["base"]), drow[3] == f4(pr["new"]),
                              drow[4] == s4(df["mean"]), drow[5] == ci_s]
                    same = all(checks)
                    T.ok("D2", f"{tag} {label}", " ; ".join(drow[1:]),
                         f"{pr['n']}|{f4(pr['base'])}|{f4(pr['new'])}|{s4(df['mean'])}|{ci_s}", same)
                    fs_rows.append((tag, clean_label(label), pr["n"], f"{drow[2]} 대 {f4(pr['base'])}", f"{drow[3]} 대 {f4(pr['new'])}",
                                    f"{drow[4]} 대 {s4(df['mean'])}", f"{drow[5]} 대 {ci_s}", yn(same)))
    n_fs = len(fs_rows)
    n_fs_ok = sum(1 for r_ in fs_rows if r_[-1] == "일치")
    md.append("재계산한 배포(`fs_d54`, 예산별 시험 커버리지와 시험 평균 샷)를 같은 시드의 잡음 없는 배포와 짝지어 문서 N4 표의 해당 행과 대조했다. "
              f"전체 {n_fs}행 가운데 일치 {n_fs_ok}행이다. 일치하지 않은 행만 아래에 싣고, 일치한 행은 요약 표에 센다. "
              "표시된 칸은 \"문서 대 재계산\"이다.\n")
    bad_fs = [r_ for r_ in fs_rows if r_[-1] != "일치"]
    if bad_fs:
        md.append(md_table(["태그", "행", "짝 n", "잡음 없음 평균", "잡음 모형 평균", "차이 평균", "차이 구간", "결과"], bad_fs) + "\n")
    else:
        md.append("불일치 행은 없다.\n")
    # compact: show the k=1 sb rows as sample
    sample = [r_ for r_ in fs_rows if r_[0] == "sb_ts_dn1" and "주 목표" in r_[1]]
    md.append("`sb_ts_dn1` 주 목표 행의 값(문서 대 재계산):\n")
    md.append(md_table(["태그", "행", "짝 n", "잡음 없음 평균", "잡음 모형 평균", "차이 평균", "차이 구간", "결과"], sample) + "\n")

    # ---------------------------------------------------------------- E: N2 and N3
    log("check E")
    md.append("## E. N2와 N3의 재요약\n")
    e_rows2, e_rows3 = [], []
    n2_doc = {}
    RE_N2 = re.compile(r"^- `(\w+)`: 짝 (\d+)개\(.*\), 평균 ([\d.]+), 95% t 구간 \[([\d.]+), ([\d.]+)\]\. (.+)$")
    RE_N3 = re.compile(r"^- `(\w+)`: g_match\(test_selected\) 평균 ([+-][\d.]+), 95% t 구간 \[([+-][\d.]+), ([+-][\d.]+)\], 양수 시드 (\d+)/20, g_match가 정의되지 않는 시드 (\d+)개\. (.+)$")
    doc_n2_line, doc_n3_line = {}, {}
    for ln in doc_lines:
        mm = RE_N2.match(ln)
        if mm:
            doc_n2_line[mm.group(1)] = mm.groups()
        mm = RE_N3.match(ln)
        if mm:
            doc_n3_line[mm.group(1)] = mm.groups()
    n2_table = {clean_label(r_[0]): r_ for r_ in find_table(doc_tables, "N2")}
    n3_table = {clean_label(r_[0]): r_ for r_ in find_table(doc_tables, "N3")}
    for tag in NOISE_TAGS + BASE_TAGS:
        s18 = load_json(RESULTS / f"cc_s18_equal_coverage_shots_{tag}.json")
        s20 = load_json(RESULTS / f"cc_s20_cal_selected_{tag}.json")
        s20_by = {r_["seed"]: r_ for r_ in s20["per_seed"]}
        pairs = []
        for r_ in s18["per_seed"]:
            if s20_by[r_["seed"]]["ladder_certified"] and r_["reached"]:
                pairs.append(r_)
        rv = [r_["B"] / r_["M_eq"] for r_ in pairs]
        stored_r = [r_["r"] for r_ in pairs]
        r_same = max(abs(x - y) for x, y in zip(rv, stored_r)) if rv else 0.0
        st = mean_ci(rv)
        ratio = float(np.mean([r_["B"] for r_ in pairs]) / np.mean([r_["M_eq"] for r_ in pairs]))
        drow = n2_table[tag if tag in NOISE_TAGS else f"잡음 없음 {tag}"]
        dci = parse_interval(drow[3])
        same_n = int(drow[1]) == st["n"]
        same_mean = drow[2] == f4(st["mean"])
        same_ci = drow[3] == f"[{f4(st['lo'])}, {f4(st['hi'])}]"
        same_ratio = drow[4] == f4(ratio)
        same_s18 = (drow[5] == f4(s18["summary"]["r"]["mean"])
                    and drow[6] == f"[{f4(s18['summary']['r']['ci95_t'][0])}, {f4(s18['summary']['r']['ci95_t'][1])}]")
        for nm, same, dv, mv in (("n", same_n, drow[1], st["n"]), ("mean", same_mean, drow[2], f4(st["mean"])),
                                 ("CI", same_ci, drow[3], f"[{f4(st['lo'])}, {f4(st['hi'])}]"),
                                 ("ratio of means", same_ratio, drow[4], f4(ratio)),
                                 ("S18 summary columns", same_s18, drow[5] + " " + drow[6], "S18 summary")):
            T.ok("E", f"N2 {tag} {nm}", str(dv), str(mv), same)
        T.ok("E", f"N2 {tag} stored r equals B / M_eq", "stored r", "B / M_eq", r_same < 1e-12)
        # reading sentence
        sentence = None
        if tag in NOISE_TAGS:
            gl = doc_n2_line[tag]
            if st["hi"] < 1:
                exp = "잡음 모형 아래에서도 사다리의 평균 샷이 더 적다."
            elif st["lo"] > 1:
                exp = "잡음 모형 아래에서는 고정 예산의 샷이 더 적다."
            else:
                exp = "구간이 1을 포함한다."
            sentence = (gl[5], exp)
            T.ok("E", f"N2 {tag} reading sentence", gl[5], exp, gl[5] == exp)
            T.ok("E", f"N2 {tag} reading line numbers", f"{gl[2]} [{gl[3]}, {gl[4]}] n={gl[1]}",
                 f"{f4(st['mean'])} [{f4(st['lo'])}, {f4(st['hi'])}] n={st['n']}",
                 (gl[2], gl[3], gl[4], int(gl[1])) == (f4(st["mean"]), f4(st["lo"]), f4(st["hi"]), st["n"]))
        e_rows2.append((tag, len(pairs), drow[2], f4(st["mean"]), drow[3], f"[{f4(st['lo'])}, {f4(st['hi'])}]", drow[4], f4(ratio),
                        (sentence[0] + " 대 " + sentence[1]) if sentence else "표 행만", yn(same_n and same_mean and same_ci and same_ratio and same_s18
                                                                                       and (sentence is None or sentence[0] == sentence[1]))))
        # N3
        gts = [s20_by[s]["g_match"]["g_test_selected"] for s in SEEDS]
        gcs = [s20_by[s]["g_match"]["g_cal_selected"] for s in SEEDS]
        n_undef = sum(1 for x in gts if x is None)
        gts_v = [x for x in gts if x is not None]
        gcs_v = [x for x in gcs if x is not None]
        st3, sc3 = mean_ci(gts_v), mean_ci(gcs_v)
        npos_t = int(sum(x > 0 for x in gts_v))
        npos_c = int(sum(x > 0 for x in gcs_v))
        drow3 = n3_table[tag if tag in NOISE_TAGS else f"잡음 없음 {tag}"]
        cell_t = (drow3[1] == s4(st3["mean"]) and drow3[2] == f"[{s4(st3['lo'])}, {s4(st3['hi'])}]" and drow3[3] == f"{npos_t}/20")
        cell_c = (drow3[4] == s4(sc3["mean"]) and drow3[5] == f"[{s4(sc3['lo'])}, {s4(sc3['hi'])}]" and drow3[6] == f"{npos_c}/20")
        T.ok("E", f"N3 {tag} test_selected (mean, CI, positives)", " ; ".join(drow3[1:4]),
             f"{s4(st3['mean'])} | [{s4(st3['lo'])}, {s4(st3['hi'])}] | {npos_t}/20", cell_t)
        T.ok("E", f"N3 {tag} cal_selected (mean, CI, positives)", " ; ".join(drow3[4:7]),
             f"{s4(sc3['mean'])} | [{s4(sc3['lo'])}, {s4(sc3['hi'])}] | {npos_c}/20", cell_c)
        T.ok("E", f"N3 {tag} undefined seeds = 0", "0", str(n_undef), n_undef == 0)
        sent3 = None
        if tag in NOISE_TAGS:
            gl = doc_n3_line[tag]
            if st3["lo"] > 0 and npos_t >= 15:
                exp3 = "이득이 있다."
            elif st3["hi"] < 0:
                exp3 = "고정 예산 쪽이 낫다."
            else:
                exp3 = "구간이 0을 포함한다."
            sent3 = (gl[6], exp3)
            T.ok("E", f"N3 {tag} reading sentence", gl[6], exp3, gl[6] == exp3)
            T.ok("E", f"N3 {tag} reading line numbers", f"{gl[1]} [{gl[2]}, {gl[3]}] {gl[4]}/20",
                 f"{s4(st3['mean'])} [{s4(st3['lo'])}, {s4(st3['hi'])}] {npos_t}/20",
                 (gl[1], gl[2], gl[3], int(gl[4])) == (s4(st3["mean"]), s4(st3["lo"]), s4(st3["hi"]), npos_t))
        e_rows3.append((tag, drow3[1], s4(st3["mean"]), drow3[2], f"[{s4(st3['lo'])}, {s4(st3['hi'])}]", drow3[3], f"{npos_t}/20",
                        f"{st3['lo']:+.6f} / {st3['hi']:+.6f}",
                        (sent3[0] + " 대 " + sent3[1]) if sent3 else "표 행만", yn(cell_t and cell_c and (sent3 is None or sent3[0] == sent3[1]))))
    md.append("### E-1. N2\n")
    md.append("짝은 S20의 `ladder_certified`가 참이고 S18의 `reached`가 참인 시드이며, 시드별 r = B / M_eq를 S18 산출의 `per_seed`에서 "
              "다시 계산해 평균과 95% t 구간을 구했다. 평균의 비는 평균 B를 평균 M_eq로 나눈 값이다. 판독 문장은 계획의 N2 규칙"
              "(구간 위 끝 < 1이면 사다리의 평균 샷이 더 적다, 아래 끝 > 1이면 고정 예산의 샷이 더 적다, 그 밖에는 1을 포함한다)을 "
              "전체 정밀도의 구간에 적용한 문장이다. 칸은 \"문서\"와 \"재계산\"을 따로 적는다.\n")
    md.append(md_table(["태그", "짝 n", "평균 r (문서)", "(재계산)", "95% t 구간 (문서)", "(재계산)", "평균의 비 (문서)", "(재계산)",
                        "판독 문장 (문서 대 규칙 적용)", "결과"], e_rows2) + "\n")
    md.append("### E-2. N3\n")
    md.append("판독 값은 S20 산출 `per_seed[].g_match.g_test_selected`이고 분모는 20개 시드다. 판독 문장은 계획의 N3 규칙"
              "(구간이 0보다 위이고 양수 시드가 15 이상이면 이득이 있다, 구간이 0보다 아래이면 고정 예산 쪽이 낫다, 그 밖에는 구간이 0을 포함한다)을 "
              "적용한 문장이다.\n")
    md.append(md_table(["태그", "test_selected 평균 (문서)", "(재계산)", "구간 (문서)", "(재계산)", "양수 (문서)", "(재계산)",
                        "전체 정밀도 구간 끝", "판독 문장 (문서 대 규칙 적용)", "결과(평균, 구간, 양수, cal_selected, 문장)"], e_rows3) + "\n")

    # ---------------------------------------------------------------- F: transcription
    log("check F")
    md.append("## F. 전사 대조\n")
    # F-1 SHA values
    md.append("### F-1. 문서 머리의 SHA-256\n")
    sha_rows = []
    for fn in ("cc_s40_device_noise_sb_ts_dn1.json", "cc_s40_device_noise_sb_ts_dn3.json", "cc_s40_device_noise_mg_ts_dn1.json",
               "cc_s40_device_noise_mg_ts_dn3.json", "cc_s40_schedule_sensitivity_sb_ts_seed0_k1.json"):
        mm = re.search(r"\| `" + re.escape(fn) + r"` \| `([0-9a-f]{64})` \|", doc_text)
        doc_sha = mm.group(1) if mm else None
        disk = sha256_file(RESULTS / fn)
        same = doc_sha == disk
        T.ok("F", f"SHA-256 {fn}", str(doc_sha), disk, same)
        sha_rows.append((fn, doc_sha, disk, yn(same)))
    plan_sha = sha256_file(PLAN)
    mm = re.search(r"\(SHA-256 `([0-9a-f]{64})`\)\. 이 문서의 모든 수", doc_text)
    mm_plan = re.search(r"2절\(SHA-256 `([0-9a-f]{64})`\)", doc_text)
    mm_doc_script = re.search(r"cc_s40_doc\.py`\(SHA-256 `([0-9a-f]{64})`\)", doc_text)
    plan_doc = mm_plan.group(1) if mm_plan else None
    T.ok("F", "SHA-256 plan v18c", str(plan_doc), plan_sha, plan_doc == plan_sha)
    sha_rows.append(("06_audit_response_plan_v18c.md (계획)", plan_doc, plan_sha, yn(plan_doc == plan_sha)))
    gen_sha = sha256_file(ROOT / "scripts" / "20_analysis" / "cc_s40_doc.py")
    gen_doc = mm_doc_script.group(1) if mm_doc_script else None
    T.ok("F", "SHA-256 cc_s40_doc.py (generator, file hash only)", str(gen_doc), gen_sha, gen_doc == gen_sha)
    sha_rows.append(("cc_s40_doc.py (생성 스크립트, 해시만 대조, 내용은 읽지 않음)", gen_doc, gen_sha, yn(gen_doc == gen_sha)))
    md.append(md_table(["파일", "문서 값", "디스크 값", "결과"], sha_rows) + "\n")

    # runner-recorded input hashes
    n_in, n_in_ok = 0, 0
    for tag in NOISE_TAGS:
        for key, v in S40[tag]["provenance"]["inputs"].items():
            if "path" in v and "sha256" in v:
                p = Path(v["path"])
                if not p.exists():
                    p = ROOT / "results" / Path(v["path"]).name
                same = p.exists() and sha256_file(p) == v["sha256"]
                n_in += 1
                n_in_ok += same
                T.ok("F2", f"{tag} recorded input hash {key}", v["sha256"][:16], (sha256_file(p)[:16] if p.exists() else "없음"), same)
    md.append(f"요약 JSON `provenance.inputs`에 기록된 입력 파일 SHA-256 {n_in}개(태그 4개의 합계)를 디스크의 파일과 대조했다. 일치 {n_in_ok}/{n_in}.\n")

    # F-2 N1 doc vs JSON
    md.append("### F-2. 문서 표와 요약 JSON의 전사 대조\n")
    f_items = []

    def rec_f(item, doc_v, json_v, same):
        T.ok("F3", item, str(doc_v), str(json_v), same)
        f_items.append((item, str(doc_v), str(json_v), yn(same)))

    # N1 tables vs JSON
    for tag in NOISE_TAGS + BASE_TAGS:
        for label, drow, tg_, proc in [(a, b, c, d) for (a, b, t_, c, d) in n1_defs if t_ == tag]:
            # locate JSON block
            if tag in NOISE_TAGS:
                blk = S40[tag]["N1"]["main" if label.endswith("주") else "aux"][proc]["by_budget"]
            else:
                blk = S40[[t for t in NOISE_TAGS if BASE_OF[t] == tag][0]]["N1"]["base"][proc]["by_budget"]
            for i, B in enumerate(BUDGETS):
                dv = parse_n1(drow[1 + i])
                jv = (blk[str(B)]["deployed"], blk[str(B)]["test_risk_above_alpha"])
                rec_f(f"N1 {label} {tag} B={B}", f"{dv[0]}/20, {dv[1]}", f"{jv[0]}/20, {jv[1]}", dv == jv)
    n_f_n1 = len(f_items)
    # N2/N3 tables vs JSON
    for tag in NOISE_TAGS:
        j = S40[tag]
        drow = n2_table[tag]
        r = j["N2"]["main"]["r"]
        rec_f(f"N2 {tag} mean", drow[2], f4(r["mean"]), drow[2] == f4(r["mean"]))
        rec_f(f"N2 {tag} CI", drow[3], f"[{f4(r['ci95_t'][0])}, {f4(r['ci95_t'][1])}]", drow[3] == f"[{f4(r['ci95_t'][0])}, {f4(r['ci95_t'][1])}]")
        rr = j["N2"]["main"]["ratio_of_means_descriptive"]["mean_B_over_mean_M_eq"]
        rec_f(f"N2 {tag} ratio of means", drow[4], f4(rr), drow[4] == f4(rr))
        drow3 = n3_table[tag]
        t3 = j["N3"]["main"]["test_selected"]
        c3 = j["N3"]["main"]["cal_selected"]
        rec_f(f"N3 {tag} test_selected mean", drow3[1], s4(t3["mean"]), drow3[1] == s4(t3["mean"]))
        rec_f(f"N3 {tag} test_selected CI", drow3[2], f"[{s4(t3['ci95_t'][0])}, {s4(t3['ci95_t'][1])}]",
              drow3[2] == f"[{s4(t3['ci95_t'][0])}, {s4(t3['ci95_t'][1])}]")
        rec_f(f"N3 {tag} test_selected positives", drow3[3], f"{t3['n_positive']}/20", drow3[3] == f"{t3['n_positive']}/20")
        rec_f(f"N3 {tag} cal_selected mean", drow3[4], s4(c3["mean"]), drow3[4] == s4(c3["mean"]))
        rec_f(f"N3 {tag} cal_selected positives", drow3[6], f"{c3['n_positive']}/20", drow3[6] == f"{c3['n_positive']}/20")
    # base rows
    for base in BASE_TAGS:
        jt = S40[[t for t in NOISE_TAGS if BASE_OF[t] == base][0]]
        drow = n2_table[f"잡음 없음 {base}"]
        r = jt["N2"]["base"]["r"]
        rec_f(f"N2 base {base} mean", drow[2], f4(r["mean"]), drow[2] == f4(r["mean"]))
        rec_f(f"N2 base {base} CI", drow[3], f"[{f4(r['ci95_t'][0])}, {f4(r['ci95_t'][1])}]", drow[3] == f"[{f4(r['ci95_t'][0])}, {f4(r['ci95_t'][1])}]")
        drow3 = n3_table[f"잡음 없음 {base}"]
        t3 = jt["N3"]["base"]["test_selected"]
        rec_f(f"N3 base {base} test_selected mean", drow3[1], s4(t3["mean"]), drow3[1] == s4(t3["mean"]))
        rec_f(f"N3 base {base} test_selected CI", drow3[2], f"[{s4(t3['ci95_t'][0])}, {s4(t3['ci95_t'][1])}]",
              drow3[2] == f"[{s4(t3['ci95_t'][0])}, {s4(t3['ci95_t'][1])}]")
    # N4 all rows vs JSON
    n4_json_spec = []
    for tgname, jk in (("주", "fs_d54_by_budget"), ("보조", "fs_d54_by_budget_aux")):
        for B in BUDGETS:
            n4_json_spec.append((f"fs_d54 {tgname} 목표 B = {B} 시험 커버리지", lambda N4, jk=jk, B=B: N4[jk][str(B)]["test_cov"]))
            n4_json_spec.append((f"fs_d54 {tgname} 목표 B = {B} 시험 평균 샷", lambda N4, jk=jk, B=B: N4[jk][str(B)]["test_cost"]))
    n4_json_spec += [("사다리(A2, S11) 시험 커버리지", lambda N4: N4["ladder_a2"]["test_cov"]),
                     ("사다리(A2, S11) 시험 평균 샷", lambda N4: N4["ladder_a2"]["test_shots"]),
                     ("사다리 정확 커버리지 c_lad(S7)", lambda N4: N4["ladder_exact_s7"]["c_lad"]),
                     ("사다리 기대 샷 B(S7)", lambda N4: N4["ladder_exact_s7"]["B_expected_shots"])]
    for kname, key in (("전체 커버리지 오류율", "full_coverage_error"), ("저마진 입력 비율", "low_margin_fraction")):
        for spk, sp in sp_map:
            n4_json_spec.append((f"{kname}({spk})", lambda N4, key=key, sp=sp: N4[key][sp]))
    n_n4_rows = 0
    for tag in NOISE_TAGS:
        N4 = S40[tag]["N4"]
        for label, getter in n4_json_spec:
            drow = n4_doc[tag][label]
            leaf = getter(N4)
            n_n4_rows += 1
            if leaf["n_pairs"] == 0:
                same = drow[1] == "0" and all(c == "없음" for c in drow[2:])
                rec_f(f"N4 {tag} {label}", " ; ".join(drow[1:]), "n_pairs 0", same)
                continue
            df = leaf["difference_new_minus_base"]
            ci = df["ci95_t"]
            exp = [str(leaf["n_pairs"]), f4(leaf["base"]["mean"]), f4(leaf["new"]["mean"]), s4(df["mean"]),
                   f"[{s4(ci[0])}, {s4(ci[1])}]" if ci else "없음"]
            rec_f(f"N4 {tag} {label}", " ; ".join(drow[1:]), " ; ".join(exp), list(drow[1:]) == exp)
    # S32 tables vs JSON
    n_s32 = 0
    for dB_key, h3 in (("0.01", "δ_B = 0.01"), ("0.1", "δ_B = 0.1")):
        rows_ = {clean_label(r_[0]): r_ for r_ in find_table(doc_tables, "S32", h3)}
        for tag in NOISE_TAGS:
            for lab, blk in (("주 목표", "main"), ("보조 목표", "aux")):
                drow = rows_[f"{tag} {lab}"]
                for i, B in enumerate(BUDGETS):
                    bb = S40[tag]["S32"][blk]["summary"]["by_delta_B"][dB_key]["by_budget"][str(B)]
                    exp = f"{bb['deployed_seeds']}, {bb['n_ladder']}, {bb['n_test_risk_at_or_below_alpha']}, {bb['n_test_mean_shots_at_or_below_B']}"
                    rec_f(f"S32 δ_B={dB_key} {tag} {lab} B={B}", drow[1 + i], exp, drow[1 + i] == exp)
                    n_s32 += 1
        for base in BASE_TAGS:
            drow = rows_[f"잡음 없음 {base}"]
            jt = S40[[t for t in NOISE_TAGS if BASE_OF[t] == base][0]]
            for i, B in enumerate(BUDGETS):
                bb = jt["S32"]["base"]["summary"]["by_delta_B"][dB_key]["by_budget"][str(B)]
                exp = f"{bb['deployed_seeds']}, {bb['n_ladder']}, {bb['n_test_risk_at_or_below_alpha']}, {bb['n_test_mean_shots_at_or_below_B']}"
                rec_f(f"S32 δ_B={dB_key} 잡음 없음 {base} B={B}", drow[1 + i], exp, drow[1 + i] == exp)
                n_s32 += 1
    # schedule table
    sch = load_json(RESULTS / "cc_s40_schedule_sensitivity_sb_ts_seed0_k1.json")
    srows = {clean_label(r_[0]): r_ for r_ in find_table(doc_tables, "일정 가정의 민감도")}
    sched_spec = [("개발 오류율", lambda s: s["error_rate"]["dev"]), ("교정 오류율", lambda s: s["error_rate"]["cal"]),
                  ("시험 오류율", lambda s: s["error_rate"]["test"]),
                  ("마진 회귀 기울기(개발)", lambda s: s["margin_slope"]["dev"]), ("마진 회귀 기울기(교정)", lambda s: s["margin_slope"]["cal"]),
                  ("마진 회귀 기울기(시험)", lambda s: s["margin_slope"]["test"]), ("마진 회귀 기울기(세 분할 합침)", lambda s: s["margin_slope"]["pooled"])]
    n_sched = 0
    for lab, g in sched_spec:
        drow = srows[lab]
        asap, alap = g(sch["asap"]), g(sch["alap"])
        exp = [f4(asap), f4(alap), s4(alap - asap)]
        rec_f(f"일정 민감도 {lab}", " ; ".join(drow[1:4]), " ; ".join(exp), list(drow[1:4]) == exp)
        n_sched += 1
        # difference block of JSON
        dj = g({"error_rate": sch["difference_alap_minus_asap"]["error_rate"], "margin_slope": sch["difference_alap_minus_asap"]["margin_slope"]})
        rec_f(f"일정 민감도 {lab} JSON difference block", s4(alap - asap), s4(dj), s4(alap - asap) == s4(dj))
    mm = re.search(r"잡음 없는 개발 오류율은 ([\d.]+)이다\. 대기 구간 수는 ASAP (\d+)개, ALAP (\d+)개다", doc_text)
    rec_f("일정 민감도 잡음 없는 개발 오류율", mm.group(1), f4(sch["noise_free"]["error_rate"]["dev"]), mm.group(1) == f4(sch["noise_free"]["error_rate"]["dev"]))
    rec_f("일정 민감도 대기 구간 수 ASAP", mm.group(2), str(sch["noise_program"]["asap"]["n_idle_intervals"]),
          int(mm.group(2)) == sch["noise_program"]["asap"]["n_idle_intervals"])
    rec_f("일정 민감도 대기 구간 수 ALAP", mm.group(3), str(sch["noise_program"]["alap"]["n_idle_intervals"]),
          int(mm.group(3)) == sch["noise_program"]["alap"]["n_idle_intervals"])
    mx = max(sch["checks"]["asap_equals_dump"]["max_abs_diff_by_split"].values())
    mm2 = re.search(r"분할별 최대 차이 ([\d.e+-]+) 안에서 같다\(허용 ([\d.e+-]+)\)", doc_text)
    rec_f("일정 민감도 ASAP-덤프 최대 차이", mm2.group(1), f"{mx:.1e}", mm2.group(1) == f"{mx:.1e}")
    rec_f("일정 민감도 허용 오차", mm2.group(2), f"{sch['checks']['asap_equals_dump']['tolerance']:.0e}",
          float(mm2.group(2)) == sch["checks"]["asap_equals_dump"]["tolerance"])
    md.append(f"문서의 표 칸을 요약 JSON(`cc_s40_device_noise_<태그>.json`)과 일정 민감도 JSON의 해당 값에서 같은 자릿수로 만든 문자열과 "
              f"대조했다. 대조한 칸은 N1 {n_f_n1}개, N4 {n_n4_rows}행(행당 5칸), S32 {n_s32}개, N2와 N3 표, 일정 민감도 표와 본문 문장이다. "
              f"전체 {len(f_items)}항목 가운데 일치 {sum(1 for r_ in f_items if r_[3] == '일치')}개이다. 아래 표에는 서로 다른 구역에서 "
              "고른 항목과 불일치 항목을 싣는다.\n")
    f_bad = [r_ for r_ in f_items if r_[3] != "일치"]
    pick = []
    seen = defaultdict(int)
    for r_ in f_items:
        grp = r_[0].split()[0] if not r_[0].startswith("N1") else "N1 " + r_[0].split()[1]
        if seen[grp] < 4:
            pick.append(r_)
            seen[grp] += 1
    md.append(md_table(["항목", "문서 값", "JSON에서 만든 값", "결과"], pick + [r_ for r_ in f_bad if r_ not in pick]) + "\n")

    # F-3 schedule ASAP recomputation from dumps
    md.append("### F-3. 일정 민감도 표의 ASAP 열 재계산(덤프)\n")
    d_new = load_dump("sb_ts_dn1", 0)
    d_base = load_dump("sb_ts", 0)
    sched_rows = []
    pool_x, pool_y = [], []
    for sp in ("dev", "cal", "test"):
        pn, pb, yy = d_new[f"p_exact_{sp}"], d_base[f"p_exact_{sp}"], d_new[f"y_{sp}"].astype(int)
        err = float((pn.argmax(1) != yy).mean())
        x = 2 * pb[:, 1] - 1
        yv = 2 * pn[:, 1] - 1
        slope = float((x * yv).sum() / (x * x).sum())
        pool_x.append(x)
        pool_y.append(yv)
        jerr = sch["asap"]["error_rate"][sp]
        jsl = sch["asap"]["margin_slope"][sp]
        sched_rows.append((f"{sp} 오류율", f4(jerr), f4(err), yn(f4(jerr) == f4(err) and abs(jerr - err) < 1e-12)))
        sched_rows.append((f"{sp} 마진 기울기", f4(jsl), f4(slope), yn(abs(jsl - slope) < 1e-12)))
        T.ok("G", f"schedule ASAP {sp} error rate", f4(jerr), f4(err), abs(jerr - err) < 1e-12)
        T.ok("G", f"schedule ASAP {sp} margin slope", f4(jsl), f4(slope), abs(jsl - slope) < 1e-12)
    xp, yp = np.concatenate(pool_x), np.concatenate(pool_y)
    slope_p = float((xp * yp).sum() / (xp * xp).sum())
    sched_rows.append(("세 분할 합침 마진 기울기", f4(sch["asap"]["margin_slope"]["pooled"]), f4(slope_p),
                       yn(abs(sch["asap"]["margin_slope"]["pooled"] - slope_p) < 1e-12)))
    T.ok("G", "schedule ASAP pooled margin slope", f4(sch["asap"]["margin_slope"]["pooled"]), f4(slope_p),
         abs(sch["asap"]["margin_slope"]["pooled"] - slope_p) < 1e-12)
    nf_dev = float((d_base["p_exact_dev"].argmax(1) != d_base["y_dev"].astype(int)).mean())
    sched_rows.append(("잡음 없는 개발 오류율", f4(sch["noise_free"]["error_rate"]["dev"]), f4(nf_dev),
                       yn(f4(sch["noise_free"]["error_rate"]["dev"]) == f4(nf_dev))))
    T.ok("G", "schedule noise-free dev error", f4(sch["noise_free"]["error_rate"]["dev"]), f4(nf_dev),
         f4(sch["noise_free"]["error_rate"]["dev"]) == f4(nf_dev))
    md.append("`sb_ts_dn1` 시드 0 덤프(ASAP)와 `sb_ts` 시드 0 덤프로 일정 민감도 JSON의 ASAP 값을 다시 계산했다. ALAP 열은 변환 회로와 "
              "잡음 모의기가 필요해 재계산하지 않았다(미확인).\n")
    md.append(md_table(["값", "JSON의 ASAP", "덤프에서 재계산", "결과"], sched_rows) + "\n")
    T.unver("G", "ALAP column of schedule sensitivity, idle-interval counts 33/26", "needs transpiled circuit and noise simulator (not re-run)")
    T.unver("D2", "N4 rows for ladder (A2, S11) coverage and shots", "needs A2/S11 certified ladder and test shots; only transcribed against JSON")
    T.unver("D2", "N4 rows for exact ladder coverage c_lad and expected shots B (S7)", "needs S7 exact computation; only transcribed against JSON")
    T.unver("E", "S18 M_eq per seed (first fixed M reaching the ladder coverage)", "needs exact fixed-read coverage scan; r recomputed from stored B and M_eq only")
    T.unver("E", "S20 g_match per-seed values (comparator pool and test-selected gains)", "needs S11 pool and gains; summarised from stored per-seed values only")
    T.unver("F", "S32 table values (budget certificate with ladder configurations)", "needs S32 ladder-level certification; only transcribed against JSON")
    T.unver("Z", "p_exact_* equal to the output of the stated noise model (snapshot values, gate and readout channels)",
            "needs the transpiled circuit, calibration snapshot and noise simulator; dumps are taken as given")
    T.unver("E", "S18 per-seed expected ladder shots B (S7) and exact coverage c_lad", "needs S7 exact ladder computation; taken from stored S18 values")

    # ---------------------------------------------------------------- tally
    md.append("## T. 집계\n")
    names = {"H": "H 보조 함수 대조", "R": "R 저장 S8과 시드별 대조", "S": "S S32 stored_fs_d54 블록 대조", "Z": "Z 덤프 구조 점검", "A": "A k = 3 첫 마디 정지와 대조 사례", "B": "B N1", "C": "C 목표 알파",
             "D": "D N4 단순 양", "D2": "D-2 N4 fs_d54 행", "E": "E N2와 N3", "F": "F SHA-256", "F2": "F 기록된 입력 해시",
             "F3": "F 문서 대 JSON 전사", "G": "G 일정 민감도 ASAP 재계산"}
    trows = []
    tot = Counter()
    for k in ["H", "R", "S", "Z", "A", "B", "C", "D", "D2", "E", "F", "F2", "F3", "G"]:
        c = T.c.get(k, Counter())
        trows.append((names[k], c["match"], c["mismatch"], c["notation"], c["unverified"]))
        tot.update(c)
    trows.append(("합계", tot["match"], tot["mismatch"], tot["notation"], tot["unverified"]))
    md.append(md_table(["구역", "일치 항목 수", "불일치 항목 수", "표기 차이 항목 수", "미확인 항목 수"], trows) + "\n")
    md.append("### 불일치 항목\n")
    if T.mismatch:
        md.append(md_table(["구역", "항목", "저장값", "재계산값", "비고"],
                           [(m_["check"], m_["item"], str(m_["stored"])[:120], str(m_["recomputed"])[:120], m_["note"][:160])
                            for m_ in T.mismatch]) + "\n")
    else:
        md.append("불일치 항목은 없다.\n")
    md.append("### 미확인 항목\n")
    md.append(md_table(["구역", "항목", "사유"], [(u["check"], u["item"], u["reason"]) for u in T.unverified]) + "\n")

    # ---------------------------------------------------------------- write outputs
    READ_FILES.add(DOC.resolve())
    READ_FILES.add(PLAN.resolve())
    READ_FILES.add((ROOT / "scripts" / "20_analysis" / "cc_s40_doc.py").resolve())  # hash only
    manifest = []
    for p in sorted(READ_FILES):
        manifest.append((str(p.relative_to(ROOT.resolve())).replace("\\", "/"), sha256_file(p)))
    non_dump = [m_ for m_ in manifest if not m_[0].startswith("results/instances/")]
    dumps = [m_ for m_ in manifest if m_[0].startswith("results/instances/")]
    (out_dir / "manifest_files.md").write_text(
        "### 데이터와 문서 파일(스크립트가 연 파일)\n\n" + md_table(["파일", "SHA-256"], non_dump) + "\n\n### 덤프 파일\n\n"
        + md_table(["파일", "SHA-256"], dumps) + "\n", encoding="utf-8")
    (out_dir / "tables.md").write_text("\n".join(md), encoding="utf-8")
    (out_dir / "run_log.txt").write_text("\n".join(LOG), encoding="utf-8")
    summary = {"counts": {k: dict(v) for k, v in T.c.items()}, "mismatches": T.mismatch, "notation": T.notation,
               "unverified": T.unverified, "started": now}
    (out_dir / "results.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    log("done. counts:", {k: dict(v) for k, v in T.c.items()})
    log("total mismatches:", len(T.mismatch), "notation:", len(T.notation))


if __name__ == "__main__":
    main()
