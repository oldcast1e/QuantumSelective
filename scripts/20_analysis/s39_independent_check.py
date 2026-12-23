# -*- coding: utf-8 -*-
"""S39 독립 검증: 저장된 덤프의 확률에서 (b)의 클래스별 p값과 예산별 배포를 다시 계산해 결과 JSON과 대조한다.

계획 `docs/03_protocols/06_audit_response_plan_v18b.md` 4절이 정한 검증이다. 구현 코드(프로젝트의 scripts/ 아래 모듈과 인증
함수)를 가져오거나 실행하지 않고 numpy, scipy, 표준 라이브러리만 쓴다. 입력은 읽기 전용이다.

  - 덤프:       results/instances/cc_<tag>_seed<n>.npz  (p_exact_cal/test/dev, y_cal/test/dev)
  - 대조 대상:  results/cc_s39_class_weight_<tag>.json  (per_seed[].b, config)
  - 출력:       results/s39_independent_check_<tag>.json (배타 생성, 있으면 거부)

대조하는 값(블록 (b), 임계값 1/2):
  (i)   클래스별 목표 alpha_0, alpha_1, 분할 크기와 클래스별 개수
  (ii)  구성 360개의 클래스별 p값과 교집합-합집합 p값(결과 JSON에는 사슬의 첫 마디 p값만 저장되어 있다. 나머지는 (iii)의
        사슬별 인증 접두부 길이와 인증 구성 수, 교정 수락 합이 간접으로 대조한다)
  (iii) 네 수준(fs_d54, fs_d18, bonf_d1080, bonf_d360)의 인증 구성 수와 사슬별 접두부 길이
  (iv)  다섯 예산의 배포: 유무, 고른 구성, 시험 분할의 수락 수와 오류 수(전체와 클래스별), 커버리지, 위험, 평균 샷

시드는 `--seeds`로 주거나, 생략하면 결과 JSON에서 (b), fs_d54, B = 256 배포가 있는 가장 작은 시드와 없는 가장 작은 시드를 고른다.
허용 오차: 정수, 문자열, 논리값, 선택은 정확히 일치. 실수는 절대 1e-10 또는 상대 1e-8.

실행 예 (프로젝트 루트에서):
  python -I -B scripts/20_analysis/s39_independent_check.py --tag mg_tsw
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import datetime as _dt  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import platform  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import scipy  # noqa: E402
from scipy.stats import beta, binom  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"

# ------------------------------------------------------------------------------------------------ 정의 (계획 v18b와 문서 47의 1.2절)
DELTA = 0.1
ALPHA_SCALE = 0.8
TAU = 0.5
FIXED_M = (64, 128, 256, 512, 1024)
POLICIES = tuple(f"M{m}" for m in FIXED_M) + ("ladder",)
STAGES = (64, 128, 256, 512, 1024)                 # 사다리의 누적 샷 수 단계
INCR = (64, 64, 128, 256, 512)                     # 단계 사이에 더하는 샷 수
LAMBDAS = np.round(np.linspace(0.02, 0.60, 20), 4)  # 임계값 20개 (소수 넷째 자리 반올림)
DSHOTS = (0.01, 0.05, 0.10)
BUDGETS = (64, 128, 256, 512, 1024)
LEVELS = {"fs_d54": ("fs", 54), "fs_d18": ("fs", 18), "bonf_d1080": ("bonf", 1080), "bonf_d360": ("bonf", 360)}
SEED_CAL, SEED_TEST = 1000, 2000
N_POL, N_DSH, N_LAM = len(POLICIES), len(DSHOTS), len(LAMBDAS)
N_CHAINS = N_POL * N_DSH                          # 18
CHAIN_LABELS = [f"{pol}|dshot={dsh}" for pol in POLICIES for dsh in DSHOTS]
ABS_TOL, REL_TOL = 1e-10, 1e-8


# ------------------------------------------------------------------------------------------------ 측정 규칙
_tab_cache: dict = {}


def margin_tables(M: int, eta: float):
    """k = 0..M 각각의 Clopper-Pearson 구간 [lo, hi] (양쪽 합 eta)와 그 구간의 |2q - 1| 상의 아래 끝과 위 끝."""
    key = (M, float(eta))
    if key in _tab_cache:
        return _tab_cache[key]
    k = np.arange(M + 1, dtype=float)
    lo = np.zeros(M + 1)
    hi = np.ones(M + 1)
    lo[1:] = beta.ppf(eta / 2, k[1:], M - k[1:] + 1.0)
    hi[:-1] = beta.ppf(1 - eta / 2, k[:-1] + 1.0, M - k[:-1])
    a, b = np.abs(2 * lo - 1), np.abs(2 * hi - 1)
    inside = (lo <= 0.5) & (hi >= 0.5)
    under = np.where(inside, 0.0, np.minimum(a, b))
    over = np.maximum(a, b)
    _tab_cache[key] = (under, over)
    return under, over


def draw_fixed(p1: np.ndarray, M: int, base: int, seed: int) -> np.ndarray:
    """고정 샷 M: 새 default_rng(base + seed)로 입력마다 클래스 1 횟수를 한 번에 뽑는다."""
    rng = np.random.default_rng(base + seed)
    return rng.binomial(M, p1)


def draw_ladder(p1: np.ndarray, base: int, seed: int) -> list:
    """사다리: 새 default_rng(base + seed)로 단계마다 증분 샷을 뽑아 누적한 클래스 1 횟수(단계별 배열)."""
    rng = np.random.default_rng(base + seed)
    cum = np.zeros(len(p1), dtype=np.int64)
    traj = []
    for inc in INCR:
        cum = cum + rng.binomial(inc, p1)
        traj.append(cum.copy())
    return traj


def decide_fixed(k: np.ndarray, M: int, dsh: float, lam: float):
    under, _ = margin_tables(M, dsh)
    return under[k] > lam, (k / M >= TAU).astype(np.int8), float(M)


def decide_ladder(traj: list, dsh: float, lam: float):
    n = len(traj[0])
    acc = np.zeros(n, dtype=bool)
    pred = np.zeros(n, dtype=np.int8)
    shots = np.full(n, float(STAGES[-1]))
    done = np.zeros(n, dtype=bool)
    eta = dsh / len(STAGES)
    for M, k in zip(STAGES, traj):
        under, over = margin_tables(M, eta)
        a = (~done) & (under[k] > lam)
        d = (~done) & (over[k] < lam)
        acc[a] = True
        pred[a] = (k[a] / M >= TAU).astype(np.int8)
        shots[a | d] = M
        done |= (a | d)
    return acc, pred, float(shots.mean())


# ------------------------------------------------------------------------------------------------ 교정 분할의 수락 수와 오류 수
def calibration_counts(p_cal: np.ndarray, y_cal: np.ndarray, seed: int):
    """m_y, k_y: [2, 18, 20] 클래스별 수락 수와 오류 수, cost: [18, 20] 교정 평균 샷."""
    p1 = p_cal[:, 1]
    m_y = np.zeros((2, N_CHAINS, N_LAM), dtype=np.int64)
    k_y = np.zeros((2, N_CHAINS, N_LAM), dtype=np.int64)
    cost = np.zeros((N_CHAINS, N_LAM))
    sel = [y_cal == 0, y_cal == 1]
    for pi, pol in enumerate(POLICIES):
        if pol == "ladder":
            traj = draw_ladder(p1, SEED_CAL, seed)
        else:
            M = int(pol[1:])
            kk = draw_fixed(p1, M, SEED_CAL, seed)
        for j, dsh in enumerate(DSHOTS):
            c = pi * N_DSH + j
            for h, lam in enumerate(LAMBDAS):
                if pol == "ladder":
                    acc, pred, cst = decide_ladder(traj, dsh, float(lam))
                else:
                    acc, pred, cst = decide_fixed(kk, M, dsh, float(lam))
                wrong = acc & (pred != y_cal)
                for y in (0, 1):
                    m_y[y, c, h] = int((acc & sel[y]).sum())
                    k_y[y, c, h] = int((wrong & sel[y]).sum())
                cost[c, h] = cst
    return m_y, k_y, cost


# ------------------------------------------------------------------------------------------------ 목표, p값, 인증
def class_targets(p_dev: np.ndarray, y_dev: np.ndarray):
    """alpha_y = 0.8 x (개발 분할의 클래스 y 입력 가운데 1{p_1 >= 1/2} != y인 비율). 개발 입력이 없는 클래스는 None."""
    pred = (p_dev[:, 1] >= TAU).astype(int)
    out = []
    for y in (0, 1):
        s = y_dev == y
        out.append(float(ALPHA_SCALE * np.mean(pred[s] != y)) if s.any() else None)
    return out


def overall_target(p_dev: np.ndarray, y_dev: np.ndarray) -> float:
    return float(ALPHA_SCALE * np.mean(p_dev.argmax(1) != y_dev))


def iu_pvalues(m_y: np.ndarray, k_y: np.ndarray, alphas: list):
    """클래스별 이항 꼬리 p값 P_y = F_Bin(k_y; m_y, alpha_y) (m_y = 0이면 1)와 교집합-합집합 p값 = 두 값의 최댓값.
    어느 클래스의 수락이 0이거나 목표가 0 또는 없으면 p값은 NaN(인증하지 않는다)."""
    P = np.ones(m_y.shape)
    for y in (0, 1):
        a = 0.0 if alphas[y] is None else alphas[y]
        pos = m_y[y] > 0
        P[y][pos] = binom.cdf(k_y[y][pos], m_y[y][pos], a)
    p = np.maximum(P[0], P[1])
    p = np.where((m_y == 0).any(axis=0), np.nan, p)
    if any(a is None or a == 0 for a in alphas):
        p = np.full(p.shape, np.nan)
    return p, P


def certify(p: np.ndarray, kind: str, level: float) -> np.ndarray:
    cert = np.zeros(p.shape, dtype=bool)
    if kind == "bonf":
        return p <= level                              # NaN은 거짓
    for c in range(p.shape[0]):
        for h in range(N_LAM - 1, -1, -1):             # 임계값 내림차순, 처음 실패에서 멈춘다
            if p[c, h] <= level:
                cert[c, h] = True
            else:
                break
    return cert


def threshold_margin(p: np.ndarray, cert: np.ndarray, kind: str, level: float) -> dict:
    """대조가 수준 경계에 얼마나 민감한지 보는 기술 값(대조 항목이 아니다). 기각된 노드의 p/수준 최댓값과, 기각에 실패해 사슬이
    멈춘 노드(fs) 또는 기각되지 않은 노드(bonf)의 p/수준 최솟값. 유한한 p값만 센다."""
    rej = p[cert]
    rej = rej[np.isfinite(rej)]
    stop = []
    if kind == "fs":
        for c in range(p.shape[0]):
            pref = int(cert[c].sum())
            if pref < N_LAM:
                v = p[c, N_LAM - 1 - pref]            # 임계값 내림차순에서 처음 실패한 노드
                if np.isfinite(v):
                    stop.append(float(v))
    else:
        v = p[~cert]
        stop = [float(x) for x in v[np.isfinite(v)]]
    return {"max_p_over_level_among_rejected": (float(rej.max() / level) if rej.size else None),
            "min_p_over_level_among_first_failures": (float(min(stop) / level) if stop else None)}


def select(cert: np.ndarray, m_tot: np.ndarray, cost: np.ndarray, B: int):
    """인증된 구성 가운데 교정 평균 샷 <= B + 1e-9인 것 중 교정 커버리지(모든 입력)가 가장 큰 구성. 동률은 열거 순서
    (정책 M64..M1024, 사다리 / 샷 오류 수준 / 임계값 오름차순)에서 앞선 것."""
    best, ties = None, 0
    for c in range(N_CHAINS):
        for h in range(N_LAM):
            if cert[c, h] and cost[c, h] <= B + 1e-9:
                if best is None or m_tot[c, h] > best[0]:
                    best, ties = (int(m_tot[c, h]), c, h), 1
                elif m_tot[c, h] == best[0]:
                    ties += 1
    return best, ties


def test_decisions(p_test: np.ndarray, pol: str, dsh: float, lam: float, seed: int):
    """배포 구성 하나의 시험 분할 결정: 새 default_rng(2000 + seed)."""
    p1 = p_test[:, 1]
    if pol == "ladder":
        return decide_ladder(draw_ladder(p1, SEED_TEST, seed), dsh, lam)
    M = int(pol[1:])
    return decide_fixed(draw_fixed(p1, M, SEED_TEST, seed), M, dsh, lam)


def deployment(c: int, h: int, m_tot: np.ndarray, n_cal: int, cost: np.ndarray, p_test, y_test, seed, alpha, alpha_y, cache):
    pol, dsh, lam = POLICIES[c // N_DSH], DSHOTS[c % N_DSH], float(LAMBDAS[h])
    key = (pol, lam, dsh)
    if key not in cache:
        acc, pred, tcost = test_decisions(p_test, pol, dsh, lam, seed)
        cache[key] = (acc, pred, tcost)
    acc, pred, tcost = cache[key]
    wrong = acc & (pred != y_test)
    risk = float(wrong.sum() / acc.sum()) if acc.any() else None
    cls = {}
    for y in (0, 1):
        s = y_test == y
        n, na, ne = int(s.sum()), int((acc & s).sum()), int((wrong & s).sum())
        er = (ne / na) if na else None
        tgt = alpha_y[y]
        cls[str(y)] = {"n": n, "n_accepted": na, "n_errors_accepted": ne, "coverage": (na / n) if n else None,
                       "error_rate_accepted": er, "target": tgt,
                       "held": bool(er is not None and tgt is not None and er <= tgt)}
    return {"policy": pol, "lambda": lam, "dshot": dsh, "cal_cov": int(m_tot[c, h]) / n_cal, "cal_cost": float(cost[c, h]),
            "test_cov": float(acc.mean()), "test_risk": risk, "test_cost": float(tcost),
            "held": bool(risk is not None and risk <= alpha),
            "both_classes_held": bool(all(cls[str(y)]["held"] for y in (0, 1))),
            "class_risk_undefined": [str(y) for y in (0, 1) if cls[str(y)]["error_rate_accepted"] is None],
            "class": cls, "test_risk_above_alpha": bool(risk is not None and risk > alpha)}


# ------------------------------------------------------------------------------------------------ 대조 장부
class Ledger:
    def __init__(self):
        self.items: list = []

    def add(self, group: str, seed, path: str, ours, stored, real: bool = False):
        if isinstance(ours, (bool, np.bool_)) or isinstance(stored, (bool, np.bool_)):
            real = False
        if ours is None or stored is None:
            real = False
        if real:
            a, b = float(ours), float(stored)
            if math.isnan(a) and math.isnan(b):
                ad, rd, ok, same = 0.0, 0.0, True, True
            else:
                ad = abs(a - b)
                rd = ad / max(abs(a), abs(b)) if max(abs(a), abs(b)) > 0 else 0.0
                ok = bool(ad <= ABS_TOL or rd <= REL_TOL)
                same = a == b
        else:
            ok = bool((ours is None) == (stored is None) and ours == stored)
            ad, rd, same = (0.0 if ok else 1.0), (0.0 if ok else 1.0), ok
        self.items.append({"group": group, "seed": seed, "path": path, "kind": "real" if real else "exact",
                           "ours": _clean(ours), "stored": _clean(stored), "abs_diff": ad, "rel_diff": rd,
                           "pass": ok, "identical": bool(same)})

    def summary(self) -> dict:
        out = {}
        for g in sorted({x["group"] for x in self.items}):
            rows = [x for x in self.items if x["group"] == g]
            reals = [x for x in rows if x["kind"] == "real"]
            out[g] = {"n_compared": len(rows), "n_pass": sum(x["pass"] for x in rows),
                      "n_identical": sum(x["identical"] for x in rows),
                      "n_real": len(reals), "n_real_pass": sum(x["pass"] for x in reals),
                      "max_abs_diff_real": max((x["abs_diff"] for x in reals), default=0.0),
                      "max_rel_diff_real": max((x["rel_diff"] for x in reals), default=0.0),
                      "n_exact": len(rows) - len(reals),
                      "failures": [{k: x[k] for k in ("seed", "path", "ours", "stored", "abs_diff", "rel_diff")}
                                   for x in rows if not x["pass"]]}
        return out


def _clean(o):
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        o = float(o)
        return None if math.isnan(o) else o
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    return o


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


# ------------------------------------------------------------------------------------------------ 시드 선택
def pick_seeds(per_seed: list):
    have, miss = [], []
    for row in per_seed:
        e = row["b"]["levels"]["fs_d54"]["by_budget"]["256"]
        (miss if e is None else have).append(int(row["seed"]))
    have.sort()
    miss.sort()
    if not have:
        raise SystemExit("STOP: no seed has a (b), fs_d54, B = 256 deployment in the stored result")
    if miss:
        return [have[0], miss[0]], {"rule": "smallest seed with a B = 256 deployment and smallest seed without",
                                    "seeds_with_deployment": have, "seeds_without_deployment": miss}
    if len(have) < 2:
        raise SystemExit("STOP: only one seed with a deployment and none without")
    return [have[0], have[1]], {"rule": "no seed without a deployment: two smallest seeds with a deployment",
                                "seeds_with_deployment": have, "seeds_without_deployment": miss}


# ------------------------------------------------------------------------------------------------ 비교 부분
def compare_deployment(L: Ledger, group: str, seed: int, path: str, ours, stored):
    L.add(group, seed, f"{path}.deployed", ours is not None, stored is not None)
    if ours is None or stored is None:
        return
    for key in ("policy", "lambda", "dshot"):
        L.add(group, seed, f"{path}.{key}", ours[key], stored[key])
    for key in ("cal_cov", "cal_cost", "test_cov", "test_risk", "test_cost"):
        L.add(group, seed, f"{path}.{key}", ours[key], stored[key], real=True)
    for key in ("held", "both_classes_held", "class_risk_undefined", "test_risk_above_alpha"):
        L.add(group, seed, f"{path}.{key}", ours[key], stored[key])
    for y in ("0", "1"):
        o, s = ours["class"][y], stored["class"][y]
        for key in ("n", "n_accepted", "n_errors_accepted"):
            L.add(group, seed, f"{path}.class[{y}].{key}", o[key], s[key])
        for key in ("coverage", "error_rate_accepted", "target"):
            L.add(group, seed, f"{path}.class[{y}].{key}", o[key], s[key], real=True)
        L.add(group, seed, f"{path}.class[{y}].held", o["held"], s["held"])


def first_node(cert: np.ndarray, p: np.ndarray, P: np.ndarray, m_y: np.ndarray, alphas: list):
    """fs 수준에서 첫 마디(임계값 0.60)에서 멈춘 사슬의 기록."""
    chains = []
    zero_t = [str(y) for y in (0, 1) if alphas[y] is None or alphas[y] == 0]
    h0 = N_LAM - 1
    for c in range(N_CHAINS):
        if cert[c, h0]:
            continue
        no_acc = [str(y) for y in (0, 1) if int(m_y[y, c, h0]) == 0]
        pc = {str(y): (None if (int(m_y[y, c, h0]) == 0 or str(y) in zero_t) else float(P[y, c, h0])) for y in (0, 1)}
        if zero_t:
            reason, mx = "zero_target", zero_t
        elif no_acc:
            reason, mx = "no_accepted_input", no_acc
        else:
            top = max(pc.values())
            reason, mx = "max_p", [y for y, v in pc.items() if v == top]
        pv = float(p[c, h0])
        chains.append({"chain": CHAIN_LABELS[c], "lambda": float(LAMBDAS[h0]), "p": None if math.isnan(pv) else pv,
                       "p_class": pc, "m_class": {str(y): int(m_y[y, c, h0]) for y in (0, 1)},
                       "reason": reason, "max_class": mx})
    return chains


def check_seed(tag: str, seed: int, row: dict, cfg: dict, L: Ledger) -> dict:
    with np.load(RESULTS / "instances" / f"cc_{tag}_seed{seed}.npz") as d:
        if int(d["seed"]) != seed:
            raise SystemExit(f"STOP: seed field {int(d['seed'])} differs from the file name seed {seed}")
        pc, yc = np.asarray(d["p_exact_cal"], dtype=float), np.asarray(d["y_cal"]).astype(int)
        pt, yt = np.asarray(d["p_exact_test"], dtype=float), np.asarray(d["y_test"]).astype(int)
        pd_, yd = np.asarray(d["p_exact_dev"], dtype=float), np.asarray(d["y_dev"]).astype(int)
    n_cal = len(yc)
    b = row["b"]

    # ---- (i) 목표와 분할 크기
    alpha_y = class_targets(pd_, yd)
    alpha = overall_target(pd_, yd)
    for y in (0, 1):
        L.add("i_targets", seed, f"b.alpha_class[{y}]", alpha_y[y], b["alpha_class"][str(y)], real=True)
    L.add("i_targets", seed, "alpha(overall, argmax)", alpha, row["alpha"], real=True)
    L.add("i_targets", seed, "n_cal", n_cal, row["n_cal"])
    L.add("i_targets", seed, "n_test", int(len(yt)), row["n_test"])
    L.add("i_targets", seed, "n_dev", int(len(yd)), row["n_dev"])
    for nm, yy, key in (("cal", yc, "n_cal_class"), ("test", yt, "n_test_class"), ("dev", yd, "n_dev_class")):
        for y in (0, 1):
            L.add("i_targets", seed, f"{key}[{y}]", int((yy == y).sum()), row[key][str(y)])
    n_half = {"dev": int((pd_[:, 1] == 0.5).sum()), "test": int((pt[:, 1] == 0.5).sum()), "cal": int((pc[:, 1] == 0.5).sum())}
    for sp in ("dev", "test", "cal"):
        L.add("i_targets", seed, f"p1_exactly_half.new.{sp}", n_half[sp], row["p1_exactly_half"]["new"][sp])
    for lv, (kind, div) in LEVELS.items():
        L.add("i_targets", seed, f"config.levels.{lv}.level", DELTA / div, cfg["levels"][lv]["level"], real=True)

    # ---- 교정 분할의 수락 수와 오류 수
    m_y, k_y, cost = calibration_counts(pc, yc, seed)
    m_tot = m_y.sum(0)
    p_iu, P = iu_pvalues(m_y, k_y, alpha_y)
    L.add("ii_indirect_cal_counts", seed, "checks.s34_1_new_n_cal_accepted (sum of accepted over 360 configs)",
          int(m_tot.sum()), row["checks"]["s34_1_new_n_cal_accepted"])

    out = {"alpha_class": alpha_y, "alpha": alpha, "n_cal": n_cal, "n_test": int(len(yt)), "n_dev": int(len(yd)),
           "n_p1_exactly_half": n_half, "cal_accepted_total": int(m_tot.sum()),
           "chain_labels": CHAIN_LABELS, "lambdas": [float(x) for x in LAMBDAS],
           "m_class": {str(y): m_y[y].tolist() for y in (0, 1)}, "k_class": {str(y): k_y[y].tolist() for y in (0, 1)},
           "cal_cost": cost.tolist(),
           "p_class": {str(y): _clean(P[y]) for y in (0, 1)}, "p_iu": _clean(p_iu), "levels": {}}

    cache: dict = {}
    for lv, (kind, div) in LEVELS.items():
        level = DELTA / div
        cert = certify(p_iu, kind, level)
        n_cert = int(cert.sum())
        stored_lv = b["levels"][lv]
        L.add("iii_n_certified", seed, f"{lv}.n_certified", n_cert, stored_lv["n_certified"])
        rec = {"level": level, "n_certified": n_cert, "by_budget": {}, "threshold_margin": threshold_margin(p_iu, cert, kind, level)}
        if kind == "fs":
            prefix = {CHAIN_LABELS[c]: int(cert[c].sum()) for c in range(N_CHAINS)}
            for lab in CHAIN_LABELS:
                L.add("iii_chain_prefix", seed, f"{lv}.chain_prefix_len[{lab}]", prefix[lab], stored_lv["chain_prefix_len"][lab])
            rec["chain_prefix_len"] = prefix
            # 저장된 p값의 범위: 첫 마디에서 멈춘 사슬의 p값
            mine = first_node(cert, p_iu, P, m_y, alpha_y)
            st_fn = stored_lv["first_node"]
            L.add("ii_pvalues_stored", seed, f"{lv}.first_node.n_chains_stopped", len(mine), st_fn["n_chains_stopped_at_first_node"])
            st_by = {x["chain"]: x for x in st_fn["chains"]}
            L.add("ii_pvalues_stored", seed, f"{lv}.first_node.chain_set", [x["chain"] for x in mine], [x["chain"] for x in st_fn["chains"]])
            for x in mine:
                s = st_by.get(x["chain"])
                if s is None:
                    continue
                pth = f"{lv}.first_node[{x['chain']}]"
                L.add("ii_pvalues_stored", seed, pth + ".lambda", x["lambda"], s["lambda"])
                L.add("ii_pvalues_stored", seed, pth + ".p_iu", x["p"], s["p"], real=True)
                for y in ("0", "1"):
                    L.add("ii_pvalues_stored", seed, pth + f".p_class[{y}]", x["p_class"][y], s["p_class"][y], real=True)
                    L.add("ii_pvalues_stored", seed, pth + f".m_class[{y}]", x["m_class"][y], s["m_class"][y])
                L.add("ii_pvalues_stored", seed, pth + ".reason", x["reason"], s["reason"])
                L.add("ii_pvalues_stored", seed, pth + ".max_class", x["max_class"], s["max_class"])
            rec["first_node"] = _clean(mine)
        for B in BUDGETS:
            best, ties = select(cert, m_tot, cost, B)
            if best is None:
                dep = None
            else:
                _, c, h = best
                dep = deployment(c, h, m_tot, n_cal, cost, pt, yt, seed, alpha, alpha_y, cache)
                dep["n_tied_at_max_calibration_coverage"] = ties
            rec["by_budget"][str(B)] = _clean(dep)
            if lv == "fs_d54" and B == 256:
                grp = "iv_fs_d54_B256"
            elif lv == "fs_d54":
                grp = "iv_fs_d54_other_budgets"
            else:
                grp = "x_other_levels_all_budgets"
            compare_deployment(L, grp, seed, f"{lv}.B{B}", dep, stored_lv["by_budget"][str(B)])
        out["levels"][lv] = rec
    out["n_test_configurations_drawn"] = len(cache)
    return out


# ------------------------------------------------------------------------------------------------ main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tag", required=True, help="예: mg_tsw")
    ap.add_argument("--seeds", default=None, help="쉼표로 구분한 시드. 생략하면 규칙으로 고른다.")
    ap.add_argument("--out", default=None, help="출력 JSON. 기본 results/s39_independent_check_<tag>.json (있으면 거부)")
    a = ap.parse_args(argv)
    t0 = time.time()
    started = _dt.datetime.now().isoformat(timespec="seconds")

    res_path = RESULTS / f"cc_s39_class_weight_{a.tag}.json"
    out_path = Path(a.out) if a.out else RESULTS / f"s39_independent_check_{a.tag}.json"
    if out_path.exists():
        raise SystemExit(f"STOP: {out_path} already exists (exclusive write)")
    blob = json.loads(res_path.read_text(encoding="utf-8"))
    cfg = blob["config"]
    if cfg["tag"] != a.tag:
        raise SystemExit(f"STOP: result file tag {cfg['tag']!r} differs from --tag {a.tag!r}")
    rows = {int(r["seed"]): r for r in blob["per_seed"]}
    if a.seeds:
        seeds = [int(s) for s in a.seeds.split(",")]
        sel_info = {"rule": "given by --seeds", "seeds": seeds}
    else:
        seeds, sel_info = pick_seeds(blob["per_seed"])
    print(f"tag={a.tag} seeds={seeds} ({sel_info['rule']})", flush=True)

    L = Ledger()
    per_seed = {}
    for s in seeds:
        ts = time.time()
        per_seed[str(s)] = check_seed(a.tag, s, rows[s], cfg, L)
        print(f"  seed {s}: done in {time.time() - ts:.1f}s", flush=True)

    summ = L.summary()
    n_all = sum(g["n_compared"] for g in summ.values())
    n_ok = sum(g["n_pass"] for g in summ.values())
    obj = {
        "meta": {"tag": a.tag, "seeds": seeds, "selection": sel_info, "plan": "docs/03_protocols/06_audit_response_plan_v18b.md section 4",
                 "script": Path(__file__).name, "script_sha256": sha256_file(Path(__file__).resolve()),
                 "result_json": res_path.name, "result_json_sha256": sha256_file(res_path),
                 "dumps_sha256": {str(s): sha256_file(RESULTS / "instances" / f"cc_{a.tag}_seed{s}.npz") for s in seeds},
                 "tolerance": {"real_abs": ABS_TOL, "real_rel": REL_TOL, "rule": "abs <= 1e-10 or rel <= 1e-8; the rest exact"},
                 "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
                 "platform": platform.platform(), "argv": sys.argv, "started": started,
                 "elapsed_sec": round(time.time() - t0, 2),
                 "thread_env": {v: os.environ.get(v) for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")}},
        "all_pass": bool(n_ok == n_all), "n_compared": n_all, "n_pass": n_ok,
        "summary_by_group": summ, "per_seed": per_seed, "items": L.items,
    }
    text = json.dumps(_clean(obj), ensure_ascii=False, allow_nan=False, indent=1)
    with open(out_path, "x", encoding="utf-8") as f:
        f.write(text)
    print(f"\nwrote {out_path}")
    print(f"{'group':36s} {'n':>5s} {'pass':>5s} {'ident':>5s} {'real':>5s} {'max_abs':>10s} {'max_rel':>10s}")
    for g, v in summ.items():
        print(f"{g:36s} {v['n_compared']:5d} {v['n_pass']:5d} {v['n_identical']:5d} {v['n_real']:5d} "
              f"{v['max_abs_diff_real']:10.3e} {v['max_rel_diff_real']:10.3e}")
        for fl in v["failures"][:10]:
            print("   FAIL", fl)
    print(f"total {n_ok}/{n_all}  all_pass={obj['all_pass']}  elapsed {time.time() - t0:.1f}s")
    return 0 if obj["all_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
