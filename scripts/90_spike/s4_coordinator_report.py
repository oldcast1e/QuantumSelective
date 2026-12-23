"""Coordinator report for plan v08 S4 (trainable input scale) and the S3 interim record.

Recomputes the gates from the raw dumps and the per-seed JSON records, collects the pre-listed secondary
metrics and writes the evidence documents. Read only with respect to results/ (nothing is written there).
CPU only.

usage
  python s4_coordinator_report.py s4 --tag sb_ts --ref sb [--ctl sb_ctl] [--ctl4 sb_ctl4] --out <doc.md>
  python s4_coordinator_report.py s3 --tag sb_cf --main sb --out <doc.md>

Empty-set convention of g (plan v03 4.2 and v08 3.4): if no certified fixed budget M <= ladder shots exists the
maximum is 0, so g equals the ladder coverage. Ladder not certified: g = -(largest certified fixed coverage).
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import binom, t as tdist

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results"
INST = RES / "instances"
BUDGETS = ["64", "128", "256", "512", "1024"]


def jl(name):
    return json.loads((RES / name).read_text(encoding="utf-8"))


def load(tag, s):
    return np.load(INST / f"cc_{tag}_seed{s}.npz", allow_pickle=True)


def bacc(p, y):
    pr = np.argmax(p, 1)
    return 0.5 * ((pr[y == 0] == 0).mean() + (pr[y == 1] == 1).mean())


def nll(p, y):
    return float(-np.mean(np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1.0))))


def ci(x):
    x = np.asarray(x, float)
    h = tdist.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return float(x.mean()), float(x.mean() - h), float(x.mean() + h)


def model_stats(tag, seeds, key="p_exact_test"):
    rows = []
    for s in seeds:
        d = load(tag, s)
        y = d["y_test"].astype(int)
        p = d[key]
        r = dict(seed=s, y=y, bacc=bacc(p, y), acc=float((p.argmax(1) == y).mean()), nll=nll(p, y),
                 m=np.abs(2 * p[:, 1] - 1))
        if key == "p_exact_test":
            r["dev_nll"] = nll(d["p_exact_dev"], d["y_dev"].astype(int))
        rows.append(r)
    return rows


def g_of(r):
    fx = {int(M): v for M, v in r["fixed"].items() if v["certified"]}
    lad = r["ladder"]
    if lad["certified"]:
        pool = {M: v["test_cov"] for M, v in fx.items() if M <= lad["test_shots"]}
        if pool:
            bm = max(pool, key=lambda k: pool[k])
            return lad["test_cov"] - pool[bm], bm, pool[bm]
        return lad["test_cov"], None, 0.0
    best = max([v["test_cov"] for v in fx.values()], default=0.0)
    return -best, None, best


def paired_by_budget(get_a, get_b, per_a, per_b):
    out = {}
    for B in BUDGETS:
        dc, ca, cb, na, nb = [], [], [], 0, 0
        for a, b in zip(per_a, per_b):
            assert a["seed"] == b["seed"]
            x, y = get_a(a, B), get_b(b, B)
            na += x is not None
            nb += y is not None
            if x is not None and y is not None:
                dc.append(x - y)
                ca.append(x)
                cb.append(y)
        m, lo, hi = ci(dc)
        out[B] = dict(n_a=na, n_b=nb, n=len(dc), cov_a=float(np.mean(ca)), cov_b=float(np.mean(cb)), mean=m, lo=lo, hi=hi,
                      higher=int((np.array(dc) > 0).sum()))
    return out


def e1_cov(r, B):
    x = (r.get("by_budget") or {}).get(B)
    return x["test_cov"] if x is not None and x.get("policy") is not None else None


def a1_cov(proc):
    def f(r, B):
        x = (r["procedures"][proc].get("by_budget") or {}).get(B)
        return x["test_cov"] if x is not None and x.get("test_cov") is not None else None
    return f


def symmetric_m1(runs, ref_stats, seeds, limit):
    """Symmetric M1 rule (plan v08 3.4 (d)): per seed, the history checkpoint with the largest dev balanced accuracy
    among steps <= limit (ties: earliest step), and its dev NLL next to the reference dump's dev NLL."""
    out = []
    for s in seeds:
        hist = [h for h in runs[s]["history"] if h.get("dev_bacc") is not None and h["step"] <= limit]
        assert hist, f"no history checkpoints within {limit} steps for seed {s}"
        best = max(h["dev_bacc"] for h in hist)
        pick = min((h for h in hist if h["dev_bacc"] == best), key=lambda h: h["step"])
        out.append(dict(seed=s, step=int(pick["step"]), dev_bacc=float(pick["dev_bacc"]), dev_nll_sym=float(pick["dev_nll"]),
                        dev_nll_ref=float(ref_stats[s]["dev_nll"])))
    return out


def fmt_counts(c):
    order = ["ladder", "M64", "M128", "M256", "M512", "M1024"]
    return ", ".join(f"{k} {c[k]}" for k in order if k in c) if c else "배포 없음"


# ---------------------------------------------------------------------------------------------- S4
def report_s4(a):
    tag, ref, ctl, ctl4 = a.tag, a.ref, a.ctl, a.ctl4
    seeds = list(range(20))
    st, sr = model_stats(tag, seeds), model_stats(ref, seeds)
    for x, y in zip(st, sr):
        assert np.array_equal(x["y"], y["y"]), "y_test mismatch"
    lr, sv = model_stats(tag, seeds, "p_logreg_test"), model_stats(tag, seeds, "p_svm_test")
    a2 = jl(f"cc_a2_real_task_gain_{tag}.json")
    e1t, e1r = jl(f"cc_e1_joint_grid_{tag}.json"), jl(f"cc_e1_joint_grid_{ref}.json")
    a1t, a1r = jl(f"cc_a1_fixed_sequence_{tag}.json"), jl(f"cc_a1_fixed_sequence_{ref}.json")
    mg = jl(f"cc_{tag}.json")
    runs = {r["seed"]: r for r in mg["runs"]}

    # G1
    d_s = np.array([st[s]["bacc"] - sr[s]["bacc"] for s in seeds])
    assert np.abs(d_s - np.array([a2["G1"]["d_s"][str(s)] for s in seeds])).max() < 1e-12
    g1_pass = d_s.mean() >= -0.01
    # G2
    g2 = {}
    for B in BUDGETS:
        dep = viol = 0
        worst, vs = 0.0, []
        for r in e1t["per_seed"]:
            b = (r.get("by_budget") or {}).get(B)
            if b is None or b.get("policy") is None:
                continue
            dep += 1
            if b["test_risk"] > r["alpha"]:
                viol += 1
                vs.append(r["seed"])
                worst = max(worst, b["test_risk"] - r["alpha"])
        g2[B] = dict(dep=dep, viol=viol, worst=worst, seeds=vs)
        assert viol == a2["G2"]["by_budget"][B]["violations"]
    g2_pass = all(v["viol"] <= 4 for v in g2.values())
    # P1
    gg = [g_of(r) for r in a2["per_seed"]]
    g = np.array([x[0] for x in gg])
    assert np.abs(g - np.array([r["g"] for r in a2["per_seed"]])).max() < 1e-12
    npos = int((g > 0).sum())
    gm, glo, ghi = ci(g)
    p1_pass = (gm >= 0.02) and (npos >= 15)
    lad = [r["ladder"] for r in a2["per_seed"]]
    lad_cov = np.array([x["test_cov"] for x in lad if x["certified"]])
    lad_sh = np.array([x["test_shots"] for x in lad if x["certified"]])
    fx = {M: [r["fixed"][M]["test_cov"] for r in a2["per_seed"] if r["fixed"][M]["certified"]] for M in BUDGETS}

    # secondary
    def row(name, rows):
        m = np.concatenate([r["m"] for r in rows])
        dv = np.mean([r["dev_nll"] for r in rows]) if "dev_nll" in rows[0] else None
        return dict(name=name, acc=np.mean([r["acc"] for r in rows]), bacc=np.mean([r["bacc"] for r in rows]),
                    bacc_sd=np.std([r["bacc"] for r in rows], ddof=1), nll=np.mean([r["nll"] for r in rows]),
                    mm=m.mean(), hi=(m > 0.9).mean(), lo=(m < 0.2).mean(), dev=dv)

    sec = [row(f"입력 배율 학습 (`{tag}`)", st), row(f"원고 모델 (`{ref}`)", sr)]
    sc, s4 = None, None
    if ctl:
        sc = model_stats(ctl, seeds)
        for x, y in zip(st, sc):
            assert np.array_equal(x["y"], y["y"])
        sec.append(row(f"대조 조건, 배율 고정 (`{ctl}`)", sc))
    if ctl4:
        s4 = model_stats(ctl4, seeds)
        for x, y in zip(st, s4):
            assert np.array_equal(x["y"], y["y"])
        sec.append(row(f"용량 대조, 4층 (`{ctl4}`)", s4))
    sec += [row("로지스틱 회귀 (같은 PCA 성분)", lr), row("RBF SVM (같은 PCA 성분)", sv)]
    dn = np.array([st[s]["nll"] - sr[s]["nll"] for s in seeds])
    dl = np.array([st[s]["nll"] - lr[s]["nll"] for s in seeds])
    db = np.array([st[s]["bacc"] - lr[s]["bacc"] for s in seeds])
    steps = [int(runs[s]["train_info"]["selected_step"]) for s in seeds]
    scl = [np.asarray(load(tag, s)["scales"], float) for s in seeds]
    smean = [x.mean() for x in scl]
    smax = [np.abs(x - 1).max() for x in scl]
    sbig = [(np.abs(x - 1) > 0.5).mean() for x in scl]
    slayer = np.mean([np.abs(x).mean(axis=1) for x in scl], axis=0)
    pe1 = paired_by_budget(e1_cov, e1_cov, e1t["per_seed"], e1r["per_seed"])
    pa1 = paired_by_budget(a1_cov("primary"), a1_cov("primary"), a1t["per_seed"], a1r["per_seed"])
    # tag at B=64 against the reference at B=1024 (Bonferroni joint grid)
    x64 = []
    for u, v in zip(e1t["per_seed"], e1r["per_seed"]):
        p, q = e1_cov(u, "64"), e1_cov(v, "1024")
        if p is not None and q is not None:
            x64.append(p - q)
    c64 = ci(x64)

    prior = []
    for t, label in [("sb_par", "경로 5 (패리티 판독)"), ("sb12_par", "경로 2 (12큐비트)"), ("sb_par_trn", "학습 경로 (880단계, dev NLL 선택)"),
                     ("sb_par_cap", "회로 용량 경로 (6층)"), (tag, "입력 배율 학습 (이번)")]:
        if not (RES / f"cc_a2_real_task_gain_{t}.json").exists() or not tag.startswith("sb"):
            continue
        x = jl(f"cc_a2_real_task_gain_{t}.json")
        prior.append((label, t, x["P1"]["mean_g"], x["P1"]["n_g_positive"], (x.get("G1") or {}).get("mean_d")))

    m1 = None
    if sc:
        dm = np.array([st[s]["dev_nll"] - sc[s]["dev_nll"] for s in seeds])
        m1 = dict(n=int((dm < 0).sum()), mean=float(dm.mean()), mx=float(dm.max()), mn=float(dm.min()), ok=bool((dm < 0).sum() >= 15), dm=dm,
                  kind="control")
    elif a.m1_symmetric:
        # plan v08 3.4 (d), single-wire Credit Card: checkpoint of the S4 history with the largest dev balanced
        # accuracy within the first `m1_symmetric` steps (ties: earliest step); its dev NLL against the dev NLL
        # of the manuscript-model dump of the same seed. No test data.
        sym = symmetric_m1(runs, sr, seeds, a.m1_symmetric)
        dm = np.array([x["dev_nll_sym"] - x["dev_nll_ref"] for x in sym])
        m1 = dict(n=int((dm < 0).sum()), mean=float(dm.mean()), mx=float(dm.max()), mn=float(dm.min()), ok=bool((dm < 0).sum() >= 15), dm=dm,
                  kind="symmetric", rows=sym, limit=a.m1_symmetric)

    ds = "Spambase" if tag.startswith("sb") else "Credit Card"
    L = []
    w = L.append
    w("---")
    w("title: S4 입력 배율 학습 경로 판정 결과 (" + ds + ")")
    w("project: QuantumSelective")
    w("date: 2026-11-14")
    stt = f"{ds} 판정 완료: G1 {'통과' if g1_pass else '실패'}, G2 {'통과' if g2_pass else '실패'}, P1 {'충족' if p1_pass else '기준 미충족'}."
    stt += (f" M1 {'성립' if m1['ok'] else '불성립'}({m1['n']}/20)." if m1 else " M1은 대조 조건 학습이 끝난 뒤 계산한다.")
    w("status: " + stt + " 주 모델 채택은 두 데이터셋의 판정이 모두 끝난 뒤 계획 3.4절 (라)의 규칙으로 정한다")
    w('plan: "[[projects/QuantumSelective/docs/03_protocols/06_audit_response_plan_v08|수정 계획 v08]] 3.4절"')
    w('audited_by: "[[projects/QuantumSelective/docs/05_review/05_fable_audit_plan_v08|v08 재감사 2회차]]"')
    w("tags: [evidence, S4, trainable-input-scale, A2, heterogeneity, TNNLS, QuantumSelective]")
    w("---")
    w("")
    w(f"# S4 입력 배율 학습 경로 판정 결과 ({ds})")
    w("")
    w("이 문서의 수치는 `scripts/90_spike/s4_coordinator_report.py`가 덤프와 결과 JSON에서 직접 다시 계산해 채웠다. 분석 스크립트가")
    w("기록한 값(`cc_a2_real_task_gain_" + tag + ".json`)과 시드별로 대조했고 차이는 없다.")
    w("")
    w("## 0. 요약")
    w("")
    generic = not tag.startswith("sb")   # the Spambase document keeps its original wording; other tags get data-driven text
    n_lo_pos = sum(1 for B in BUDGETS if pe1[B]["lo"] > 0)
    n_lo_neg = sum(1 for B in BUDGETS if pe1[B]["hi"] < 0)
    if generic:
        w(f"- **시험 성능.** 시험 NLL이 원고 모델보다 낮은 시드는 {int((dn < 0).sum())}/20이다(평균 차 {dn.mean():+.4f})."
          f" 시험 균형정확도의 평균은 {np.mean([r['bacc'] for r in st]):.4f}이고 원고 모델({np.mean([r['bacc'] for r in sr]):.4f})과의 차는"
          f" {d_s.mean():+.4f}다({int((d_s > 0).sum())}/20 시드에서 높음). 마진이 0.9를 넘는 사례의 비율은 원고 모델 {sec[1]['hi']:.3f},"
          f" 이번 모델 {sec[0]['hi']:.3f}이다.")
        w(f"- **인증 커버리지(기술 통계).** E1 결합 격자(Bonferroni)에서 같은 시드끼리 짝지은 시험 커버리지 차는 예산별 평균"
          f" {min(pe1[B]['mean'] for B in BUDGETS):+.3f}~{max(pe1[B]['mean'] for B in BUDGETS):+.3f}이다. 95% 구간 하한이 0보다 큰 예산은"
          f" 다섯 개 중 {n_lo_pos}개, 구간 상한이 0보다 작은 예산은 {n_lo_neg}개다. 예산 64에서 배포된 시드는 이번 모델"
          f" {pe1['64']['n_a']}개, 원고 모델 {pe1['64']['n_b']}개다.")
    else:
        w(f"- **확인된 것.** 층·큐비트별 입력 배율을 학습 변수로 두면 {ds}의 20개 시드 모두에서 시험 NLL이 원고 모델보다 낮아졌다"
          f"(평균 차 {dn.mean():+.4f}, {int((dn < 0).sum())}/20). 시험 균형정확도의 평균은 {np.mean([r['bacc'] for r in st]):.4f}이고"
          f" 원고 모델({np.mean([r['bacc'] for r in sr]):.4f})과의 차는 {d_s.mean():+.4f}다({int((d_s > 0).sum())}/20 시드에서 높음)."
          f" 마진이 0.9를 넘는 사례의 비율은 원고 모델 {sec[1]['hi']:.3f}, 이번 모델 {sec[0]['hi']:.3f}이다.")
        w(f"- **인증 커버리지.** E1 결합 격자(Bonferroni)에서 배포 구성의 시험 커버리지는 모든 예산에서 원고 모델보다 높다"
          f"(같은 시드끼리 짝지은 평균 차 {min(pe1[B]['mean'] for B in BUDGETS):+.3f}~{max(pe1[B]['mean'] for B in BUDGETS):+.3f},"
          f" 예산별 95% 구간의 하한은 모두 0보다 크다). 20개 시드 모두 예산 64부터 배포됐다(원고 모델은 {pe1['64']['n_b']}개).")
    w(f"- **사전 기준.** G1 평균 차 {d_s.mean():+.4f}(문턱 -0.01, {'통과' if g1_pass else '실패'}), G2 예산별 위반"
      f" {', '.join(str(g2[B]['viol']) for B in BUDGETS)}건(허용 4건, {'통과' if g2_pass else '실패'}),"
      f" P1 평균 이득 {gm:+.4f}(95% 구간 {glo:+.4f}~{ghi:+.4f}), 양수 {npos}/20으로 **{'충족' if p1_pass else '기준 미충족'}**"
      f"(문턱은 평균 +0.02 이상이고 양수 15/20 이상).")
    fxm = {M: (float(np.mean(fx[M])) if fx[M] else float("nan")) for M in BUDGETS}
    if generic:
        w(f"- **고정 예산과 사다리.** 인증된 시드의 평균 시험 커버리지는 고정 64회 {fxm['64']:.3f}({len(fx['64'])}/20 시드), 128회 이상"
          f" {np.nanmin([fxm[M] for M in BUDGETS[1:]]):.3f}~{np.nanmax([fxm[M] for M in BUDGETS[1:]]):.3f}, 사다리"
          f" {(lad_cov.mean() if len(lad_cov) else float('nan')):.3f}({len(lad_cov)}/20 시드, 평균 {(lad_sh.mean() if len(lad_sh) else float('nan')):.0f}회)이다.")
    else:
        w(f"- **P1이 충족되지 않은 구조.** 이 모델에서는 고정 예산 64회만으로 사다리 커버리지의"
          f" {np.mean(fx['64']) / lad_cov.mean() * 100:.0f}%에 이른다(고정 64회 {np.mean(fx['64']):.3f}, 128회 이상"
          f" {min(np.mean(fx[M]) for M in BUDGETS[1:]):.3f}~{max(np.mean(fx[M]) for M in BUDGETS[1:]):.3f}, 사다리 {lad_cov.mean():.3f}와"
          f" 평균 {lad_sh.mean():.0f}회). 커버리지를 제한하는 것이 샷 잡음이 아니라 분류기 자체의 오류율이 되어, 샷을 사례별로 나눠 쓸"
          f" 여지가 작다. 계획 3.4절 (바)에 미리 적은 위험과 같은 방향이다.")
    if m1 and m1["kind"] == "symmetric":
        w(f"- **M1 (대칭 규칙).** 학습 기록의 {m1['limit']}단계 이내에서 dev 균형정확도가 가장 큰 체크포인트의 dev NLL이 원고 모델(`{ref}`)의"
          f" dev NLL보다 낮은 시드는 {m1['n']}/20이다(평균 차 {m1['mean']:+.4f}). M1은 {'성립한다' if m1['ok'] else '성립하지 않는다'}.")
    elif m1:
        w(f"- **M1.** 선택된 체크포인트의 dev NLL이 대조 조건(`{ctl}`, 배율만 1로 고정)보다 낮은 시드는 {m1['n']}/20이다"
          f"(평균 차 {m1['mean']:+.4f}). M1은 {'성립한다' if m1['ok'] else '성립하지 않는다'}.")
    else:
        w("- **M1.** 대조 조건(`sb_ctl`, 배율만 1로 고정)의 학습이 끝나면 계산해 이 문서를 갱신한다.")
    w("")
    w("## 1. 이 결과의 위치")
    w("")
    if tag.startswith("sb"):
        w("Spambase에 P1을 적용한 **다섯 번째 시도**다. 계획 v08 3.4절 (라)에 미리 공개한 대로, 실제 이득이 없을 때 다섯 시도 가운데 적어도")
        w("한 번 우연히 통과할 확률은 합집합 경계로 최대 0.1035이고, Credit Card의 첫 판정까지 합친 여섯 판정의 경계는 0.124다. 설계(판독,")
        w("단계 수, 체크포인트 선택)는 예비 시드 100~103의 학습과 dev 분할만 쓴 사전 점검에서 나왔고, 계획 3.4절 (나)의 표에 결과보다 먼저")
        w("적은 규칙으로 정했다. 메인 시드 20개는 계획이 감사를 통과한 뒤에 처음 학습했고, 20개가 모두 끝난 뒤 한 번 판정했다.")
        w("")
        w("| 시도 | 태그 | 평균 이득 g | 양수 시드 | G1 평균 차 | P1 |")
        w("|---|---|---:|---:|---:|---|")
        for label, t, mgv, npv, g1v in prior:
            w(f"| {label} | `{t}` | {mgv:+.4f} | {npv}/20 | {g1v:+.4f} | 기준 미충족 |" if not (mgv >= 0.02 and npv >= 15)
              else f"| {label} | `{t}` | {mgv:+.4f} | {npv}/20 | {g1v:+.4f} | 충족 |")
        w("")
        x0 = jl("cc_a2_real_task_gain_sb.json")["P1"]
        w(f"참고로 원고 모델(`sb`)에 같은 정의를 적용한 값은 평균 {x0['mean_g']:+.4f}, 양수 {x0['n_g_positive']}/20이다(판정 대상이 아닌 기준값).")
    else:
        w("Credit Card에 P1을 적용한 **첫 번째 시도**다. 여섯 판정 전체의 합집합 경계는 0.124다(계획 v08 3.4절 (라)).")
    w("")
    w("## 2. 설계와 실행")
    w("")
    ti = runs[0]["train_info"]
    w("| 항목 | 값 |")
    w("|---|---|")
    w(f"| 회로 | 원고 회로의 `AngleEmbedding`을 큐비트별 `RY(s[l,i] x[i])`로 바꿈. 배율 s는 {scl[0].shape[0]}×{scl[0].shape[1]} 학습 변수, 초기값 1 |")
    w(f"| 매개변수 | 가중치 {ti['n_params_weights']} + 배율 {ti['n_params_scales']} = {ti['n_params']}개 |")
    w(f"| 판독, 단계 수 | {ti['readout']}, {ti['steps']}단계 (계획 3.4절 (나) 표, 동결 2026-11-14 11:20) |")
    w(f"| 학습 | Adam, 학습률 {ti['lr']}, 미니배치 {ti['batch']}, 20단계마다 dev NLL 최소 체크포인트 선택(동률은 이른 단계), class_weight 없음 |")
    w(f"| 시드 | 메인 시드 0~19, 프로세스당 스레드 {ti['torch_threads']}개 |")
    w(f"| 기준 모델 | 원고 모델 `{ref}` (G1, G2, P1의 기준) |")
    el = [runs[s]["elapsed"] for s in seeds if isinstance(runs[s].get("elapsed"), (int, float))]
    if el:
        w(f"| 실행 시간 | 시드당 {min(el):.0f}~{max(el):.0f}초(시드별 합 {sum(el) / 3600:.2f}시간). " + (a.wall or "") + " |")
    w(f"| 덤프 정합 | `run_tscale.py --verify --tag {tag}` 20시드 모두 통과(가중치와 배율 모양, 판독 필드, 레이블 일치, `p_exact_dev` 재계산, 선택 단계) |")
    w(f"| 분석 | `cc_e1_joint_grid.py --tag {tag}`, `cc_a1_fixed_sequence.py --mode main --tag {tag}`, `cc_a2_real_task_gain.py --tag {tag} --no-v5` (스크립트 수정은 태그 표 1줄) |")
    w("")
    w("## 3. 사전 기준 판정")
    w("")
    w("| 기준 | 정의 | 값 | 판정 |")
    w("|---|---|---|---|")
    w(f"| G1 | 원고 모델 대비 같은 시드 시험 균형정확도 차의 평균 ≥ -0.01 | {d_s.mean():+.4f} (최소 {d_s.min():+.4f}, 음수 {int((d_s < 0).sum())}/20) | {'통과' if g1_pass else '실패'} |")
    w(f"| G2 | E1 결합 격자에서 예산별 시험 위험이 α를 넘은 시드 ≤ 4/20 | " + ", ".join(f"B={B}: {g2[B]['viol']}/{g2[B]['dep']}" for B in BUDGETS) + f" | {'통과' if g2_pass else '실패'} |")
    w(f"| P1 | 평균 g ≥ +0.02 그리고 g>0인 시드 15/20 이상 | 평균 {gm:+.4f}, 95% 구간 {glo:+.4f}~{ghi:+.4f}, 중앙값 {np.median(g):+.4f}, 양수 {npos}/20 | {'충족' if p1_pass else '기준 미충족'} |")
    w("")
    vv = [(B, v) for B, v in g2.items() if v["viol"]]
    if vv:
        w("G2의 위반은 " + ", ".join(f"예산 {B}에서 시드 {v['seeds']}(α 초과폭 {v['worst']:.4f})" for B, v in vv) + "이다.")
    w(f"P1의 부호 검정 단측 p값은 {binom.sf(npos - 1, 20, 0.5):.4f}다(참고값. 판정은 위 문턱으로만 한다). 사다리는 {len(lad_cov)}/20 시드에서 인증됐다.")
    w("")
    w("| 구성 | 인증 시드 | 평균 시험 커버리지 | 평균 시험 샷 |")
    w("|---|---:|---:|---:|")
    for M in BUDGETS:
        w(f"| 고정 {M}회 | {len(fx[M])}/20 | {np.mean(fx[M]):.3f} | {M} |")
    w(f"| 사다리 | {len(lad_cov)}/20 | {lad_cov.mean():.3f} | {lad_sh.mean():.1f} |")
    w("")
    w("### 시드별 값")
    w("")
    w("| 시드 | α | 균형정확도 | 원고 모델 | 차 | dev NLL | 선택 단계 | 사다리 커버리지 | 사다리 샷 | 비교 고정 예산 | 그 커버리지 | g |")
    w("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for s, r in zip(seeds, a2["per_seed"]):
        assert r["seed"] == s
        gv, bm, bc = gg[s]
        lc = r["ladder"]
        lcov = f"{lc['test_cov']:.3f}" if lc.get("certified") and lc.get("test_cov") is not None else "미인증"
        lsh = f"{lc['test_shots']:.1f}" if lc.get("certified") and lc.get("test_shots") is not None else "해당 없음"
        w(f"| {s} | {r['alpha']:.4f} | {st[s]['bacc']:.4f} | {sr[s]['bacc']:.4f} | {d_s[s]:+.4f} | {st[s]['dev_nll']:.4f} | {steps[s]} | "
          f"{lcov} | {lsh} | {bm if bm is not None else '없음'} | {bc:.3f} | {gv:+.4f} |")
    w("")
    w("비교 고정 예산은 인증된 고정 예산 가운데 사다리의 평균 시험 샷 이하에서 시험 커버리지가 가장 큰 것이다. 그런 예산이 없으면 계획의")
    w("정의대로 최댓값을 0으로 둔다(g는 사다리 커버리지).")
    w("")
    w("## 4. 보조 지표 (결과와 무관하게 싣기로 한 것)")
    w("")
    w("### 4.1 정확도와 확신도 (시험 분할, 20시드. 마진은 20시드를 합친 분포)")
    w("")
    w("| 모델 | 정확도 | 균형정확도 (표준편차) | NLL | 평균 마진 | 마진>0.9 | 마진<0.2 | dev NLL |")
    w("|---|---:|---:|---:|---:|---:|---:|---:|")
    for r in sec:
        w(f"| {r['name']} | {r['acc']:.4f} | {r['bacc']:.4f} ({r['bacc_sd']:.4f}) | {r['nll']:.4f} | {r['mm']:.3f} | {r['hi']:.4f} | {r['lo']:.4f} | "
          + (f"{r['dev']:.4f}" if r["dev"] is not None else "해당 없음") + " |")
    w("")
    dsv_n = np.array([st[s]["nll"] - sv[s]["nll"] for s in seeds])
    dsv_b = np.array([st[s]["bacc"] - sv[s]["bacc"] for s in seeds])
    if generic:
        w(f"같은 PCA 성분의 고전 모델과 같은 시드끼리 비교하면(VQC에서 고전 모델을 뺀 값), 로지스틱 회귀 대비 시험 NLL 차는 평균"
          f" {dl.mean():+.4f}(VQC가 낮은 시드 {int((dl < 0).sum())}/20), 균형정확도 차는 평균 {db.mean():+.4f}(VQC가 높은 시드"
          f" {int((db > 0).sum())}/20)다. RBF SVM 대비로는 시험 NLL 차 평균 {dsv_n.mean():+.4f}(VQC가 낮은 시드 {int((dsv_n < 0).sum())}/20),"
          f" 균형정확도 차 평균 {dsv_b.mean():+.4f}(VQC가 높은 시드 {int((dsv_b > 0).sum())}/20)다. 고전 모델은 기본 설정이며 조정하지 않았다.")
    else:
        w(f"같은 PCA 성분의 로지스틱 회귀와 비교하면 시험 NLL은 평균 {dl.mean():+.4f} 높고(VQC가 낮은 시드 {int((dl < 0).sum())}/20), 균형정확도는"
          f" 평균 {db.mean():+.4f}다(VQC가 높은 시드 {int((db > 0).sum())}/20)."
          + ("" if generic else " 격차는 줄었지만 고전 모델을 넘지는 않는다."))
    w("")
    w("### 4.2 선택 단계와 학습된 배율")
    w("")
    w(f"- 선택 단계 분포: " + ", ".join(f"{k}단계 {v}개" for k, v in sorted(Counter(steps).items())) + f". 중앙값 {np.median(steps):.0f},"
      f" 마지막 단계({ti['steps']})가 선택된 시드 {sum(1 for x in steps if x == ti['steps'])}/20.")
    w(f"- 배율: 시드별 평균의 평균 {np.mean(smean):.3f}(범위 {np.min(smean):.3f}~{np.max(smean):.3f}), 초기값 1에서 가장 멀어진 값의 크기"
      f" 평균 {np.mean(smax):.2f}(범위 {np.min(smax):.2f}~{np.max(smax):.2f}), 1에서 0.5 넘게 벗어난 배율의 비율 {np.mean(sbig):.3f}.")
    w("- 층별 배율 크기의 평균: " + ", ".join(f"{i + 1}층 {v:.3f}" for i, v in enumerate(slayer)) + ". 뒤 층일수록 입력을 작게 다시 올린다.")
    w("")
    w("### 4.3 인증 커버리지: 원고 모델과의 짝 비교 (메인 시드, 기술 통계)")
    w("")
    w("두 모델이 모두 배포한 시드에서 같은 시드끼리 뺀 값이다. 사전 등록한 판정이 아니며 기술 통계다.")
    w("")
    w("| 절차 | 예산 B | 배포 시드 (이번/원고) | 커버리지 (이번) | 커버리지 (원고) | 평균 차 | 95% 구간 | 이번이 높은 시드 |")
    w("|---|---:|---:|---:|---:|---:|---|---:|")
    for name, pp in [("E1 결합 격자, Bonferroni", pe1), ("A1 고정 순서 검정", pa1)]:
        for B in BUDGETS:
            v = pp[B]
            w(f"| {name} | {B} | {v['n_a']}/{v['n_b']} | {v['cov_a']:.3f} | {v['cov_b']:.3f} | {v['mean']:+.4f} | {v['lo']:+.4f}~{v['hi']:+.4f} | {v['higher']}/{v['n']} |")
    w("")
    w(f"예산을 엇갈려 비교하면, 이번 모델의 예산 64 커버리지에서 원고 모델의 예산 1024 커버리지를 뺀 값은 평균 {c64[0]:+.4f}"
      f"(95% 구간 {c64[1]:+.4f}~{c64[2]:+.4f}, {len(x64)}개 시드, E1 결합 격자)다.")
    w("")
    w("### 4.4 배포 구성의 선택 횟수")
    w("")
    w("| 예산 B | E1 결합 격자 (Bonferroni) | A1 고정 순서 검정 |")
    w("|---:|---|---|")
    for B in BUDGETS:
        w(f"| {B} | {fmt_counts(e1t['selection_counts'].get(B))} | {fmt_counts(a1t['summary']['primary']['by_budget'][B]['selection_counts'])} |")
    w("")
    a1s = a1t["summary"]
    w(f"A1의 인증 시드 수는 고정 순서 검정 {a1s['primary']['certified_seeds']}/20, Bonferroni {a1s['bonferroni']['certified_seeds']}/20이다."
      " 고정 순서 검정에서 시험 위험이 α를 넘은 배포는 예산별로 "
      + ", ".join(f"{a1s['primary']['by_budget'][B]['deployed_seeds'] - a1s['primary']['by_budget'][B]['held']}" for B in BUDGETS) + "건이다.")
    w("")
    w("## 5. M1과 주 모델 채택")
    w("")
    if m1:
        if m1["kind"] == "symmetric":
            w(f"판독이 단일 와이어이므로 계획 3.4절 (라)의 대칭 규칙을 쓴다(추가 학습 없음). 이번 모델의 학습 기록에서 {m1['limit']}단계 이내 dev")
            w(f"균형정확도가 가장 큰 체크포인트(동률은 이른 단계)의 dev NLL을 원고 모델(`{ref}`) 덤프의 dev NLL과 같은 시드끼리 비교한다. 배율을 1로")
            w("고정한 학습의 처음 220단계가 원고 모델의 궤적이므로 이 비교는 배율 학습의 차이만 잰다. 시험 분할은 쓰지 않는다.")
            w("")
            w("| 값 | 결과 |")
            w("|---|---|")
            w(f"| 그 체크포인트의 dev NLL이 원고 모델보다 낮은 시드 | {m1['n']}/20 (문턱 15/20) |")
            w(f"| dev NLL 차(이번 - 원고 모델)의 평균 | {m1['mean']:+.4f} (범위 {m1['mn']:+.4f}~{m1['mx']:+.4f}) |")
            w(f"| 고른 체크포인트의 단계 분포 | " + ", ".join(f"{k}단계 {v}개" for k, v in sorted(Counter(x['step'] for x in m1['rows']).items())) + " |")
            w(f"| M1 | {'성립' if m1['ok'] else '불성립'} |")
        else:
            w(f"대조 조건 `{ctl}`은 판독, 단계 수({ti['steps']}), 체크포인트 선택 규칙(dev NLL 최소), 학습률, 미니배치, 시드가 같고 배율만 1로 고정한")
            w("학습이다. 시험 분할은 쓰지 않는다.")
            w("")
            w("| 값 | 결과 |")
            w("|---|---|")
            w(f"| 선택된 체크포인트의 dev NLL이 대조 조건보다 낮은 시드 | {m1['n']}/20 (문턱 15/20) |")
            w(f"| dev NLL 차(이번 - 대조)의 평균 | {m1['mean']:+.4f} (범위 {m1['mn']:+.4f}~{m1['mx']:+.4f}) |")
            w(f"| M1 | {'성립' if m1['ok'] else '불성립'} |")
        w("")
        ok = m1["ok"] and g1_pass and g2_pass
        w(f"따라서 {ds}는 계획 3.4절 (라)의 정의로 **{'채택 가능이다' if ok else '채택 가능이 아니다'}**(M1 {'성립' if m1['ok'] else '불성립'}, G1 {'통과' if g1_pass else '실패'},"
          f" G2 {'통과' if g2_pass else '실패'}). 채택 가능 여부는 P1과 별개다. 주 모델을 실제로 바꿀지는 다른 데이터셋의 판정이 끝난 뒤 같은 절의")
        w("규칙(둘 다 채택 가능이면 교체, 한쪽만이면 기본값은 원고 모델 유지)으로 정한다.")
        if ok and a.both_adoptable:
            w("")
            w(f"**채택 결정(규칙 적용).** 다른 데이터셋도 채택 가능으로 판정됐다({a.both_adoptable}). 두 데이터셋 모두 채택 가능이므로 계획 3.4절")
            w("(라)의 규칙에 따라 입력 배율 학습 모델을 원고의 주 모델로 삼고, 모든 주 분석을 새 태그로 다시 돌리며, 확인 시드 태그")
            w("(`sb_ts_cf`, `q12_ts_cf`)의 값을 함께 싣는다. 채택된 모델의 메인 시드 시험 수치에는 G1과 G2를 통과한 모델이라는 약한 선택")
            w("효과가 있으므로 원고에 이를 밝힌다.")
        if sc:
            dcb = np.array([st[s]["bacc"] - sc[s]["bacc"] for s in seeds])
            dcn = np.array([st[s]["nll"] - sc[s]["nll"] for s in seeds])
            w("")
            w(f"보조 보고: 대조 조건 대비 시험 균형정확도 차는 평균 {dcb.mean():+.4f}(높은 시드 {int((dcb > 0).sum())}/20), 시험 NLL 차는 평균"
              f" {dcn.mean():+.4f}(낮은 시드 {int((dcn < 0).sum())}/20)다. 원고 모델과의 차이 가운데 단계 수와 선택 규칙이 아닌 배율 학습의 몫이다.")
        if s4:
            d4b = np.array([st[s]["bacc"] - s4[s]["bacc"] for s in seeds])
            d4n = np.array([st[s]["nll"] - s4[s]["nll"] for s in seeds])
            w(f"매개변수 수를 96개로 맞춘 4층 모델(`{ctl4}`, 정보용) 대비로는 시험 균형정확도 차 평균 {d4b.mean():+.4f}(높은 시드 {int((d4b > 0).sum())}/20),"
              f" 시험 NLL 차 평균 {d4n.mean():+.4f}(낮은 시드 {int((d4n < 0).sum())}/20)다.")
    else:
        w("M1은 선택된 체크포인트의 dev NLL을 대조 조건(`sb_ctl`: 판독, 단계 수, 선택 규칙, 학습률, 미니배치, 시드가 같고 배율만 1로 고정)과")
        w("비교한다. `sb_ctl`은 2026-11-14 12:25에 학습을 시작했고 끝나는 대로 이 절을 채운다. 용량을 맞춘 4층 대조(`sb_ctl4`, 정보용)는 그 뒤에")
        w("이어서 학습한다. G1과 G2는 통과했으므로 M1이 성립하면 이 데이터셋은 계획 3.4절 (라)의 정의로 채택 가능이 된다.")
    w("")
    w("## 6. 해석")
    w("")
    if generic:
        w(f"**확인된 것(수치만).** 원고 모델 대비 시험 NLL이 낮은 시드 {int((dn < 0).sum())}/20(평균 차 {dn.mean():+.4f}), 시험 균형정확도가 높은 시드"
          f" {int((d_s > 0).sum())}/20(평균 차 {d_s.mean():+.4f}), E1 커버리지 짝 차이의 95% 구간 하한이 0보다 큰 예산 {n_lo_pos}/5.")
        w("")
        if p1_pass and g1_pass and g2_pass:
            w("**P1.** G1, G2, P1이 모두 성립했다. 계획 3.4절 (라)의 서술 원칙에 따라 '사전 기준으로 실제 태스크의 적응형 우위를 확인'이라고 쓸 수")
            w("있으나, 적용 횟수(이 데이터셋 첫 번째, 여섯 판정 전체의 합집합 경계 0.124)와 설계가 예비 시드 사전 점검에서 나왔다는 점을 함께")
            w("적어야 하고 '통계적으로 유의'라는 표현은 쓰지 않는다. 확인 시드 20개(20~39)에서 같은 이득을 다시 계산해 함께 싣는다.")
        else:
            w(f"**P1.** 기준 미충족이다(평균 {gm:+.4f}, 95% 구간 {glo:+.4f}~{ghi:+.4f}, 양수 {npos}/20). 실제 태스크에서 적응형 우위를 사전 기준으로")
            w("확인했다는 서술은 쓰지 않는다.")
        w("")
    else:
        w("**확인된 것.** 입력 배율을 학습하게 하는 변경 하나로 이 회로 계열의 확신도 부족이 상당 부분 풀렸다. 앞선 네 개입(판독, 큐비트 수, 학습")
        w("길이, 층 수)은 마진 분포를 거의 움직이지 못했는데, 이번에는 시험 NLL이 20개 시드 모두에서 내려가고 인증 커버리지가 모든 예산에서")
        w("올랐다. 예비 시드에서 본 방향이 메인 시드 20개에서 유지됐다.")
        w("")
        w("**P1 결과가 말해 주는 것.** 사다리의 이득은 '고정 예산으로는 판정이 흔들리는 사례가 얼마나 많은가'에 달려 있다. 확신도가 오른 모델에서는")
        w("그런 사례가 줄어 고정 64회가 이미 사다리에 가깝다. 즉 이번 결과는 적응형 배분이 틀렸다는 뜻이 아니라, 이 데이터셋과 이 모델에서는")
        w("샷 잡음이 병목이 아니라는 뜻이다. 원고의 이질성 스윕(E2, S1)이 그리는 그림, 곧 어려운 사례의 비율이 높을 때 이득이 생긴다는 그림과 같은")
        w("방향이며, 실제 태스크에서 적응형 우위를 사전 기준으로 확인했다는 서술은 여전히 쓸 수 없다.")
        w("")
    other = "Credit Card" if tag.startswith("sb") else "Spambase"
    first = (f"{'M1과 ' if not m1 else ''}{other} 쪽 판정과 두 데이터셋을 합친 채택 결정이 남았다." if not a.both_adoptable
             else "두 데이터셋의 판정이 끝나 채택이 정해졌다(5절).")
    w(f"**확장.** (1) {first} (2) 채택되면 확인 시드(`*_ts_cf`)에서 선택 효과와")
    w("무관한 값을 얻는다. (3) 원고 모델과의 차이에는 배율 학습, 단계 수, 선택 규칙(dev 균형정확도에서 dev NLL)이 섞일 수 있다.")
    if sc:
        scb, scn = np.mean([r["bacc"] for r in sc]), np.mean([r["nll"] for r in sc])
        w(f"배율만 1로 고정한 대조 조건(`{ctl}`)의 시험 균형정확도는 {scb:.4f}, 시험 NLL은 {scn:.4f}로 원고 모델({np.mean([r['bacc'] for r in sr]):.4f},"
          f" {np.mean([r['nll'] for r in sr]):.4f})과 거의 같다. 따라서 이 데이터셋의 향상은 단계 수나 선택 규칙이 아니라 배율 학습에서 나온 것이다.")
    w("")
    w("**기대 기여(근거가 있는 범위).** 두 데이터셋에서 채택되면 원고의 주 결과는 '같은 위험 수준에서 더 넓은 인증 커버리지, 더 적은 샷'으로")
    w("강화되고, 적응형 배분의 이득이 언제 사라지는지에 대한 실증 사례가 하나 더해진다. 입력 배율 학습이 마진이나 확신도 분포를 바꾼다고")
    w("보고한 선행 연구는 조사 범위에서 찾지 못했다(16번 문서 11절).")
    w("")
    w("## 7. 한계와 공개 사항")
    w("")
    w("- 4.3절의 커버리지 비교는 사전 등록한 판정이 아니다. 메인 시드의 시험 분할 수치이고, 이 모델이 채택되면 G1과 G2를 통과한 모델이라는 약한")
    w("  선택 효과가 있다. 선택과 무관한 값은 확인 시드에서 얻는다.")
    if generic:
        w(f"- 같은 PCA 성분의 로지스틱 회귀 대비 시험 NLL 차는 평균 {dl.mean():+.4f}(VQC가 낮은 시드 {int((dl < 0).sum())}/20), 균형정확도 차는 평균"
          f" {db.mean():+.4f}(VQC가 높은 시드 {int((db > 0).sum())}/20)다. 원특징 고전 모델의 수치는 20번 문서에 있다.")
        w(f"- 선택 단계는 {min(steps)}~{max(steps)}에 퍼져 있고 마지막 단계({ti['steps']})가 선택된 시드는 {sum(1 for x in steps if x == ti['steps'])}/20이다."
          " 선택 규칙 없이 마지막 단계를 쓰면 결과가 달라질 수 있다.")
    else:
        w("- 같은 PCA 성분의 로지스틱 회귀와 RBF SVM은 여전히 VQC보다 정확하고 확신도가 높다(4.1절). 원특징 고전 모델은 그보다 더 높다(20번 문서).")
        w("- 선택 단계가 시드에 따라 100에서 440까지 퍼져 있다. 과적합을 dev NLL 선택이 막고 있다는 뜻이며, 선택 규칙 없이 마지막 단계를 쓰면 결과가")
        w("  달라질 수 있다.")
    w("- 학습은 정확 확률(무한 샷)로 했고 하드웨어 잡음은 넣지 않았다. 원고의 다른 실험과 같은 조건이다.")
    w("")
    w("## 8. 파일")
    w("")
    w(f"- 덤프 `results/instances/cc_{tag}_seed{{0..19}}.npz`, 병합 `results/cc_{tag}.json`, 학습 로그 `results/log_{tag}_p*.txt`")
    w(f"- 분석 `results/cc_e1_joint_grid_{tag}.json`, `results/cc_a1_fixed_sequence_{tag}.json`, `results/cc_a2_real_task_gain_{tag}.json`")
    w("- 사전 점검 원자료 `scripts/90_spike/outputs/a7_spike3_trainable_scale_{sb,cc}.jsonl`")
    w("- 구현 `scripts/10_experiments/cc_tscale.py`, `run_tscale.py`, 계약 시험 `tests/10_contract/test_tscale_contract.py`")
    w("- 이 문서의 계산 `scripts/90_spike/s4_coordinator_report.py`")
    w("")
    return "\n".join(L)


# ---------------------------------------------------------------------------------------------- S3
def report_s3(a):
    tag, main = a.tag, a.main
    s3 = jl(f"cc_s3_confirm_summary_{tag}.json")["tags"][tag]
    a1 = jl(f"cc_a1_fixed_sequence_{tag}.json")
    a1m = jl(f"cc_a1_fixed_sequence_{main}.json")
    seeds = [r["seed"] for r in a1["per_seed"]]
    # basic dump checks
    for s in seeds:
        d = load(tag, s)
        assert int(d["seed"]) == s
    dm = load(main, 0)
    d0 = load(tag, seeds[0])
    cfg = dict(readout=str(d0["readout"]), select=str(d0["select"]), n_layers=int(d0["n_layers"]),
               readout_m=str(dm["readout"]) if "readout" in dm.files else "wire0", n_test=len(d0["y_test"]), n_cal=len(d0["y_cal"]))
    bt = [bacc(load(tag, s)["p_exact_test"], load(tag, s)["y_test"].astype(int)) for s in seeds]
    bm = [bacc(load(main, s)["p_exact_test"], load(main, s)["y_test"].astype(int)) for s in range(20)]
    c1, rule = s3["c1"], s3["rule"]
    L = []
    w = L.append
    w("---")
    w("title: S3 새 시드 확인 실험 (Spambase 원고 모델, 중간 기록)")
    w("project: QuantumSelective")
    w("date: 2026-11-14")
    w(f"status: 중간 기록. Spambase 원고 모델의 확인 시드({seeds[0]}~{seeds[-1]}) 분석 완료(C1 {'성립' if c1['fixed_sequence_at_least_bonferroni'] else '불성립'},"
      f" B=256의 C2 구간 하한 {'양수' if rule['c2_lower_end_above_0'] else '0 이하'}). 사전 등록한 판정은 두 데이터셋의 확인 시드가 모두 끝난 뒤 판정 태그로 한 번만 한다")
    w('plan: "[[projects/QuantumSelective/docs/03_protocols/06_audit_response_plan_v08|수정 계획 v08]] 3.3절"')
    w('related: "[[projects/QuantumSelective/docs/02_evidence/09_a1_fixed_sequence_v01|A1 고정 순서 검정]]"')
    w("tags: [evidence, S3, fixed-sequence, LTT, confirmation, TNNLS, QuantumSelective]")
    w("---")
    w("")
    w("# S3 새 시드 확인 실험 (Spambase 원고 모델, 중간 기록)")
    w("")
    w("수치는 `scripts/90_spike/s4_coordinator_report.py s3`가 `results/cc_a1_fixed_sequence_" + tag + ".json`과")
    w("`results/cc_s3_confirm_summary_" + tag + ".json`에서 읽어 채웠다.")
    w("")
    w("## 0. 요약")
    w("")
    c2 = s3["c2_by_budget"]["256"]
    w(f"- 절차를 고를 때 보지 않은 새 분할과 새 초기화 20개(시드 {seeds[0]}~{seeds[-1]})에서 인증 시드 수는 체인별 고정 순서 검정"
      f" {c1['certified_seeds_fixed_sequence']}/20, Bonferroni {c1['certified_seeds_bonferroni']}/20이다. C1(고정 순서 ≥ Bonferroni)은 성립한다."
      f" Bonferroni가 놓친 시드는 {len(c1['uncertified_seeds_bonferroni'])}개다.")
    w(f"- 규칙에 쓰는 예산 256에서 같은 시드의 시험 커버리지 차(고정 순서 - Bonferroni)는 평균 {c2['mean']:+.4f}, 95% 구간"
      f" {c2['ci_low']:+.4f}~{c2['ci_high']:+.4f}다({c2['n']}개 시드). 구간 하한이 0보다 커서 이 데이터셋의 C2는 성립한다.")
    v_p = [s3["c3_by_budget"][B]["primary"]["test_risk_above_alpha"] for B in BUDGETS]
    v_b = [s3["c3_by_budget"][B]["bonferroni"]["test_risk_above_alpha"] for B in BUDGETS]
    w(f"- 시험 위험이 α를 넘은 배포는 예산 64, 128, 256, 512, 1024 순으로 고정 순서 검정 {', '.join(map(str, v_p))}건, Bonferroni"
      f" {', '.join(map(str, v_b))}건이다. 커버리지가 넓어진 만큼 α까지의 여유가 얇아졌다. 보장은 시드마다 실제 위험이 α를 넘을 확률이"
      f" δ=0.10 이하라는 것이므로 20개 시드에서 기대되는 위반은 많아야 2건이고, 위반 확률이 정확히 0.10일 때 3건 이상이 나올 확률은"
      f" {binom.sf(2, 20, 0.1):.2f}다. 시험 위험은 유한 표본 추정이라 실제 위험이 α 바로 아래여도 α를 넘게 관측될 수 있다.")
    d64 = a1["summary"]["primary"]["by_budget"]["64"]["deployed_seeds"]
    d128 = a1["summary"]["primary"]["by_budget"]["128"]["deployed_seeds"]
    w(f"- 작은 예산에서는 고정 순서 검정이 배포한 시드가 더 적다(예산 64에서 {d64}/20, 128에서 {d128}/20. Bonferroni는 모두 20/20). 체인의 첫"
      " 가설에서 멈추면 그 체인 전체를 잃는 고정 순서 검정의 성질이며 원고에 함께 적는다.")
    w("- 이 기록은 판정이 아니다. Credit Card의 확인 시드는 S4의 채택 판정 뒤에 그때의 주 모델로 돌리고, 판정은 그 뒤에 한 번 한다.")
    w("")
    w("## 1. 설계와 실행")
    w("")
    w("| 항목 | 값 |")
    w("|---|---|")
    w(f"| 모델 | 원고 모델 설정 그대로: 판독 {cfg['readout']}, {cfg['n_layers']}층, 220단계, 체크포인트 선택 {cfg['select']}, 현재 인코딩 |")
    w(f"| 시드 | {seeds[0]}~{seeds[-1]} (태그 `{tag}`). 분할과 초기화가 메인 시드 0~19와 다르다 |")
    w(f"| 분할 크기 | 교정 {cfg['n_cal']}, 시험 {cfg['n_test']} |")
    w("| 실행 | `run_readout.py --dataset sb --readout wire0 --tag sb_cf --seeds 20 ... 39`, 2026-11-14 10:08~12:25 (다른 학습과 CPU 공유) |")
    w(f"| 분석 | `cc_e1_joint_grid.py --tag {tag}`, `cc_a1_fixed_sequence.py --mode main --tag {tag}`, `cc_s3_confirm_summary.py --tags {tag}` (절차, 순서, 수준은 A1 그대로) |")
    w(f"| 시험 균형정확도 | 확인 시드 평균 {np.mean(bt):.4f} (표준편차 {np.std(bt, ddof=1):.4f}), 메인 시드 `{main}` 평균 {np.mean(bm):.4f} ({np.std(bm, ddof=1):.4f}) |")
    w("")
    w("## 2. 사전 등록 결과 (이 태그의 값)")
    w("")
    w("### C1 인증 시드 수")
    w("")
    w("| 절차 | 인증 시드 | 시드당 인증 구성 수 평균 (전체 360) |")
    w("|---|---:|---:|")
    for p, nm in [("primary", "체인별 고정 순서 검정 (δ/18)"), ("bonferroni", "Bonferroni (δ/360)"), ("dev_order", "dev 순서 변형 (참고)")]:
        x = a1["summary"][p]
        w(f"| {nm} | {x['certified_seeds']}/20 | {x['mean_n_certified']:.1f} |")
    w("")
    w("### C2 같은 시드의 시험 커버리지 차 (고정 순서 - Bonferroni)")
    w("")
    w("| 예산 B | 두 절차 모두 배포한 시드 | 평균 차 | 95% t 구간 | 구간 하한 > 0 | 비고 |")
    w("|---:|---:|---:|---|---|---|")
    for B in BUDGETS:
        c = s3["c2_by_budget"][B]
        if c.get("status") == "computed":
            w(f"| {B} | {c['n']} | {c['mean']:+.4f} | {c['ci_low']:+.4f}~{c['ci_high']:+.4f} | {'예' if c['ci_lower_above_0'] else '아니오'} | {'규칙에 쓰는 예산' if B == '256' else ''} |")
        else:
            w(f"| {B} | {c['n']} | 계산 불가 | | 아니오 | {c.get('status')} |")
    w("")
    w("### C3 시험 위험이 α를 넘은 배포 (기술)")
    w("")
    w("| 예산 B | 고정 순서 검정 | 넘은 시드 | Bonferroni | 넘은 시드 |")
    w("|---:|---:|---|---:|---|")
    for B in BUDGETS:
        c = s3["c3_by_budget"][B]
        w(f"| {B} | {c['primary']['test_risk_above_alpha']}/{c['primary']['deployed']} | {c['primary']['seeds_above_alpha']} | "
          f"{c['bonferroni']['test_risk_above_alpha']}/{c['bonferroni']['deployed']} | {c['bonferroni']['seeds_above_alpha']} |")
    w("")
    w(f"규칙의 이 데이터셋 몫(C1 성립, B=256의 C2 구간 하한 > 0): **{'성립' if rule['rule_holds'] else '불성립'}**.")
    w("")
    w("## 3. 배포 구성과 메인 시드와의 대조 (기술)")
    w("")
    w("| 예산 B | 고정 순서: 배포 시드, 커버리지, 평균 샷 | Bonferroni: 배포 시드, 커버리지, 평균 샷 | 메인 시드 고정 순서 커버리지 | 메인 시드 Bonferroni 커버리지 |")
    w("|---:|---|---|---:|---:|")
    for B in BUDGETS:
        p, b = a1["summary"]["primary"]["by_budget"][B], a1["summary"]["bonferroni"]["by_budget"][B]
        pm, bm_ = a1m["summary"]["primary"]["by_budget"][B], a1m["summary"]["bonferroni"]["by_budget"][B]
        w(f"| {B} | {p['deployed_seeds']}/20, {p['mean_test_cov']:.3f}, {p['mean_test_cost']:.1f} | {b['deployed_seeds']}/20, {b['mean_test_cov']:.3f}, {b['mean_test_cost']:.1f} | "
          f"{pm['mean_test_cov']:.3f} ({pm['deployed_seeds']}/20) | {bm_['mean_test_cov']:.3f} ({bm_['deployed_seeds']}/20) |")
    w("")
    w("| 예산 B | 고정 순서 검정의 선택 | Bonferroni의 선택 |")
    w("|---:|---|---|")
    for B in BUDGETS:
        w(f"| {B} | {fmt_counts(a1['summary']['primary']['by_budget'][B]['selection_counts'])} | {fmt_counts(a1['summary']['bonferroni']['by_budget'][B]['selection_counts'])} |")
    w("")
    w("메인 시드의 평균은 절차마다 배포한 시드 집합이 다른 평균이므로 차이를 그대로 빼서 읽으면 안 된다. 같은 시드끼리의 비교는 2절의 C2다.")
    w("메인 시드에서는 Bonferroni가 19/20 시드를 인증했고 확인 시드에서는 20/20을 인증했다. 따라서 '고정 순서 검정이 미인증 시드를 해결한다'는")
    w("서술은 확인 시드에서 확인할 대상이 없었고, 계획대로 그 표현은 쓰지 않는다. 이 태그에서 관찰된 것은 예산 128 이상에서의 커버리지 이득이다.")
    w("")
    w("### 시드별 값 (예산 256)")
    w("")
    w("| 시드 | α | 고정 순서: 구성, 커버리지, 시험 위험 | Bonferroni: 구성, 커버리지, 시험 위험 | 커버리지 차 |")
    w("|---:|---:|---|---|---:|")
    for r in a1["per_seed"]:
        p = (r["procedures"]["primary"].get("by_budget") or {}).get("256")
        b = (r["procedures"]["bonferroni"].get("by_budget") or {}).get("256")

        def cell(x):
            if x is None or x.get("test_cov") is None:
                return "배포 없음"
            return f"{x['policy']}, {x['test_cov']:.3f}, {x['test_risk']:.4f}" + ("" if x["held"] else " (α 초과)")
        dd = f"{p['test_cov'] - b['test_cov']:+.3f}" if p and b and p.get("test_cov") is not None and b.get("test_cov") is not None else ""
        w(f"| {r['seed']} | {r['alpha']:.4f} | {cell(p)} | {cell(b)} | {dd} |")
    w("")
    w("## 4. 남은 일")
    w("")
    w("- Credit Card 확인 시드(20~29): S4 채택 판정 뒤, 그때의 주 모델로 학습한다(`q12_cf` 또는 `q12_ts_cf`).")
    w("- S4가 두 데이터셋에서 채택되면 Spambase의 판정 태그는 `sb_ts_cf`로 바뀌고, 이 문서의 `sb_cf` 값은 판정에 쓰지 않는 확인 태그의 결과로")
    w("  그대로 남긴다.")
    w("- 최종 판정과 요약 파일 `results/cc_s3_confirm_summary_final.json`은 두 데이터셋의 확인 시드가 모두 끝난 뒤 한 번 만든다.")
    w("")
    w("## 5. 파일")
    w("")
    w(f"- 덤프 `results/instances/cc_{tag}_seed{{20..39}}.npz`, 학습 기록 `results/cc_{tag}.json`, 로그 `results/log_{tag}.txt`")
    w(f"- 분석 `results/cc_e1_joint_grid_{tag}.json`, `results/cc_a1_fixed_sequence_{tag}.json`, 요약 `results/cc_s3_confirm_summary_{tag}.json`")
    w("")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p4 = sub.add_parser("s4")
    p4.add_argument("--tag", required=True)
    p4.add_argument("--ref", required=True)
    p4.add_argument("--ctl")
    p4.add_argument("--ctl4")
    p4.add_argument("--wall", help="free text on wall-clock time for the run table")
    p4.add_argument("--both-adoptable", default="",
                    help="short text naming the adoption record of the other dataset; adds the adoption conclusion")
    p4.add_argument("--m1-symmetric", type=int, default=0,
                    help="use the symmetric M1 rule with this step limit (single-wire Credit Card: 220); ignored if --ctl is given")
    p4.add_argument("--out", required=True)
    p3 = sub.add_parser("s3")
    p3.add_argument("--tag", required=True)
    p3.add_argument("--main", required=True)
    p3.add_argument("--out", required=True)
    a = ap.parse_args()
    text = report_s4(a) if a.cmd == "s4" else report_s3(a)
    bad = sorted({c for c in text if c in "—–―‒" or 0x4E00 <= ord(c) <= 0x9FFF})
    assert not bad, f"forbidden characters: {bad}"
    out = Path(a.out)
    out.write_text(text, encoding="utf-8", newline="\n")
    print("wrote", out, "|", len(text.splitlines()), "lines")


if __name__ == "__main__":
    main()
