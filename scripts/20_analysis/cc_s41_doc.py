# -*- coding: utf-8 -*-
"""S41 evidence document from the hardware analysis (plan docs/03_protocols/06_audit_response_plan_v18c.md section 3).

Reads the analysis JSON written by `cc_s41_qpu.py hardware`, the gate report it names, optionally the gate reports of
other snapshots (plan: "본 관문의 값은 스냅숏마다 모두 결과 문서에 적는다") and the plan file (its claim scope paragraph
is quoted verbatim), and writes docs/02_evidence/54_s41_qpu_results_v01.md with exclusive create. Every number comes from
these files and the SHA-256 of every input is recorded. The reading sentences use the plan's wording literally (H1
phrases, "인증된 구성 없음", "그 예산 안에 인증된 구성 없음", "판독 신호 없음", "시작점 없음", "시작점을 개발 기록으로 정한
고정 순서 검정", "측정값을 바꾸지 않는 회로 축약", the H2 shot sentence and the comparison sentence), and every design,
target and budget is shown. The text is checked for dashes, hanja and evaluative words before it is written.

Usage:
  python -B scripts/20_analysis/cc_s41_doc.py --analysis <analysis.json> --gate-report <gate.json>
      [--other-gate <gate.json> <sim_record.json>]...
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DOC_DEFAULT = ROOT / "docs" / "02_evidence" / "54_s41_qpu_results_v01.md"
PLAN_REL = "docs/03_protocols/06_audit_response_plan_v18c.md"
PLAN_SHA256 = "8244c70a33f938eae0642c513a27ba9766dc91f7dc75998de3590236a1e8fefb"
ANALYSIS_SCHEMA = "s41-hardware-analysis-v1"
BUDGETS = ("64", "128", "256")
DESIGNS = ("D0", "D1", "D2")
TARGETS = (("primary", "주 목표", "α_hw"), ("auxiliary", "보조 목표", "α"))
POLICY_KO = {"M64": "고정 64", "M128": "고정 128", "M256": "고정 256", "ladder": "사다리 (64, 128, 256)"}
MIN_ACCEPTED_FOR_PHRASE = 30
SCOPE_START = "- **주장 범위와 전제.** "
SCOPE_END = "\n- H1:"
NO_SIGNAL = "판독 신호 없음"
BANNED = ("—", "–", "―", " - ", "재현", "우수", "탁월", "뛰어", "획기", "놀라", "훌륭", "만족스", "인상적", "명백",
          "분명히", "현저", "유의미", "의미 있는", "성공적", "안타깝", "아쉽", "고무적", "기대 이상", "기대 이하")
HANJA = re.compile(r"[⺀-⿟㐀-䶿一-鿿豈-﫿]")


def sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def f4(x, signed=False) -> str:
    if x is None:
        return "없음"
    return f"{x:+.4f}" if signed else f"{x:.4f}"


def n_(x) -> str:
    return "없음" if x is None else f"{int(x):,}"


def v_(x) -> str:
    return "없음" if x is None else str(x)


def scope_paragraph(plan_text: str) -> str:
    """The plan's claim scope paragraph, joined into one line (plan lines 342 to 350)."""
    i = plan_text.index(SCOPE_START) + len(SCOPE_START)
    j = plan_text.index(SCOPE_END, i)
    return " ".join(line.strip() for line in plan_text[i:j].splitlines())


def absent_text(block: dict) -> str:
    return "그 예산 안에 인증된 구성 없음" if block["n_certified"] else "인증된 구성 없음"


def config_txt(d: dict) -> str:
    return f"{POLICY_KO[d['policy']]}, δ_shot = {d['dshot']}, λ = {d['threshold']}"


def h1_phrase(dep: dict, alpha: float):
    """Plan H1: the phrase by the one-sided 95% lower bound; none below 30 accepted test inputs."""
    if dep["test_accepted"] < MIN_ACCEPTED_FOR_PHRASE:
        return None
    return "시험 위험이 보장과 어긋나지 않는다" if dep["test_risk_lower_onesided95"] <= alpha else "시험 위험이 목표를 넘는다"


def deploy_lines(block: dict, budget: str, alpha_name: str, with_phrase: bool) -> list:
    dep = block["by_budget"][budget]
    if dep is None:
        return [f"배포 없음: {absent_text(block)}."]
    tw = dep["test_risk_twosided95"]
    lines = [f"배포 구성: {config_txt(dep)}(교정 수락 {n_(dep['cal_accepted'])}, 교정 오류 {n_(dep['cal_errors'])}, "
             f"교정 평균 샷 {dep['cal_mean_shots']:.1f}).",
             f"시험 수락 {n_(dep['test_accepted'])}, 시험 오류 {n_(dep['test_errors'])}, 시험 커버리지 "
             f"{f4(dep['test_coverage'])}, 선택 위험 점추정 {f4(dep['test_risk'])}, 단측 95% Clopper-Pearson 하한 "
             f"{f4(dep['test_risk_lower_onesided95'])}, 상한 {f4(dep['test_risk_upper_onesided95'])}, 양측 95% 구간 "
             f"{'없음' if tw is None else '[' + f4(tw[0]) + ', ' + f4(tw[1]) + ']'}, 시험 평균 샷 "
             f"{dep['test_mean_shots']:.1f}, 점추정이 {alpha_name} 이하인지: "
             f"{'예' if dep['test_risk_at_or_below_target'] else '아니오'}."]
    if with_phrase:
        ph = h1_phrase(dep, block["alpha"])
        lines.append(f"{ph}." if ph else f"시험 수락 수가 {MIN_ACCEPTED_FOR_PHRASE} 미만이라 문구 없이 값만 적는다.")
    return lines


def chain_table(block: dict, L: list) -> None:
    w = L.append
    w(f"사슬 수준 {block['level']:.6g}, 오류 0일 때 인증에 필요한 최소 교정 수락 수 "
      f"{n_(block['cal_accepted_min_if_zero_errors'])}, 인증된 구성 {n_(block['n_certified'])}개.")
    w("")
    w("| 정책 | δ_shot | 시작 임계값 | 개발 수락 | 첫 마디 교정 수락 | 첫 마디 교정 오류 | 첫 마디 p값 | "
      "인증 하한(첫 마디 위험의 단측 상한) | 인증 수 |")
    w("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for c in block["chains"]:
        s = c["start"]
        if s is None:
            w(f"| {POLICY_KO[c['policy']]} | {c['dshot']} | 시작점 없음 | 없음 | 없음 | 없음 | 없음 | 없음 | 0 |")
        else:
            w(f"| {POLICY_KO[c['policy']]} | {c['dshot']} | {s['threshold']} | {n_(s['dev_accepted'])} | "
              f"{n_(s['cal_accepted'])} | {n_(s['cal_errors'])} | {s['pvalue']:.3g} | {f4(s['cal_risk_upper'])} | "
              f"{n_(c['n_certified'])} |")
    w("")


def full_table(analyses: dict, L: list, note_missing: str, designs=None) -> None:
    """All three designs x two targets x three budgets (plan: values for all of them regardless of the result).

    `designs` limits the rows to the designs that the block computes (the shot-order sensitivity computes D0 only).
    """
    w = L.append
    w("| 설계 | 목표 | B | 배포 구성 | 시험 수락 | 시험 오류 | 시험 커버리지 | 선택 위험 | 단측 하한 | 단측 상한 | 시험 평균 샷 |")
    w("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for d in (DESIGNS if designs is None else designs):
        a = analyses.get(d)
        for tk, tko, _name in TARGETS:
            for B in BUDGETS:
                if a is None:
                    w(f"| {d} | {tko} | {B} | {note_missing} | | | | | | | |")
                    continue
                if a.get("skipped"):
                    w(f"| {d} | {tko} | {B} | 하지 않음(교정 입력 {n_(a['n_cal_available'])}개) | | | | | | | |")
                    continue
                blk = a[tk]
                if blk is None:
                    w(f"| {d} | {tko} | {B} | 목표가 정의되지 않음 | | | | | | | |")
                    continue
                dep = blk["by_budget"][B]
                if dep is None:
                    w(f"| {d} | {tko} | {B} | {absent_text(blk)} | | | | | | | |")
                    continue
                w(f"| {d} | {tko} | {B} | {config_txt(dep)} | {n_(dep['test_accepted'])} | {n_(dep['test_errors'])} | "
                  f"{f4(dep['test_coverage'])} | {f4(dep['test_risk'])} | {f4(dep['test_risk_lower_onesided95'])} | "
                  f"{f4(dep['test_risk_upper_onesided95'])} | {dep['test_mean_shots']:.1f} |")
    w("")


def coverage(analyses: dict, design: str, target: str, budget: str):
    a = analyses.get(design) or {}
    blk = None if a.get("skipped") else a.get(target)
    dep = None if blk is None else blk["by_budget"][budget]
    return None if dep is None else dep["test_coverage"]


def h2_table(analyses: dict, target: str, L: list) -> None:
    """Plan H2 (and H3 in the same form): D1 and D2, deployment, test coverage and the difference to D0 on the same test
    inputs, for every budget."""
    w = L.append
    w("| 설계 | 교정 입력 | B | 배포 | 시험 커버리지 | D0 시험 커버리지 | D0 대비 차이 |")
    w("| --- | --- | --- | --- | --- | --- | --- |")
    for d in ("D1", "D2"):
        a = analyses.get(d)
        if a is None:
            continue
        for B in BUDGETS:
            if a.get("skipped"):
                w(f"| {d} | {n_(a['n_cal_available'])} | {B} | 하지 않음(교정 입력이 390개보다 적다) | | | |")
                continue
            blk = a[target]
            if blk is None:
                w(f"| {d} | {n_(a['n_cal'])} | {B} | 목표가 정의되지 않음 | | | |")
                continue
            dep = blk["by_budget"][B]
            cov, cov0 = coverage(analyses, d, target, B), coverage(analyses, "D0", target, B)
            diff = None if cov is None or cov0 is None else cov - cov0
            w(f"| {d} | {n_(a['n_cal'])} | {B} | {absent_text(blk) if dep is None else config_txt(dep)} | {f4(cov)} | "
              f"{f4(cov0)} | {f4(diff, True)} |")
    w("")


def gate_section(gate: dict, title: str, L: list) -> None:
    w = L.append
    w(f"### {title}")
    w("")
    w(f"모형의 마진 유지율(모형 마진을 잡음 없는 마진에 원점을 지나는 최소제곱으로 회귀한 기울기) "
      f"{f4(gate.get('margin_retention'))}. 모의 개발 오류율 {f4(gate.get('dev_error'))}. 관문 통과(D0, 주 목표, B = 256에서 "
      f"모의 배포가 있는지): {'예' if gate.get('passed') else '아니오'}.")
    w("")
    analyses = gate.get("analyses") or {}
    full_table(analyses, L, NO_SIGNAL)
    for d in DESIGNS:
        a = analyses.get(d) or {}
        for tk, tko, _name in TARGETS:
            blk = None if a.get("skipped") else a.get(tk)
            if blk is not None:
                w(f"관문 {d}, {tko}의 사슬 첫 마디.")
                w("")
                chain_table(blk, L)


def render(an: dict, gate: dict, inputs: list, plan_text: str, created: str, script_sha: str,
           other_gates=(), version: str = "v01") -> str:
    L = []
    w = L.append
    c = an["included_counts"]
    w(f"# S41 실기기 소규모 실측 결과 {version} (J = {an['J']}, 입력 수: 개발 {n_(c['dev'])}, 교정 {n_(c['cal'])}, "
      f"시험 {n_(c['test'])})")
    w("")
    head = "시드 하나, 장치 하나, 실행 한 번의 사례 연구다."
    if an["reduced"]:
        head += f" 잡 {an['J']}개만 끝나 그 잡들에 든 입력에 같은 규칙을 적용한 축소 분석이다."
    w(head + f" 생성 {created}. 생성 스크립트 `scripts/20_analysis/cc_s41_doc.py`(SHA-256 `{script_sha}`). 계획 "
      f"`{PLAN_REL}` 3절(SHA-256 `{PLAN_SHA256}`). 이 문서의 모든 수는 아래 입력 파일에서 옮겼다.")
    w("")
    w("## 입력 파일")
    w("")
    w("| 파일 | SHA-256 |")
    w("| --- | --- |")
    for name, sha in inputs:
        w(f"| `{name}` | `{sha}` |")
    files = an.get("inputs_files") or {}
    for role, sha in sorted(an["inputs_sha256"].items()):
        w(f"| `{files.get(role, role)}` | `{sha}` |")
    w("")
    codes = {**(an.get("run_code_sha256") or {}), **an["code_sha256"]}
    w("코드: " + ", ".join(f"`{k}` `{v}`" for k, v in sorted(codes.items())) + ".")
    w("")
    w("## 실행과 잡")
    w("")
    w(f"장치 `{an['device']}`, 쓴 물리 큐비트 {an['q8']}, 측정한 물리 큐비트 {an['measured_physical']}. 실행 회로는 측정값을 "
      "바꾸지 않는 회로 축약이다: 마지막 층의 고리에서 CNOT(0, 1)과 CNOT(7, 0)을 빼고 7번 논리 큐비트를 측정한다. "
      f"종료 사유(기록 그대로): `{an['run_end_reason']}`.")
    w("")
    w("| 시도 | 종류 | 분할 번호 | 잡 번호 | 상태 | 청구 초 | 사전 잡 판정 | 재제출 대상 |")
    w("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for j in an["jobs"]:
        w(f"| {j['attempt']} | {'사전 잡' if j['kind'] == 'pilot' else '주 잡'} | {j['slot'] or ''} | "
          f"`{v_(j['job_id'])}` | {v_(j['status'])} | {v_(j['charged_seconds'])} | {j['pilot_verdict'] or ''} | "
          f"{j['resubmission_of'] or ''} |")
    w("")
    w(f"판독에 쓴 잡(순열 순서의 앞 {an['J']}개): " + (", ".join(f"`{x}`" for x in an["job_ids_included"]) or "없음")
      + ". 서버의 잡은 이 실행에서 지우지 않았고 지울지는 사용자가 정한다.")
    w("")
    s = an["snapshots"]
    w(f"S41 스냅숏(SHA-256 `{s['s41_sha256']}`, 조회 {v_(s['s41_query_time_utc'])})과 S40 덤프의 스냅숏(SHA-256 "
      f"`{s['s40_sha256']}`, 조회 {v_(s['s40_query_time_utc'])})은 {'다르다' if s['differs'] else '같다'}. 이 문서의 "
      "S40 모형(k = 1)은 S41의 장치, 배치, 사전 잡 직전 스냅숏으로 `sb_ts` 시드 0만 계산한 값(태그 `sb_ts_dn1_s41`)이다.")
    w("")
    w("## 주장 범위와 전제")
    w("")
    w(scope_paragraph(plan_text))
    w("")
    w("## 판독")
    w("")
    if not an["readable"]:
        w(f"J = {an['J']}이 3 이하이므로 판독하지 않는다. 끝난 잡과 사유만 위에 적었다.")
        w("")
    else:
        _reading(an, L)
    w("## 실행 전 관문")
    w("")
    w("관문은 하드웨어의 기록을 쓰지 않으며 스냅숏마다 값을 적는다.")
    w("")
    gate_section(gate, f"이 실행의 관문(S41 스냅숏 `{s['s41_sha256'][:16]}`)", L)
    for snap_sha, query_time, g in other_gates:
        gate_section(g, f"다른 시점의 관문(스냅숏 `{snap_sha[:16]}`, 조회 {v_(query_time)})", L)
    return "\n".join(L) + "\n"


def _reading(an: dict, L: list) -> None:
    w = L.append
    rep = an["analysis"]
    analyses = rep["analyses"]
    w("사슬의 시작점: 시작점을 개발 기록으로 정한 고정 순서 검정(본선과 다르다. 본선은 모든 사슬이 임계값 0.60에서 "
      "시작한다). 기록의 앞 M비트를 M샷 측정으로 읽는다.")
    w("")
    w(f"하드웨어 개발 오류율 {f4(rep['dev_error'])}(개발 입력의 256샷 다수결, 동률은 1). 보조 목표 α "
      f"{f4(an['auxiliary_alpha'])}(원고의 시드 0 α).")
    w("")
    if rep["status"] == "no_signal":
        w(f"{NO_SIGNAL}. 하드웨어 개발 오류율이 0.5 이상이라 H1에서 H3까지 판독하지 않는다.")
        w("")
        w("### 세 설계, 두 목표, 세 예산의 값")
        w("")
        full_table(analyses, L, NO_SIGNAL)
    else:
        if rep["status"] == "primary_undefined":
            w("하드웨어 개발 오류율이 0이라 주 목표의 분석을 하지 않고 보조 목표만 판독한다.")
            w("")
        d0 = analyses["D0"]
        w("### H1: D0, 주 목표, B = 256")
        w("")
        if d0["primary"] is None:
            w("주 목표가 정의되지 않는다.")
            w("")
        else:
            w(f"α_hw = {f4(d0['primary']['alpha'])}. 교정 입력 {n_(d0['n_cal'])}개, 시험 입력 {n_(d0['n_test'])}개.")
            w("")
            for line in deploy_lines(d0["primary"], "256", "α_hw", True):
                w(line)
                w("")
            if d0["primary"]["by_budget"]["256"] is None:
                chain_table(d0["primary"], L)
        w("### H2: D1과 D2")
        w("")
        if d0["primary"] is None:
            w("주 목표가 정의되지 않는다.")
            w("")
        else:
            h2_table(analyses, "primary", L)
        d1, d2 = analyses.get("D1") or {}, analyses.get("D2") or {}
        shots = [f"D1 {n_(d1['n_cal'] * 64)}"] if d1 and not d1.get("skipped") else []
        if d2 and not d2.get("skipped"):
            shots.append(f"D2 {n_(d2['n_cal'] * 256)}")
        n_dev = d0["n_dev"]
        w(f"인증에 쓴 교정 샷은 {', '.join(shots)}이다. 목표와 사슬 시작점을 정하는 데 개발 입력 {n_(n_dev)}개의 "
          f"기록(256샷이면 {n_(n_dev * 256)}샷)을 따로 썼다."
          + (" D2는 남은 교정 입력이 390개보다 적어 하지 않았다." if d2.get("skipped") else ""))
        w("")
        w("### H3: 보조 목표")
        w("")
        w(f"보조 목표(원고의 시드 0 α = {f4(an['auxiliary_alpha'])})의 세 분석은 주 분석의 δ에 들어 있지 않으며 각각 δ/3 "
          "수준의 보조 분석이다. H1과 H2가 적는 값을 같은 꼴로 적고 문구는 붙이지 않는다.")
        w("")
        w("D0, 보조 목표, B = 256.")
        w("")
        for line in deploy_lines(d0["auxiliary"], "256", "α", False):
            w(line)
            w("")
        if d0["auxiliary"]["by_budget"]["256"] is None:
            chain_table(d0["auxiliary"], L)
        h2_table(analyses, "auxiliary", L)
        w("### 세 설계, 두 목표, 세 예산의 값")
        w("")
        full_table(analyses, L, NO_SIGNAL)
        w("### 사슬의 시작점과 첫 마디")
        w("")
        for d in DESIGNS:
            a = analyses.get(d) or {}
            for tk, tko, _name in TARGETS:
                blk = None if a.get("skipped") else a.get(tk)
                if blk is not None:
                    w(f"{d}, {tko}.")
                    w("")
                    chain_table(blk, L)
        w("### 샷 순서의 민감도(기술 값)")
        w("")
        sh = an["shuffled_d0"]
        w("입력마다 `default_rng([41, 4, 입력 번호])`로 256비트를 섞은 기록에서 D0을 다시 계산한 값이다. 주 분석은 받은 "
          f"순서의 앞부분을 그대로 쓴다. 섞은 기록의 개발 오류율 {f4(sh['dev_error'])}.")
        w("")
        full_table({"D0": sh["D0"]} if sh.get("D0") else {}, L, NO_SIGNAL, designs=("D0",))
    cmp_ = an["comparison"]
    de, pr = cmp_["dev_error"], cmp_["pearson_r"]
    sl, cv = cmp_["margin_slope_through_origin"], cmp_["d0_primary_b256_test_coverage"]
    w("### 예측과의 대조(기술 값)")
    w("")
    w(f"개발 오류율은 하드웨어 {f4(de['hardware'])}, S40 모형(k = 1) {f4(de['model_k1'])}, 잡음 없음 "
      f"{f4(de['noise_free'])}다. 입력 {n_(cmp_['n_inputs'])}개에서 하드웨어 빈도와 모형 p_1의 피어슨 상관은 "
      f"{f4(pr['model_k1'])}, 하드웨어 마진을 모형 마진에 원점을 지나는 최소제곱으로 회귀한 기울기는 "
      f"{f4(sl['model_k1'])}다(잡음 없는 p_1에 대해서는 {f4(pr['noise_free'])}, {f4(sl['noise_free'])}). D0, 주 목표, "
      f"B = 256의 시험 커버리지는 하드웨어 {f4(cv['hardware'])}, 모형 모의 {f4(cv['model_simulation'])}다.")
    w("")
    w("마진은 2 × (1의 빈도 또는 p_1) − 1이다. 하드웨어의 예측은 256비트 다수결(동률은 1), 모형과 잡음 없음의 예측은 두 "
      "확률 가운데 큰 쪽이다. 모형 모의는 이 실행의 관문 기록이다.")
    w("")


def check_text(text: str) -> None:
    for bad in BANNED:
        if bad in text:
            raise SystemExit(f"STOP: the document text contains {bad!r}")
    if HANJA.search(text):
        raise SystemExit("STOP: the document text contains hanja")


def _load_other_gate(gate_path: Path, record_path: Path):
    g = json.loads(gate_path.read_text(encoding="utf-8"))
    rec = json.loads(record_path.read_text(encoding="utf-8"))
    if rec.get("schema") != "device-noise-dump-v1" or not str(rec.get("tag", "")).startswith("sb_ts_dn1_s41"):
        raise SystemExit(f"REFUSED: {record_path} is not an S41 device-noise side record")
    out_dump = rec["output_dump"]
    if (g.get("inputs_sha256") or {}).get(out_dump["file"]) != out_dump["sha256"]:
        raise SystemExit(f"REFUSED: {gate_path} was not made from the dump of {record_path}")
    return rec["snapshot"]["sha256"], rec["snapshot"].get("query_time_utc"), g


def build_parser():
    ap = argparse.ArgumentParser(description="S41 evidence document (plan v18c section 3)")
    ap.add_argument("--analysis", required=True, help="JSON written by cc_s41_qpu.py hardware")
    ap.add_argument("--gate-report", required=True, help="the gate report named in the analysis")
    ap.add_argument("--other-gate", nargs=2, action="append", default=[], metavar=("GATE_JSON", "SIM_RECORD_JSON"),
                    help="a gate report of another snapshot and the side record of its dump (repeatable)")
    ap.add_argument("--plan", default=str(ROOT / PLAN_REL))
    ap.add_argument("--out", default=str(DOC_DEFAULT), help="document path (never overwritten)")
    return ap


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"REFUSED: {out} already exists")
    ap_, gp, pp = Path(a.analysis), Path(a.gate_report), Path(a.plan)
    if sha256_file(pp) != PLAN_SHA256:
        raise SystemExit("REFUSED: the plan file differs from the frozen plan")
    an = json.loads(ap_.read_text(encoding="utf-8"))
    if an.get("schema") != ANALYSIS_SCHEMA or an.get("plan_sha256") != PLAN_SHA256:
        raise SystemExit("REFUSED: not an S41 hardware analysis made under this plan")
    if an["inputs_sha256"].get("gate_report") != sha256_file(gp):
        raise SystemExit("REFUSED: the gate report is not the one named in the analysis")
    gate = json.loads(gp.read_text(encoding="utf-8"))
    inputs = [(ap_.name, sha256_file(ap_)), (pp.name, PLAN_SHA256)]
    others = []
    for g_path, r_path in a.other_gate:
        g_path, r_path = Path(g_path), Path(r_path)
        snap_sha, query_time, g = _load_other_gate(g_path, r_path)
        others.append((snap_sha, query_time, g))
        inputs += [(f"{g_path.parent.name}/{g_path.name}", sha256_file(g_path)),
                   (f"{r_path.parent.name}/{r_path.name}", sha256_file(r_path))]
    created = _dt.datetime.now().astimezone().isoformat(timespec="seconds")
    m = re.search(r"_(v\d+)\.md$", out.name)
    text = render(an, gate, inputs, pp.read_text(encoding="utf-8"), created, sha256_file(__file__), others,
                  version=m.group(1) if m else "v01")
    check_text(text)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "x", encoding="utf-8", newline="\n") as f:
        f.write(text)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
