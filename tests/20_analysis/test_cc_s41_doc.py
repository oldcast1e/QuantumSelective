"""Offline tests of cc_s41_doc.py on synthetic S41 analyses (plan v18c section 3, "판독 규칙").

The analyses come from `cc_s41_qpu.py hardware` on the synthetic run directories of test_cc_s41_hardware.py; the
documents are written to pytest's tmp directory, never under docs/. The frozen plan file is read (its SHA-256 is checked
and its claim scope paragraph is quoted)."""

import json
import re
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts" / "20_analysis"))
sys.path.insert(0, str(HERE))

import cc_s41_doc as DOC  # noqa: E402
import test_cc_s41_hardware as H  # noqa: E402

PLAN = HERE.parents[1] / "docs" / "03_protocols" / "06_audit_response_plan_v18c.md"
SHOT_SENTENCE_J6 = ("인증에 쓴 교정 샷은 D1 96,000, D2 99,840이다. 목표와 사슬 시작점을 정하는 데 개발 입력 500개의 "
                    "기록(256샷이면 128,000샷)을 따로 썼다.")
HANJA = re.compile(r"[⺀-⿟㐀-䶿一-鿿豈-﫿]")


@pytest.fixture(autouse=True)
def _plan_present():
    if not PLAN.exists():
        pytest.skip("frozen plan file not present")


def make_doc(tmp_path, J, invert=False, s40_same=False, extra=()):
    files = H.make_inputs(tmp_path / "in", invert=invert)
    an, run, s40, an_path = H.run_hw(files, J, tmp_path, s40_same=s40_same)
    out = tmp_path / "doc" / "54_s41_qpu_results_v01.md"
    assert DOC.main(["--analysis", str(an_path), "--gate-report", str(files["gate"]), "--out", str(out), *extra]) == 0
    return out.read_text(encoding="utf-8"), an, files, an_path, out


def assert_clean(text):
    for bad in ("—", "–", "―", " - "):
        assert bad not in text
    assert not HANJA.search(text)


def test_j6_document_uses_the_plan_wording_and_shows_every_cell(tmp_path):
    text, an, files, an_path, out = make_doc(tmp_path, 6)
    assert an["status"] == "ok"
    lines = text.splitlines()
    assert lines[0].startswith("# S41") and "J = 6" in lines[0] and "개발 500, 교정 1,500, 시험 1,000" in lines[0]
    assert "시드 하나, 장치 하나, 실행 한 번의 사례 연구다." in text and "축소 분석" not in text
    scope = DOC.scope_paragraph(PLAN.read_text(encoding="utf-8"))
    assert scope.startswith("인증이 요구하는 것은 (입력, 라벨, 256비트 기록)의 묶음이") and scope.endswith("실행 한 번이다.")
    assert scope in text
    assert SHOT_SENTENCE_J6 in text
    assert "측정값을 바꾸지 않는 회로 축약" in text and "CNOT(0, 1)과 CNOT(7, 0)" in text
    assert "시작점을 개발 기록으로 정한 고정 순서 검정" in text
    assert "각각 δ/3 수준의 보조 분석" in text
    assert re.search(r"개발 오류율은 하드웨어 \d\.\d{4}, S40 모형\(k = 1\) \d\.\d{4}, 잡음 없음 \d\.\d{4}다\. 입력 3,000개에서 "
                     r"하드웨어 빈도와 모형 p_1의 피어슨 상관은 -?\d\.\d{4}, 하드웨어 마진을 모형 마진에 원점을 지나는 "
                     r"최소제곱으로 회귀한 기울기는 -?\d\.\d{4}다\(잡음 없는 p_1에 대해서는 -?\d\.\d{4}, -?\d\.\d{4}\)\. "
                     r"D0, 주 목표, B = 256의 시험 커버리지는 하드웨어 (\d\.\d{4}|없음), 모형 모의 (\d\.\d{4}|없음)다\.", text)
    for jid in an["job_ids_included"] + ["job_pilot_01"]:
        assert f"`{jid}`" in text
    assert "은 다르다." in text
    assert DOC.sha256_file(an_path) in text and DOC.PLAN_SHA256 in text
    for role in ("sim_record", "s40_record", "gate_report", "bits_slot6"):
        assert f"| `{an['inputs_files'][role]}` | `{an['inputs_sha256'][role]}` |" in text
    for d in ("D0", "D1", "D2"):
        for t in ("주 목표", "보조 목표"):
            for b in ("64", "128", "256"):
                assert any(ln.startswith(f"| {d} | {t} | {b} |") for ln in lines), (d, t, b)
    dep = an["analysis"]["analyses"]["D0"]["primary"]["by_budget"]["256"]
    if dep is not None and dep["test_accepted"] >= 30:
        phrase = ("시험 위험이 보장과 어긋나지 않는다" if dep["test_risk_lower_onesided95"] <= dep_alpha(an)
                  else "시험 위험이 목표를 넘는다")
        assert phrase in text
    assert_clean(text)
    with pytest.raises(SystemExit, match="exists"):
        DOC.main(["--analysis", str(an_path), "--gate-report", str(files["gate"]), "--out", str(out)])


def dep_alpha(an):
    return an["analysis"]["analyses"]["D0"]["primary"]["alpha"]


def test_j5_document_is_a_reduced_analysis_with_actual_shot_counts(tmp_path):
    text, an, *_ = make_doc(tmp_path, 5)
    d1 = an["analysis"]["analyses"]["D1"]["n_cal"]
    assert "축소 분석" in text and "J = 5" in text.splitlines()[0]
    assert f"인증에 쓴 교정 샷은 D1 {d1 * 64:,}, D2 99,840이다." in text
    assert_clean(text)


def test_j3_document_reads_nothing(tmp_path):
    text, an, *_ = make_doc(tmp_path, 3, s40_same=True)
    assert "판독하지 않는다" in text and "### H1" not in text and "개발 오류율은 하드웨어" not in text
    assert "은 같다." in text
    assert_clean(text)


def test_no_signal_document(tmp_path):
    text, an, *_ = make_doc(tmp_path, 6, invert=True)
    assert an["status"] == "no_signal"
    assert "판독 신호 없음. 하드웨어 개발 오류율이 0.5 이상이라 H1에서 H3까지 판독하지 않는다." in text
    assert "### H1" not in text
    assert_clean(text)


def test_other_snapshot_gate_is_listed(tmp_path):
    files = H.make_inputs(tmp_path / "in")
    an, run, s40, an_path = H.run_hw(files, 6, tmp_path)
    other = tmp_path / "other"
    other.mkdir()
    rec = json.loads(files["sim_record"].read_text(encoding="utf-8"))
    rec["snapshot"] = {"file": "snapshot_old.json", "sha256": "f" * 64, "query_time_utc": "2026-12-01T00:00:00+00:00"}
    (other / "seed0.json").write_text(json.dumps(rec), encoding="utf-8")
    out = tmp_path / "doc.md"
    assert DOC.main(["--analysis", str(an_path), "--gate-report", str(files["gate"]), "--out", str(out),
                     "--other-gate", str(files["gate"]), str(other / "seed0.json")]) == 0
    text = out.read_text(encoding="utf-8")
    assert "다른 시점의 관문(스냅숏 `ffffffffffffffff`" in text
    bad = dict(rec, output_dump={"file": rec["output_dump"]["file"], "sha256": "0" * 64})
    (other / "bad.json").write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(SystemExit, match="not made from"):
        DOC.main(["--analysis", str(an_path), "--gate-report", str(files["gate"]), "--out", str(tmp_path / "d2.md"),
                  "--other-gate", str(files["gate"]), str(other / "bad.json")])


def test_refusals(tmp_path):
    files = H.make_inputs(tmp_path / "in")
    an, run, s40, an_path = H.run_hw(files, 6, tmp_path)
    other_gate = tmp_path / "gate_other.json"
    other_gate.write_text(files["gate"].read_text(encoding="utf-8"), encoding="utf-8")
    with pytest.raises(SystemExit, match="gate report"):
        DOC.main(["--analysis", str(an_path), "--gate-report", str(other_gate), "--out", str(tmp_path / "x.md")])
    fake_plan = tmp_path / "plan.md"
    fake_plan.write_text("x", encoding="utf-8")
    with pytest.raises(SystemExit, match="plan"):
        DOC.main(["--analysis", str(an_path), "--gate-report", str(files["gate"]), "--plan", str(fake_plan),
                  "--out", str(tmp_path / "y.md")])
    bad = json.loads(an_path.read_text(encoding="utf-8"))
    bad["schema"] = "other"
    bad_path = tmp_path / "bad.json"
    bad_path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(SystemExit, match="not an S41"):
        DOC.main(["--analysis", str(bad_path), "--gate-report", str(files["gate"]), "--out", str(tmp_path / "z.md")])
    assert not any((tmp_path / n).exists() for n in ("x.md", "y.md", "z.md"))


def test_text_check_rejects_dashes_hanja_and_evaluative_words():
    for bad in ("a — b", "a – b", "a - b", "漢字", "결과가 우수하다", "재현했다"):
        with pytest.raises(SystemExit):
            DOC.check_text(bad)
    DOC.check_text("값만 적는다. 마진은 2 × p − 1이다.")


def test_h1_phrase_rule():
    base = {"test_accepted": 30, "test_risk_lower_onesided95": 0.05}
    assert DOC.h1_phrase(base, 0.05) == "시험 위험이 보장과 어긋나지 않는다"
    assert DOC.h1_phrase(base, 0.049) == "시험 위험이 목표를 넘는다"
    assert DOC.h1_phrase({**base, "test_accepted": 29}, 0.05) is None
    assert DOC.absent_text({"n_certified": 0}) == "인증된 구성 없음"
    assert DOC.absent_text({"n_certified": 3}) == "그 예산 안에 인증된 구성 없음"
