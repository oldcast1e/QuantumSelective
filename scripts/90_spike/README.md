# 90_spike — 타당성 검증 스크립트 (탐색용, 동결 전)

TNNLS 확장 설계의 타당성을 판정하기 위해 2026-11-09에 돌린 일회성 분석들. **아직 채택·동결된
실험 코드가 아니다** — 번호 90은 `10_experiments`/`20_analysis`/`30_figures`의 정식 파이프라인과
구분하기 위한 것이다.

스크래치패드는 언제든 사라질 수 있는데(`CLAUDE.md` 임시 디렉토리 규칙) 이 스크립트들이 아래
증거 문서 3편의 유일한 재현 경로라서 프로젝트 안으로 옮겨 보존했다.

| 스크립트 | 뒷받침하는 문서 | 핵심 결과 |
|---|---|---|
| `monotonicity_check.py` | [[projects/QuantumSelective/docs/02_evidence/01_selective_risk_monotonicity_v01\|01_선택적 위험 비단조성]] | 전 샷 예산에서 비단조 → CRC 불가, LTT 필요 |
| `ltt_power.py` | [[projects/QuantumSelective/docs/02_evidence/02_ltt_power_analysis_v01\|02_LTT 검정력 분석]] | n_cal=1,500·α=0.05·2D 격자에서 인증 불가 → 데이터셋 권고 역전 |
| `adaptive_savings.py` | [[projects/QuantumSelective/docs/02_evidence/03_adaptive_shot_savings_v01\|03_적응형 샷 절감]] | 인증 절감 ~20–36% vs 달성 상한 ~70%, 품질 손실 0 |

## 공통 전제

- 입력은 **기존** `results/instances/p1_main_L3_s1024_noiseless_seed{0..4}_{dev,val}.npz`뿐이다.
  새 학습·회로 실행·다운로드가 전혀 없다.
- 핵심은 덤프의 `p_exact`(인스턴스별 정확 상태벡터 확률, 180×4). 여기서 다항 샘플링하면
  임의의 샷 수를 **근사가 아니라 정확히** 시뮬레이션할 수 있다.
- 실행: `python scripts/90_spike/<script>.py`
  (프로젝트 루트에서. `qja` 환경, PennyLane 0.45.1 / sklearn 1.9.0 / scipy 1.18.0)

## 주의

- 세 스크립트 모두 **digits 4클래스** 데이터를 쓴다. 실험 데이터셋(이진)으로 확정되면
  같은 분석을 그 데이터로 재실행해야 한다 — 증거 문서들의 "한계" 절 참고.
- `adaptive_savings.py`의 정규 근사 행은 **보장이 아니라 달성 상한**이다. 논문에 보장으로
  제시하면 안 된다.
- 단계 집합·$\delta'$ 배분·격자 범위는 임의로 정한 값이다. 사전등록 시 동결 대상.
- 채택이 확정되면 `20_analysis/`로 이관하고 `release/` 동결 절차를 거칠 것.
