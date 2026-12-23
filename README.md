# Certified Measurement-Policy Selection for Selective Variational Quantum Classification

Code, stored results, and reproduction instructions for the paper of the same title (submitted to IEEE
Transactions on Neural Networks and Learning Systems).

A variational quantum classifier (VQC) spends measurement shots on every prediction. The paper selects a
shot policy and an acceptance threshold from finite calibration data by applying learn-then-test to 360
configurations: fixed budgets of 64 to 1024 shots and a five-stage Clopper-Pearson ladder that adds shots
as needed. The selected policy keeps the error rate among accepted predictions below a target with
prescribed confidence, and a shot-faithfulness theorem bounds the probability of accepting a decision
that disagrees with the infinite-shot classifier. The experiments use three UCI datasets (Default of
Credit Card Clients, Spambase, MAGIC Gamma Telescope) with 20 seeds each.

This repository lets a reader check the paper at three levels.

| Level | What it does | Needs | Time |
|---|---|---|---|
| 1 | Regenerate the tables and figures from the stored result files | this repository | under 1 minute |
| 2 | Re-run an analysis from the stored per-seed probabilities and compare it with the stored result | this repository | 0.5 to 3 minutes for each Spambase example below |
| 3 | Retrain a circuit from the raw data and compare the new probabilities with the stored ones | the UCI files | 6 minutes for one Spambase seed, longer for the other tasks |

## Contents

| Path | Content |
|---|---|
| `reproduce.py` | Level 1 in one command |
| `scripts/10_experiments/` | data loading, circuit, training runners, probability dumps |
| `scripts/20_analysis/` | risk control (`cc_risk_control.py`), the analyses (`cc_e*.py`, `cc_a*.py`, `cc_s*.py`), `compare_stored_result.py` |
| `scripts/30_figures/`, `scripts/40_submission/` | figure and table generators that read stored results only |
| `scripts/90_spike/` | exploratory prototypes, not used by the paper |
| `tests/` | pytest suite for the experiment and analysis code, `deselect_fresh_clone.txt` |
| `results/instances/*.npz` | per-seed probability dumps, 531 files, about 300 MB |
| `results/*.json` | stored output of the analyses, 309 files, about 240 MB |
| `data/external/README.md` | how to obtain the three datasets (Level 3 only) |

Scripts named `p1_*`, `sqa_core.py` and `run_core.py` belong to an earlier preliminary study on a digits
task. The paper does not use them.

## Setup

```
git clone https://github.com/oldcast1e/QuantumSelective.git
cd QuantumSelective
python -m pip install -r requirements.txt
```

The stored results were produced with Python 3.12.13, NumPy 2.5.2, SciPy 1.18.0, scikit-learn 1.9.0,
PennyLane 0.45.1 (`default.qubit`) and PyTorch 2.13.0 on Windows 10. The checks described below were run
with these versions in a fresh clone on the same machine. Other platforms were not tested.

Run every command from the repository root. Files are stored byte for byte (`.gitattributes` turns line-end
conversion off) because several analysis scripts verify the SHA-256 of other scripts before they run.
Please do not let an editor or a git setting rewrite line endings.

## Level 1: tables and figures from the stored results

```
python reproduce.py
```

The script runs the generator scripts one after another in a temporary folder, moves the result to `out/`
when all of them have passed, and stops at the first failure. It refuses to start when `out/` already
exists. `python reproduce.py --main-only` limits the run to the four items of the main text.

| Paper item | Output | Generator | Stored inputs (`results/`) |
|---|---|---|---|
| Table II, certified deployment | `out/main/tab2_certified_deployment.tex` | `scripts/40_submission/tnnls_tab_select_d3.py` | `cc_s8_fs_levels_{q12_ts,sb_ts,mg_ts}.json` |
| Table III, baselines | `out/main/tab3_baselines.tex` | `scripts/40_submission/tnnls_tab_baselines_v2.py` | `cc_s10_vq_ladder_*`, `cc_s23_sequential_baselines_*`, `cc_a4_baselines_*` |
| Fig. 4, certified coverage on two tasks | `out/main/fig4_results.pdf` | `scripts/30_figures/tnnls_fig2_main.py` | `cc_s8_fs_levels_*`, `cc_s11_fine_fixed_*` |
| Fig. 5, coverage of a fixed read relative to the ladder | `out/main/fig5_equal_coverage.pdf` | `scripts/30_figures/tnnls_fig_equal_coverage.py` | `cc_s25_fixed_curve_*`, `cc_s18_equal_coverage_shots_*` |

Table I lists the experimental setup and Figs. 1 to 3 are schematic drawings, so they have no generator.

Values to expect in `out/main/tab2_certified_deployment.tex` (mean over 20 seeds, mean calibration budget
B = 256 shots, fixed-sequence testing at one third of the error level):

| Task (tag) | Test coverage | Test selective risk | Mean target | Coverage gain over Bonferroni |
|---|---|---|---|---|
| Credit card (`q12_ts`) | 0.791 | 0.144 | 0.156 | +0.012 |
| Spambase (`sb_ts`) | 0.796 | 0.088 | 0.111 | +0.027 |
| MAGIC (`mg_ts`) | 0.758 | 0.156 | 0.174 | +0.020 |

`out/main/tab3_baselines.tex` starts with the Clopper-Pearson ladder on the comparison grid: coverage 0.7893
at 293 mean shots (Credit card) and 0.7846 at 286 mean shots (Spambase). The log of the Fig. 5 step
(`out/logs/06_tnnls_fig_equal_coverage.log`) reports the mean ladder shots and the mean equal-coverage
fixed budget: 265 and 697 (Credit card), 247 and 668 (Spambase).

The same run also regenerates the tables of the supplementary material:

| Supplement content | Output | Generator |
|---|---|---|
| classifiers at full coverage, certification procedures, baselines, circuit sensitivity, controlled margin profiles, readout noise and drift, fresh seeds | `out/assets/tables/tab_*.tex`, `out/assets/figures/` | `tnnls_make_assets.py`, `tnnls_tab_select_compact.py`, `tnnls_tab_select_d3.py`, `tnnls_tab_gain_summary.py` |
| statistical validity and sensitivity analyses S6 to S16 | `out/supplement/tab_r2_*.tex` | `tnnls_r2_supp_tables.py`, `tnnls_supp_q12_ctl_table.py`, `tnnls_supp_q12_ctl4_table.py` |
| analyses S17 to S19 | `out/supplement/tab_r3_*.tex` | `tnnls_supp_s17_s19_tables.py` |
| analyses S29 to S31 | `out/supplement/tab_r6_*.tex` | `tnnls_supp_s29_s31_tables.py` |
| analyses S32 and S34 | `out/supplement/tab_r7_*.tex` | `tnnls_supp_s32_s34_tables.py` |
| alternative ladder schedules (S37) | `out/assets/tables/tab_s37_schedules.tex` | `tnnls_supp_s37_schedule_table.py` |

Two generators are not part of `reproduce.py`: `tnnls_supp_s20_s25_tables.py` (tables `tab_r4_*`) and
`tnnls_supp_s24_s27_tables.py` (tables `tab_r5_*`, including the third dataset). Besides the stored
results they cross-check their output against the authors' internal result notes, which are not
distributed, and they stop when the notes are absent. Their stored inputs are in `results/`
(`cc_s20_*` to `cc_s27_*`), and their tables appear in the supplementary PDF.

## Level 2: re-running an analysis from the dumps

Every analysis starts from the per-seed dumps `results/instances/cc_<tag>_seed<k>.npz`. A dump holds what
one trained circuit outputs on its dev, calibration and test rows, so no simulation is needed to re-run
the risk control.

| Array | Content |
|---|---|
| `p_exact_dev`, `p_exact_cal`, `p_exact_test` | infinite-shot class probabilities of the VQC, shape (rows, 2) |
| `y_dev`, `y_cal`, `y_test` | labels |
| `p_logreg_cal`, `p_logreg_test`, `p_svm_cal`, `p_svm_test` | class probabilities of logistic regression and of an RBF support vector machine trained on the same PCA features |
| `weights`, `scales` | trained circuit parameters and input scales |
| `seed`, `n_layers`, `readout`, `select`, `schema_version` | run description |

Finite-shot outcomes are drawn from these probabilities with fixed random seeds inside the analysis
scripts, so a re-run gives the same numbers.

Main tags:

| Tag | Model and data | Seeds |
|---|---|---|
| `q12_ts` | Credit card, 12 qubits, trainable input scale | 0 to 19 |
| `sb_ts` | Spambase, 8 qubits, trainable input scale | 0 to 19 |
| `mg_ts` | MAGIC, 8 qubits, trainable input scale, evaluated once under a prespecified protocol | 0 to 19 |
| `q12_ts_cf`, `sb_ts_cf` | the same models on fresh seeds | 20 to 29, 20 to 39 |
| `q12`, `sb`, `q12_ctl`, `q12_ctl4`, `sb_ctl`, `sb_ctl4`, `mg_ctl` | fixed-scale reference models and controls for the trainable input scale | 0 to 19 |
| `sb_par`, `sb12_par`, `sb_par_trn`, `sb_par_cap` | circuit variants for the sensitivity study | 0 to 19 |

Example, the analysis behind Table II for Spambase:

```
python scripts/20_analysis/cc_s8_fs_levels.py --tag sb_ts --out-dir out/rerun
python scripts/20_analysis/compare_stored_result.py results/cc_s8_fs_levels_sb_ts.json out/rerun/cc_s8_fs_levels_sb_ts.json
```

The second command walks both files and prints `SAME` when every computed value agrees (it skips time
stamps, paths and recorded file hashes). Before it computes anything new, `cc_s8_fs_levels.py` recomputes
the nominal-level procedure and stops unless it equals the stored `cc_a1_fixed_sequence_<tag>.json`.

Re-runs checked in a fresh clone, all with `--tag sb_ts --out-dir out/rerun`:

| Analysis | Script | Time | Compared with the stored file |
|---|---|---|---|
| S6, constant-level early deferral | `cc_s6_early_deferral.py` | 159 s | 2,844 values, largest difference 0 |
| S7, measurement-cost diagnostics | `cc_s7_cost_diagnostics.py` | 22 s | 1,204 values, largest difference 0 |
| S8, fixed-sequence testing at reduced levels (Table II, Fig. 4) | `cc_s8_fs_levels.py` | 54 s | 9,741 values, largest difference 0 |
| S10, validation-quantile ladder (Table III) | `cc_s10_vq_ladder.py` | 91 s | 2,772 values, largest difference 0 |

The Credit card tag `q12_ts` has 10,000 calibration rows and takes several times longer. On another
platform or with other library versions the last digits may differ; `compare_stored_result.py --tol 1e-9`
accepts such differences.

Notes on the other scripts:

- Each script states its purpose, inputs and checks in its docstring, and `--help` lists its options.
  Pass `--out-dir` so that a re-run does not write into `results/`. The scripts refuse to overwrite an
  existing output file.
- `cc_e1_joint_grid.py` and `cc_a1_fixed_sequence.py` have no `--out-dir` and write into `results/`
  (`cc_e1_joint_grid.py` replaces its stored file). Use a copy of the repository if you re-run them.
- Several later scripts, for example `cc_s23_sequential_baselines.py` and the full run of
  `cc_s25_fixed_curve.py`, also read the authors' prespecified analysis plan to record its SHA-256. The plan
  files are internal notes and are not distributed, so these runs stop in a fresh clone. Their stored
  outputs are in `results/`, and Level 1 regenerates the paper items from them. The regression checks of
  three such scripts do run without the plan and pass in a fresh clone:
  `cc_s11_fine_fixed.py --tag sb_ts --dry-run` (99 s), `cc_s18_equal_coverage_shots.py --tag sb_ts --checks-only`
  and `cc_s25_fixed_curve.py --tag sb_ts --checks-only` (a few seconds each). They recompute stored
  quantities from the dumps and compare them with the stored files.
- Result files are published as produced. Provenance fields may name folders of the authors' workstation.
  A home-folder path in 21 provenance strings of nine files was replaced by the placeholder `<scratch>`.
- `results/` also holds outputs of analyses that the submitted paper does not report, for example the
  class-weighted variants (`*_tsw`) and the device-noise variants (`*_dn1`, `*_dn3`).
- Some helper scripts that produce the authors' internal notes (for example `*_doc.py`) contain Korean
  text. The experiment and analysis scripts are documented in English.

## Level 3: retraining

Download the datasets as described in `data/external/README.md` and point `AIMLAB_DATA_ROOT` to the folder
that contains `external/`. The training runner refuses to overwrite existing dumps, so use a new tag:

```
python scripts/10_experiments/run_tscale.py --dataset sb --readout wire0 --tag sb_ts_chk --seeds 0 --threads 1
```

This trains the Spambase circuit of seed 0 (8 qubits, 3 layers, 440 Adam steps, learning rate 0.08, batch
1024, checkpoint at the lowest dev negative log-likelihood) and writes
`results/instances/cc_sb_ts_chk_seed0.npz`. Compare it with the stored dump of the same seed:

```
python -c "import numpy as np; a=np.load('results/instances/cc_sb_ts_seed0.npz'); b=np.load('results/instances/cc_sb_ts_chk_seed0.npz'); print({k: float(np.abs(a[k]-b[k]).max()) for k in a.files if a[k].dtype.kind=='f'})"
```

In a fresh clone this run took 6 minutes on one CPU thread and reproduced the stored dump exactly: the
largest difference is 0 for the VQC probabilities, the classical probabilities, the weights and the input
scales.

The stored runs used `--threads 1` for Spambase and MAGIC and `--threads 4 --steps 220` for Credit card
(`--dataset cc`). Trained weights are reproducible bit for bit only at the same thread count. On a machine
that ran several jobs at once, the stored runs took about 27 minutes (Spambase), 16 minutes (MAGIC) and
100 minutes (Credit card) per seed. MAGIC is trained by `run_third_train.py`; the Credit card and MAGIC
retraining were not repeated for this release. `run_tscale.py --verify` recomputes the dev probabilities of
existing dumps from their stored weights.

## Tests

```
python -m pytest tests -q @tests/deselect_fresh_clone.txt
```

`tests/` is the authors' development suite: 56 files, from which 1,001 tests are collected when the
optional `qiskit` package is absent. The argument file leaves out 173 tests that cannot pass outside the
authors' workspace. With it, a fresh clone gives 817 passed and 15 skipped (four modules need `qiskit`,
eight tests need a plan note, three are optional runs that an environment variable switches on). The
suite takes about half an hour on one process.

| Tests left out | Reason |
|---|---|
| 125 | they call an analysis script that reads the authors' prespecified plan note to record its SHA-256 (see Level 2); the notes are not distributed |
| 44 | guards of the training runners which require that no stored class-weighted or third-dataset output exists yet; they were written before those runs and stop wherever the stored dumps are present |
| 2 | they read per-seed training records (`results/_pieces/`), which are not distributed |
| 2 | checks of a thread-setting line in a training log and of a row label in a supplementary table, which do not pass in the authors' workspace either |

`python -m pytest tests -q` runs the suite without leaving anything out.

## Not included

The manuscript sources, the authors' planning and review notes, run logs, standalone weight files, and the
records of the hardware jobs are not part of this repository. The scripts written for hardware runs
(`qpu_*.py`, `cc_s41_*.py`, `verify_s41_independent.py`) are included as code only; the paper reports
simulation results and names hardware execution as future work.
