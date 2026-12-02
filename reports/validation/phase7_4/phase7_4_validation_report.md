# PromptOps Phase 7.4: Controlled Regression Detection & End-to-End Validation Report

**Date:** 2026-12-02  
**Approved Strict Baseline:** `v2_gemma3_4b_prompt_v1_phase7_strict_run1` ([gemma3_4b_prompt_v1_strict.json](file:///c:/ALLMLPROJ/MAINMLPROJS/PromptOps/baselines/v2/gemma3_4b_prompt_v1_strict.json))  
**Strict Baseline Integrity SHA-256:** `6f851383e7dee112403ee237cc26c54b1da1e2fe05c354bd6f2c919bdbe935d1`  
**Live GitHub Actions Self-Hosted Runner Status:** **Unavailable locally** (`*actions.runner*` service and runner installation absent on host, `gh` CLI absent). All experiments executed locally end-to-end using the exact CI CLI scripts and strict gate configuration; live GitHub Actions workflow triggering remains pending self-hosted runner registration.

---

## 1. Consolidated Experiment Comparison Summary

| Experiment | Prompt | Composite Accuracy | Category Accuracy | Priority Accuracy | Regression Result |
|---|---|---:|---:|---:|---|
| Approved baseline | Original (`prompt/v1.yaml`) | 32.00% | 50.00% | 52.00% | Reference |
| A | Unchanged (`prompt/v1.yaml`) | 32.00% | 50.00% | 52.00% | `PASSED` (`exit=0`, `status=unchanged`, `severity=none`, `latency_included=false`) |
| B | Degraded (`prompt/experiments/v1_degraded_bias.yaml`) | 6.00% | 28.00% | 24.00% | `FAILED` (`exit=1`, `status=regression`, `severity=critical`, `latency_included=false`, 15 newly failed cases) |

---

## 2. Shared Experiment Configuration & Provenance Identifiers

- **Model:** `gemma3:4b`
- **Model Digest (pre- and post-inference verified):** `a2af6cc3eb7fa8be8504abaf9b04e88f17a119ec3f04a3addf55f92841195f5a`
- **Golden Dataset:** [datasets/v2/github_issues.json](file:///c:/ALLMLPROJ/MAINMLPROJS/PromptOps/datasets/v2/github_issues.json) (`version: v2`, `50` cases, SHA-256 `d22f8f0ea3f04574a175a860f0672e10a42dc9e01a0462d467c1b80f02456add`)
- **Inference Parameters:** `temperature=0.0`, `max_tokens=150`, `--timeout 300`, `--warmup`, `output_schema={category: string, priority: string, summary: string}`
- **Regression Gate Flags:** `--strict --ignore-latency` (default unmodified `RegressionThresholds`: `accuracy_drop_warning=0.01`, `accuracy_drop_critical=5.0`, `f1_drop_warning=0.05`, `f1_drop_critical=0.10`, `class_f1_drop_warning=0.05`, `class_f1_drop_critical=0.10`, `newly_failed_cases_warning=1`, `newly_failed_cases_critical=3`)

---

## 3. Experiment A: Unchanged Prompt Control

- **Prompt:** [prompt/v1.yaml](file:///c:/ALLMLPROJ/MAINMLPROJS/PromptOps/prompt/v1.yaml) (`version: v1`, SHA-256 `4a11bade4192f56583cb7bd3ad4b9cefc7c63d9f37f528ffdfd6a754355e3f58`)
- **Isolated Database:** [exp_a_eval.db](file:///c:/ALLMLPROJ/MAINMLPROJS/PromptOps/reports/validation/phase7_4/exp_a_eval.db) (`run_id=1`, `50` persisted cases; DB parity verified)
- **Candidate Artifact:** [exp_a_candidate.json](file:///c:/ALLMLPROJ/MAINMLPROJS/PromptOps/reports/validation/phase7_4/exp_a_candidate.json) (`integrity_sha256: bad23d659179f2f241bc1cd55b3388b530f85221823fd3d5ef9c85e3ee23f991`)
- **Regression Outputs:** [exp_a_regression.json](file:///c:/ALLMLPROJ/MAINMLPROJS/PromptOps/reports/validation/phase7_4/exp_a_regression.json), [exp_a_regression.md](file:///c:/ALLMLPROJ/MAINMLPROJS/PromptOps/reports/validation/phase7_4/exp_a_regression.md), [exp_a_regression.html](file:///c:/ALLMLPROJ/MAINMLPROJS/PromptOps/reports/validation/phase7_4/exp_a_regression.html)
- **Warm-up:** `executed=true`, `excluded_from_metrics=true`, `latency_ms=19500.38`, `parsed_successfully=true`
- **Case Counts:** `50` total / `50` completed / `16` passed / `34` failed / `50` valid JSON outputs (`100%`)
- **Metrics vs. Baseline:**
  - Composite Accuracy: `32.00%` (`delta=0.00`)
  - Category Accuracy: `50.00%` (`delta=0.00`) | Category Macro F1: `0.4813` (`delta=0.0000`) | Category Weighted F1: `0.4740` (`delta=0.0000`)
  - Priority Accuracy: `52.00%` (`delta=0.00`) | Priority Macro F1: `0.4505` (`delta=0.0000`) | Priority Weighted F1: `0.4692`
  - Latency (retained for transparency, excluded from status/gating): `avg_latency_ms=200481.84 ms` (vs. baseline `214445.40 ms`, `-6.51%`, metric status `ignored`), wall-clock `duration_sec=406.839 s` (vs. baseline `423.738 s`)
- **Case Churn:** `0` recovered, `0` newly failed, `16` unchanged passing, `34` unchanged failing.
- **Comparison & CLI Outcome:** `confidence=strict (digest_verified=True)`, `status=unchanged`, `severity=none`, `latency_included=false`, `gate_outcome=passed`, CLI `exit_code=0`. All quality metrics (`accuracy`, `category_accuracy`, `priority_accuracy`, F1) matched the strict baseline identically (`0.00` delta), and excluded latency does not alter comparison status.

---

## 4. Experiment B: Deliberately Degraded Prompt Control

- **Prompt:** [v1_degraded_bias.yaml](file:///c:/ALLMLPROJ/MAINMLPROJS/PromptOps/prompt/experiments/v1_degraded_bias.yaml) (`version: v1-degraded-bias`, SHA-256 `5ee582c62843ca31be86fea064574ed95ee26c551febf51cf00acd775c6ce4f0`)
- **Degradation Mechanism:** Instructs the model to always return valid schema JSON while forcing `category="documentation"` and `priority="low"` regardless of issue content. Prediction counts confirmed `50/50` valid JSON parses, `50/50` `"low"` priority predictions, and `39/50` `"documentation"` category predictions.
- **Isolated Database:** [exp_b_eval.db](file:///c:/ALLMLPROJ/MAINMLPROJS/PromptOps/reports/validation/phase7_4/exp_b_eval.db) (`run_id=1`, `50` persisted cases; DB parity verified)
- **Candidate Artifact:** [exp_b_candidate.json](file:///c:/ALLMLPROJ/MAINMLPROJS/PromptOps/reports/validation/phase7_4/exp_b_candidate.json) (`integrity_sha256: d778b3d8b24c8a96df01753bd8db16be79a0c3b5d5c0b38623e46e9883fb6448`)
- **Regression Outputs:** [exp_b_regression.json](file:///c:/ALLMLPROJ/MAINMLPROJS/PromptOps/reports/validation/phase7_4/exp_b_regression.json), [exp_b_regression.md](file:///c:/ALLMLPROJ/MAINMLPROJS/PromptOps/reports/validation/phase7_4/exp_b_regression.md), [exp_b_regression.html](file:///c:/ALLMLPROJ/MAINMLPROJS/PromptOps/reports/validation/phase7_4/exp_b_regression.html)
- **Warm-up:** `executed=true`, `excluded_from_metrics=true`, `latency_ms=22236.64`, `parsed_successfully=true`
- **Case Counts:** `50` total / `50` completed / `3` passed / `47` failed / `50` valid JSON outputs (`100%`)
- **Metrics vs. Baseline:**
  - Composite Accuracy: `6.00%` (`-26.00 pp`, `CRITICAL`)
  - Category Accuracy: `28.00%` (`-22.00 pp`, `CRITICAL`) | Category Macro F1: `0.2610` (`-0.2203`, `CRITICAL`) | Category Weighted F1: `0.2622` (`-0.2118`, `CRITICAL`)
  - Priority Accuracy: `24.00%` (`-28.00 pp`, `CRITICAL`) | Priority Macro F1: `0.1290` (`-0.3215`, `CRITICAL`) | Priority Weighted F1: `0.0929`
  - Latency (retained for transparency, excluded from status/gating): `avg_latency_ms=250531.26 ms` (vs. baseline `214445.40 ms`, `+16.83%`, metric status `ignored`), wall-clock `duration_sec=483.679 s`
- **Case Churn & Class Drops:** `15` newly failed cases (`GH003`, `GH008`, `GH012`, `GH014`, `GH015`, `GH018`, `GH020`, `GH024`, `GH030`, `GH031`, `GH036`, `GH037`, `GH045`, `GH046`, `GH050`), `2` recovered (`GH034`, `GH035` whose ground truth matched the forced labels), `1` unchanged passing (`GH039`), `32` unchanged failing. Priority F1 dropped to `0.0000` for `high` and `medium`; Category F1 dropped across `documentation`, `database`, `ui`, `feature-request`, `authentication`, and `bug`.
- **Comparison & CLI Outcome:** `confidence=strict (digest_verified=True)`, `prompt_changed=True` (permitted), `status=regression`, `severity=critical`, `latency_included=false`, `gate_outcome=failed_critical`, CLI `exit_code=1`.

---

## 5. Experiment C: Compatibility Rejection Verification (Pre-Inference)

Verified in [tests/test_phase7_4_validation.py](file:///c:/ALLMLPROJ/MAINMLPROJS/PromptOps/tests/test_phase7_4_validation.py) (`test_experiment_c_all_seven_compatibility_conditions`) without model inference (`generate.await_count == 0`):

| # | Condition Tested | Expected Result | Observed Actual Result |
|---|---|---|---|
| 1 | Changed model digest | Rejected before inference | `CompatibilityError` / `ProvenanceValidationError`, `generate.await_count == 0` |
| 2 | Changed dataset SHA-256 | Rejected before inference | `CompatibilityError` (`Dataset SHA-256 mismatch before inference`) |
| 3 | Missing model digest | Rejected before inference | `CompatibilityError` / `ProvenanceValidationError`, `generate.await_count == 0` |
| 4 | Incompatible `temperature` (`0.7` vs `0.0`) | Rejected before inference | `CompatibilityError` (`Temperature mismatch`), CLI preflight `exit_code=2` |
| 5 | Incompatible `max_tokens` (`256` vs `150`) | Rejected before inference | `CompatibilityError` (`Max tokens mismatch`) |
| 6 | Incompatible `output_schema` | Rejected before inference | `CompatibilityError` (`Output schema mismatch`) |
| 7 | Changed prompt hash (all else matching) | Permitted cleanly | `prompt_changed=True`, `verify_preflight_compatibility` & strict `verify_baseline_compatibility` pass |

---

## 6. Experiment D: Baseline Protection & Database Immutability

- **Strict Baseline Preserved:** [gemma3_4b_prompt_v1_strict.json](file:///c:/ALLMLPROJ/MAINMLPROJS/PromptOps/baselines/v2/gemma3_4b_prompt_v1_strict.json) verified before and after all experiments with unchanged `Integrity SHA256: 6f851383e7dee112403ee237cc26c54b1da1e2fe05c354bd6f2c919bdbe935d1`.
- **Legacy Baseline Preserved:** [gemma3_4b_prompt_v1.json](file:///c:/ALLMLPROJ/MAINMLPROJS/PromptOps/baselines/v2/gemma3_4b_prompt_v1.json) verified unchanged (`Integrity SHA256: 60eb023d06db742936a7ae4bf9f808d1aea67f187b20f58ca08496888f72dc2a`).
- **Original Prompt & Workflow Default Protected:** [prompt/v1.yaml](file:///c:/ALLMLPROJ/MAINMLPROJS/PromptOps/prompt/v1.yaml) preserves SHA-256 `4a11bade4192f56583cb7bd3ad4b9cefc7c63d9f37f528ffdfd6a754355e3f58`; [.github/workflows/prompt-regression.yml](file:///c:/ALLMLPROJ/MAINMLPROJS/PromptOps/.github/workflows/prompt-regression.yml) defaults `prompt_path` to `prompt/v1.yaml`. Zero candidate artifacts were promoted.
- **Historical Databases Untouched:**
  - `data/evaluation.db`: `5` runs, `25` cases.
  - `data/validation.db`: `18` runs (`run_id` 1..18), `495` cases.
  - `data/validation_phase7.db`: `1` run, `50` cases.
