# PromptOps CI Evaluation, Provenance & Baseline Management Guide

This document specifies the Phase 7.2 artifact schemas, CLI interfaces, compatibility guardrails, latency instrumentation boundaries, and baseline approval workflow for reproducible prompt regression testing.

---

## 1. Evaluation & Baseline Artifact Schema (`schema_version: "1.0"`)

PromptOps CI evaluations produce self-contained, integrity-hashed JSON artifacts managed by [app/evaluation/provenance.py](file:///c:/ALLMLPROJ/MAINMLPROJS/PromptOps/app/evaluation/provenance.py). SQLite (`data/evaluation.db` or `--db-path`) retains its existing V2 schema unchanged.

### Top-Level Structure

| Field | Type | Description |
| :--- | :--- | :--- |
| `schema_version` | `string` | Currently `"1.0"`. |
| `artifact_type` | `"evaluation" \| "baseline"` | Distinguishes a candidate evaluation from an approved Git-tracked baseline. |
| `provenance` | `EvaluationProvenance` | Run ID, status (`completed`/`incomplete`/`failed`), timestamps, duration, prompt path/version/SHA-256, dataset path/version/SHA-256/expected count, inference config (`model`, `model_digest`, `temperature`, `max_tokens`, `output_schema`, `timeout_sec`), warm-up isolation flag, and host environment (`python_version`, `os_platform`, `inference_backend`, `backend_version`). |
| `summary` | `EvaluationSummary` | V2 aggregate metrics (`total_cases`, `passed_cases`, `failed_cases`, `accuracy`, `category_accuracy`, `priority_accuracy`, `composite_accuracy`, `avg_latency_ms`, `category_metrics`, `priority_metrics`, `difficulty_breakdown`, `tag_breakdown`). |
| `case_results` | `List[CaseResult]` | Complete per-case predictions, expected values, field pass flags, raw LLM responses, errors, and latencies. |
| `approval` | `ApprovalMetadata \| null` | Required when `artifact_type == "baseline"`. Records `baseline_id`, `approved_at`, `approved_by`, `source_db`, `source_run_id`, and `notes`. |
| `integrity_sha256` | `string` | Canonical SHA-256 digest computed over all fields except `integrity_sha256` to detect truncation or tampering. |

---

## 2. Latency Instrumentation Boundary

`EvaluationRunner.evaluate()` ([app/evaluation/runner.py](file:///c:/ALLMLPROJ/MAINMLPROJS/PromptOps/app/evaluation/runner.py)) creates all case tasks concurrently under `asyncio.Semaphore(5)` and records `time.perf_counter()` **before** acquiring the semaphore.

- **Case `latency_ms` / `summary.avg_latency_ms`:** Total request-cycle latency including `asyncio.Semaphore(5)` queue wait time + Ollama scheduling/inference.
- **`provenance.duration_sec`:** End-to-end wall-clock duration for the full evaluation batch.
- **Warm-up:** When `--warmup` is passed to `scripts/run_evaluation_ci.py`, one warm-up request runs prior to timing `duration_sec` and is strictly excluded from `summary` and `case_results`.
- **CI Regression Gating Note:** Because shared or resource-constrained hosts introduce variance into request-cycle latency, use `--ignore-latency` (or explicit `--latency-warning-pct` / `--latency-critical-pct` thresholds) in `scripts/check_regression.py` when gating purely on prompt quality.

---

## 3. Compatibility Guardrails

Before comparing a candidate JSON artifact against an approved baseline JSON artifact, `verify_baseline_compatibility()` enforces:

1. **Completeness:** Both artifacts must have `status == "completed"` and `completed_cases == expected_cases == len(case_results) > 0`.
2. **Model Identity:** `baseline.model == candidate.model`.
3. **Strict Model Digest & Provenance Check:** By default (`allow_missing_digest=False`), both artifacts must have `provenance_status == "strict_reproducible"` and matching non-empty `model_digest` values. Missing digests are **never** silently accepted as a match.
4. **Explicit Lower-Confidence Fallback (`--allow-missing-digest`):** When comparing against a legacy partial-provenance baseline (such as Run #10, where `model_digest` was not historically recorded), `--allow-missing-digest` allows model-name-only comparison and explicitly labels `comparison_confidence: "low_model_name_only"` with a provenance warning.
5. **Dataset Integrity:** `baseline.dataset.sha256 == candidate.dataset.sha256` and identical case ID sets.
6. **Inference Parameters:** Identical `temperature`, `max_tokens`, and `output_schema`.
7. **Prompt Hash Variance Permitted:** `prompt.sha256` is expected to differ when testing a modified prompt and does **not** trigger a compatibility error.

Note: `integrity_sha256` verifies that the JSON artifact bytes have not changed since file generation; it does **not** prove historical provenance (`provenance.provenance_status` and `provenance.field_evidence` track historical evidence separately).

Incompatible artifacts fail immediately with **exit code `2`** (`CONFIGURATION ERROR`).

---

## 4. Regression Gate Exit Codes (`scripts/check_regression.py`)

| Exit Code | Meaning | Trigger Condition |
| :---: | :--- | :--- |
| **`0`** | Pass | `severity` is `"none"`, or `"warning"` without `--strict`. |
| **`1`** | Regression Failure | `severity == "critical"`, or `severity == "warning"` with `--strict`. |
| **`2`** | Configuration / Infra Error | Invalid thresholds, missing/corrupt artifact, failed integrity digest, incomplete run, incompatible model/dataset/config, or missing DB run. |

---

## 5. Baseline Approval Policy

1. **Single Complete Run Rule:** A baseline must represent **one complete evaluated run** over the entire target dataset (e.g., Run #10 with 50 cases in `baselines/v2/gemma3_4b_prompt_v1.json`). Never concatenate multiple repetitions into a pseudo-dataset.
2. **Pre-Export Verification:** Exporting from SQLite (`scripts/manage_baseline.py export-from-db`) verifies run completeness, case ID parity with the dataset, model identity, and prompt version, and computes exact prompt/dataset SHA-256 hashes plus `integrity_sha256`.
3. **Verification:** Every baseline committed to Git can be audited offline using `scripts/manage_baseline.py verify`.

---

## 6. CLI Usage & Complete Example Commands

### 1. Validate a prompt and golden dataset
```powershell
$env:PYTHONPATH="."; .\.venv\Scripts\python scripts/validate_prompts.py `
  --prompt prompt/v1.yaml `
  --dataset datasets/v2/github_issues.json
```

### 2. Run a candidate CI evaluation (isolated from `data/evaluation.db`)
```powershell
$env:PYTHONPATH="."; .\.venv\Scripts\python scripts/run_evaluation_ci.py `
  --prompt prompt/v2.yaml `
  --dataset datasets/v2/github_issues.json `
  --model gemma3:4b `
  --db-path tmp/ci_eval.db `
  --json-out reports/ci/candidate_run.json `
  --warmup `
  --timeout 120
```

### 3. Export or verify an approved baseline
```powershell
# Export from verified DB run + historical manifest (marks legacy partial provenance honestly)
$env:PYTHONPATH="."; .\.venv\Scripts\python scripts/manage_baseline.py export-from-db `
  --db-path data/validation.db `
  --run-id 10 `
  --prompt prompt/v1.yaml `
  --dataset datasets/v2/github_issues.json `
  --model gemma3:4b `
  --manifest-path reports/benchmarks/v2/benchmark_manifest.json `
  --baseline-id v2_gemma3_4b_prompt_v1_run10 `
  --approved-by "abhinand" `
  --out baselines/v2/gemma3_4b_prompt_v1.json

# Or promote a fresh Phase 7.2 CI evaluation JSON (includes recorded model_digest -> strict_reproducible)
$env:PYTHONPATH="."; .\.venv\Scripts\python scripts/manage_baseline.py promote-artifact `
  --candidate reports/ci/baseline_candidate.json `
  --baseline-id v2_gemma3_4b_prompt_v1_strict `
  --approved-by "abhinand" `
  --out baselines/v2/gemma3_4b_prompt_v1_strict.json

# Verify baseline schema & SHA-256 integrity
$env:PYTHONPATH="."; .\.venv\Scripts\python scripts/manage_baseline.py verify `
  --baseline baselines/v2/gemma3_4b_prompt_v1.json
```

### 4. Compare a candidate evaluation against an approved baseline
```powershell
# Strict comparison (requires strict_reproducible baseline + matching model_digest)
$env:PYTHONPATH="."; .\.venv\Scripts\python scripts/check_regression.py `
  --baseline-file baselines/v2/gemma3_4b_prompt_v1_strict.json `
  --candidate-file reports/ci/candidate_run.json `
  --ignore-latency `
  --json-out reports/ci/regression_result.json `
  --markdown-out reports/ci/regression_summary.md `
  --html-out reports/ci/regression_report.html

# Legacy lower-confidence comparison (explicit --allow-missing-digest when baseline lacks model_digest)
$env:PYTHONPATH="."; .\.venv\Scripts\python scripts/check_regression.py `
  --baseline-file baselines/v2/gemma3_4b_prompt_v1.json `
  --candidate-file reports/ci/candidate_run.json `
  --allow-missing-digest `
  --ignore-latency
```

### 5. Handling an incompatible model or dataset comparison (Exits with code 2)
```powershell
$env:PYTHONPATH="."; .\.venv\Scripts\python scripts/check_regression.py `
  --baseline-file baselines/v2/gemma3_4b_prompt_v1.json `
  --candidate-file reports/ci/mistral_candidate_run.json `
  --json-out reports/ci/regression_error.json
# Prints CONFIGURATION ERROR (Model mismatch: baseline='gemma3:4b' vs candidate='mistral:latest') and exits with code 2.
```
