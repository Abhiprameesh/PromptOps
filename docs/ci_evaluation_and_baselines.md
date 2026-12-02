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

---

## 7. Phase 7.3 GitHub Actions CI/CD Integration

PromptOps separates **offline validation on every PR** from **real-model Ollama evaluation on trusted self-hosted runners** so contributor pull requests receive fast feedback without exposing local infrastructure or secrets.

### Two-Workflow Architecture

| Workflow | File | Runner | Triggers | Purpose |
| :--- | :--- | :--- | :--- | :--- |
| **Workflow A: PR Validation & Offline Checks** | [pr-validation.yml](file:///c:/ALLMLPROJ/MAINMLPROJS/PromptOps/.github/workflows/pr-validation.yml) | `ubuntu-latest` (GitHub-hosted) | `pull_request` (`main`), `push` (`main`), `workflow_dispatch` | Prompt YAML & V2 dataset validation, strict & legacy baseline integrity checks, full offline `unittest` suite, and static workflow validation. Zero Ollama dependency. |
| **Workflow B: Prompt Regression Gate (Self-Hosted Ollama)** | [prompt-regression.yml](file:///c:/ALLMLPROJ/MAINMLPROJS/PromptOps/.github/workflows/prompt-regression.yml) | `self-hosted` | `push` (`main` on prompt/dataset/eval/baseline paths), `workflow_dispatch` | Pre-flight validation, Ollama health & digest verification, isolated 50-case `gemma3:4b` evaluation with warm-up, strict regression gate (without `--allow-missing-digest`), `$GITHUB_STEP_SUMMARY`, and 30-day artifact upload. |

### Security Model & Fork PR Isolation

- **No untrusted PR execution on `self-hosted`:** [prompt-regression.yml](file:///c:/ALLMLPROJ/MAINMLPROJS/PromptOps/.github/workflows/prompt-regression.yml) intentionally omits `pull_request` and `pull_request_target` triggers and carries an explicit job-level `if:` guard (`github.event_name == 'workflow_dispatch' || (github.event_name == 'push' && github.ref == 'refs/heads/main')`). External fork PRs only run Workflow A on ephemeral `ubuntu-latest` VMs.
- **Least-privilege permissions:** Both workflows declare `permissions: { contents: read }`. Neither workflow uses repository write tokens, secrets in untrusted contexts, or auto-commits.
- **Mandatory strictness (no bypass toggle):** Workflow B has **no** strictness override input. Every regression gate run enforces baseline integrity, `strict_reproducible` provenance, non-empty matching `model_digest`, matching `dataset.sha256`, compatible inference settings, and `--strict` quality gating without `--allow-missing-digest`.
- **Prompt path confinement & consistency:** Workflow dispatch inputs (`prompt_path`) and `timeout_sec` pass solely via environment variables (`env:`), never raw `${{ inputs.* }}` interpolation into shell commands. [ci_workflow_checks.py](file:///c:/ALLMLPROJ/MAINMLPROJS/PromptOps/scripts/ci_workflow_checks.py) enforces POSIX relative paths strictly inside `prompt/` (`.yaml`/`.yml`, rejecting empty/whitespace strings, absolute paths, drive letters, backslashes, `..` traversal, and symlinks) with **no silent fallback** to another prompt. The identical validated prompt path flows from pre-flight validation into `scripts/validate_prompts.py`, `scripts/run_evaluation_ci.py`, and post-evaluation parity verification.
- **Pre- and post-inference digest & dataset checks:** Pre-flight reads `model_digest`, `dataset.sha256`, `model`, `temperature`, `max_tokens`, and `output_schema` dynamically from [gemma3_4b_prompt_v1_strict.json](file:///c:/ALLMLPROJ/MAINMLPROJS/PromptOps/baselines/v2/gemma3_4b_prompt_v1_strict.json) (not hardcoded in YAML) and verifies exact live Ollama `gemma3:4b` digest parity **before** warm-up/inference and **after** inference (`--expected-model-digest`, `--require-digest`, plus `post-verify`).
- **No auto-promotion:** CI never modifies or promotes files under `baselines/`.

### Concurrency Protection

Workflow B enforces:
```yaml
concurrency:
  group: promptops-ollama-self-hosted
  cancel-in-progress: false
```
This serializes real Ollama benchmark jobs so a single local GPU/CPU Ollama server is never oversubscribed across parallel workflow triggers and an active evaluation is never canceled mid-run.

### Self-Hosted Runner Setup & Environment Requirements

> [!NOTE]
> Live GitHub Actions execution requires registering an online `self-hosted` runner connected to GitHub; never register tokens or run external fork PRs on the self-hosted runner.

1. **Workflow Runner Labels & OS Compatibility Check:**
   - [pr-validation.yml](file:///c:/ALLMLPROJ/MAINMLPROJS/PromptOps/.github/workflows/pr-validation.yml) targets `runs-on: ubuntu-latest` (GitHub-hosted only).
   - [prompt-regression.yml](file:///c:/ALLMLPROJ/MAINMLPROJS/PromptOps/.github/workflows/prompt-regression.yml) targets `runs-on: self-hosted` (relying solely on the built-in `self-hosted` label, with no OS constraint label).
   - Both **Linux** (`ubuntu` / Debian) and **Windows** (`Windows 11` / Server) hosts are compatible **provided Git for Windows (`bash.exe`) is available on the system `PATH` on Windows**, because evaluation and summary steps specify `shell: bash`.

2. **Repository Runner Registration:**
   - In GitHub: **Repository Settings -> Actions -> Runners -> New self-hosted runner**, select your host OS/architecture (`Windows x64` or `Linux x64`), extract the official `actions-runner` archive into a non-privileged local folder (e.g., `C:\actions-runner` or `~/actions-runner`), and configure with the ephemeral registration token from the GitHub UI (accept default `self-hosted` label; optionally add a secondary label if dedicating multiple machines later).

3. **Python 3.12, Virtual Environment & Dependencies:**
   - Workflow steps configure `actions/setup-python@v5` with `python-version: "3.12"` and `pip install -r requirements.txt`.
   - Ensure Python `3.12` is installed locally (either in the runner's `AGENT_TOOLSDIRECTORY` or system `PATH`), verify clean dependency installation (`python -m pip install -r requirements.txt`), and optionally verify locally in a project `.venv`:
     ```powershell
     py -3.12 -m venv .venv
     .\.venv\Scripts\python -m pip install -r requirements.txt
     ```

4. **Ollama Installation, Startup & Model Digest Verification:**
   - Install Ollama (`ollama` CLI / desktop daemon) on the runner host and ensure `ollama serve` starts automatically for the OS service account running the GitHub Actions runner.
   - Pull `gemma3:4b` (`ollama pull gemma3:4b`) and verify its live digest matches [gemma3_4b_prompt_v1_strict.json](file:///c:/ALLMLPROJ/MAINMLPROJS/PromptOps/baselines/v2/gemma3_4b_prompt_v1_strict.json) (`a2af6cc3eb7fa8be8504abaf9b04e88f17a119ec3f04a3addf55f92841195f5a`):
     ```powershell
     $env:PYTHONPATH="."; .\.venv\Scripts\python scripts/ci_workflow_checks.py check-ollama-digest `
       --model gemma3:4b `
       --expected-digest a2af6cc3eb7fa8be8504abaf9b04e88f17a119ec3f04a3addf55f92841195f5a
     ```

5. **Environment Variables & Repository Configuration:**
   - Default workflow environment: `OLLAMA_HOST` falls back to `http://localhost:11434`, `PYTHONPATH="."`, `PYTHONUNBUFFERED="1"`.
   - If Ollama listens on a non-default URL/port, add a repository Actions Variable `OLLAMA_HOST` under **Settings -> Secrets and variables -> Actions -> Variables**.

6. **Service Startup, Restart & Online Verification:**
   - **Windows:** Configure the runner service during setup (`.\config.cmd ... --runasservice`) or start manually via `.\run.cmd`. Ensure Ollama runs in a session/service reachable on `http://localhost:11434` by the runner service account (`NetworkService` or dedicated user). Restart both services after driver/CUDA/Windows updates.
   - **Linux:** Install and start as a systemd service (`sudo ./svc.sh install && sudo ./svc.sh start`, status via `sudo ./svc.sh status`, restart via `sudo ./svc.sh restart`).
   - **Verify online status:** Confirm the runner appears green as **Idle** under **Repository Settings -> Actions -> Runners** before dispatching `prompt-regression.yml`.

7. **Safe Runner Removal & Re-Registration:**
   - Stop the runner service first (`sudo ./svc.sh stop` / `sudo ./svc.sh uninstall` on Linux, or stop/uninstall Windows runner service).
   - Generate a fresh **Remove runner** token under **Repository Settings -> Actions -> Runners -> ... -> Remove** and run `./config.sh remove --token <REMOVE_TOKEN>` (or `.\config.cmd remove --token <REMOVE_TOKEN>` on Windows) before re-registering or retiring the host.

### Triggering Manual Regression Runs (`workflow_dispatch`)

From the GitHub **Actions** tab -> **Prompt Regression Gate (Self-Hosted Ollama)** -> **Run workflow**:

- `prompt_path` (default: `prompt/v1.yaml`): Candidate POSIX YAML path strictly inside `prompt/` to evaluate against `datasets/v2/github_issues.json` (empty/invalid paths fail with exit `2` without fallback).
- `timeout_sec` (default: `300`): Per-request HTTP timeout (`(0, 3600]`) passed to `run_evaluation_ci.py` (50 concurrent queued `gemma3:4b` requests can exceed 120s).
- Strict compatibility and `--strict` regression gating are mandatory and cannot be disabled through workflow inputs.

### Interpreting Outcomes, Exit Codes, Latency & Artifacts

- **Exit `0` (`PASSED`):** Pre-flight, pre/post digest verification, full 50-case evaluation, strict provenance & digest compatibility (`comparison_confidence=strict`), and regression gate (`--strict`) all passed.
- **Exit `1` (`REGRESSION_DETECTED`):** Complete evaluation and post-verification ran cleanly, and `scripts/check_regression.py` flagged a `CRITICAL` or `WARNING` degradation. Only `check_regression.py` failing with exit `1` produces workflow exit `1`. Inspect `regression_summary.md` and `regression_report.html` before fixing the prompt or superseding the baseline.
- **Exit `2` (`INFRASTRUCTURE_OR_COMPATIBILITY_ERROR` / `INFRASTRUCTURE_OR_EVALUATION_ERROR`):** Invalid prompt path, missing or mismatched dataset SHA-256, Ollama unreachable, missing `gemma3:4b` model or digest, pre/post-inference `model_digest` mismatch, incomplete evaluation (`< 50` cases), tampered artifact, or regression gate configuration/compatibility error. Pre-gate evaluation failures never mask themselves as exit `1` regressions.
- **Local static verification vs. live GitHub Actions execution:** Local unit tests (`tests/test_github_workflows_v2.py`) and CLI dry-runs verify YAML schema, triggers, input containment, pre/post digest logic with mocked clients, exit-code mapping, and artifact compatibility offline; end-to-end live workflow execution happens only after pushing to GitHub with an online `self-hosted` runner serving Ollama.
- **Latency behavior:** Workflow B prints both wall-clock `duration_sec` and request-cycle `avg_latency_ms` in `$GITHUB_STEP_SUMMARY`, and passes `--ignore-latency` to `check_regression.py` so noisy shared-host timings do not create false-positive quality failures.
- **Artifact download (`retention-days: 30`):** Each Workflow B run uploads `prompt-regression-reports-<run_id>` containing `candidate_run.json`, `regression_result.json`, `regression_summary.md`, `regression_report.html`, and the isolated run SQLite file `tmp/ci_eval_<run_id>.db`. Production databases (`data/evaluation.db`, `data/validation.db`, `data/validation_phase7.db`) are never modified.

### Manually Promoting a New Approved Baseline

If an intentional prompt update improves performance and clears review:
1. Download `candidate_run.json` from the Workflow B artifact bundle (`prompt-regression-reports-<run_id>`).
2. Promote it locally with explicit attribution:
   ```powershell
   $env:PYTHONPATH="."; .\.venv\Scripts\python scripts/manage_baseline.py promote-artifact `
     --candidate path\to\candidate_run.json `
     --baseline-id v2_gemma3_4b_prompt_v2_strict `
     --approved-by "<reviewer>" `
     --notes "Approved prompt v2 baseline after CI regression review" `
     --out baselines/v2/gemma3_4b_prompt_v1_strict.json
   ```
3. Verify offline integrity (`scripts/manage_baseline.py verify`) and open a PR for code review.

### Troubleshooting

| Symptom | Likely Cause | Resolution |
| :--- | :--- | :--- |
| Workflow B stuck in *Queued* | No online `self-hosted` runner, or previous Ollama job still running (`cancel-in-progress: false`). | Check runner service status under Repo Settings -> Actions -> Runners, or wait for active evaluation to finish. |
| Ollama health check exits `2` | Ollama daemon stopped or `OLLAMA_HOST` points to wrong port/host. | Start `ollama serve` on the runner host and verify `curl $OLLAMA_HOST/api/tags`. |
| Gate exits `2`: `Model digest mismatch` | `gemma3:4b` tag on runner was re-pulled to a newer quantization/build than the strict baseline. | Restore the pinned Ollama digest or capture and peer-review a new `strict_reproducible` baseline for the updated digest. |
| `run_evaluation_ci.py` exits `2` on timeout | Runner CPU/GPU contention caused requests under `Semaphore(5)` to exceed `--timeout`. | Dispatch Workflow B with higher `timeout_sec` (e.g. `420`) and confirm no other heavy GPU workload runs on the host. |
| Workflow A fails YAML or strict check | Invalid workflow YAML syntax, modified baseline without recomputing `integrity_sha256`, or modified prompt breaking placeholders. | Re-run `python -m unittest discover -s tests -p "test_*.py"` and `scripts/validate_prompts.py` locally before pushing. |
