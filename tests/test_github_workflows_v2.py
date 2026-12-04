import asyncio
import json
import os
import subprocess
import sys
import shutil
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict
from unittest.mock import AsyncMock, MagicMock

import yaml

from app.core.config import load_prompt_config
from app.evaluation.loader import load_dataset
from app.evaluation.provenance import (
    CompatibilityError,
    ProvenanceValidationError,
    build_evaluation_artifact,
    compute_file_sha256,
    load_and_validate_artifact,
    save_artifact,
    verify_baseline_compatibility,
)
from app.evaluation.results import CaseResult, EvaluationResult
from app.llm.client import OllamaClient
from scripts.ci_workflow_checks import (
    render_github_step_summary,
    resolve_workflow_exit_code,
    validate_prompt_path_within_dir,
    verify_ollama_live_digest,
    verify_post_eval_candidate,
    verify_preflight_compatibility,
)
from scripts.run_evaluation_ci import execute_ci_evaluation

PR_WORKFLOW_PATH = Path(".github/workflows/pr-validation.yml")
REGRESSION_WORKFLOW_PATH = Path(".github/workflows/prompt-regression.yml")
STRICT_BASELINE_PATH = Path("baselines/v2/gemma3_4b_prompt_v1_strict.json")
V2_DATASET_PATH = Path("datasets/v2/github_issues.json")
V1_PROMPT_PATH = Path("prompt/v1.yaml")


def _load_workflow(path: Path) -> Dict[str, Any]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert isinstance(raw, dict)
    return raw


def _get_on_section(workflow: Dict[str, Any]) -> Dict[str, Any]:
    # PyYAML (YAML 1.1) parses unquoted `on:` as boolean True.
    on_block = workflow.get("on") if "on" in workflow else workflow.get(True)
    assert isinstance(on_block, dict)
    return on_block


class TestGitHubWorkflowsAndSecurityHardening(unittest.TestCase):
    """Verification of Phase 7.3 & 7.3.1 CI workflow security, digest, path, and exit-code hardening."""

    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_pr_validation_workflow_structure_and_offline_guarantees(self):
        self.assertTrue(PR_WORKFLOW_PATH.is_file(), f"Missing {PR_WORKFLOW_PATH}")
        wf = _load_workflow(PR_WORKFLOW_PATH)
        on_cfg = _get_on_section(wf)

        self.assertIn("pull_request", on_cfg)
        self.assertIn("main", on_cfg["pull_request"]["branches"])
        self.assertIn("push", on_cfg)
        self.assertIn("main", on_cfg["push"]["branches"])
        self.assertIn("workflow_dispatch", on_cfg)
        self.assertEqual(wf.get("permissions"), {"contents": "read"})

        jobs = wf.get("jobs", {})
        self.assertEqual(len(jobs), 1)
        job = next(iter(jobs.values()))
        self.assertEqual(job["runs-on"], "ubuntu-latest")

        full_text = PR_WORKFLOW_PATH.read_text(encoding="utf-8")
        self.assertNotIn("self-hosted", full_text)
        self.assertNotIn("run_evaluation_ci.py", full_text)
        self.assertNotIn("secrets.", full_text)
        self.assertNotIn("promote-artifact", full_text)

        run_cmds = "\n".join(str(s.get("run", "")) for s in job["steps"] if "run" in s)
        self.assertIn("scripts/validate_prompts.py", run_cmds)
        self.assertIn("scripts/manage_baseline.py verify", run_cmds)
        self.assertIn("baselines/v2/gemma3_4b_prompt_v1_strict.json", run_cmds)
        self.assertIn("unittest discover -s tests", run_cmds)
        self.assertNotIn("${{ inputs.", run_cmds)

    def test_strict_override_removed_and_workflow_security_hardened(self):
        self.assertTrue(REGRESSION_WORKFLOW_PATH.is_file(), f"Missing {REGRESSION_WORKFLOW_PATH}")
        wf = _load_workflow(REGRESSION_WORKFLOW_PATH)
        on_cfg = _get_on_section(wf)

        # 1. Strictness override must be completely removed from inputs and env
        dispatch_inputs = on_cfg["workflow_dispatch"]["inputs"]
        self.assertNotIn("strict", dispatch_inputs)
        self.assertIn("prompt_path", dispatch_inputs)
        self.assertEqual(dispatch_inputs["prompt_path"]["default"], "prompt/v1.yaml")

        # 10. Fork PRs & pull_request_target cannot trigger self-hosted evaluation
        self.assertNotIn("pull_request", on_cfg)
        self.assertNotIn("pull_request_target", on_cfg)
        self.assertIn("push", on_cfg)
        self.assertIn("main", on_cfg["push"]["branches"])

        # Least-privilege permissions & safe concurrency
        self.assertEqual(wf.get("permissions"), {"contents": "read"})
        concurrency = wf.get("concurrency", {})
        self.assertTrue(concurrency.get("group"))
        self.assertIs(concurrency.get("cancel-in-progress"), False)

        job = wf["jobs"]["prompt-regression"]
        self.assertEqual(job["runs-on"], "self-hosted")
        self.assertNotIn("pull_request", str(job.get("if", "")))
        self.assertIn("github.event_name == 'workflow_dispatch'", str(job.get("if", "")))

        env = job.get("env", {})
        self.assertNotIn("INPUT_STRICT", env)
        self.assertEqual(env.get("BASELINE_PATH"), "baselines/v2/gemma3_4b_prompt_v1_strict.json")
        self.assertEqual(env.get("DATASET_PATH"), "datasets/v2/github_issues.json")
        self.assertEqual(env.get("MODEL_NAME"), "gemma3:4b")
        self.assertTrue(str(env.get("EVAL_DB_PATH", "")).startswith("tmp/ci_eval_"))

        raw_text = REGRESSION_WORKFLOW_PATH.read_text(encoding="utf-8")
        # Never allow-missing-digest, never auto-promote, never touch prod DBs, never hardcode digest
        self.assertNotIn("--allow-missing-digest", raw_text)
        self.assertNotIn("INPUT_STRICT", raw_text)
        self.assertNotIn("promote-artifact", raw_text)
        self.assertNotIn("git push", raw_text)
        self.assertNotIn("git commit", raw_text)
        self.assertNotIn("data/evaluation.db", raw_text)
        self.assertNotIn("data/validation.db", raw_text)
        self.assertNotIn("data/validation_phase7.db", raw_text)
        self.assertNotIn("a2af6cc3eb7fa8be8504abaf9b04e88f17a119ec3f04a3addf55f92841195f5a", raw_text)

        # User-controlled inputs must not be directly interpolated inside run scripts
        for step in job["steps"]:
            if "run" in step:
                run_body = str(step["run"])
                self.assertNotIn("${{ inputs.", run_body)
                self.assertNotIn("${{ github.event.", run_body)

        # Required verification & strict gating commands present
        self.assertIn("scripts/ci_workflow_checks.py preflight", raw_text)
        self.assertIn("scripts/ci_workflow_checks.py check-ollama-digest", raw_text)
        self.assertIn("scripts/run_evaluation_ci.py", raw_text)
        self.assertIn("--expected-model-digest \"$BASELINE_DIGEST\"", raw_text)
        self.assertIn("--require-digest", raw_text)
        self.assertIn("scripts/ci_workflow_checks.py post-verify", raw_text)
        self.assertIn("scripts/check_regression.py", raw_text)
        self.assertIn("--strict", raw_text)
        self.assertIn("--ignore-latency", raw_text)
        self.assertIn('scripts/validate_prompts.py \\\n            --prompt "$VALIDATED_PROMPT"', raw_text)
        self.assertIn('scripts/run_evaluation_ci.py \\\n            --prompt "$VALIDATED_PROMPT"', raw_text)

        upload_steps = [
            s for s in job["steps"] if str(s.get("uses", "")).startswith("actions/upload-artifact@")
        ]
        self.assertEqual(len(upload_steps), 1)
        self.assertEqual(upload_steps[0].get("if"), "always()")
        self.assertEqual(upload_steps[0]["with"].get("retention-days"), 30)

    def test_diagnostic_helpers_work_without_project_dependencies(self):
        code = r"""
import builtins
original_import = builtins.__import__
def blocked(name, *args, **kwargs):
    if name == "app" or name.startswith("app.") or name == "ollama":
        raise AssertionError("project dependency imported: " + name)
    return original_import(name, *args, **kwargs)
builtins.__import__ = blocked
from scripts.ci_workflow_checks import render_github_step_summary, resolve_workflow_exit_code
resolution = resolve_workflow_exit_code(False, False, None, False, None)
assert resolution["exit_code"] == 2
assert "INFRASTRUCTURE_OR_COMPATIBILITY_ERROR" in render_github_step_summary(resolution)
"""
        env = dict(os.environ)
        env["PYTHONPATH"] = str(Path.cwd())
        result = subprocess.run(
            [sys.executable, "-S", "-c", code],
            cwd=Path.cwd(), env=env, capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_exit_code_resolution_without_project_dependencies(self):
        code = r"""
import builtins
original_import = builtins.__import__
def blocked(name, *args, **kwargs):
    if name == "app" or name.startswith("app.") or name == "ollama":
        raise AssertionError("project dependency imported: " + name)
    return original_import(name, *args, **kwargs)
builtins.__import__ = blocked
from scripts.ci_workflow_checks import resolve_workflow_exit_code
assert resolve_workflow_exit_code(False, False, None, False, None)["exit_code"] == 2
assert resolve_workflow_exit_code(True, True, 0, True, 0)["exit_code"] == 0
assert resolve_workflow_exit_code(True, True, 0, True, 1)["exit_code"] == 1
assert resolve_workflow_exit_code(True, True, 1, False, None)["exit_code"] == 2
"""
        env = dict(os.environ)
        env["PYTHONPATH"] = str(Path.cwd())
        result = subprocess.run(
            [sys.executable, "-S", "-c", code],
            cwd=Path.cwd(), env=env, capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_self_hosted_workflow_uses_explicit_ci_venv_interpreter(self):
        workflow = _load_workflow(REGRESSION_WORKFLOW_PATH)
        job = workflow["jobs"]["prompt-regression"]
        self.assertEqual(job["env"]["CI_PYTHON"], "./.ci_venv/Scripts/python.exe")
        raw_text = REGRESSION_WORKFLOW_PATH.read_text(encoding="utf-8")
        self.assertNotIn("py -3.12", raw_text)
        self.assertNotIn("python scripts/", raw_text)
        self.assertNotIn("python - <<", raw_text)
        self.assertGreaterEqual(raw_text.count('"$CI_PYTHON"'), 7)
        self.assertNotRegex(raw_text, r"(?m)^\s*(?:python(?:\.exe)?|py)(?:\s|$)")
        self.assertIn("exit 2", raw_text)
        for step in job["steps"]:
            if step.get("if") == "always()" and "ci_workflow_diagnostics.ps1" in step.get("run", ""):
                self.assertEqual(step.get("shell"), "powershell")
        self.assertIn("$env:LOCALAPPDATA", raw_text)
        self.assertIn("--version", raw_text)
        self.assertIn("GITHUB_PATH", raw_text)
        self.assertIn("Remove-Item -LiteralPath $venvPath", raw_text)
        self.assertIn("CI_VENV_CLEANED=true", raw_text)

    def test_diagnostic_selector_has_no_bare_python_or_py_fallback(self):
        diagnostic_path = Path("scripts/ci_workflow_diagnostics.ps1")
        content = diagnostic_path.read_text(encoding="utf-8")
        self.assertLess(content.index("$venvPython"), content.index("$bootstrapPython"))
        self.assertIn('BOOTSTRAP_PYTHON_VERIFIED -eq "true"', content)
        self.assertIn('CI_VENV_CLEANED -eq "true"', content)
        self.assertIn("--version", content)
        self.assertNotIn("py -", content)
        self.assertNotRegex(content, r"(?m)^\s*python(?:\.exe)?\s")
        self.assertIn("Write-NativeInfrastructureSummary", content)

    def test_both_workflows_parse_as_yaml(self):
        for path in (PR_WORKFLOW_PATH, REGRESSION_WORKFLOW_PATH):
            with self.subTest(path=path):
                self.assertIsInstance(_load_workflow(path), dict)

    def test_invalid_prompt_paths_rejected_without_fallback(self):
        repo_root = self.temp_dir / "repo"
        (repo_root / "prompt").mkdir(parents=True)
        (repo_root / "prompt" / "v1.yaml").write_text("version: v1\n", encoding="utf-8")
        (repo_root / "prompt" / "nested").mkdir()
        (repo_root / "prompt" / "nested" / "v2.yml").write_text("version: v2\n", encoding="utf-8")
        (repo_root / "outside.yaml").write_text("version: bad\n", encoding="utf-8")

        self.assertEqual(
            validate_prompt_path_within_dir("prompt/v1.yaml", repo_root=repo_root),
            "prompt/v1.yaml",
        )
        self.assertEqual(
            validate_prompt_path_within_dir("prompt/nested/v2.yml", repo_root=repo_root),
            "prompt/nested/v2.yml",
        )

        invalid_inputs = [
            "",
            "   ",
            "../outside.yaml",
            "prompt/../outside.yaml",
            "prompt/../prompt/v1.yaml",
            "./prompt/v1.yaml",
            "/etc/passwd",
            "C:\\prompt\\v1.yaml",
            "prompt\\v1.yaml",
            "outside.yaml",
            "prompt/missing.yaml",
            "prompt",
            "datasets/v2/github_issues.json",
        ]
        for bad in invalid_inputs:
            with self.assertRaises(ProvenanceValidationError, msg=f"Should reject {bad!r}"):
                validate_prompt_path_within_dir(bad, repo_root=repo_root)

    def test_preflight_rejects_missing_digest_and_dataset_mismatch_before_inference_allows_prompt_change(self):
        strict_base = load_and_validate_artifact(STRICT_BASELINE_PATH, expected_artifact_type="baseline")

        # 5. Modified prompt inside prompt/ with different hash remains compatible
        temp_repo = self.temp_dir / "repo_preflight"
        (temp_repo / "prompt").mkdir(parents=True)
        modified_prompt_text = V1_PROMPT_PATH.read_text(encoding="utf-8").replace('version: "v1"', 'version: "v2"')
        (temp_repo / "prompt" / "v2_candidate.yaml").write_text(modified_prompt_text, encoding="utf-8")

        preflight_ok = verify_preflight_compatibility(
            baseline_path=STRICT_BASELINE_PATH,
            prompt_input="prompt/v2_candidate.yaml",
            dataset_path=V2_DATASET_PATH,
            model="gemma3:4b",
            temperature=0.0,
            max_tokens=150,
            timeout_sec=300.0,
            repo_root=temp_repo,
        )
        self.assertEqual(preflight_ok["validated_prompt_path"], "prompt/v2_candidate.yaml")
        self.assertTrue(preflight_ok["prompt_changed"])

        # 2. Baseline missing digest rejected before inference
        legacy_base = strict_base.model_copy(
            update={
                "provenance": strict_base.provenance.model_copy(
                    update={
                        "provenance_status": "legacy_partial_provenance",
                        "inference_config": strict_base.provenance.inference_config.model_copy(
                            update={"model_digest": None}
                        ),
                    }
                )
            }
        ).with_integrity_digest()
        legacy_path = self.temp_dir / "legacy_baseline.json"
        save_artifact(legacy_base, legacy_path)
        with self.assertRaises(CompatibilityError):
            verify_preflight_compatibility(
                baseline_path=legacy_path,
                prompt_input="prompt/v2_candidate.yaml",
                dataset_path=V2_DATASET_PATH,
                model="gemma3:4b",
                temperature=0.0,
                max_tokens=150,
                timeout_sec=300.0,
                repo_root=temp_repo,
            )

        # 4. Dataset hash mismatch rejected before inference
        ds_data = json.loads(V2_DATASET_PATH.read_text(encoding="utf-8"))
        ds_data["cases"][0]["input"]["title"] = "Tampered issue title for mismatch test"
        bad_ds_path = self.temp_dir / "modified_dataset.json"
        bad_ds_path.write_text(json.dumps(ds_data), encoding="utf-8")
        with self.assertRaises(CompatibilityError) as ctx_ds:
            verify_preflight_compatibility(
                baseline_path=STRICT_BASELINE_PATH,
                prompt_input="prompt/v2_candidate.yaml",
                dataset_path=bad_ds_path,
                model="gemma3:4b",
                temperature=0.0,
                max_tokens=150,
                timeout_sec=300.0,
                repo_root=temp_repo,
            )
        self.assertIn("Dataset SHA-256 mismatch before inference", str(ctx_ds.exception))

    def test_pre_and_post_inference_digest_verification_and_candidate_parity(self):
        strict_base = load_and_validate_artifact(STRICT_BASELINE_PATH, expected_artifact_type="baseline")
        expected_digest = strict_base.provenance.inference_config.model_digest
        assert expected_digest is not None

        # 3a. Pre-inference live digest mismatch fails before inference
        mismatch_client = MagicMock(spec=OllamaClient)
        mismatch_client.check_health = AsyncMock(
            return_value={
                "available": True,
                "installed_models": ["gemma3:4b"],
                "requested_model": "gemma3:4b",
                "model_installed": True,
                "model_digest": "f" * 64,
            }
        )
        with self.assertRaises(CompatibilityError):
            asyncio.run(
                verify_ollama_live_digest(
                    model="gemma3:4b",
                    expected_digest=expected_digest,
                    client=mismatch_client,
                )
            )

        # 3b. execute_ci_evaluation rejects digest mismatch before warm-up or inference (0 generate calls)
        mismatch_client.generate = AsyncMock()
        with self.assertRaises(ProvenanceValidationError):
            asyncio.run(
                execute_ci_evaluation(
                    prompt_path=V1_PROMPT_PATH,
                    dataset_path=V2_DATASET_PATH,
                    model="gemma3:4b",
                    db_path=self.temp_dir / "aborted.db",
                    json_out=self.temp_dir / "aborted.json",
                    warmup=True,
                    client=mismatch_client,
                    expected_model_digest=expected_digest,
                    require_digest=True,
                )
            )
        self.assertEqual(mismatch_client.generate.await_count, 0)

        # 9a. Post-inference mid-run digest drift raises ProvenanceValidationError
        drifting_client = MagicMock(spec=OllamaClient)
        drifting_client.check_health = AsyncMock(
            side_effect=[
                {
                    "available": True,
                    "installed_models": ["gemma3:4b"],
                    "requested_model": "gemma3:4b",
                    "model_installed": True,
                    "model_digest": expected_digest,
                },
                {
                    "available": True,
                    "installed_models": ["gemma3:4b"],
                    "requested_model": "gemma3:4b",
                    "model_installed": True,
                    "model_digest": "e" * 64,
                },
            ]
        )
        drifting_client.generate = AsyncMock(
            return_value='{"category": "bug", "priority": "high", "summary": "Valid test summary."}'
        )
        with self.assertRaises(ProvenanceValidationError) as ctx_drift:
            asyncio.run(
                execute_ci_evaluation(
                    prompt_path=V1_PROMPT_PATH,
                    dataset_path=V2_DATASET_PATH,
                    model="gemma3:4b",
                    db_path=self.temp_dir / "drift.db",
                    json_out=self.temp_dir / "drift.json",
                    warmup=False,
                    client=drifting_client,
                    expected_model_digest=expected_digest,
                    require_digest=True,
                )
            )
        self.assertIn("Post-inference model digest verification failed", str(ctx_drift.exception))

        # 7 & 9b. Clean run records pre-inference digest & prompt parity verified post-eval
        clean_client = MagicMock(spec=OllamaClient)
        clean_client.check_health = AsyncMock(
            return_value={
                "available": True,
                "installed_models": ["gemma3:4b"],
                "requested_model": "gemma3:4b",
                "model_installed": True,
                "model_digest": expected_digest,
            }
        )
        clean_client.generate = AsyncMock(
            return_value='{"category": "bug", "priority": "high", "summary": "Valid test summary."}'
        )
        cand_out = self.temp_dir / "clean_cand.json"
        summary = asyncio.run(
            execute_ci_evaluation(
                prompt_path=V1_PROMPT_PATH,
                dataset_path=V2_DATASET_PATH,
                model="gemma3:4b",
                db_path=self.temp_dir / "clean.db",
                json_out=cand_out,
                warmup=False,
                client=clean_client,
                expected_model_digest=expected_digest,
                require_digest=True,
            )
        )
        self.assertEqual(summary["model_digest"], expected_digest)
        self.assertEqual(summary["post_model_digest"], expected_digest)
        post = verify_post_eval_candidate(
            baseline_path=STRICT_BASELINE_PATH,
            candidate_path=cand_out,
            expected_prompt_path="prompt/v1.yaml",
            expected_prompt_sha256=compute_file_sha256(V1_PROMPT_PATH),
            expected_dataset_sha256=compute_file_sha256(V2_DATASET_PATH),
            expected_model_digest=expected_digest,
        )
        self.assertEqual(post["model_digest"], expected_digest)

    def test_exit_code_semantics_distinguish_pass_regression_and_infra_error(self):
        # 8. Pass -> 0
        self.assertEqual(resolve_workflow_exit_code(True, True, 0, True, 0)["exit_code"], 0)
        # Genuine gate regression -> 1
        res_reg = resolve_workflow_exit_code(True, True, 0, True, 1)
        self.assertEqual(res_reg["exit_code"], 1)
        self.assertEqual(res_reg["status"], "REGRESSION_DETECTED")
        # Eval runner failure (even raw eval_exit=1) -> workflow infra failure exit 2
        res_eval_err = resolve_workflow_exit_code(True, True, 1, False, None)
        self.assertEqual(res_eval_err["exit_code"], 2)
        self.assertEqual(res_eval_err["status"], "INFRASTRUCTURE_OR_EVALUATION_ERROR")
        # Preflight failure -> 2
        self.assertEqual(resolve_workflow_exit_code(False, False, None, False, None)["exit_code"], 2)
        # Ollama digest failure -> 2
        self.assertEqual(resolve_workflow_exit_code(True, False, None, False, None)["exit_code"], 2)
        # Gate compatibility error -> 2
        self.assertEqual(resolve_workflow_exit_code(True, True, 0, True, 2)["exit_code"], 2)

    def test_strict_baseline_uses_contemporaneous_evidence_classification(self):
        baseline = load_and_validate_artifact(STRICT_BASELINE_PATH, expected_artifact_type="baseline")
        self.assertEqual(baseline.provenance.provenance_status, "strict_reproducible")
        self.assertEqual(baseline.summary.total_cases, 50)
        self.assertEqual(baseline.summary.composite_accuracy, 32.0)

        ev = baseline.provenance.field_evidence
        for key in (
            "model",
            "model_digest",
            "prompt",
            "dataset",
            "temperature",
            "max_tokens",
            "output_schema",
            "case_count",
            "status",
            "environment",
            "warmup",
        ):
            self.assertEqual(ev.get(key), "captured_contemporaneously", f"Unexpected evidence for {key}")
        self.assertEqual(ev.get("approval"), "supplied_manually")

    def test_live_build_evaluation_artifact_defaults_to_captured_contemporaneously(self):
        prompt_cfg = load_prompt_config(V1_PROMPT_PATH)
        full_dataset = load_dataset(V2_DATASET_PATH)
        subset_dataset = full_dataset.model_copy(update={"cases": full_dataset.cases[:1]})
        eval_res = EvaluationResult(
            total_cases=1,
            passed_cases=1,
            failed_cases=0,
            accuracy=100.0,
            category_accuracy=100.0,
            priority_accuracy=100.0,
            composite_accuracy=100.0,
            avg_latency_ms=10.0,
            case_results=[
                CaseResult(
                    case_id=subset_dataset.cases[0].id,
                    expected_category=subset_dataset.cases[0].expected.category,
                    predicted_category=subset_dataset.cases[0].expected.category,
                    passed=True,
                    expected_priority=subset_dataset.cases[0].expected.priority,
                    predicted_priority=subset_dataset.cases[0].expected.priority,
                    category_passed=True,
                    priority_passed=True,
                    summary_valid=True,
                    latency_ms=10.0,
                )
            ],
        )
        artifact = build_evaluation_artifact(
            run_id=1,
            eval_result=eval_res,
            prompt_config=prompt_cfg,
            prompt_path=V1_PROMPT_PATH,
            prompt_sha256=compute_file_sha256(V1_PROMPT_PATH),
            dataset=subset_dataset,
            dataset_path=V2_DATASET_PATH,
            dataset_sha256=compute_file_sha256(V2_DATASET_PATH),
            started_at="2026-12-02T00:00:00",
            completed_at="2026-12-02T00:00:05",
            duration_sec=5.0,
            environment={
                "python_version": "3.12.3",
                "os_platform": "Linux",
                "inference_backend": "ollama",
                "backend_version": "0.40.19",
            },
            model_digest="deadbeef" * 8,
            warmup_info={"executed": True, "excluded_from_metrics": True, "latency_ms": 5.0, "parsed_successfully": True},
        )
        self.assertEqual(artifact.provenance.provenance_status, "strict_reproducible")
        self.assertEqual(artifact.provenance.field_evidence["model_digest"], "captured_contemporaneously")
        self.assertEqual(artifact.provenance.field_evidence["environment"], "captured_contemporaneously")
        self.assertEqual(artifact.provenance.field_evidence["warmup"], "captured_contemporaneously")

    def test_render_github_step_summary_uses_verified_regression_schema(self):
        cand_a = Path("reports/validation/phase7_4/exp_a_candidate.json")
        reg_a = Path("reports/validation/phase7_4/exp_a_regression.json")
        res_ok = resolve_workflow_exit_code(True, True, 0, True, 0)
        summary_a = render_github_step_summary(res_ok, candidate_path=cand_a, regression_path=reg_a)

        self.assertIn("`PASSED` (`exit=0`)", summary_a)
        self.assertIn("Status:** `unchanged` (severity=`none`, gate_outcome=`passed`, latency_included=`False`)", summary_a)
        self.assertIn("`strict` (digest_verified=`True`)", summary_a)
        self.assertIn("`v2_gemma3_4b_prompt_v1_phase7_strict_run1`", summary_a)
        self.assertIn("| Composite Accuracy | 32.00% | 32.00% | +0.00% | `UNCHANGED` |", summary_a)
        self.assertIn("| Avg Latency (Excluded) | 214445.40 ms | 200481.84 ms | -13963.56 ms | `IGNORED` |", summary_a)
        self.assertNotIn("`None`", summary_a)

        cand_b = Path("reports/validation/phase7_4/exp_b_candidate.json")
        reg_b = Path("reports/validation/phase7_4/exp_b_regression.json")
        res_fail = resolve_workflow_exit_code(True, True, 0, True, 1)
        summary_b = render_github_step_summary(res_fail, candidate_path=cand_b, regression_path=reg_b)

        self.assertIn("`REGRESSION_DETECTED` (`exit=1`)", summary_b)
        self.assertIn("Status:** `regression` (severity=`critical`, gate_outcome=`failed_critical`, latency_included=`False`)", summary_b)
        self.assertIn("| Composite Accuracy | 32.00% | 6.00% | -26.00% | `CRITICAL` |", summary_b)
        self.assertNotIn("`None`", summary_b)
