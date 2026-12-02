import asyncio
import hashlib
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import httpx

from app.evaluation.provenance import (
    CompatibilityError,
    ProvenanceValidationError,
    compute_file_sha256,
    export_baseline_from_db,
    load_and_validate_artifact,
    save_artifact,
    validate_dataset_file,
    validate_prompt_file,
    verify_baseline_compatibility,
)
from app.llm.client import (
    ModelNotInstalledError,
    OllamaClient,
    OllamaTimeoutError,
    OllamaUnavailableError,
)
from scripts.run_evaluation_ci import execute_ci_evaluation


def _make_mock_ollama_client(
    response_json: str = '{"category": "bug", "priority": "high", "summary": "Valid test summary."}',
    model_name: str = "gemma3:4b",
    model_digest: str = "a2af6cc3eb7fa8be8504abaf9b04e88f17a119ec3f04a3addf55f92841195f5a",
) -> MagicMock:
    client = MagicMock(spec=OllamaClient)
    client.check_health = AsyncMock(
        return_value={
            "available": True,
            "installed_models": [model_name],
            "requested_model": model_name,
            "model_installed": True,
            "model_digest": model_digest,
        }
    )
    client.generate = AsyncMock(return_value=response_json)
    return client


class TestCIProvenanceAndGate(unittest.TestCase):
    """Offline automated verification for Phase 7.2 provenance, CI CLI, baseline, and gate."""

    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp())
        self.v1_prompt = Path("prompt/v1.yaml")
        self.v2_dataset = Path("datasets/v2/github_issues.json")
        self.baseline_path = Path("baselines/v2/gemma3_4b_prompt_v1.json")

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_prompt_and_dataset_sha256_hashing(self):
        """Verify SHA-256 hashes match exact raw file bytes."""
        expected_prompt_sha = hashlib.sha256(self.v1_prompt.read_bytes()).hexdigest()
        expected_ds_sha = hashlib.sha256(self.v2_dataset.read_bytes()).hexdigest()

        self.assertEqual(compute_file_sha256(self.v1_prompt), expected_prompt_sha)
        self.assertEqual(compute_file_sha256(self.v2_dataset), expected_ds_sha)

        _, p_sha, p_details = validate_prompt_file(self.v1_prompt)
        _, d_sha, d_details = validate_dataset_file(self.v2_dataset)
        self.assertEqual(p_sha, expected_prompt_sha)
        self.assertEqual(d_sha, expected_ds_sha)
        self.assertEqual(p_details["placeholders"], ["body", "title"])
        self.assertEqual(d_details["expected_cases"], 50)

    def test_prompt_validation_missing_and_unsupported_placeholders(self):
        """Verify prompt validation catches missing required placeholders and unsupported placeholders."""
        base_yaml = self.v1_prompt.read_text(encoding="utf-8")

        # Missing {body}
        missing_body = self.temp_dir / "missing_body.yaml"
        missing_body.write_text(
            base_yaml.replace("Description:\n  {body}", "Description:\n  missing"),
            encoding="utf-8",
        )
        with self.assertRaises(ProvenanceValidationError) as ctx1:
            validate_prompt_file(missing_body)
        self.assertIn("missing required template placeholder", str(ctx1.exception))

        # Unsupported {severity}
        unsupported = self.temp_dir / "unsupported_placeholder.yaml"
        unsupported.write_text(
            base_yaml.replace("{body}", "{body}\n  Severity: {severity}"),
            encoding="utf-8",
        )
        with self.assertRaises(ProvenanceValidationError) as ctx2:
            validate_prompt_file(unsupported)
        self.assertIn("unsupported template placeholder", str(ctx2.exception))

        # Missing output_schema field
        bad_schema = self.temp_dir / "bad_schema.yaml"
        bad_schema.write_text(
            base_yaml.replace("  summary: string", ""),
            encoding="utf-8",
        )
        with self.assertRaises(ProvenanceValidationError) as ctx3:
            validate_prompt_file(bad_schema)
        self.assertIn("output_schema missing required key", str(ctx3.exception))

    def test_dataset_schema_validation_rejects_duplicates_and_empty_fields(self):
        """Verify dataset validation fails on duplicate IDs or empty issue titles/bodies."""
        raw = json.loads(self.v2_dataset.read_text(encoding="utf-8"))
        dup_ds = dict(raw)
        dup_ds["cases"] = [raw["cases"][0], raw["cases"][0]]
        dup_path = self.temp_dir / "dup.json"
        dup_path.write_text(json.dumps(dup_ds), encoding="utf-8")
        with self.assertRaises(ProvenanceValidationError) as ctx1:
            validate_dataset_file(dup_path)
        self.assertIn("duplicate case ID", str(ctx1.exception))

        empty_body = dict(raw)
        c0 = json.loads(json.dumps(raw["cases"][0]))
        c0["input"]["body"] = "   "
        empty_body["cases"] = [c0]
        empty_path = self.temp_dir / "empty_body.json"
        empty_path.write_text(json.dumps(empty_body), encoding="utf-8")
        with self.assertRaises(ProvenanceValidationError) as ctx2:
            validate_dataset_file(empty_path)
        self.assertIn("empty body", str(ctx2.exception))

    def test_validate_prompts_cli_exit_codes(self):
        """Verify validate_prompts.py CLI succeeds on valid inputs and fails nonzero on bad prompt."""
        ok = subprocess.run(
            [
                sys.executable,
                "-m",
                "scripts.validate_prompts",
                "--prompt",
                str(self.v1_prompt),
                "--dataset",
                str(self.v2_dataset),
            ],
            capture_output=True,
            text=True,
        )
        self.assertEqual(ok.returncode, 0)
        self.assertIn("VALIDATION RESULT: PASSED", ok.stdout)

        bad_prompt = self.temp_dir / "bad.yaml"
        bad_prompt.write_text("version: 'v1'\n", encoding="utf-8")
        bad = subprocess.run(
            [
                sys.executable,
                "-m",
                "scripts.validate_prompts",
                "--prompt",
                str(bad_prompt),
                "--skip-dataset",
            ],
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(bad.returncode, 0)

    def test_initial_baseline_integrity_and_tamper_rejection(self):
        """Verify committed Run #10 baseline reflects legacy partial provenance honestly and rejects tampering."""
        baseline = load_and_validate_artifact(self.baseline_path, expected_artifact_type="baseline")
        self.assertEqual(baseline.provenance.run_id, 10)
        self.assertEqual(baseline.provenance.provenance_status, "legacy_partial_provenance")
        self.assertEqual(baseline.summary.total_cases, 50)
        self.assertEqual(len(baseline.case_results), 50)
        self.assertEqual(baseline.provenance.inference_config.model, "gemma3:4b")
        self.assertIsNone(baseline.provenance.inference_config.model_digest)
        self.assertEqual(baseline.provenance.field_evidence["model_digest"], "unknown_unverifiable")
        self.assertEqual(baseline.provenance.field_evidence["model"], "recorded_historically")
        self.assertTrue(baseline.provenance.warmup.executed)
        self.assertEqual(baseline.provenance.environment.backend_version, "ollama version is 0.40.17")
        self.assertEqual(baseline.summary.accuracy, 32.0)

        # Tampering with accuracy invalidates integrity_sha256
        tampered = json.loads(self.baseline_path.read_text(encoding="utf-8"))
        tampered["summary"]["accuracy"] = 99.0
        tampered_path = self.temp_dir / "tampered.json"
        tampered_path.write_text(json.dumps(tampered), encoding="utf-8")
        with self.assertRaises(ProvenanceValidationError) as ctx:
            load_and_validate_artifact(tampered_path, expected_artifact_type="baseline")
        self.assertIn("integrity check failed", str(ctx.exception))

        # Incomplete baseline rejection (49 cases instead of 50)
        incomplete = baseline.model_copy(
            update={
                "case_results": baseline.case_results[:49],
                "provenance": baseline.provenance.model_copy(update={"completed_cases": 49}),
            }
        ).with_integrity_digest()
        inc_path = self.temp_dir / "incomplete_baseline.json"
        save_artifact(incomplete, inc_path)
        with self.assertRaises(ProvenanceValidationError) as ctx_inc:
            load_and_validate_artifact(inc_path, expected_artifact_type="baseline")
        self.assertIn("incomplete", str(ctx_inc.exception))

    def test_strict_baseline_artifact_verification_and_compatibility(self):
        """Verify committed strict Phase 7.2.2 baseline passes strict checks without --allow-missing-digest."""
        strict_path = Path("baselines/v2/gemma3_4b_prompt_v1_strict.json")
        strict_base = load_and_validate_artifact(strict_path, expected_artifact_type="baseline")

        self.assertEqual(strict_base.provenance.provenance_status, "strict_reproducible")
        self.assertEqual(strict_base.provenance.run_id, 1)
        self.assertEqual(strict_base.summary.total_cases, 50)
        self.assertEqual(len(strict_base.case_results), 50)
        self.assertTrue(strict_base.provenance.warmup.executed)
        self.assertTrue(strict_base.provenance.warmup.excluded_from_metrics)
        self.assertEqual(strict_base.provenance.inference_config.model, "gemma3:4b")
        self.assertIsNotNone(strict_base.provenance.inference_config.model_digest)

        # Same digest, dataset, config, different prompt hash -> allowed in strict mode
        cand_diff_prompt = strict_base.model_copy(
            update={
                "artifact_type": "evaluation",
                "approval": None,
                "provenance": strict_base.provenance.model_copy(
                    update={
                        "prompt": strict_base.provenance.prompt.model_copy(
                            update={"version": "v2", "sha256": "f" * 64}
                        )
                    }
                ),
            }
        ).with_integrity_digest()
        compat = verify_baseline_compatibility(strict_base, cand_diff_prompt, allow_missing_digest=False)
        self.assertTrue(compat["compatible"])
        self.assertTrue(compat["prompt_changed"])
        self.assertTrue(compat["model_digest_verified"])
        self.assertEqual(compat["comparison_confidence"], "strict")

        # Different model digest -> rejected
        cand_bad_digest = cand_diff_prompt.model_copy(
            update={
                "provenance": cand_diff_prompt.provenance.model_copy(
                    update={
                        "inference_config": cand_diff_prompt.provenance.inference_config.model_copy(
                            update={"model_digest": "a" * 64}
                        )
                    }
                )
            }
        ).with_integrity_digest()
        with self.assertRaises(CompatibilityError):
            verify_baseline_compatibility(strict_base, cand_bad_digest, allow_missing_digest=False)

        # Different dataset hash -> rejected
        cand_bad_ds = cand_diff_prompt.model_copy(
            update={
                "provenance": cand_diff_prompt.provenance.model_copy(
                    update={
                        "dataset": cand_diff_prompt.provenance.dataset.model_copy(
                            update={"sha256": "b" * 64}
                        )
                    }
                )
            }
        ).with_integrity_digest()
        with self.assertRaises(CompatibilityError):
            verify_baseline_compatibility(strict_base, cand_bad_ds, allow_missing_digest=False)

    def test_missing_historical_evidence_not_backfilled_from_current_env(self):
        """Verify DB export without historical manifest records environment/warmup/digest as unknown_unverifiable."""
        artifact = export_baseline_from_db(
            db_path=Path("data/validation.db"),
            run_id=10,
            prompt_path=self.v1_prompt,
            dataset_path=self.v2_dataset,
            baseline_id="test_no_manifest",
            approved_by="auditor",
            expected_model="gemma3:4b",
        )
        self.assertEqual(artifact.provenance.provenance_status, "legacy_partial_provenance")
        self.assertIsNone(artifact.provenance.inference_config.model_digest)
        self.assertEqual(artifact.provenance.field_evidence["model_digest"], "unknown_unverifiable")
        self.assertEqual(artifact.provenance.field_evidence["environment"], "unknown_unverifiable")
        self.assertEqual(artifact.provenance.field_evidence["warmup"], "unknown_unverifiable")
        self.assertIn("unknown", artifact.provenance.environment.backend_version)

    def test_ci_evaluation_export_and_isolation_from_production_db(self):
        """Verify execute_ci_evaluation executes warmup + full run, exports JSON, and leaves production DB untouched."""
        eval_db_before = sqlite3.connect("data/evaluation.db").execute(
            "SELECT count(*) FROM evaluation_runs"
        ).fetchone()[0]

        ci_db = self.temp_dir / "ci_eval.db"
        json_out = self.temp_dir / "candidate.json"
        mock_client = _make_mock_ollama_client()

        summary = asyncio.run(
            execute_ci_evaluation(
                prompt_path=self.v1_prompt,
                dataset_path=self.v2_dataset,
                model="gemma3:4b",
                db_path=ci_db,
                json_out=json_out,
                warmup=True,
                client=mock_client,
            )
        )

        self.assertEqual(summary["total_cases"], 50)
        self.assertTrue(summary["warmup"]["executed"])
        self.assertTrue(summary["warmup"]["excluded_from_metrics"])
        # 1 warmup + 50 dataset cases = 51 generate calls
        self.assertEqual(mock_client.generate.await_count, 51)
        self.assertTrue(ci_db.exists())
        self.assertTrue(json_out.exists())

        loaded = load_and_validate_artifact(json_out, expected_artifact_type="evaluation")
        self.assertEqual(loaded.provenance.run_id, summary["run_id"])
        self.assertEqual(loaded.provenance.prompt.sha256, compute_file_sha256(self.v1_prompt))
        self.assertEqual(loaded.provenance.dataset.sha256, compute_file_sha256(self.v2_dataset))
        self.assertEqual(len(loaded.case_results), 50)

        eval_db_after = sqlite3.connect("data/evaluation.db").execute(
            "SELECT count(*) FROM evaluation_runs"
        ).fetchone()[0]
        self.assertEqual(eval_db_before, eval_db_after)

    def test_compatibility_checks_prompt_allowed_and_mismatches_rejected(self):
        """Verify strict digest matching, missing-digest rejection, explicit fallback, and mismatch rejections."""
        legacy_baseline = load_and_validate_artifact(self.baseline_path, expected_artifact_type="baseline")
        strict_baseline = legacy_baseline.model_copy(
            update={
                "provenance": legacy_baseline.provenance.model_copy(
                    update={
                        "provenance_status": "strict_reproducible",
                        "inference_config": legacy_baseline.provenance.inference_config.model_copy(
                            update={"model_digest": "a2af6cc3eb7fa8be8504abaf9b04e88f17a119ec3f04a3addf55f92841195f5a"}
                        ),
                    }
                )
            }
        ).with_integrity_digest()

        # 1. Modified prompt hash with matching model, digest, dataset, config -> strict compatible
        mod_prompt = self.temp_dir / "v2_prompt.yaml"
        mod_prompt.write_text(
            self.v1_prompt.read_text(encoding="utf-8").replace('version: "v1"', 'version: "v2"'),
            encoding="utf-8",
        )
        ci_db = self.temp_dir / "compat.db"
        cand_path = self.temp_dir / "cand_v2.json"
        asyncio.run(
            execute_ci_evaluation(
                prompt_path=mod_prompt,
                dataset_path=self.v2_dataset,
                model="gemma3:4b",
                db_path=ci_db,
                json_out=cand_path,
                warmup=False,
                client=_make_mock_ollama_client(),
            )
        )
        candidate = load_and_validate_artifact(cand_path, expected_artifact_type="evaluation")
        compat = verify_baseline_compatibility(strict_baseline, candidate)
        self.assertTrue(compat["compatible"])
        self.assertTrue(compat["prompt_changed"])
        self.assertTrue(compat["model_digest_verified"])
        self.assertEqual(compat["comparison_confidence"], "strict")

        # 1b. Legacy baseline with missing digest is REJECTED under strict mode (allow_missing_digest=False)
        with self.assertRaises(CompatibilityError) as ctx_legacy_strict:
            verify_baseline_compatibility(legacy_baseline, candidate, allow_missing_digest=False)
        self.assertIn("missing model_digest", str(ctx_legacy_strict.exception))

        # 1c. Candidate missing digest is also REJECTED under strict mode
        cand_no_digest = candidate.model_copy(
            update={
                "provenance": candidate.provenance.model_copy(
                    update={
                        "inference_config": candidate.provenance.inference_config.model_copy(
                            update={"model_digest": None}
                        )
                    }
                )
            }
        ).with_integrity_digest()
        with self.assertRaises(CompatibilityError):
            verify_baseline_compatibility(strict_baseline, cand_no_digest, allow_missing_digest=False)

        # 1d. Explicit allow_missing_digest=True permits model-name-only fallback marked lower-confidence
        fallback_compat = verify_baseline_compatibility(legacy_baseline, candidate, allow_missing_digest=True)
        self.assertTrue(fallback_compat["compatible"])
        self.assertFalse(fallback_compat["model_digest_verified"])
        self.assertEqual(fallback_compat["comparison_confidence"], "low_model_name_only")
        self.assertIn("LOWER CONFIDENCE", fallback_compat["confidence_warning"])

        # 2. Model mismatch rejected
        bad_model = candidate.model_copy(
            update={
                "provenance": candidate.provenance.model_copy(
                    update={
                        "inference_config": candidate.provenance.inference_config.model_copy(
                            update={"model": "mistral:latest"}
                        )
                    }
                )
            }
        ).with_integrity_digest()
        with self.assertRaises(CompatibilityError) as ctx_m:
            verify_baseline_compatibility(strict_baseline, bad_model)
        self.assertIn("Model mismatch", str(ctx_m.exception))

        # 3. Model digest mismatch rejected (even with allow_missing_digest=True!)
        bad_digest = candidate.model_copy(
            update={
                "provenance": candidate.provenance.model_copy(
                    update={
                        "inference_config": candidate.provenance.inference_config.model_copy(
                            update={"model_digest": "deadbeef" * 8}
                        )
                    }
                )
            }
        ).with_integrity_digest()
        with self.assertRaises(CompatibilityError) as ctx_md:
            verify_baseline_compatibility(strict_baseline, bad_digest, allow_missing_digest=True)
        self.assertIn("Model digest mismatch", str(ctx_md.exception))

        # 4. Dataset SHA-256 mismatch rejected
        bad_ds = candidate.model_copy(
            update={
                "provenance": candidate.provenance.model_copy(
                    update={
                        "dataset": candidate.provenance.dataset.model_copy(
                            update={"sha256": "0" * 64}
                        )
                    }
                )
            }
        ).with_integrity_digest()
        with self.assertRaises(CompatibilityError) as ctx_ds:
            verify_baseline_compatibility(strict_baseline, bad_ds)
        self.assertIn("Dataset SHA-256 mismatch", str(ctx_ds.exception))

        # 5. Temperature & max_tokens mismatch rejected
        bad_temp = candidate.model_copy(
            update={
                "provenance": candidate.provenance.model_copy(
                    update={
                        "inference_config": candidate.provenance.inference_config.model_copy(
                            update={"temperature": 0.7, "max_tokens": 300}
                        )
                    }
                )
            }
        ).with_integrity_digest()
        with self.assertRaises(CompatibilityError) as ctx_cfg:
            verify_baseline_compatibility(strict_baseline, bad_temp)
        self.assertIn("Temperature mismatch", str(ctx_cfg.exception))
        self.assertIn("Max tokens mismatch", str(ctx_cfg.exception))

    def test_regression_gate_artifact_mode_exit_codes_and_outputs(self):
        """Verify check_regression.py artifact mode exit codes (0, 1, 2), strict digest rejection, fallback, and outputs."""
        legacy_baseline = load_and_validate_artifact(self.baseline_path, expected_artifact_type="baseline")
        strict_baseline = legacy_baseline.model_copy(
            update={
                "provenance": legacy_baseline.provenance.model_copy(
                    update={
                        "provenance_status": "strict_reproducible",
                        "inference_config": legacy_baseline.provenance.inference_config.model_copy(
                            update={"model_digest": "a2af6cc3eb7fa8be8504abaf9b04e88f17a119ec3f04a3addf55f92841195f5a"}
                        ),
                    }
                )
            }
        ).with_integrity_digest()
        strict_base_path = self.temp_dir / "strict_baseline.json"
        save_artifact(strict_baseline, strict_base_path)

        # 1. Identical strict candidate -> Exit 0 + JSON/MD/HTML outputs
        identical_cand = strict_baseline.model_copy(
            update={"artifact_type": "evaluation", "approval": None}
        ).with_integrity_digest()
        cand_same_path = self.temp_dir / "cand_same.json"
        save_artifact(identical_cand, cand_same_path)

        json_out = self.temp_dir / "gate.json"
        md_out = self.temp_dir / "gate.md"
        html_out = self.temp_dir / "gate.html"

        res_pass = subprocess.run(
            [
                sys.executable,
                "-m",
                "scripts.check_regression",
                "--baseline-file",
                str(strict_base_path),
                "--candidate-file",
                str(cand_same_path),
                "--ignore-latency",
                "--json-out",
                str(json_out),
                "--markdown-out",
                str(md_out),
                "--html-out",
                str(html_out),
            ],
            capture_output=True,
            text=True,
        )
        self.assertEqual(res_pass.returncode, 0, res_pass.stdout + res_pass.stderr)
        self.assertTrue(json_out.exists())
        self.assertTrue(md_out.exists())
        self.assertTrue(html_out.exists())

        gate_json = json.loads(json_out.read_text(encoding="utf-8"))
        self.assertEqual(gate_json["gate_outcome"], "passed")
        self.assertEqual(gate_json["exit_code"], 0)
        self.assertEqual(gate_json["provenance"]["comparison_confidence"], "strict")
        self.assertIn("PromptOps Regression Gate: PASSED", md_out.read_text(encoding="utf-8"))
        self.assertIn("<!DOCTYPE html>", html_out.read_text(encoding="utf-8"))

        # 1b. Legacy Run #10 baseline WITHOUT --allow-missing-digest -> Exit 2 (strict rejection)
        res_legacy_rejected = subprocess.run(
            [
                sys.executable,
                "-m",
                "scripts.check_regression",
                "--baseline-file",
                str(self.baseline_path),
                "--candidate-file",
                str(cand_same_path),
                "--ignore-latency",
            ],
            capture_output=True,
            text=True,
        )
        self.assertEqual(res_legacy_rejected.returncode, 2)
        self.assertIn("CONFIGURATION ERROR", res_legacy_rejected.stdout)

        # 1c. Legacy Run #10 baseline WITH --allow-missing-digest -> Exit 0 + lower-confidence marker
        legacy_md_out = self.temp_dir / "legacy_gate.md"
        res_legacy_fallback = subprocess.run(
            [
                sys.executable,
                "-m",
                "scripts.check_regression",
                "--baseline-file",
                str(self.baseline_path),
                "--candidate-file",
                str(cand_same_path),
                "--allow-missing-digest",
                "--ignore-latency",
                "--markdown-out",
                str(legacy_md_out),
            ],
            capture_output=True,
            text=True,
        )
        self.assertEqual(res_legacy_fallback.returncode, 0, res_legacy_fallback.stdout + res_legacy_fallback.stderr)
        self.assertIn("low_model_name_only", res_legacy_fallback.stdout)
        self.assertIn("low_model_name_only", legacy_md_out.read_text(encoding="utf-8"))

        # 2. Degraded candidate -> Exit 1 (CRITICAL regression)
        degraded_cases = [
            c.model_copy(update={"passed": False, "category_passed": False, "predicted_category": "wrong"})
            for c in strict_baseline.case_results
        ]
        degraded_cand = strict_baseline.model_copy(
            update={
                "artifact_type": "evaluation",
                "approval": None,
                "case_results": degraded_cases,
                "summary": strict_baseline.summary.model_copy(
                    update={
                        "passed_cases": 0,
                        "failed_cases": 50,
                        "accuracy": 0.0,
                        "category_accuracy": 0.0,
                        "composite_accuracy": 0.0,
                    }
                ),
            }
        ).with_integrity_digest()
        cand_deg_path = self.temp_dir / "cand_deg.json"
        save_artifact(degraded_cand, cand_deg_path)

        res_fail = subprocess.run(
            [
                sys.executable,
                "-m",
                "scripts.check_regression",
                "--baseline-file",
                str(strict_base_path),
                "--candidate-file",
                str(cand_deg_path),
                "--ignore-latency",
            ],
            capture_output=True,
            text=True,
        )
        self.assertEqual(res_fail.returncode, 1)
        self.assertIn("CI/CD GATE: FAILED", res_fail.stdout)

        # 3. Warning severity: Exit 0 non-strict, Exit 1 --strict
        warn_cand = strict_baseline.model_copy(
            update={
                "artifact_type": "evaluation",
                "approval": None,
                "summary": strict_baseline.summary.model_copy(update={"accuracy": 30.0}),
            }
        ).with_integrity_digest()
        cand_warn_path = self.temp_dir / "cand_warn.json"
        save_artifact(warn_cand, cand_warn_path)

        res_warn_ok = subprocess.run(
            [
                sys.executable,
                "-m",
                "scripts.check_regression",
                "--baseline-file",
                str(strict_base_path),
                "--candidate-file",
                str(cand_warn_path),
                "--ignore-latency",
            ],
            capture_output=True,
            text=True,
        )
        self.assertEqual(res_warn_ok.returncode, 0)

        res_warn_strict = subprocess.run(
            [
                sys.executable,
                "-m",
                "scripts.check_regression",
                "--baseline-file",
                str(strict_base_path),
                "--candidate-file",
                str(cand_warn_path),
                "--ignore-latency",
                "--strict",
            ],
            capture_output=True,
            text=True,
        )
        self.assertEqual(res_warn_strict.returncode, 1)

        # 4. Incompatible model in CLI -> Exit 2
        bad_model_cand = strict_baseline.model_copy(
            update={
                "artifact_type": "evaluation",
                "approval": None,
                "provenance": strict_baseline.provenance.model_copy(
                    update={
                        "inference_config": strict_baseline.provenance.inference_config.model_copy(
                            update={"model": "llama3:latest"}
                        )
                    }
                ),
            }
        ).with_integrity_digest()
        cand_bad_model_path = self.temp_dir / "cand_bad_model.json"
        save_artifact(bad_model_cand, cand_bad_model_path)

        err_json = self.temp_dir / "err_gate.json"
        res_incompat = subprocess.run(
            [
                sys.executable,
                "-m",
                "scripts.check_regression",
                "--baseline-file",
                str(strict_base_path),
                "--candidate-file",
                str(cand_bad_model_path),
                "--json-out",
                str(err_json),
            ],
            capture_output=True,
            text=True,
        )
        self.assertEqual(res_incompat.returncode, 2)
        self.assertIn("CONFIGURATION ERROR", res_incompat.stdout)
        self.assertEqual(json.loads(err_json.read_text(encoding="utf-8"))["exit_code"], 2)

    def test_ollama_client_health_timeout_and_failure_handling(self):
        """Verify OllamaClient handles unavailable daemon, missing model, and request timeout cleanly."""
        client = OllamaClient(timeout=1.0)

        # Unavailable daemon on health check
        client.client.list = AsyncMock(side_effect=ConnectionError("Connection refused"))
        with self.assertRaises(OllamaUnavailableError):
            asyncio.run(client.check_health("gemma3:4b"))

        # Missing model on health check
        client.client.list = AsyncMock(return_value={"models": [{"model": "mistral:latest", "digest": "abc"}]})
        with self.assertRaises(ModelNotInstalledError):
            asyncio.run(client.check_health("gemma3:4b"))

        # Timeout on generate
        prompt_cfg, _, _ = validate_prompt_file(self.v1_prompt)
        client.client.chat = AsyncMock(side_effect=httpx.ReadTimeout("Timed out"))
        with self.assertRaises(OllamaTimeoutError):
            asyncio.run(client.generate(prompt_cfg, "test input"))


if __name__ == "__main__":
    unittest.main()
