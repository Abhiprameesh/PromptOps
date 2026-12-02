import asyncio
import json
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import yaml

from app.evaluation.provenance import (
    CompatibilityError,
    ProvenanceValidationError,
    compute_file_sha256,
    load_and_validate_artifact,
    save_artifact,
    verify_baseline_compatibility,
)
from app.llm.client import OllamaClient
from scripts.ci_workflow_checks import (
    validate_prompt_path_within_dir,
    verify_ollama_live_digest,
    verify_preflight_compatibility,
)
from scripts.run_evaluation_ci import execute_ci_evaluation

STRICT_BASELINE_PATH = Path("baselines/v2/gemma3_4b_prompt_v1_strict.json")
LEGACY_BASELINE_PATH = Path("baselines/v2/gemma3_4b_prompt_v1.json")
V1_PROMPT_PATH = Path("prompt/v1.yaml")
DEGRADED_PROMPT_PATH = Path("prompt/experiments/v1_degraded_bias.yaml")
V2_DATASET_PATH = Path("datasets/v2/github_issues.json")


class TestPhase74ValidationAndExperiments(unittest.TestCase):
    """Experiment C (Compatibility Rejections) & Experiment D (Baseline Protection)."""

    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_experiment_c_all_seven_compatibility_conditions(self):
        strict_base = load_and_validate_artifact(STRICT_BASELINE_PATH, expected_artifact_type="baseline")
        expected_digest = strict_base.provenance.inference_config.model_digest
        assert expected_digest is not None

        temp_repo = self.temp_dir / "repo"
        (temp_repo / "prompt" / "experiments").mkdir(parents=True)
        shutil.copyfile(V1_PROMPT_PATH, temp_repo / "prompt" / "v1.yaml")
        shutil.copyfile(DEGRADED_PROMPT_PATH, temp_repo / "prompt" / "experiments" / "v1_degraded_bias.yaml")

        # 1. Changed model digest rejected before inference
        bad_digest_client = MagicMock(spec=OllamaClient)
        bad_digest_client.check_health = AsyncMock(
            return_value={
                "available": True,
                "installed_models": ["gemma3:4b"],
                "requested_model": "gemma3:4b",
                "model_installed": True,
                "model_digest": "9" * 64,
            }
        )
        bad_digest_client.generate = AsyncMock()
        with self.assertRaises(CompatibilityError):
            asyncio.run(verify_ollama_live_digest("gemma3:4b", expected_digest, client=bad_digest_client))
        with self.assertRaises(ProvenanceValidationError):
            asyncio.run(
                execute_ci_evaluation(
                    prompt_path=V1_PROMPT_PATH,
                    dataset_path=V2_DATASET_PATH,
                    model="gemma3:4b",
                    db_path=self.temp_dir / "no_inf1.db",
                    json_out=self.temp_dir / "no_inf1.json",
                    warmup=True,
                    client=bad_digest_client,
                    expected_model_digest=expected_digest,
                    require_digest=True,
                )
            )
        self.assertEqual(bad_digest_client.generate.await_count, 0)

        # 2. Changed dataset hash rejected before inference (CLI + preflight)
        ds_payload = json.loads(V2_DATASET_PATH.read_text(encoding="utf-8"))
        ds_payload["cases"][0]["input"]["title"] = "Modified title alters dataset sha256"
        mod_ds_path = self.temp_dir / "modified_ds.json"
        mod_ds_path.write_text(json.dumps(ds_payload), encoding="utf-8")
        with self.assertRaises(CompatibilityError):
            verify_preflight_compatibility(
                baseline_path=STRICT_BASELINE_PATH,
                prompt_input="prompt/v1.yaml",
                dataset_path=mod_ds_path,
                model="gemma3:4b",
                temperature=0.0,
                max_tokens=150,
                timeout_sec=300.0,
                repo_root=temp_repo,
            )

        # 3. Missing model digest rejected before inference (both baseline and live)
        missing_dig_base = strict_base.model_copy(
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
        missing_dig_path = self.temp_dir / "missing_dig_base.json"
        save_artifact(missing_dig_base, missing_dig_path)
        with self.assertRaises(CompatibilityError):
            verify_preflight_compatibility(
                baseline_path=missing_dig_path,
                prompt_input="prompt/v1.yaml",
                dataset_path=V2_DATASET_PATH,
                model="gemma3:4b",
                temperature=0.0,
                max_tokens=150,
                timeout_sec=300.0,
                repo_root=temp_repo,
            )

        no_digest_client = MagicMock(spec=OllamaClient)
        no_digest_client.check_health = AsyncMock(
            return_value={
                "available": True,
                "installed_models": ["gemma3:4b"],
                "requested_model": "gemma3:4b",
                "model_installed": True,
                "model_digest": None,
            }
        )
        no_digest_client.generate = AsyncMock()
        with self.assertRaises(ProvenanceValidationError):
            asyncio.run(
                execute_ci_evaluation(
                    prompt_path=V1_PROMPT_PATH,
                    dataset_path=V2_DATASET_PATH,
                    model="gemma3:4b",
                    db_path=self.temp_dir / "no_inf3.db",
                    json_out=self.temp_dir / "no_inf3.json",
                    client=no_digest_client,
                    expected_model_digest=expected_digest,
                    require_digest=True,
                )
            )
        self.assertEqual(no_digest_client.generate.await_count, 0)

        # 4. Incompatible temperature rejected before inference
        with self.assertRaises(CompatibilityError) as ctx_temp:
            verify_preflight_compatibility(
                baseline_path=STRICT_BASELINE_PATH,
                prompt_input="prompt/v1.yaml",
                dataset_path=V2_DATASET_PATH,
                model="gemma3:4b",
                temperature=0.7,
                max_tokens=150,
                timeout_sec=300.0,
                repo_root=temp_repo,
            )
        self.assertIn("Temperature mismatch", str(ctx_temp.exception))

        # 5. Incompatible max_tokens rejected before inference
        with self.assertRaises(CompatibilityError) as ctx_tok:
            verify_preflight_compatibility(
                baseline_path=STRICT_BASELINE_PATH,
                prompt_input="prompt/v1.yaml",
                dataset_path=V2_DATASET_PATH,
                model="gemma3:4b",
                temperature=0.0,
                max_tokens=256,
                timeout_sec=300.0,
                repo_root=temp_repo,
            )
        self.assertIn("Max tokens mismatch", str(ctx_tok.exception))

        # 6. Incompatible output schema rejected before inference
        schema_prompt = yaml.safe_load(V1_PROMPT_PATH.read_text(encoding="utf-8"))
        schema_prompt["output_schema"]["category"] = "integer"
        bad_schema_rel = "prompt/experiments/bad_schema.yaml"
        (temp_repo / bad_schema_rel).write_text(yaml.safe_dump(schema_prompt), encoding="utf-8")
        with self.assertRaises(CompatibilityError) as ctx_sch:
            verify_preflight_compatibility(
                baseline_path=STRICT_BASELINE_PATH,
                prompt_input=bad_schema_rel,
                dataset_path=V2_DATASET_PATH,
                model="gemma3:4b",
                temperature=0.0,
                max_tokens=150,
                timeout_sec=300.0,
                repo_root=temp_repo,
            )
        self.assertIn("Output schema mismatch", str(ctx_sch.exception))

        # CLI preflight exits 2 on temperature mismatch
        cli_bad_temp = subprocess.run(
            [
                sys.executable,
                "scripts/ci_workflow_checks.py",
                "preflight",
                "--baseline",
                str(STRICT_BASELINE_PATH),
                "--prompt",
                "prompt/v1.yaml",
                "--dataset",
                str(V2_DATASET_PATH),
                "--model",
                "gemma3:4b",
                "--temperature",
                "0.5",
                "--max-tokens",
                "150",
                "--timeout",
                "300",
            ],
            capture_output=True,
            text=True,
        )
        self.assertEqual(cli_bad_temp.returncode, 2)

        # 7. Changed prompt hash permitted when all other conditions match
        ok_res = verify_preflight_compatibility(
            baseline_path=STRICT_BASELINE_PATH,
            prompt_input="prompt/experiments/v1_degraded_bias.yaml",
            dataset_path=V2_DATASET_PATH,
            model="gemma3:4b",
            temperature=0.0,
            max_tokens=150,
            timeout_sec=300.0,
            repo_root=temp_repo,
        )
        self.assertTrue(ok_res["prompt_changed"])

    def test_experiment_d_baseline_protection_and_phase74_parity(self):
        # Approved strict & legacy baselines intact
        strict_base = load_and_validate_artifact(STRICT_BASELINE_PATH, expected_artifact_type="baseline")
        self.assertEqual(
            strict_base.integrity_sha256,
            "6f851383e7dee112403ee237cc26c54b1da1e2fe05c354bd6f2c919bdbe935d1",
        )
        self.assertEqual(strict_base.summary.composite_accuracy, 32.0)

        legacy_base = load_and_validate_artifact(LEGACY_BASELINE_PATH, expected_artifact_type="baseline")
        self.assertEqual(
            legacy_base.integrity_sha256,
            "60eb023d06db742936a7ae4bf9f808d1aea67f187b20f58ca08496888f72dc2a",
        )

        # Original v1.yaml preserved & workflow default stays prompt/v1.yaml
        self.assertEqual(
            compute_file_sha256(V1_PROMPT_PATH),
            "4a11bade4192f56583cb7bd3ad4b9cefc7c63d9f37f528ffdfd6a754355e3f58",
        )
        wf = yaml.safe_load(Path(".github/workflows/prompt-regression.yml").read_text(encoding="utf-8"))
        on_cfg = wf.get("on") if "on" in wf else wf.get(True)
        self.assertEqual(on_cfg["workflow_dispatch"]["inputs"]["prompt_path"]["default"], "prompt/v1.yaml")
        self.assertEqual(validate_prompt_path_within_dir("prompt/experiments/v1_degraded_bias.yaml"), "prompt/experiments/v1_degraded_bias.yaml")

        # Historical DBs immutable
        expected_db_counts = {
            "data/evaluation.db": (5, 25),
            "data/validation.db": (18, 495),
            "data/validation_phase7.db": (1, 50),
        }
        for db_path, (exp_runs, exp_cases) in expected_db_counts.items():
            conn = sqlite3.connect(db_path)
            r = conn.execute("SELECT COUNT(*) FROM evaluation_runs").fetchone()[0]
            c = conn.execute("SELECT COUNT(*) FROM case_results").fetchone()[0]
            conn.close()
            self.assertEqual((r, c), (exp_runs, exp_cases), f"DB modified: {db_path}")

        # Experiment A & B artifacts verified and compatible with baseline
        exp_a = load_and_validate_artifact(
            Path("reports/validation/phase7_4/exp_a_candidate.json"), expected_artifact_type="evaluation"
        )
        exp_b = load_and_validate_artifact(
            Path("reports/validation/phase7_4/exp_b_candidate.json"), expected_artifact_type="evaluation"
        )
        compat_a = verify_baseline_compatibility(strict_base, exp_a, allow_missing_digest=False)
        compat_b = verify_baseline_compatibility(strict_base, exp_b, allow_missing_digest=False)
        self.assertFalse(compat_a["prompt_changed"])
        self.assertTrue(compat_b["prompt_changed"])
        self.assertEqual(compat_a["comparison_confidence"], "strict")
        self.assertEqual(compat_b["comparison_confidence"], "strict")
