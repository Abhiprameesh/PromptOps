import argparse
import asyncio
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

from app.core.schemas import GitHubIssue
from app.evaluation.provenance import (
    ProvenanceValidationError,
    build_evaluation_artifact,
    collect_environment_info,
    load_and_validate_artifact,
    save_artifact,
    validate_dataset_file,
    validate_prompt_file,
)
from app.evaluation.runner import EvaluationRunner
from app.llm.client import (
    ModelNotInstalledError,
    OllamaClient,
    OllamaTimeoutError,
    OllamaUnavailableError,
)
from app.llm.formatter import build_user_prompt
from app.llm.parser import parse_llm_response
from app.services.inference import InferenceService
from app.storage.database import Database


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="PromptOps Production CI Evaluation Runner",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--prompt",
        type=Path,
        required=True,
        help="Path to candidate prompt YAML file.",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        required=True,
        help="Path to golden dataset JSON file.",
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Ollama model identifier to evaluate (selected independently of prompt YAML).",
    )
    parser.add_argument(
        "--db-path",
        type=Path,
        required=True,
        help="Target SQLite database path for persisting the candidate run.",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        required=True,
        help="Output path for the self-contained JSON evaluation provenance artifact.",
    )
    parser.add_argument(
        "--warmup",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Execute one isolated warm-up inference (excluded from metrics) before evaluation.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Optional override for sampling temperature.",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="Optional override for max output tokens (num_predict).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=120.0,
        help="Per-request Ollama HTTP timeout in seconds.",
    )
    parser.add_argument(
        "--ollama-host",
        type=str,
        default=None,
        help="Optional Ollama server URL override.",
    )
    parser.add_argument(
        "--expected-model-digest",
        type=str,
        default=None,
        help="Optional expected model digest (rejected with exit code 2 before inference if mismatched).",
    )
    parser.add_argument(
        "--require-digest",
        action="store_true",
        help="Require non-empty model_digest before and after evaluation (exits with code 2 if missing).",
    )
    return parser.parse_args()


async def execute_ci_evaluation(
    prompt_path: Path,
    dataset_path: Path,
    model: str,
    db_path: Path,
    json_out: Path,
    warmup: bool = False,
    temperature: Optional[float] = None,
    max_tokens: Optional[int] = None,
    timeout: float = 120.0,
    ollama_host: Optional[str] = None,
    client: Optional[OllamaClient] = None,
    expected_model_digest: Optional[str] = None,
    require_digest: bool = False,
) -> Dict[str, Any]:
    """
    Execute a full CI evaluation run with provenance tracking, health checks,
    optional warm-up isolation, atomic DB persistence, and JSON artifact verification.
    """
    # 1 & 2. Validate prompt/dataset and compute exact SHA-256 hashes
    prompt_cfg, prompt_sha, _ = validate_prompt_file(prompt_path)
    dataset, dataset_sha, _ = validate_dataset_file(dataset_path)

    # 3 & 5. Apply independent model and inference parameter overrides
    effective_temp = float(temperature) if temperature is not None else float(prompt_cfg.temperature)
    effective_max_tokens = int(max_tokens) if max_tokens is not None else int(prompt_cfg.max_tokens)
    if effective_temp < 0.0:
        raise ProvenanceValidationError(f"Invalid negative temperature: {effective_temp}")
    if effective_max_tokens <= 0:
        raise ProvenanceValidationError(f"Invalid non-positive max_tokens: {effective_max_tokens}")

    effective_cfg = prompt_cfg.model_copy(
        update={
            "model": model,
            "temperature": effective_temp,
            "max_tokens": effective_max_tokens,
        }
    )

    # 4. Verify Ollama availability, model installation, and pre-inference model digest
    ollama_client = client if client is not None else OllamaClient(timeout=timeout, host=ollama_host)
    health = await ollama_client.check_health(model=model)
    model_digest = (health.get("model_digest") or "").strip() or None
    if (require_digest or expected_model_digest) and not model_digest:
        raise ProvenanceValidationError(
            f"Strict CI evaluation requires a non-empty model_digest for '{model}', got None."
        )
    if expected_model_digest and model_digest != expected_model_digest.strip():
        raise ProvenanceValidationError(
            f"Pre-inference model digest mismatch for '{model}': "
            f"expected baseline digest '{expected_model_digest.strip()}', live Ollama digest '{model_digest}'."
        )

    # 6 & 7. Optional isolated warm-up inference (never included in EvaluationResult)
    warmup_info: Dict[str, Any] = {
        "executed": False,
        "excluded_from_metrics": True,
        "latency_ms": None,
        "parsed_successfully": None,
    }
    if warmup:
        warmup_issue = GitHubIssue(
            title="CI warm-up health check",
            body="Automated model warm-up inference excluded from benchmark metrics.",
        )
        w_start = time.perf_counter()
        raw_warmup = await ollama_client.generate(
            effective_cfg,
            build_user_prompt(warmup_issue, effective_cfg),
        )
        w_lat = round((time.perf_counter() - w_start) * 1000.0, 2)
        parsed_ok = False
        try:
            parse_llm_response(raw_warmup)
            parsed_ok = True
        except Exception:
            parsed_ok = False
        warmup_info = {
            "executed": True,
            "excluded_from_metrics": True,
            "latency_ms": w_lat,
            "parsed_successfully": parsed_ok,
        }

    # 8 & 9. Execute complete evaluation (failed cases remain in denominator)
    service = InferenceService(client=ollama_client)
    runner = EvaluationRunner(service=service)

    started_at = datetime.now().isoformat()
    t0 = time.perf_counter()
    eval_result = await runner.evaluate(dataset=dataset, prompt_config=effective_cfg)
    duration_sec = round(time.perf_counter() - t0, 3)
    completed_at = datetime.now().isoformat()

    expected_count = len(dataset.cases)
    if eval_result.total_cases != expected_count or len(eval_result.case_results) != expected_count:
        raise RuntimeError(
            f"Incomplete evaluation: expected {expected_count} cases, "
            f"recorded total={eval_result.total_cases}, case_results={len(eval_result.case_results)}."
        )

    # 9b. Verify post-inference model digest did not change mid-run
    post_health = await ollama_client.check_health(model=model)
    post_model_digest = (post_health.get("model_digest") or "").strip() or None
    if model_digest and post_model_digest != model_digest:
        raise ProvenanceValidationError(
            f"Post-inference model digest verification failed for '{model}': "
            f"pre='{model_digest}' vs post='{post_model_digest}'. Rejecting potentially mixed run."
        )

    # 10. Persist to explicitly supplied database (never defaults to data/evaluation.db)
    try:
        with Database(db_path) as db:
            run_id = db.save_run(eval_result, effective_cfg.version, effective_cfg.model)
            persisted_run = db.get_extended_run_by_id(run_id)
            persisted_cases = db.get_extended_case_results(run_id)
    except Exception as exc:
        raise RuntimeError(f"Database persistence failed for '{db_path}': {exc}") from exc

    if persisted_run is None or len(persisted_cases) != expected_count:
        raise RuntimeError(
            f"Database verification failed for run #{run_id}: expected {expected_count} persisted cases, "
            f"found {len(persisted_cases) if persisted_cases else 0}."
        )

    # 11. Build and export JSON provenance artifact
    env_info = collect_environment_info(inference_backend="ollama")
    artifact = build_evaluation_artifact(
        run_id=run_id,
        eval_result=eval_result,
        prompt_config=effective_cfg,
        prompt_path=prompt_path,
        prompt_sha256=prompt_sha,
        dataset=dataset,
        dataset_path=dataset_path,
        dataset_sha256=dataset_sha,
        started_at=started_at,
        completed_at=completed_at,
        duration_sec=duration_sec,
        environment=env_info,
        model_digest=model_digest,
        timeout_sec=timeout,
        warmup_info=warmup_info,
        artifact_type="evaluation",
    )

    try:
        saved_path = save_artifact(artifact, json_out)
        verified_artifact = load_and_validate_artifact(saved_path, expected_artifact_type="evaluation")
    except Exception as exc:
        raise RuntimeError(f"JSON provenance export/verification failed for '{json_out}': {exc}") from exc

    # 12. Verify exported artifact matches persisted SQLite run
    if (
        verified_artifact.provenance.run_id != persisted_run[0]
        or verified_artifact.summary.total_cases != persisted_run[4]
        or verified_artifact.summary.accuracy != persisted_run[7]
        or len(verified_artifact.case_results) != len(persisted_cases)
    ):
        raise RuntimeError("Artifact parity check failed against persisted SQLite run record.")

    return {
        "run_id": run_id,
        "artifact_path": str(saved_path),
        "prompt_path": Path(prompt_path).as_posix(),
        "prompt_sha256": prompt_sha,
        "dataset_sha256": dataset_sha,
        "model": effective_cfg.model,
        "model_digest": model_digest,
        "post_model_digest": post_model_digest,
        "total_cases": verified_artifact.summary.total_cases,
        "accuracy": verified_artifact.summary.accuracy,
        "category_accuracy": verified_artifact.summary.category_accuracy,
        "priority_accuracy": verified_artifact.summary.priority_accuracy,
        "avg_latency_ms": verified_artifact.summary.avg_latency_ms,
        "duration_sec": duration_sec,
        "warmup": warmup_info,
    }


def main() -> int:
    args = parse_args()

    print("=" * 75)
    print("PROMPTOPS CI EVALUATION RUNNER")
    print("=" * 75)
    print(f"Prompt   : {args.prompt}")
    print(f"Dataset  : {args.dataset}")
    print(f"Model    : {args.model}")
    print(f"DB Path  : {args.db_path}")
    print(f"JSON Out : {args.json_out}")
    print(f"Warmup   : {args.warmup} | Timeout: {args.timeout}s")
    print("-" * 75)

    try:
        summary = asyncio.run(
            execute_ci_evaluation(
                prompt_path=args.prompt,
                dataset_path=args.dataset,
                model=args.model,
                db_path=args.db_path,
                json_out=args.json_out,
                warmup=args.warmup,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
                timeout=args.timeout,
                ollama_host=args.ollama_host,
                expected_model_digest=args.expected_model_digest,
                require_digest=args.require_digest,
            )
        )
    except (ProvenanceValidationError,) as exc:
        print(f"CONFIGURATION / VALIDATION ERROR: {exc}", file=sys.stderr)
        return 2
    except (OllamaUnavailableError, ModelNotInstalledError, OllamaTimeoutError) as exc:
        print(f"INFRASTRUCTURE / OLLAMA ERROR: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"EVALUATION EXECUTION ERROR: {exc}", file=sys.stderr)
        return 1

    print(f"Run ID           : #{summary['run_id']}")
    print(f"Prompt SHA-256   : {summary['prompt_sha256']}")
    print(f"Dataset SHA-256  : {summary['dataset_sha256']}")
    print(f"Cases Evaluated  : {summary['total_cases']}")
    print(f"Composite Acc    : {summary['accuracy']:.2f}%")
    print(f"Category Acc     : {summary['category_accuracy']:.2f}%")
    print(f"Priority Acc     : {summary['priority_accuracy']:.2f}%")
    print(f"Avg Req Latency  : {summary['avg_latency_ms']:.2f} ms (incl. semaphore queue)")
    print(f"Wall Duration    : {summary['duration_sec']:.2f} s")
    print(f"Artifact Export  : {summary['artifact_path']}")
    print("=" * 75)
    return 0


if __name__ == "__main__":
    sys.exit(main())
