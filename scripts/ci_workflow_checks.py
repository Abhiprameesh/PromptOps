import argparse
import asyncio
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:")


def validate_prompt_path_within_dir(
    prompt_input: str,
    repo_root: Optional[Path] = None,
) -> str:
    """
    Strictly validate that a candidate prompt path resolves to an existing YAML file
    inside the repository's `prompt/` directory without path traversal or fallback.
    Returns the canonical repository-relative POSIX path (e.g. 'prompt/v1.yaml').
    """
    from app.evaluation.provenance import ProvenanceValidationError

    if prompt_input is None or not isinstance(prompt_input, str):
        raise ProvenanceValidationError("Prompt path must be a non-empty string.")

    raw = prompt_input.strip()
    if not raw:
        raise ProvenanceValidationError(
            "Empty prompt path rejected: no silent fallback to another prompt is permitted."
        )
    if "\x00" in raw:
        raise ProvenanceValidationError("Invalid NUL byte in prompt path.")
    if "\\" in raw:
        raise ProvenanceValidationError(
            f"Backslashes are not permitted in workflow prompt path '{raw}'; use POSIX 'prompt/<file>.yaml'."
        )
    if raw.startswith("/") or WINDOWS_DRIVE_RE.match(raw) or Path(raw).is_absolute():
        raise ProvenanceValidationError(
            f"Absolute prompt path '{raw}' is forbidden; path must be relative inside 'prompt/'."
        )

    parts = [p for p in raw.split("/") if p]
    if not parts or parts[0] != "prompt" or any(part in (".", "..") for part in parts):
        raise ProvenanceValidationError(
            f"Rejected prompt path '{raw}': path must stay strictly inside 'prompt/' without '.' or '..' segments."
        )

    root = (repo_root or Path.cwd()).resolve()
    prompts_dir = (root / "prompt").resolve()
    candidate = root.joinpath(*parts)

    if candidate.is_symlink():
        raise ProvenanceValidationError(f"Symlink prompt path is not permitted: '{raw}'.")

    resolved = candidate.resolve()
    try:
        resolved.relative_to(prompts_dir)
    except ValueError as exc:
        raise ProvenanceValidationError(
            f"Resolved prompt path escapes 'prompt/' directory: '{raw}'."
        ) from exc

    if not resolved.is_file():
        raise ProvenanceValidationError(f"Candidate prompt file does not exist: '{raw}'.")
    if resolved.suffix not in (".yaml", ".yml"):
        raise ProvenanceValidationError(f"Candidate prompt must be a .yaml/.yml file: '{raw}'.")

    return resolved.relative_to(root).as_posix()


def verify_preflight_compatibility(
    baseline_path: Path,
    prompt_input: str,
    dataset_path: Path,
    model: str,
    temperature: float,
    max_tokens: int,
    timeout_sec: float,
    repo_root: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Enforce mandatory pre-inference validation and baseline compatibility checks before
    running any Ollama inference. Prompt SHA-256 differences remain explicitly allowed.
    """
    from app.evaluation.provenance import (
        CompatibilityError,
        ProvenanceValidationError,
        load_and_validate_artifact,
        validate_dataset_file,
        validate_prompt_file,
    )

    if timeout_sec <= 0 or timeout_sec > 3600:
        raise ProvenanceValidationError(
            f"Invalid timeout_sec={timeout_sec}: must be > 0 and <= 3600 seconds."
        )

    root = (repo_root or Path.cwd()).resolve()
    canonical_prompt = validate_prompt_path_within_dir(prompt_input, repo_root=root)
    prompt_file = root / canonical_prompt

    baseline = load_and_validate_artifact(Path(baseline_path), expected_artifact_type="baseline")
    b_prov = baseline.provenance

    if b_prov.provenance_status != "strict_reproducible":
        raise CompatibilityError(
            f"Strict CI gate requires a 'strict_reproducible' baseline, got '{b_prov.provenance_status}'."
        )

    baseline_digest = (b_prov.inference_config.model_digest or "").strip() or None
    if not baseline_digest:
        raise CompatibilityError("Strict CI baseline is missing required model_digest.")

    prompt_cfg, prompt_sha, _ = validate_prompt_file(prompt_file)
    dataset, dataset_sha, _ = validate_dataset_file(Path(dataset_path))

    errors = []
    if b_prov.inference_config.model != model:
        errors.append(
            f"Model mismatch before inference: baseline='{b_prov.inference_config.model}' vs configured='{model}'."
        )
    if b_prov.dataset.sha256 != dataset_sha:
        errors.append(
            f"Dataset SHA-256 mismatch before inference: baseline='{b_prov.dataset.sha256}' vs dataset='{dataset_sha}'."
        )
    if b_prov.dataset.expected_cases != len(dataset.cases):
        errors.append(
            f"Dataset case count mismatch before inference: baseline={b_prov.dataset.expected_cases} vs dataset={len(dataset.cases)}."
        )
    if float(b_prov.inference_config.temperature) != float(temperature):
        errors.append(
            f"Temperature mismatch before inference: baseline={b_prov.inference_config.temperature} vs configured={temperature}."
        )
    if int(b_prov.inference_config.max_tokens) != int(max_tokens):
        errors.append(
            f"Max tokens mismatch before inference: baseline={b_prov.inference_config.max_tokens} vs configured={max_tokens}."
        )
    if b_prov.inference_config.output_schema != dict(prompt_cfg.output_schema):
        errors.append(
            f"Output schema mismatch before inference: baseline={b_prov.inference_config.output_schema} vs prompt={prompt_cfg.output_schema}."
        )

    if errors:
        raise CompatibilityError(" | ".join(errors))

    return {
        "validated_prompt_path": canonical_prompt,
        "prompt_sha256": prompt_sha,
        "dataset_sha256": dataset_sha,
        "baseline_digest": baseline_digest,
        "prompt_changed": prompt_sha != b_prov.prompt.sha256,
    }


async def verify_ollama_live_digest(
    model: str,
    expected_digest: str,
    ollama_host: Optional[str] = None,
    client: Optional[Any] = None,
) -> str:
    """Verify Ollama availability, installed model, non-empty digest, and exact digest match."""
    from app.evaluation.provenance import CompatibilityError

    if client is None:
        from app.llm.client import OllamaClient

        client = OllamaClient(host=ollama_host)
    ollama = client
    health = await ollama.check_health(model=model)
    live_digest = (health.get("model_digest") or "").strip() or None
    if not health.get("available") or not health.get("model_installed") or not live_digest:
        raise CompatibilityError(
            f"Ollama health check failed for '{model}': missing availability or model_digest ({live_digest!r})."
        )
    if live_digest != expected_digest.strip():
        raise CompatibilityError(
            f"Model digest mismatch before inference: baseline='{expected_digest.strip()}' vs live='{live_digest}'."
        )
    return live_digest


def verify_post_eval_candidate(
    baseline_path: Path,
    candidate_path: Path,
    expected_prompt_path: str,
    expected_prompt_sha256: str,
    expected_dataset_sha256: str,
    expected_model_digest: str,
) -> Dict[str, Any]:
    """
    Verify post-evaluation artifact consistency: exact prompt path/SHA, dataset SHA,
    and model digest parity with pre-inference & strict baseline provenance.
    """
    from app.evaluation.provenance import CompatibilityError, load_and_validate_artifact

    baseline = load_and_validate_artifact(Path(baseline_path), expected_artifact_type="baseline")
    candidate = load_and_validate_artifact(Path(candidate_path), expected_artifact_type="evaluation")
    c_prov = candidate.provenance
    b_digest = (baseline.provenance.inference_config.model_digest or "").strip() or None

    errors = []
    if c_prov.prompt.path != expected_prompt_path:
        errors.append(
            f"Candidate prompt path mismatch: expected='{expected_prompt_path}', recorded='{c_prov.prompt.path}'."
        )
    if c_prov.prompt.sha256 != expected_prompt_sha256:
        errors.append(
            f"Candidate prompt SHA-256 mismatch: expected='{expected_prompt_sha256}', recorded='{c_prov.prompt.sha256}'."
        )
    if c_prov.dataset.sha256 != expected_dataset_sha256:
        errors.append(
            f"Candidate dataset SHA-256 mismatch: expected='{expected_dataset_sha256}', recorded='{c_prov.dataset.sha256}'."
        )
    c_digest = (c_prov.inference_config.model_digest or "").strip() or None
    if not c_digest:
        errors.append("Candidate evaluation artifact is missing model_digest.")
    elif c_digest != expected_model_digest or c_digest != b_digest:
        errors.append(
            f"Candidate model_digest mismatch: baseline='{b_digest}', pre='{expected_model_digest}', candidate='{c_digest}'."
        )

    if errors:
        raise CompatibilityError(" | ".join(errors))

    return {
        "prompt_path": c_prov.prompt.path,
        "prompt_sha256": c_prov.prompt.sha256,
        "model_digest": c_digest,
    }


def resolve_workflow_exit_code(
    preflight_ok: bool,
    health_ok: bool,
    eval_exit: Optional[int],
    post_verify_ok: bool,
    gate_exit: Optional[int],
) -> Dict[str, Any]:
    """
    Map individual CI workflow phase outcomes into unambiguous Phase 7.3.1 exit codes:
      - 0: Evaluation and strict regression gate passed
      - 1: Genuine regression detected by scripts/check_regression.py
      - 2: Any preflight, Ollama, digest, compatibility, or incomplete-eval infra failure
    """
    if not preflight_ok:
        return {"exit_code": 2, "status": "INFRASTRUCTURE_OR_COMPATIBILITY_ERROR", "reason": "Preflight validation or baseline compatibility failed."}
    if not health_ok:
        return {"exit_code": 2, "status": "INFRASTRUCTURE_OR_COMPATIBILITY_ERROR", "reason": "Ollama health check or pre-inference digest check failed."}
    if eval_exit != 0:
        return {"exit_code": 2, "status": "INFRASTRUCTURE_OR_EVALUATION_ERROR", "reason": f"Evaluation runner failed cleanly before gate (eval_exit={eval_exit})."}
    if not post_verify_ok:
        return {"exit_code": 2, "status": "INFRASTRUCTURE_OR_COMPATIBILITY_ERROR", "reason": "Post-inference provenance or digest verification failed."}
    if gate_exit == 0:
        return {"exit_code": 0, "status": "PASSED", "reason": "Evaluation and strict regression gate passed."}
    if gate_exit == 1:
        return {"exit_code": 1, "status": "REGRESSION_DETECTED", "reason": "Strict regression gate detected performance degradation."}
    return {"exit_code": 2, "status": "INFRASTRUCTURE_OR_COMPATIBILITY_ERROR", "reason": f"Regression gate compatibility/configuration error (gate_exit={gate_exit})."}


def _write_github_output(values: Dict[str, str]) -> None:
    gh_out = os.environ.get("GITHUB_OUTPUT")
    if not gh_out:
        return
    with open(gh_out, "a", encoding="utf-8") as f:
        for k, v in values.items():
            f.write(f"{k}={v}\n")


def render_github_step_summary(
    resolution: Dict[str, Any],
    candidate_path: Optional[Path] = None,
    regression_path: Optional[Path] = None,
) -> str:
    """
    Build the Markdown summary for $GITHUB_STEP_SUMMARY directly from verified
    evaluation and check_regression.py JSON schemas.
    """
    lines: List[str] = [
        "## PromptOps CI Regression Report",
        "",
        f"- **Final Gate Status:** `{resolution['status']}` (`exit={resolution['exit_code']}`)",
        f"- **Outcome Detail:** {resolution['reason']}",
    ]

    if candidate_path is not None and Path(candidate_path).is_file():
        cand = json.loads(Path(candidate_path).read_text(encoding="utf-8"))
        prov = cand["provenance"]
        summ = cand["summary"]
        lines.extend([
            "",
            "### Provenance & Execution",
            f"- **Model:** `{prov['inference_config']['model']}`",
            f"- **Model Digest:** `{prov['inference_config'].get('model_digest')}`",
            f"- **Prompt:** `{prov['prompt']['path']}` (`{prov['prompt']['version']}`, `sha256={prov['prompt']['sha256']}`)",
            f"- **Dataset:** `{prov['dataset']['path']}` (`{prov['dataset']['version']}`, `sha256={prov['dataset']['sha256']}`)",
            f"- **Cases:** `{prov['completed_cases']}/{prov['expected_cases']}` (failed cases: `{summ['failed_cases']}`)",
            f"- **Wall-Clock Duration:** `{prov['duration_sec']}s` (reported separately from queued `avg_latency_ms={summ['avg_latency_ms']:.2f}ms`; latency excluded from quality gate/status)",
            "",
            "### Candidate Summary Metrics",
            f"- **Composite Accuracy:** `{summ['composite_accuracy']:.2f}%`",
            f"- **Category Accuracy:** `{summ['category_accuracy']:.2f}%`",
            f"- **Priority Accuracy:** `{summ['priority_accuracy']:.2f}%`",
        ])

    if regression_path is not None and Path(regression_path).is_file():
        reg = json.loads(Path(regression_path).read_text(encoding="utf-8"))
        reg_prov = reg.get("provenance") or {}
        lines.extend([
            "",
            "### Regression Comparison",
            f"- **Status:** `{reg.get('status')}` (severity=`{reg.get('severity')}`, gate_outcome=`{reg.get('gate_outcome')}`, latency_included=`{reg.get('latency_included')}`)",
            f"- **Comparison Confidence:** `{reg_prov.get('comparison_confidence', 'unknown')}` (digest_verified=`{reg_prov.get('model_digest_verified')}`)",
            f"- **Baseline ID:** `{reg_prov.get('baseline_id')}`",
            f"- **Recommended Action:** {reg.get('recommended_action')}",
        ])
        metrics_comp = reg.get("metrics_comparison") or {}
        table_rows = []
        for key, label, suffix in (
            ("composite_accuracy", "Composite Accuracy", "%"),
            ("category_accuracy", "Category Accuracy", "%"),
            ("priority_accuracy", "Priority Accuracy", "%"),
            ("avg_latency_ms", "Avg Latency (Excluded)", " ms"),
        ):
            m = metrics_comp.get(key)
            if not m or m.get("previous") is None or m.get("current") is None:
                continue
            delta_val = m.get("delta")
            delta_str = f"{delta_val:+.2f}{suffix}" if delta_val is not None else "N/A"
            table_rows.append(
                f"| {label} | {m['previous']:.2f}{suffix} | {m['current']:.2f}{suffix} | {delta_str} | `{str(m.get('status', '')).upper()}` |"
            )
        if table_rows:
            lines.extend([
                "",
                "| Metric | Baseline | Candidate | Delta | Metric Status |",
                "|---|---:|---:|---:|---|",
                *table_rows,
            ])

    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="PromptOps CI Workflow Security & Provenance Checks")
    sub = parser.add_subparsers(dest="command", required=True)

    p_pre = sub.add_parser("preflight")
    p_pre.add_argument("--baseline", type=Path, required=True)
    p_pre.add_argument("--prompt", type=str, required=True)
    p_pre.add_argument("--dataset", type=Path, required=True)
    p_pre.add_argument("--model", type=str, required=True)
    p_pre.add_argument("--temperature", type=float, required=True)
    p_pre.add_argument("--max-tokens", type=int, required=True)
    p_pre.add_argument("--timeout", type=float, required=True)

    p_health = sub.add_parser("check-ollama-digest")
    p_health.add_argument("--model", type=str, required=True)
    p_health.add_argument("--expected-digest", type=str, required=True)
    p_health.add_argument("--ollama-host", type=str, default=None)

    p_post = sub.add_parser("post-verify")
    p_post.add_argument("--baseline", type=Path, required=True)
    p_post.add_argument("--candidate", type=Path, required=True)
    p_post.add_argument("--expected-prompt-path", type=str, required=True)
    p_post.add_argument("--expected-prompt-sha", type=str, required=True)
    p_post.add_argument("--expected-dataset-sha", type=str, required=True)
    p_post.add_argument("--expected-digest", type=str, required=True)

    args = parser.parse_args()
    from app.evaluation.provenance import CompatibilityError, ProvenanceValidationError

    try:
        if args.command == "preflight":
            info = verify_preflight_compatibility(
                baseline_path=args.baseline,
                prompt_input=args.prompt,
                dataset_path=args.dataset,
                model=args.model,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
                timeout_sec=args.timeout,
            )
            _write_github_output(
                {
                    "validated_prompt_path": info["validated_prompt_path"],
                    "prompt_sha256": info["prompt_sha256"],
                    "dataset_sha256": info["dataset_sha256"],
                    "baseline_digest": info["baseline_digest"],
                }
            )
            print(f"[PASS] Preflight validated: prompt={info['validated_prompt_path']} sha256={info['prompt_sha256'][:12]}... digest={info['baseline_digest'][:12]}...")
            return 0

        if args.command == "check-ollama-digest":
            digest = asyncio.run(
                verify_ollama_live_digest(
                    model=args.model,
                    expected_digest=args.expected_digest,
                    ollama_host=args.ollama_host,
                )
            )
            _write_github_output({"live_digest": digest})
            print(f"[PASS] Live Ollama digest verified for '{args.model}': {digest}")
            return 0

        if args.command == "post-verify":
            res = verify_post_eval_candidate(
                baseline_path=args.baseline,
                candidate_path=args.candidate,
                expected_prompt_path=args.expected_prompt_path,
                expected_prompt_sha256=args.expected_prompt_sha,
                expected_dataset_sha256=args.expected_dataset_sha,
                expected_model_digest=args.expected_digest,
            )
            print(f"[PASS] Post-evaluation artifact parity verified: prompt={res['prompt_path']} digest={res['model_digest'][:12]}...")
            return 0

    except (ProvenanceValidationError, CompatibilityError) as exc:
        print(f"[FAIL] Strict CI workflow check failed: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"[FAIL] Infrastructure error in CI workflow check: {exc}", file=sys.stderr)
        return 2

    return 2


if __name__ == "__main__":
    sys.exit(main())
