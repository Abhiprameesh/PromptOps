import hashlib
import json
import platform
import string
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple

from pydantic import BaseModel, Field

from app.core.config import PromptConfig, load_prompt_config
from app.evaluation.loader import load_dataset
from app.evaluation.results import CaseResult, EvaluationResult
from app.evaluation.schema import GoldenDataset
from app.storage.database import Database

ARTIFACT_SCHEMA_VERSION = "1.0"
REQUIRED_PROMPT_PLACEHOLDERS = {"title", "body"}
SUPPORTED_PROMPT_PLACEHOLDERS = {"title", "body"}
REQUIRED_OUTPUT_SCHEMA_KEYS = {"category", "priority", "summary"}

EvidenceClassification = Literal[
    "captured_contemporaneously",
    "recorded_historically",
    "reconstructed_from_artifacts",
    "supplied_manually",
    "verified_current_env_only",
    "unknown_unverifiable",
]
ProvenanceStatus = Literal["strict_reproducible", "legacy_partial_provenance"]


class ProvenanceValidationError(ValueError):
    """Raised when a prompt, dataset, evaluation artifact, or baseline fails validation."""


class CompatibilityError(ValueError):
    """Raised when baseline and candidate artifacts are incompatible for comparison."""


def compute_file_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest from the exact bytes of a file."""
    file_path = Path(path)
    if not file_path.is_file():
        raise ProvenanceValidationError(f"File not found for hashing: {file_path}")
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(8192):
            h.update(chunk)
    return h.hexdigest()


def compute_canonical_sha256(payload: Dict[str, Any]) -> str:
    """Compute deterministic SHA-256 hex digest of a JSON-serializable dictionary."""
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def get_ollama_cli_version() -> str:
    """Return local `ollama --version` string if available, else 'unavailable'."""
    try:
        out = subprocess.check_output(["ollama", "--version"], text=True, timeout=5)
        return out.strip()
    except Exception:
        return "unavailable"


def collect_environment_info(
    inference_backend: str = "ollama",
    backend_version: Optional[str] = None,
) -> Dict[str, str]:
    """Capture host Python, OS, and inference backend version metadata."""
    return {
        "python_version": sys.version.split()[0],
        "os_platform": platform.platform(),
        "inference_backend": inference_backend,
        "backend_version": backend_version or get_ollama_cli_version(),
    }


def extract_template_placeholders(template: str) -> List[str]:
    """Extract format field names from a Python format template string."""
    formatter = string.Formatter()
    fields: List[str] = []
    for _, field_name, _, _ in formatter.parse(template):
        if field_name is not None:
            # Strip attribute/index accessors if someone writes {title.strip}
            root_name = field_name.split(".")[0].split("[")[0]
            fields.append(root_name)
    return fields


def validate_prompt_file(prompt_path: Path) -> Tuple[PromptConfig, str, Dict[str, Any]]:
    """
    Load and strictly validate a prompt YAML file without modifying it.
    Checks Pydantic PromptConfig fields, template placeholders, and output schema.
    Returns (PromptConfig, sha256, validation_details).
    """
    path = Path(prompt_path)
    if not path.is_file():
        raise ProvenanceValidationError(f"Prompt file not found: {path}")

    sha256 = compute_file_sha256(path)

    try:
        config = load_prompt_config(str(path))
    except Exception as exc:
        raise ProvenanceValidationError(f"Failed to parse PromptConfig from '{path}': {exc}") from exc

    if not config.version or not config.version.strip():
        raise ProvenanceValidationError(f"Prompt '{path}' has an empty 'version' field.")
    if not config.name or not config.name.strip():
        raise ProvenanceValidationError(f"Prompt '{path}' has an empty 'name' field.")
    if not config.model or not config.model.strip():
        raise ProvenanceValidationError(f"Prompt '{path}' has an empty 'model' field.")
    if config.temperature < 0.0:
        raise ProvenanceValidationError(
            f"Prompt '{path}' has invalid negative temperature: {config.temperature}"
        )
    if config.max_tokens <= 0:
        raise ProvenanceValidationError(
            f"Prompt '{path}' has invalid non-positive max_tokens: {config.max_tokens}"
        )
    if not config.system_prompt or not config.system_prompt.strip():
        raise ProvenanceValidationError(f"Prompt '{path}' has an empty 'system_prompt'.")
    if not config.user_prompt_template or not config.user_prompt_template.strip():
        raise ProvenanceValidationError(f"Prompt '{path}' has an empty 'user_prompt_template'.")

    try:
        observed_placeholders = set(extract_template_placeholders(config.user_prompt_template))
    except ValueError as exc:
        raise ProvenanceValidationError(
            f"Prompt '{path}' has malformed format syntax in 'user_prompt_template': {exc}"
        ) from exc

    missing_placeholders = sorted(REQUIRED_PROMPT_PLACEHOLDERS - observed_placeholders)
    if missing_placeholders:
        raise ProvenanceValidationError(
            f"Prompt '{path}' is missing required template placeholder(s): {missing_placeholders}"
        )

    unsupported_placeholders = sorted(observed_placeholders - SUPPORTED_PROMPT_PLACEHOLDERS)
    if unsupported_placeholders:
        raise ProvenanceValidationError(
            f"Prompt '{path}' contains unsupported template placeholder(s): {unsupported_placeholders}. "
            f"Supported placeholders: {sorted(SUPPORTED_PROMPT_PLACEHOLDERS)}"
        )

    output_keys = set(config.output_schema.keys()) if isinstance(config.output_schema, dict) else set()
    missing_schema_keys = sorted(REQUIRED_OUTPUT_SCHEMA_KEYS - output_keys)
    if missing_schema_keys:
        raise ProvenanceValidationError(
            f"Prompt '{path}' output_schema missing required key(s): {missing_schema_keys}"
        )

    details = {
        "path": path.as_posix(),
        "version": config.version,
        "name": config.name,
        "model": config.model,
        "temperature": config.temperature,
        "max_tokens": config.max_tokens,
        "sha256": sha256,
        "placeholders": sorted(observed_placeholders),
        "output_schema": config.output_schema,
    }
    return config, sha256, details


def validate_dataset_file(dataset_path: Path) -> Tuple[GoldenDataset, str, Dict[str, Any]]:
    """
    Load and validate a golden dataset JSON file without modifying labels.
    Returns (GoldenDataset, sha256, validation_details).
    """
    path = Path(dataset_path)
    if not path.is_file():
        raise ProvenanceValidationError(f"Dataset file not found: {path}")

    sha256 = compute_file_sha256(path)

    try:
        dataset = load_dataset(str(path))
    except Exception as exc:
        raise ProvenanceValidationError(f"Failed to validate GoldenDataset '{path}': {exc}") from exc

    if not dataset.cases:
        raise ProvenanceValidationError(f"Dataset '{path}' contains zero test cases.")

    seen_ids = set()
    for case in dataset.cases:
        if not case.id or not case.id.strip():
            raise ProvenanceValidationError(f"Dataset '{path}' contains a case with an empty ID.")
        if case.id in seen_ids:
            raise ProvenanceValidationError(f"Dataset '{path}' contains duplicate case ID '{case.id}'.")
        seen_ids.add(case.id)
        if not case.input.title or not case.input.title.strip():
            raise ProvenanceValidationError(f"Dataset '{path}' case '{case.id}' has empty title.")
        if not case.input.body or not case.input.body.strip():
            raise ProvenanceValidationError(f"Dataset '{path}' case '{case.id}' has empty body.")

    details = {
        "path": path.as_posix(),
        "version": dataset.version,
        "expected_cases": len(dataset.cases),
        "sha256": sha256,
    }
    return dataset, sha256, details


class PromptProvenance(BaseModel):
    path: str
    version: str
    sha256: str


class DatasetProvenance(BaseModel):
    path: str
    version: str
    sha256: str
    expected_cases: int


class InferenceConfigProvenance(BaseModel):
    model: str
    model_digest: Optional[str] = None
    temperature: float
    max_tokens: int
    output_schema: Dict[str, str]
    timeout_sec: Optional[float] = None


class WarmupProvenance(BaseModel):
    executed: bool = False
    excluded_from_metrics: bool = True
    latency_ms: Optional[float] = None
    parsed_successfully: Optional[bool] = None


class EnvironmentProvenance(BaseModel):
    python_version: str
    os_platform: str
    inference_backend: str
    backend_version: str


class EvaluationProvenance(BaseModel):
    run_id: int
    status: Literal["completed", "incomplete", "failed"]
    provenance_status: ProvenanceStatus = "strict_reproducible"
    started_at: str
    completed_at: str
    duration_sec: float
    expected_cases: int
    completed_cases: int
    prompt: PromptProvenance
    dataset: DatasetProvenance
    inference_config: InferenceConfigProvenance
    warmup: WarmupProvenance = Field(default_factory=WarmupProvenance)
    environment: EnvironmentProvenance
    field_evidence: Dict[str, EvidenceClassification] = Field(default_factory=dict)
    provenance_notes: Optional[str] = None
    latency_scope_note: str = (
        "Case latency_ms reflects total request-cycle latency measured from EvaluationRunner task creation "
        "(including asyncio.Semaphore(5) queue wait time) until inference completion, preserving V2 DB parity."
    )


class ApprovalMetadata(BaseModel):
    baseline_id: str
    approved_at: str
    approved_by: str
    source_db: str
    source_run_id: int
    notes: Optional[str] = None


class EvaluationSummary(BaseModel):
    total_cases: int
    passed_cases: int
    failed_cases: int
    accuracy: float
    category_accuracy: Optional[float] = None
    priority_accuracy: Optional[float] = None
    composite_accuracy: Optional[float] = None
    avg_latency_ms: Optional[float] = None
    category_metrics: Optional[Dict[str, Any]] = None
    priority_metrics: Optional[Dict[str, Any]] = None
    difficulty_breakdown: Optional[Dict[str, Any]] = None
    tag_breakdown: Optional[Dict[str, Any]] = None


class EvaluationArtifact(BaseModel):
    schema_version: str = ARTIFACT_SCHEMA_VERSION
    artifact_type: Literal["evaluation", "baseline"]
    provenance: EvaluationProvenance
    summary: EvaluationSummary
    case_results: List[CaseResult]
    approval: Optional[ApprovalMetadata] = None
    integrity_sha256: str = ""

    def compute_integrity_digest(self) -> str:
        payload = self.model_dump(exclude={"integrity_sha256"})
        return compute_canonical_sha256(payload)

    def with_integrity_digest(self) -> "EvaluationArtifact":
        digest = self.compute_integrity_digest()
        return self.model_copy(update={"integrity_sha256": digest})


def build_evaluation_artifact(
    run_id: int,
    eval_result: EvaluationResult,
    prompt_config: PromptConfig,
    prompt_path: Path,
    prompt_sha256: str,
    dataset: GoldenDataset,
    dataset_path: Path,
    dataset_sha256: str,
    started_at: str,
    completed_at: str,
    duration_sec: float,
    environment: Dict[str, str],
    model_digest: Optional[str] = None,
    timeout_sec: Optional[float] = None,
    warmup_info: Optional[Dict[str, Any]] = None,
    artifact_type: Literal["evaluation", "baseline"] = "evaluation",
    approval: Optional[ApprovalMetadata] = None,
    provenance_status: Optional[ProvenanceStatus] = None,
    field_evidence: Optional[Dict[str, EvidenceClassification]] = None,
    provenance_notes: Optional[str] = None,
) -> EvaluationArtifact:
    """Assemble a complete, integrity-hashed EvaluationArtifact from an EvaluationResult."""
    expected_cases = len(dataset.cases)
    completed_cases = len(eval_result.case_results)
    status: Literal["completed", "incomplete", "failed"] = (
        "completed"
        if eval_result.total_cases == expected_cases and completed_cases == expected_cases
        else "incomplete"
    )

    warmup_prov = (
        WarmupProvenance(**warmup_info)
        if warmup_info is not None
        else WarmupProvenance(executed=False, excluded_from_metrics=True)
    )

    resolved_evidence: Dict[str, EvidenceClassification] = dict(field_evidence) if field_evidence else {
        "model": "captured_contemporaneously",
        "model_digest": "captured_contemporaneously" if model_digest else "unknown_unverifiable",
        "prompt": "captured_contemporaneously",
        "dataset": "captured_contemporaneously",
        "temperature": "captured_contemporaneously",
        "max_tokens": "captured_contemporaneously",
        "output_schema": "captured_contemporaneously",
        "case_count": "captured_contemporaneously",
        "status": "captured_contemporaneously",
        "environment": "captured_contemporaneously",
        "warmup": "captured_contemporaneously",
    }

    if provenance_status is not None:
        resolved_status: ProvenanceStatus = provenance_status
    elif model_digest and all(
        v in (
            "captured_contemporaneously",
            "recorded_historically",
            "reconstructed_from_artifacts",
            "supplied_manually",
        )
        for k, v in resolved_evidence.items()
        if k != "approval"
    ):
        resolved_status = "strict_reproducible"
    else:
        resolved_status = "legacy_partial_provenance"

    artifact = EvaluationArtifact(
        schema_version=ARTIFACT_SCHEMA_VERSION,
        artifact_type=artifact_type,
        provenance=EvaluationProvenance(
            run_id=run_id,
            status=status,
            provenance_status=resolved_status,
            started_at=started_at,
            completed_at=completed_at,
            duration_sec=round(float(duration_sec), 3),
            expected_cases=expected_cases,
            completed_cases=completed_cases,
            prompt=PromptProvenance(
                path=Path(prompt_path).as_posix(),
                version=prompt_config.version,
                sha256=prompt_sha256,
            ),
            dataset=DatasetProvenance(
                path=Path(dataset_path).as_posix(),
                version=dataset.version,
                sha256=dataset_sha256,
                expected_cases=expected_cases,
            ),
            inference_config=InferenceConfigProvenance(
                model=prompt_config.model,
                model_digest=model_digest,
                temperature=float(prompt_config.temperature),
                max_tokens=int(prompt_config.max_tokens),
                output_schema=dict(prompt_config.output_schema),
                timeout_sec=timeout_sec,
            ),
            warmup=warmup_prov,
            environment=EnvironmentProvenance(**environment),
            field_evidence=resolved_evidence,
            provenance_notes=provenance_notes,
        ),
        summary=EvaluationSummary(
            total_cases=eval_result.total_cases,
            passed_cases=eval_result.passed_cases,
            failed_cases=eval_result.failed_cases,
            accuracy=eval_result.accuracy,
            category_accuracy=eval_result.category_accuracy,
            priority_accuracy=eval_result.priority_accuracy,
            composite_accuracy=eval_result.composite_accuracy,
            avg_latency_ms=eval_result.avg_latency_ms,
            category_metrics=eval_result.category_metrics,
            priority_metrics=eval_result.priority_metrics,
            difficulty_breakdown=eval_result.difficulty_breakdown,
            tag_breakdown=eval_result.tag_breakdown,
        ),
        case_results=list(eval_result.case_results),
        approval=approval,
    )
    return artifact.with_integrity_digest()


def save_artifact(artifact: EvaluationArtifact, output_path: Path) -> Path:
    """Atomically write an EvaluationArtifact to disk as formatted JSON."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    final_artifact = artifact if artifact.integrity_sha256 else artifact.with_integrity_digest()
    tmp = out.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(final_artifact.model_dump(), f, indent=2)
    tmp.replace(out)
    return out


def load_and_validate_artifact(
    artifact_path: Path,
    expected_artifact_type: Optional[Literal["evaluation", "baseline"]] = None,
    require_complete: bool = True,
) -> EvaluationArtifact:
    """
    Load an evaluation or baseline JSON artifact, validate its Pydantic schema,
    verify its SHA-256 internal integrity digest, and enforce completeness checks.
    """
    path = Path(artifact_path)
    if not path.is_file():
        raise ProvenanceValidationError(f"Artifact file not found: {path}")

    try:
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
    except Exception as exc:
        raise ProvenanceValidationError(f"Invalid JSON in artifact '{path}': {exc}") from exc

    try:
        artifact = EvaluationArtifact.model_validate(raw)
    except Exception as exc:
        raise ProvenanceValidationError(f"Artifact schema validation failed for '{path}': {exc}") from exc

    if not artifact.integrity_sha256:
        raise ProvenanceValidationError(f"Artifact '{path}' is missing integrity_sha256.")

    expected_digest = artifact.compute_integrity_digest()
    if artifact.integrity_sha256 != expected_digest:
        raise ProvenanceValidationError(
            f"Artifact integrity check failed for '{path}': "
            f"recorded {artifact.integrity_sha256[:12]}... != computed {expected_digest[:12]}..."
        )

    if expected_artifact_type is not None and artifact.artifact_type != expected_artifact_type:
        raise ProvenanceValidationError(
            f"Artifact '{path}' has artifact_type='{artifact.artifact_type}', expected '{expected_artifact_type}'."
        )

    if artifact.artifact_type == "baseline" and artifact.approval is None:
        raise ProvenanceValidationError(f"Baseline artifact '{path}' is missing approval metadata.")

    if require_complete:
        prov = artifact.provenance
        if prov.status != "completed":
            raise ProvenanceValidationError(
                f"Artifact '{path}' has status='{prov.status}'; only completed evaluations are accepted."
            )
        if (
            prov.expected_cases <= 0
            or prov.completed_cases != prov.expected_cases
            or artifact.summary.total_cases != prov.expected_cases
            or len(artifact.case_results) != prov.expected_cases
        ):
            raise ProvenanceValidationError(
                f"Artifact '{path}' is incomplete: expected {prov.expected_cases} cases, "
                f"found completed_cases={prov.completed_cases}, total_cases={artifact.summary.total_cases}, "
                f"case_results={len(artifact.case_results)}."
            )

        case_ids = [c.case_id for c in artifact.case_results]
        if len(case_ids) != len(set(case_ids)):
            raise ProvenanceValidationError(f"Artifact '{path}' contains duplicate case_ids.")

    return artifact


def verify_baseline_compatibility(
    baseline: EvaluationArtifact,
    candidate: EvaluationArtifact,
    allow_missing_digest: bool = False,
) -> Dict[str, Any]:
    """
    Ensure candidate and baseline artifacts evaluate the exact same model, dataset,
    inference configuration, and output schema before running regression detection.
    Strict mode (allow_missing_digest=False) requires non-empty matching model_digest
    on both artifacts and rejects legacy partial-provenance baselines.
    Prompt hash changes are explicitly permitted (and expected) when testing modified prompts.
    """
    b_prov = baseline.provenance
    c_prov = candidate.provenance
    errors: List[str] = []

    if b_prov.status != "completed" or b_prov.completed_cases != b_prov.expected_cases:
        errors.append(
            f"Baseline run #{b_prov.run_id} is incomplete (status={b_prov.status}, {b_prov.completed_cases}/{b_prov.expected_cases})."
        )
    if c_prov.status != "completed" or c_prov.completed_cases != c_prov.expected_cases:
        errors.append(
            f"Candidate run #{c_prov.run_id} is incomplete (status={c_prov.status}, {c_prov.completed_cases}/{c_prov.expected_cases})."
        )

    if b_prov.inference_config.model != c_prov.inference_config.model:
        errors.append(
            f"Model mismatch: baseline='{b_prov.inference_config.model}' vs candidate='{c_prov.inference_config.model}'."
        )

    b_dig = (b_prov.inference_config.model_digest or "").strip() or None
    c_dig = (c_prov.inference_config.model_digest or "").strip() or None
    digest_verified = False
    comparison_confidence = "strict"
    confidence_warning: Optional[str] = None

    if b_dig and c_dig:
        if b_dig != c_dig:
            errors.append(f"Model digest mismatch: baseline='{b_dig}' vs candidate='{c_dig}'.")
        elif b_prov.provenance_status != "strict_reproducible" and not allow_missing_digest:
            errors.append(
                f"Baseline run #{b_prov.run_id} has provenance_status='{b_prov.provenance_status}', "
                "which is rejected under strict compatibility checks without explicit fallback."
            )
        else:
            digest_verified = True
    else:
        if not allow_missing_digest:
            errors.append(
                f"Strict model digest check failed: missing model_digest "
                f"(baseline={b_dig!r}, candidate={c_dig!r}). "
                "Missing digest information cannot be treated as a digest match; "
                "enable explicit model-name-only fallback (--allow-missing-digest) or capture a fresh baseline."
            )
        else:
            digest_verified = False
            comparison_confidence = "low_model_name_only"
            confidence_warning = (
                "LOWER CONFIDENCE: Model digest missing on baseline and/or candidate; "
                "compatibility verified by model identifier only."
            )

    if b_prov.dataset.sha256 != c_prov.dataset.sha256:
        errors.append(
            f"Dataset SHA-256 mismatch: baseline='{b_prov.dataset.sha256}' vs candidate='{c_prov.dataset.sha256}'."
        )

    if b_prov.dataset.expected_cases != c_prov.dataset.expected_cases:
        errors.append(
            f"Dataset case count mismatch: baseline={b_prov.dataset.expected_cases} vs candidate={c_prov.dataset.expected_cases}."
        )

    if float(b_prov.inference_config.temperature) != float(c_prov.inference_config.temperature):
        errors.append(
            f"Temperature mismatch: baseline={b_prov.inference_config.temperature} vs candidate={c_prov.inference_config.temperature}."
        )

    if int(b_prov.inference_config.max_tokens) != int(c_prov.inference_config.max_tokens):
        errors.append(
            f"Max tokens mismatch: baseline={b_prov.inference_config.max_tokens} vs candidate={c_prov.inference_config.max_tokens}."
        )

    if b_prov.inference_config.output_schema != c_prov.inference_config.output_schema:
        errors.append(
            f"Output schema mismatch: baseline={b_prov.inference_config.output_schema} vs candidate={c_prov.inference_config.output_schema}."
        )

    baseline_ids = {c.case_id for c in baseline.case_results}
    candidate_ids = {c.case_id for c in candidate.case_results}
    if baseline_ids != candidate_ids:
        errors.append(
            f"Evaluated case ID sets differ (missing={sorted(baseline_ids - candidate_ids)}, extra={sorted(candidate_ids - baseline_ids)})."
        )

    if errors:
        raise CompatibilityError(" | ".join(errors))

    return {
        "compatible": True,
        "model": c_prov.inference_config.model,
        "model_digest_verified": digest_verified,
        "comparison_confidence": comparison_confidence,
        "confidence_warning": confidence_warning,
        "baseline_provenance_status": b_prov.provenance_status,
        "candidate_provenance_status": c_prov.provenance_status,
        "dataset_version": c_prov.dataset.version,
        "dataset_sha256": c_prov.dataset.sha256,
        "prompt_changed": b_prov.prompt.sha256 != c_prov.prompt.sha256,
        "baseline_prompt_version": b_prov.prompt.version,
        "baseline_prompt_sha256": b_prov.prompt.sha256,
        "candidate_prompt_version": c_prov.prompt.version,
        "candidate_prompt_sha256": c_prov.prompt.sha256,
    }


def artifact_to_regression_inputs(
    artifact: EvaluationArtifact,
) -> Tuple[tuple, List[tuple]]:
    """
    Convert an EvaluationArtifact into the exact 16-element run tuple and 12-element
    case result tuples consumed by RegressionDetector.compare() and HTMLReportGenerator.
    """
    prov = artifact.provenance
    summ = artifact.summary

    run_tuple = (
        prov.run_id,
        prov.completed_at,
        prov.prompt.version,
        prov.inference_config.model,
        summ.total_cases,
        summ.passed_cases,
        summ.failed_cases,
        summ.accuracy,
        summ.category_accuracy,
        summ.priority_accuracy,
        summ.composite_accuracy,
        summ.avg_latency_ms,
        summ.category_metrics,
        summ.priority_metrics,
        summ.difficulty_breakdown,
        summ.tag_breakdown,
    )

    case_tuples: List[tuple] = []
    for c in sorted(artifact.case_results, key=lambda item: item.case_id):
        case_tuples.append(
            (
                c.case_id,
                c.expected_category,
                c.predicted_category,
                int(c.passed),
                c.error,
                c.expected_priority,
                c.predicted_priority,
                int(c.category_passed) if c.category_passed is not None else None,
                int(c.priority_passed) if c.priority_passed is not None else None,
                int(c.summary_valid) if c.summary_valid is not None else None,
                c.latency_ms,
                c.raw_response,
            )
        )

    return run_tuple, case_tuples


def export_baseline_from_db(
    db_path: Path,
    run_id: int,
    prompt_path: Path,
    dataset_path: Path,
    baseline_id: str,
    approved_by: str,
    expected_model: Optional[str] = None,
    model_digest: Optional[str] = None,
    temperature: Optional[float] = None,
    max_tokens: Optional[int] = None,
    started_at: Optional[str] = None,
    completed_at: Optional[str] = None,
    duration_sec: float = 0.0,
    environment: Optional[Dict[str, str]] = None,
    warmup_info: Optional[Dict[str, Any]] = None,
    notes: Optional[str] = None,
    provenance_status: Optional[ProvenanceStatus] = None,
    field_evidence: Optional[Dict[str, EvidenceClassification]] = None,
    provenance_notes: Optional[str] = None,
) -> EvaluationArtifact:
    """
    Export a verified, complete SQLite evaluation run into an approved Baseline EvaluationArtifact.
    Strict pre-export verification ensures exact case counts, model identity, dataset IDs, and hashes.
    """
    prompt_cfg, prompt_sha, _ = validate_prompt_file(prompt_path)
    dataset, dataset_sha, _ = validate_dataset_file(dataset_path)

    effective_model = expected_model or prompt_cfg.model
    effective_temp = float(temperature) if temperature is not None else float(prompt_cfg.temperature)
    effective_max_tokens = int(max_tokens) if max_tokens is not None else int(prompt_cfg.max_tokens)
    effective_prompt_cfg = prompt_cfg.model_copy(
        update={
            "model": effective_model,
            "temperature": effective_temp,
            "max_tokens": effective_max_tokens,
        }
    )

    if not Path(db_path).is_file():
        raise ProvenanceValidationError(f"Source database not found: {db_path}")

    with Database(db_path) as db:
        ext_run = db.get_extended_run_by_id(run_id)
        if ext_run is None:
            raise ProvenanceValidationError(f"Run #{run_id} not found in database '{db_path}'.")
        ext_cases = db.get_extended_case_results(run_id)

    (
        db_run_id,
        db_timestamp,
        db_prompt_ver,
        db_model,
        db_total_cases,
        db_passed_cases,
        db_failed_cases,
        db_accuracy,
        db_cat_acc,
        db_pri_acc,
        db_comp_acc,
        db_avg_lat,
        db_cat_metrics,
        db_pri_metrics,
        db_diff_breakdown,
        db_tag_breakdown,
    ) = ext_run

    if db_model != effective_model:
        raise ProvenanceValidationError(
            f"Run #{run_id} model mismatch: DB has '{db_model}', expected '{effective_model}'."
        )
    if db_prompt_ver != prompt_cfg.version:
        raise ProvenanceValidationError(
            f"Run #{run_id} prompt version mismatch: DB has '{db_prompt_ver}', prompt file has '{prompt_cfg.version}'."
        )
    if db_total_cases != len(dataset.cases) or len(ext_cases) != len(dataset.cases):
        raise ProvenanceValidationError(
            f"Run #{run_id} incomplete: expected {len(dataset.cases)} cases, "
            f"DB total_cases={db_total_cases}, case_results={len(ext_cases)}."
        )

    dataset_case_ids = {c.id for c in dataset.cases}
    db_case_ids = {c[0] for c in ext_cases}
    if db_case_ids != dataset_case_ids:
        raise ProvenanceValidationError(
            f"Run #{run_id} case IDs do not match dataset '{dataset_path}': "
            f"missing={sorted(dataset_case_ids - db_case_ids)}, extra={sorted(db_case_ids - dataset_case_ids)}."
        )

    case_results = [
        CaseResult(
            case_id=c[0],
            expected_category=c[1],
            predicted_category=c[2],
            passed=bool(c[3]),
            error=c[4],
            expected_priority=c[5],
            predicted_priority=c[6],
            category_passed=bool(c[7]) if c[7] is not None else None,
            priority_passed=bool(c[8]) if c[8] is not None else None,
            summary_valid=bool(c[9]) if c[9] is not None else None,
            latency_ms=float(c[10]) if c[10] is not None else None,
            raw_response=c[11],
        )
        for c in ext_cases
    ]

    eval_result = EvaluationResult(
        total_cases=db_total_cases,
        passed_cases=db_passed_cases,
        failed_cases=db_failed_cases,
        accuracy=db_accuracy,
        case_results=case_results,
        category_accuracy=db_cat_acc,
        priority_accuracy=db_pri_acc,
        composite_accuracy=db_comp_acc,
        avg_latency_ms=db_avg_lat,
        category_metrics=db_cat_metrics,
        priority_metrics=db_pri_metrics,
        difficulty_breakdown=db_diff_breakdown,
        tag_breakdown=db_tag_breakdown,
    )

    approval = ApprovalMetadata(
        baseline_id=baseline_id,
        approved_at=datetime.now().isoformat(),
        approved_by=approved_by,
        source_db=Path(db_path).as_posix(),
        source_run_id=db_run_id,
        notes=notes,
    )

    resolved_env = environment or {
        "python_version": "unknown (not recorded in sqlite)",
        "os_platform": "unknown (not recorded in sqlite)",
        "inference_backend": "ollama",
        "backend_version": "unknown (not recorded in sqlite)",
    }

    resolved_evidence = dict(field_evidence) if field_evidence else {
        "model": "recorded_historically",
        "model_digest": "supplied_manually" if model_digest else "unknown_unverifiable",
        "prompt": "reconstructed_from_artifacts",
        "dataset": "reconstructed_from_artifacts",
        "temperature": "reconstructed_from_artifacts",
        "max_tokens": "reconstructed_from_artifacts",
        "output_schema": "reconstructed_from_artifacts",
        "case_count": "recorded_historically",
        "status": "recorded_historically",
        "environment": "reconstructed_from_artifacts" if environment else "unknown_unverifiable",
        "warmup": "reconstructed_from_artifacts" if warmup_info else "unknown_unverifiable",
        "approval": "supplied_manually",
    }

    resolved_status: ProvenanceStatus = (
        provenance_status
        if provenance_status is not None
        else (
            "strict_reproducible"
            if model_digest and resolved_evidence.get("model_digest") == "recorded_historically"
            else "legacy_partial_provenance"
        )
    )

    return build_evaluation_artifact(
        run_id=db_run_id,
        eval_result=eval_result,
        prompt_config=effective_prompt_cfg,
        prompt_path=prompt_path,
        prompt_sha256=prompt_sha,
        dataset=dataset,
        dataset_path=dataset_path,
        dataset_sha256=dataset_sha,
        started_at=started_at or str(db_timestamp),
        completed_at=completed_at or str(db_timestamp),
        duration_sec=duration_sec,
        environment=resolved_env,
        model_digest=model_digest,
        warmup_info=warmup_info,
        artifact_type="baseline",
        approval=approval,
        provenance_status=resolved_status,
        field_evidence=resolved_evidence,
        provenance_notes=provenance_notes,
    )
