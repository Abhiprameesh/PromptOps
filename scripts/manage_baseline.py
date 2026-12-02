import argparse
import sys
from datetime import datetime
from pathlib import Path

from app.evaluation.provenance import (
    ApprovalMetadata,
    ProvenanceValidationError,
    export_baseline_from_db,
    load_and_validate_artifact,
    save_artifact,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="PromptOps Approved Baseline Artifact Manager",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # export-from-db
    p_db = subparsers.add_parser(
        "export-from-db",
        help="Export and approve a verified complete SQLite run as a baseline JSON artifact.",
    )
    p_db.add_argument("--db-path", type=Path, required=True, help="Source SQLite database path.")
    p_db.add_argument("--run-id", type=int, required=True, help="Source evaluation run ID.")
    p_db.add_argument("--prompt", type=Path, required=True, help="Prompt YAML file used for the run.")
    p_db.add_argument("--dataset", type=Path, required=True, help="Golden dataset JSON used for the run.")
    p_db.add_argument("--model", type=str, required=True, help="Expected model identifier.")
    p_db.add_argument("--baseline-id", type=str, required=True, help="Unique baseline identifier.")
    p_db.add_argument("--approved-by", type=str, required=True, help="Approver identifier.")
    p_db.add_argument("--out", type=Path, required=True, help="Output baseline JSON path.")
    p_db.add_argument("--model-digest", type=str, default=None, help="Optional Ollama model digest.")
    p_db.add_argument("--temperature", type=float, default=None, help="Effective temperature.")
    p_db.add_argument("--max-tokens", type=int, default=None, help="Effective max_tokens.")
    p_db.add_argument("--started-at", type=str, default=None, help="Optional ISO start timestamp.")
    p_db.add_argument("--completed-at", type=str, default=None, help="Optional ISO completion timestamp.")
    p_db.add_argument("--duration-sec", type=float, default=0.0, help="Optional wall-clock duration in seconds.")
    p_db.add_argument("--manifest-path", type=Path, default=None, help="Optional historical benchmark manifest JSON to extract recorded environment & warmup evidence.")
    p_db.add_argument("--notes", type=str, default=None, help="Approval rationale / notes.")

    # promote-artifact
    p_prom = subparsers.add_parser(
        "promote-artifact",
        help="Promote a verified evaluation JSON artifact into an approved baseline JSON artifact.",
    )
    p_prom.add_argument("--candidate", type=Path, required=True, help="Verified candidate evaluation JSON.")
    p_prom.add_argument("--baseline-id", type=str, required=True, help="Unique baseline identifier.")
    p_prom.add_argument("--approved-by", type=str, required=True, help="Approver identifier.")
    p_prom.add_argument("--out", type=Path, required=True, help="Output baseline JSON path.")
    p_prom.add_argument("--notes", type=str, default=None, help="Approval rationale / notes.")

    # verify
    p_ver = subparsers.add_parser(
        "verify",
        help="Validate a baseline JSON artifact's schema, completeness, and integrity SHA-256.",
    )
    p_ver.add_argument("--baseline", type=Path, required=True, help="Baseline JSON file to verify.")

    return parser.parse_args()


def main() -> int:
    args = parse_args()

    try:
        if args.command == "export-from-db":
            env_info = None
            warmup_info = None
            started_at = args.started_at
            completed_at = args.completed_at
            duration_sec = args.duration_sec
            field_evidence = {
                "model": "recorded_historically",
                "model_digest": "supplied_manually" if args.model_digest else "unknown_unverifiable",
                "prompt": "reconstructed_from_artifacts",
                "dataset": "reconstructed_from_artifacts",
                "temperature": "reconstructed_from_artifacts",
                "max_tokens": "reconstructed_from_artifacts",
                "output_schema": "reconstructed_from_artifacts",
                "case_count": "recorded_historically",
                "status": "recorded_historically",
                "environment": "unknown_unverifiable",
                "warmup": "unknown_unverifiable",
                "approval": "supplied_manually",
            }
            provenance_notes = (
                "Exported from SQLite historical run. Historical model_digest was not persisted during Phase 6.2; "
                "requires --allow-missing-digest for legacy model-name-only comparison or a fresh Phase 7.2 baseline run for strict digest-verified CI gating."
            )

            if args.manifest_path is not None:
                import json
                with open(args.manifest_path, "r", encoding="utf-8") as mf:
                    manifest = json.load(mf)
                m_env = manifest.get("environment", {})
                if m_env:
                    env_info = {
                        "python_version": str(m_env.get("python_version", "")).split()[0],
                        "os_platform": str(m_env.get("platform", "unknown")),
                        "inference_backend": "ollama",
                        "backend_version": str(m_env.get("ollama_version", "unknown")),
                    }
                    field_evidence["environment"] = "recorded_historically"
                slug = args.model.replace(":", "_").replace("/", "_")
                w_entry = manifest.get("warmups", {}).get(f"{slug}_warmup")
                if w_entry:
                    warmup_info = {
                        "executed": True,
                        "excluded_from_metrics": True,
                        "latency_ms": w_entry.get("latency_ms"),
                        "parsed_successfully": w_entry.get("parsed_successfully"),
                    }
                    field_evidence["warmup"] = "recorded_historically"
                for r_val in manifest.get("runs", {}).values():
                    if r_val.get("run_id") == args.run_id:
                        started_at = started_at or r_val.get("started_at")
                        completed_at = completed_at or r_val.get("completed_at")
                        if not duration_sec and r_val.get("duration_sec"):
                            duration_sec = float(r_val["duration_sec"])
                        break
                if manifest.get("prompt", {}).get("sha256"):
                    field_evidence["prompt"] = "recorded_historically"
                if manifest.get("dataset", {}).get("sha256"):
                    field_evidence["dataset"] = "recorded_historically"

            artifact = export_baseline_from_db(
                db_path=args.db_path,
                run_id=args.run_id,
                prompt_path=args.prompt,
                dataset_path=args.dataset,
                baseline_id=args.baseline_id,
                approved_by=args.approved_by,
                expected_model=args.model,
                model_digest=args.model_digest,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
                started_at=started_at,
                completed_at=completed_at,
                duration_sec=duration_sec,
                environment=env_info,
                warmup_info=warmup_info,
                notes=args.notes,
                provenance_status="legacy_partial_provenance" if not args.model_digest else None,
                field_evidence=field_evidence,
                provenance_notes=provenance_notes if not args.model_digest else None,
            )
            out_path = save_artifact(artifact, args.out)
            verified = load_and_validate_artifact(out_path, expected_artifact_type="baseline")
            print(f"[PASS] Exported & verified baseline '{verified.approval.baseline_id}' -> {out_path}")
            print(f"       Run ID: #{verified.provenance.run_id} | Model: {verified.provenance.inference_config.model} | Cases: {verified.summary.total_cases}")
            print(f"       Integrity SHA-256: {verified.integrity_sha256}")
            return 0

        if args.command == "promote-artifact":
            candidate = load_and_validate_artifact(args.candidate, expected_artifact_type="evaluation")
            approval = ApprovalMetadata(
                baseline_id=args.baseline_id,
                approved_at=datetime.now().isoformat(),
                approved_by=args.approved_by,
                source_db=str(args.candidate.as_posix()),
                source_run_id=candidate.provenance.run_id,
                notes=args.notes,
            )
            updated_evidence = dict(candidate.provenance.field_evidence)
            updated_evidence["approval"] = "supplied_manually"
            baseline = candidate.model_copy(
                update={
                    "artifact_type": "baseline",
                    "provenance": candidate.provenance.model_copy(
                        update={"field_evidence": updated_evidence}
                    ),
                    "approval": approval,
                }
            ).with_integrity_digest()
            out_path = save_artifact(baseline, args.out)
            verified = load_and_validate_artifact(out_path, expected_artifact_type="baseline")
            print(f"[PASS] Promoted candidate artifact to baseline '{verified.approval.baseline_id}' -> {out_path}")
            print(f"       Integrity SHA-256: {verified.integrity_sha256}")
            return 0

        if args.command == "verify":
            baseline = load_and_validate_artifact(args.baseline, expected_artifact_type="baseline")
            prov = baseline.provenance
            print(f"[PASS] Baseline verified: {args.baseline}")
            print(f"       Baseline ID      : {baseline.approval.baseline_id}")
            print(f"       Provenance Status: {prov.provenance_status}")
            print(f"       Source Run ID    : #{prov.run_id}")
            print(f"       Model            : {prov.inference_config.model} (digest={prov.inference_config.model_digest})")
            print(f"       Prompt           : {prov.prompt.path} ({prov.prompt.version}, sha256={prov.prompt.sha256[:12]}...)")
            print(f"       Dataset          : {prov.dataset.path} ({prov.dataset.version}, cases={prov.completed_cases}/{prov.expected_cases}, sha256={prov.dataset.sha256[:12]}...)")
            print(f"       Composite Acc    : {baseline.summary.accuracy:.2f}%")
            print(f"       Integrity SHA256 : {baseline.integrity_sha256}")
            return 0

    except ProvenanceValidationError as exc:
        print(f"[FAIL] Baseline validation/export error: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"[FAIL] Unexpected error: {exc}", file=sys.stderr)
        return 1

    return 2


if __name__ == "__main__":
    sys.exit(main())
