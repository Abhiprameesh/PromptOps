import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.evaluation.provenance import (
    CompatibilityError,
    ProvenanceValidationError,
    artifact_to_regression_inputs,
    load_and_validate_artifact,
    verify_baseline_compatibility,
)
from app.reporting.html_report import HTMLReportGenerator
from app.reporting.regression import RegressionDetector, RegressionThresholds
from app.storage.database import Database


def parse_args():
    parser = argparse.ArgumentParser(
        description="PromptOps Automated Regression Detection & CI/CD Gate",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--db-path",
        type=Path,
        default=None,
        help="Optional SQLite database path (defaults to configured data/evaluation.db).",
    )
    parser.add_argument(
        "--baseline-file",
        type=Path,
        default=None,
        help="Path to approved baseline JSON provenance artifact (artifact comparison mode).",
    )
    parser.add_argument(
        "--candidate-file",
        type=Path,
        default=None,
        help="Path to candidate evaluation JSON provenance artifact (artifact comparison mode).",
    )
    parser.add_argument(
        "--previous-run",
        type=int,
        default=None,
        help="Baseline run ID (defaults to second latest run in database mode).",
    )
    parser.add_argument(
        "--current-run",
        type=int,
        default=None,
        help="Target run ID to evaluate (defaults to latest run in database mode).",
    )
    parser.add_argument(
        "--critical-threshold",
        type=float,
        default=None,
        help="Accuracy drop percentage (pp) that triggers a CRITICAL failure (blocks CI)",
    )
    parser.add_argument(
        "--warning-threshold",
        type=float,
        default=None,
        help="Accuracy drop percentage (pp) that triggers a WARNING",
    )
    parser.add_argument(
        "--f1-critical",
        type=float,
        default=None,
        help="Overall macro/weighted F1 drop decimal that triggers a CRITICAL failure",
    )
    parser.add_argument(
        "--f1-warning",
        type=float,
        default=None,
        help="Overall macro/weighted F1 drop decimal that triggers a WARNING",
    )
    parser.add_argument(
        "--class-f1-critical",
        type=float,
        default=None,
        help="Per-class F1 drop decimal that triggers a CRITICAL failure",
    )
    parser.add_argument(
        "--class-f1-warning",
        type=float,
        default=None,
        help="Per-class F1 drop decimal that triggers a WARNING",
    )
    parser.add_argument(
        "--latency-critical-pct",
        type=float,
        default=None,
        help="Latency relative percentage increase that triggers a CRITICAL failure",
    )
    parser.add_argument(
        "--latency-warning-pct",
        type=float,
        default=None,
        help="Latency relative percentage increase that triggers a WARNING",
    )
    parser.add_argument(
        "--newly-failed-critical",
        type=int,
        default=None,
        help="Count of newly failed cases that triggers a CRITICAL failure",
    )
    parser.add_argument(
        "--newly-failed-warning",
        type=int,
        default=None,
        help="Count of newly failed cases that triggers a WARNING",
    )
    parser.add_argument(
        "--ignore-latency",
        action="store_true",
        help="Disable latency regression gating (recommended on shared/noisy CI hosts).",
    )
    parser.add_argument(
        "--allow-missing-digest",
        action="store_true",
        help="Allow lower-confidence model-name-only comparison when baseline or candidate lacks model_digest.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail (exit code 1) on WARNING severity as well as CRITICAL",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to write machine-readable regression JSON output.",
    )
    parser.add_argument(
        "--markdown-out",
        type=Path,
        default=None,
        help="Optional path to write GitHub Actions Markdown summary output.",
    )
    parser.add_argument(
        "--html-out",
        type=Path,
        default=None,
        help="Optional path to write standalone HTML regression report.",
    )
    return parser.parse_args()


def _render_markdown_summary(report: Dict[str, Any], gate_passed: bool, strict: bool) -> str:
    """Render a GitHub-flavored Markdown summary from a RegressionDetector report."""
    severity = str(report.get("severity", "none")).upper()
    status = str(report.get("status", "unchanged")).upper()
    gate_label = "PASSED" if gate_passed else "FAILED"
    badge = "✅" if gate_passed else "⛔"

    lines: List[str] = [
        f"## {badge} PromptOps Regression Gate: {gate_label}",
        "",
        f"- **Overall Status:** `{status}` (Severity: `{severity}`, Strict Mode: `{strict}`)",
        f"- **Baseline Run:** `#{report.get('previous_run')}` ({report.get('previous_timestamp')})",
        f"- **Candidate Run:** `#{report.get('current_run')}` ({report.get('current_timestamp')})",
        f"- **Model:** `{report.get('model')}` | **Prompt Version:** `{report.get('prompt_version')}`",
        f"- **Latency Included in Gate/Status:** `{report.get('latency_included', True)}`",
    ]

    prov = report.get("provenance")
    if isinstance(prov, dict):
        lines.extend([
            f"- **Comparison Confidence:** `{prov.get('comparison_confidence', 'strict')}` (Digest Verified: `{prov.get('model_digest_verified')}`)",
            f"- **Baseline Provenance Status:** `{prov.get('baseline_provenance_status', 'unknown')}`",
            f"- **Baseline Prompt SHA-256:** `{prov.get('baseline_prompt_sha256', 'N/A')[:16]}...`",
            f"- **Candidate Prompt SHA-256:** `{prov.get('candidate_prompt_sha256', 'N/A')[:16]}...` (Changed: `{prov.get('prompt_changed')}`)",
            f"- **Dataset:** `{prov.get('dataset_version')}` (`{prov.get('dataset_sha256', 'N/A')[:16]}...`)",
        ])
        if prov.get("confidence_warning"):
            lines.append(f"- ⚠️ **Provenance Warning:** {prov['confidence_warning']}")

    lines.extend([
        "",
        "### Metrics Comparison",
        "",
        "| Metric | Baseline | Candidate | Delta | Status |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ])

    for metric_name, data in report.get("metrics_comparison", {}).items():
        prev_str = f"{data['previous']:.4f}" if isinstance(data.get("previous"), float) and "f1" in metric_name else (
            f"{data['previous']:.2f}" if data.get("previous") is not None else "N/A"
        )
        curr_str = f"{data['current']:.4f}" if isinstance(data.get("current"), float) and "f1" in metric_name else (
            f"{data['current']:.2f}" if data.get("current") is not None else "N/A"
        )
        if data.get("delta") is not None:
            sign = "+" if data["delta"] > 0 else ""
            delta_str = f"{sign}{data['delta']:.4f}" if "f1" in metric_name else f"{sign}{data['delta']:.2f}"
        else:
            delta_str = "N/A"
        lines.append(
            f"| `{metric_name}` | {prev_str} | {curr_str} | {delta_str} | `{data.get('status', 'N/A').upper()}` |"
        )

    churn = report.get("case_analysis", {})
    lines.extend([
        "",
        "### Case-Level Churn",
        "",
        f"- **Recovered:** {len(churn.get('recovered', []))} {churn.get('recovered') or ''}",
        f"- **Newly Failed:** {len(churn.get('newly_failed', []))} {churn.get('newly_failed') or ''}",
        f"- **Unchanged Passing:** {len(churn.get('unchanged_passing', []))}",
        f"- **Unchanged Failing:** {len(churn.get('unchanged_failing', []))}",
        "",
        f"**Recommended Action:** {report.get('recommended_action')}",
    ])
    return "\n".join(lines) + "\n"


def _write_error_outputs(args: argparse.Namespace, error_type: str, message: str) -> None:
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "status": "error",
            "severity": "error",
            "gate_outcome": "error",
            "exit_code": 2,
            "error_type": error_type,
            "message": message,
        }
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    if args.markdown_out is not None:
        args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
        md = (
            f"## ❌ PromptOps Regression Gate: {error_type}\n\n"
            f"- **Exit Code:** `2`\n"
            f"- **Details:** {message}\n"
        )
        with open(args.markdown_out, "w", encoding="utf-8") as f:
            f.write(md)


def main():
    args = parse_args()

    # Validate mode exclusivity / completeness
    if (args.baseline_file is not None) != (args.candidate_file is not None):
        msg = "Both --baseline-file and --candidate-file must be supplied together in artifact mode."
        print("=" * 75)
        print("❌ CONFIGURATION ERROR")
        print("=" * 75)
        print(f"Configuration error: {msg}")
        _write_error_outputs(args, "CONFIGURATION ERROR", msg)
        sys.exit(2)

    try:
        thresholds = RegressionThresholds.from_env()
        if args.critical_threshold is not None:
            thresholds.accuracy_drop_critical = args.critical_threshold
        if args.warning_threshold is not None:
            thresholds.accuracy_drop_warning = args.warning_threshold
        if args.f1_critical is not None:
            thresholds.f1_drop_critical = args.f1_critical
        if args.f1_warning is not None:
            thresholds.f1_drop_warning = args.f1_warning
        if args.class_f1_critical is not None:
            thresholds.class_f1_drop_critical = args.class_f1_critical
        if args.class_f1_warning is not None:
            thresholds.class_f1_drop_warning = args.class_f1_warning
        if args.latency_critical_pct is not None:
            thresholds.latency_increase_critical_pct = args.latency_critical_pct
        if args.latency_warning_pct is not None:
            thresholds.latency_increase_warning_pct = args.latency_warning_pct
        if args.newly_failed_critical is not None:
            thresholds.newly_failed_cases_critical = args.newly_failed_critical
        if args.newly_failed_warning is not None:
            thresholds.newly_failed_cases_warning = args.newly_failed_warning
        thresholds.validate()
    except ValueError as e:
        print("=" * 75)
        print("❌ CONFIGURATION ERROR")
        print("=" * 75)
        print(f"Configuration error: {str(e)}")
        _write_error_outputs(args, "CONFIGURATION ERROR", str(e))
        sys.exit(2)

    curr_run_tuple = None
    curr_cases_tuples = None

    if args.baseline_file is not None and args.candidate_file is not None:
        # Artifact Comparison Mode (CI/CD)
        try:
            baseline = load_and_validate_artifact(args.baseline_file, expected_artifact_type="baseline")
            candidate = load_and_validate_artifact(args.candidate_file, expected_artifact_type=None)
            compat_info = verify_baseline_compatibility(
                baseline,
                candidate,
                allow_missing_digest=args.allow_missing_digest,
            )
            prev_run_tuple, prev_cases_tuples = artifact_to_regression_inputs(baseline)
            curr_run_tuple, curr_cases_tuples = artifact_to_regression_inputs(candidate)
            report = RegressionDetector.compare(
                previous_run=prev_run_tuple,
                current_run=curr_run_tuple,
                previous_cases=prev_cases_tuples,
                current_cases=curr_cases_tuples,
                thresholds=thresholds,
                ignore_latency=args.ignore_latency,
            )
            report["provenance"] = {
                **compat_info,
                "baseline_id": baseline.approval.baseline_id if baseline.approval else None,
                "baseline_file": args.baseline_file.as_posix(),
                "candidate_file": args.candidate_file.as_posix(),
                "ignore_latency": args.ignore_latency,
            }
        except (ProvenanceValidationError, CompatibilityError) as e:
            print("=" * 75)
            print("❌ CONFIGURATION ERROR")
            print("=" * 75)
            print(f"Artifact / compatibility error: {str(e)}")
            _write_error_outputs(args, "COMPATIBILITY / ARTIFACT ERROR", str(e))
            sys.exit(2)
        except Exception as e:
            print("=" * 75)
            print("❌ REGRESSION DETECTION ERROR")
            print("=" * 75)
            print(f"Error: {str(e)}")
            _write_error_outputs(args, "REGRESSION DETECTION ERROR", str(e))
            sys.exit(2)
    else:
        # Database Comparison Mode (Local / Legacy compatible)
        db = Database(args.db_path) if args.db_path is not None else Database()
        try:
            report = RegressionDetector.compare_from_db(
                db=db,
                previous_run_id=args.previous_run,
                current_run_id=args.current_run,
                thresholds=thresholds,
                ignore_latency=args.ignore_latency,
            )
            curr_id = report.get("current_run")
            if curr_id is not None and args.html_out is not None:
                curr_run_tuple = db.get_extended_run_by_id(curr_id) or db.get_run_by_id(curr_id)
                curr_cases_tuples = db.get_extended_case_results(curr_id) or db.get_case_results(curr_id)
        except Exception as e:
            print("=" * 75)
            print("❌ REGRESSION DETECTION ERROR")
            print("=" * 75)
            print(f"Error: {str(e)}")
            db.close()
            _write_error_outputs(args, "REGRESSION DETECTION ERROR", str(e))
            sys.exit(2)

        db.close()

    # Determine CI/CD outcome
    if report["severity"] == "critical":
        gate_passed = False
        exit_code = 1
        gate_outcome = "failed_critical"
    elif report["severity"] == "warning" and args.strict:
        gate_passed = False
        exit_code = 1
        gate_outcome = "failed_warning_strict"
    elif report["severity"] == "warning":
        gate_passed = True
        exit_code = 0
        gate_outcome = "passed_with_warning"
    else:
        gate_passed = True
        exit_code = 0
        gate_outcome = "passed"

    report["gate_outcome"] = gate_outcome
    report["strict_mode"] = args.strict
    report["exit_code"] = exit_code

    # Optional structured outputs
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

    if args.markdown_out is not None:
        args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
        md_text = _render_markdown_summary(report, gate_passed=gate_passed, strict=args.strict)
        with open(args.markdown_out, "w", encoding="utf-8") as f:
            f.write(md_text)

    if args.html_out is not None and curr_run_tuple is not None:
        args.html_out.parent.mkdir(parents=True, exist_ok=True)
        data = HTMLReportGenerator._extract_run_data(
            run_id=report["current_run"],
            result=(curr_run_tuple, curr_cases_tuples or []),
            prompt_version=report["prompt_version"],
            model=report["model"],
        )
        html_content = HTMLReportGenerator._build_html(data, report)
        with open(args.html_out, "w", encoding="utf-8") as f:
            f.write(html_content)

    # Console Output Formatter
    print("=" * 75)
    print("🤖 PROMPTOPS REGRESSION DETECTION REPORT")
    print("=" * 75)
    print(f"Baseline Run : ID #{report['previous_run']} ({report['previous_timestamp']})")
    print(f"Current Run  : ID #{report['current_run']} ({report['current_timestamp']})")
    print(f"Prompt Ver   : {report['prompt_version']}")
    print(f"Model        : {report['model']}")
    if isinstance(report.get("provenance"), dict):
        p = report["provenance"]
        print(f"Confidence   : {p.get('comparison_confidence', 'strict')} (digest_verified={p.get('model_digest_verified')}, baseline_status={p.get('baseline_provenance_status')})")
        print(f"Prompt Hash  : {p.get('baseline_prompt_sha256', '')[:12]}... -> {p.get('candidate_prompt_sha256', '')[:12]}... (changed={p.get('prompt_changed')})")
        print(f"Dataset Hash : {p.get('dataset_sha256', '')[:12]}...")
        if p.get("confidence_warning"):
            print(f"⚠️ Warning   : {p['confidence_warning']}")
    print("-" * 75)

    print("\n📊 KEY METRICS COMPARISON:")
    print(f"{'Metric':<25} {'Baseline':<12} {'Current':<12} {'Delta':<12} {'Status'}")
    print("-" * 75)

    for metric_name, data in report.get("metrics_comparison", {}).items():
        prev_str = f"{data['previous']:.2f}" if data['previous'] is not None else "N/A"
        curr_str = f"{data['current']:.2f}" if data['current'] is not None else "N/A"
        if data['delta'] is not None:
            delta_sign = "+" if data['delta'] > 0 else ""
            delta_str = f"{delta_sign}{data['delta']:.2f}"
        else:
            delta_str = "N/A"

        status_icon = (
            "🔴 CRITICAL"
            if data["status"] == "critical"
            else "🟡 WARNING"
            if data["status"] == "warning"
            else "🟢 IMPROVED"
            if data["status"] == "improved"
            else "⚪ UNCHANGED"
            if data["status"] == "unchanged"
            else "⚪ IGNORED"
            if data["status"] == "ignored"
            else "⚪ N/A"
        )

        print(f"{metric_name:<25} {prev_str:<12} {curr_str:<12} {delta_str:<12} {status_icon}")

    # Case Churn
    case_analysis = report.get("case_analysis", {})
    if any(case_analysis.values()):
        print("\n🔍 CASE-LEVEL CHURN:")
        newly_failed = case_analysis.get("newly_failed", [])
        recovered = case_analysis.get("recovered", [])
        unchanged_p = case_analysis.get("unchanged_passing", [])
        unchanged_f = case_analysis.get("unchanged_failing", [])
        added_cases = case_analysis.get("added_cases", [])
        removed_cases = case_analysis.get("removed_cases", [])
        missing_pass_cases = case_analysis.get("missing_pass_cases", [])
        duplicate_cases = case_analysis.get("duplicate_cases", [])

        print(f"  🟢 Recovered (Fixed)    : {len(recovered)} cases {recovered if recovered else ''}")
        print(f"  🔴 Newly Failed (Broke) : {len(newly_failed)} cases {newly_failed if newly_failed else ''}")
        print(f"  ⚪ Unchanged Passing    : {len(unchanged_p)} cases")
        print(f"  ⚪ Unchanged Failing    : {len(unchanged_f)} cases")
        if added_cases:
            print(f"  ➕ Added Cases          : {len(added_cases)} cases {added_cases}")
        if removed_cases:
            print(f"  ➖ Removed Cases        : {len(removed_cases)} cases {removed_cases}")
        if missing_pass_cases:
            print(f"  ⚠️ Missing Status Cases : {len(missing_pass_cases)} cases {missing_pass_cases}")
        if duplicate_cases:
            print(f"  ⚠️ Duplicate Cases      : {len(duplicate_cases)} cases {duplicate_cases}")

    # Class-level F1 changes
    class_analysis = report.get("class_analysis", {})
    degraded_classes = []
    for target in ["category", "priority"]:
        for cls_name, info in class_analysis.get(target, {}).items():
            if info["status"] in ("degraded", "warning", "critical"):
                degraded_classes.append((target, cls_name, info["previous_f1"], info["current_f1"], info["delta"]))

    if degraded_classes:
        print("\n⚠️ DEGRADED CLASS PERFORMANCE:")
        for target, cls_name, p_f1, c_f1, d in degraded_classes:
            print(f"  - [{target.upper()}] '{cls_name}': F1 dropped from {p_f1:.4f} to {c_f1:.4f} ({d:+.4f})")

    # Overall Summary
    print("\n" + "=" * 75)
    severity = report.get("severity", "none").upper()
    status_str = report.get("status", "unchanged").upper()

    if report["severity"] == "critical":
        status_banner = f"🔴 {status_str} (SEVERITY: {severity})"
    elif report["severity"] == "warning":
        status_banner = f"🟡 {status_str} (SEVERITY: {severity})"
    elif report["status"] == "improved":
        status_banner = f"🟢 {status_str} (SEVERITY: {severity})"
    else:
        status_banner = f"⚪ {status_str} (SEVERITY: {severity})"

    print(f"OVERALL STATUS     : {status_banner}")
    print(f"RECOMMENDED ACTION : {report.get('recommended_action')}")
    print("=" * 75)

    # Determine Exit Code for CI/CD
    if report["severity"] == "critical":
        print("\n⛔ CI/CD GATE: FAILED (Critical regression threshold exceeded)")
        sys.exit(1)
    elif report["severity"] == "warning" and args.strict:
        print("\n⛔ CI/CD GATE: FAILED (--strict mode enabled: warning treated as failure)")
        sys.exit(1)
    else:
        print("\n✅ CI/CD GATE: PASSED")
        sys.exit(0)


if __name__ == "__main__":
    main()
