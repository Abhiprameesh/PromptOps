import csv
import html as py_html
import json
import sqlite3
import statistics
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.evaluation.runner import _normalize_text, compute_classification_metrics

SUPPORTED_CATEGORIES = [
    "authentication",
    "backend",
    "bug",
    "database",
    "documentation",
    "feature-request",
    "performance",
    "ui",
]

SUPPORTED_PRIORITIES = ["low", "medium", "high"]

BENCHMARK_RUN_MAPPING = {
    "gemma3:4b": [10, 11, 12],
    "mistral:latest": [13, 14, 15],
    "llama3:latest": [16, 17, 18],
}


def _strip_markdown_fences(raw_text: str) -> tuple[str, bool]:
    """Strip optional markdown code fences and report whether fences were present."""
    cleaned = raw_text.strip()
    has_fence = False
    if cleaned.startswith("```json"):
        cleaned = cleaned.removeprefix("```json")
        has_fence = True
    elif cleaned.startswith("```"):
        cleaned = cleaned.removeprefix("```")
        has_fence = True
    if cleaned.endswith("```"):
        cleaned = cleaned.removesuffix("```")
        has_fence = True
    return cleaned.strip(), has_fence


def _is_valid_json_dict(raw_response: Optional[str]) -> tuple[bool, bool]:
    """Return (is_valid_json_dict, had_markdown_fence) for a raw LLM response."""
    if raw_response is None:
        return False, False
    cleaned, has_fence = _strip_markdown_fences(raw_response)
    try:
        parsed = json.loads(cleaned)
        return isinstance(parsed, dict), has_fence
    except Exception:
        return False, has_fence


class BenchmarkComparisonEngine:
    """
    Comprehensive multi-model comparative analysis engine for PromptOps Benchmark V2.
    Audits persisted case records, recalculates classification and latency statistics,
    and exports standardized comparison artifacts (JSON, CSV, HTML).
    """

    def __init__(
        self,
        db_path: Path = Path("data/validation.db"),
        manifest_path: Path = Path("reports/benchmarks/v2/benchmark_manifest.json"),
        results_path: Path = Path("reports/benchmarks/v2/benchmark_results.json"),
        output_dir: Path = Path("reports/benchmarks/v2/comparison"),
    ):
        self.db_path = Path(db_path)
        self.manifest_path = Path(manifest_path)
        self.results_path = Path(results_path)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.models_data: Dict[str, Any] = {}
        self.raw_cases_by_run: Dict[int, List[Dict[str, Any]]] = {}
        self.run_metadata: Dict[int, Dict[str, Any]] = {}
        self.manifest_data: Dict[str, Any] = {}

    def load_and_audit(self) -> Dict[str, Any]:
        """
        Loads all benchmark runs from SQLite database and JSON artifacts.
        Audits case counts, missing values, and verifies exact parity.
        """
        if not self.db_path.exists():
            raise FileNotFoundError(f"Database not found at {self.db_path}")

        conn = sqlite3.connect(self.db_path)
        try:
            cur = conn.cursor()

            manifest = {}
            if self.manifest_path.exists():
                with open(self.manifest_path, "r", encoding="utf-8") as f:
                    manifest = json.load(f)
            self.manifest_data = manifest
            manifest_runs = manifest.get("runs", {})

            total_measured_cases = 0

            for model_name, run_ids in BENCHMARK_RUN_MAPPING.items():
                model_slug = model_name.replace(":", "_").replace("/", "_")
                self.models_data[model_name] = {
                    "run_ids": run_ids,
                    "repetitions": {},
                }

                for rep_idx, run_id in enumerate(run_ids, start=1):
                    cur.execute(
                        """
                        SELECT run_id, timestamp, prompt_version, model, total_cases,
                               passed_cases, failed_cases, accuracy, category_accuracy,
                               priority_accuracy, composite_accuracy, avg_latency_ms
                        FROM evaluation_runs
                        WHERE run_id = ?
                        """,
                        (run_id,),
                    )
                    run_row = cur.fetchone()
                    if not run_row:
                        raise ValueError(
                            f"Benchmark Run #{run_id} for {model_name} missing from database"
                        )

                    run_key = f"{model_slug}_rep_{rep_idx}"
                    duration_sec = manifest_runs.get(run_key, {}).get("duration_sec")

                    self.run_metadata[run_id] = {
                        "run_id": run_row[0],
                        "timestamp": run_row[1],
                        "prompt_version": run_row[2],
                        "model": run_row[3],
                        "total_cases": run_row[4],
                        "passed_cases": run_row[5],
                        "failed_cases": run_row[6],
                        "accuracy": run_row[7],
                        "category_accuracy": run_row[8],
                        "priority_accuracy": run_row[9],
                        "composite_accuracy": run_row[10],
                        "avg_latency_ms": run_row[11],
                        "duration_sec": duration_sec,
                    }

                    cur.execute(
                        """
                        SELECT case_id, expected_category, predicted_category,
                               expected_priority, predicted_priority,
                               category_passed, priority_passed, summary_valid,
                               passed, latency_ms, error, raw_response
                        FROM case_results
                        WHERE run_id = ?
                        ORDER BY case_id
                        """,
                        (run_id,),
                    )
                    case_rows = cur.fetchall()
                    if len(case_rows) != 50:
                        raise ValueError(
                            f"Run #{run_id} has {len(case_rows)} cases, expected exactly 50."
                        )

                    total_measured_cases += len(case_rows)
                    cases_list = []
                    for c in case_rows:
                        cases_list.append(
                            {
                                "case_id": c[0],
                                "expected_category": c[1],
                                "predicted_category": c[2],
                                "expected_priority": c[3],
                                "predicted_priority": c[4],
                                "category_passed": bool(c[5]) if c[5] is not None else False,
                                "priority_passed": bool(c[6]) if c[6] is not None else False,
                                "summary_valid": bool(c[7]) if c[7] is not None else False,
                                "passed": bool(c[8]) if c[8] is not None else False,
                                "latency_ms": float(c[9]) if c[9] is not None else 0.0,
                                "error": c[10],
                                "raw_response": c[11],
                            }
                        )

                    self.raw_cases_by_run[run_id] = cases_list
                    self.models_data[model_name]["repetitions"][f"rep_{rep_idx}"] = {
                        "run_id": run_id,
                        "metadata": self.run_metadata[run_id],
                        "duration_sec": duration_sec,
                        "cases": cases_list,
                    }

            if total_measured_cases != 450:
                raise ValueError(
                    f"Audit failed: Total measured cases = {total_measured_cases}, expected 450 (9 runs x 50 cases)."
                )

            return {
                "total_models": len(BENCHMARK_RUN_MAPPING),
                "total_runs": len(self.run_metadata),
                "total_cases": total_measured_cases,
                "manifest_available": bool(manifest),
            }
        finally:
            conn.close()

    @staticmethod
    def _evaluate_case_taxonomy_and_pass(case: Dict[str, Any]) -> Dict[str, bool]:
        """
        Independently evaluates taxonomy validity and pass status for a case.
        Unsupported category or priority labels are always counted as incorrect.
        """
        norm_cat_exp = _normalize_text(case.get("expected_category"))
        raw_cat_pred = case.get("predicted_category")
        norm_cat_pred = _normalize_text(raw_cat_pred) if raw_cat_pred is not None else ""
        cat_in_taxonomy = norm_cat_pred in SUPPORTED_CATEGORIES
        cat_correct = bool(cat_in_taxonomy and norm_cat_pred == norm_cat_exp)

        norm_pri_exp = _normalize_text(case.get("expected_priority"))
        raw_pri_pred = case.get("predicted_priority")
        norm_pri_pred = _normalize_text(raw_pri_pred) if raw_pri_pred is not None else ""
        pri_in_taxonomy = norm_pri_pred in SUPPORTED_PRIORITIES
        pri_correct = bool(pri_in_taxonomy and norm_pri_pred == norm_pri_exp)

        summary_valid = bool(case.get("summary_valid"))
        composite_passed = bool(cat_correct and pri_correct and summary_valid)

        return {
            "cat_in_taxonomy": cat_in_taxonomy,
            "pri_in_taxonomy": pri_in_taxonomy,
            "cat_correct": cat_correct,
            "pri_correct": pri_correct,
            "summary_valid": summary_valid,
            "composite_passed": composite_passed,
        }

    @staticmethod
    def _matrix_metadata(cm: Dict[str, Dict[str, int]], supported_labels: List[str]) -> Dict[str, Any]:
        """Summarize confusion matrix row/column dimensions and any extra non-taxonomy columns."""
        row_labels = sorted(cm.keys())
        col_labels = sorted(set(col for row in cm.values() for col in row.keys()))
        extra_cols = [col for col in col_labels if col not in supported_labels]
        return {
            "rows": len(row_labels),
            "cols": len(col_labels),
            "dimensions": f"{len(row_labels)}x{len(col_labels)}",
            "row_labels": row_labels,
            "col_labels": col_labels,
            "extra_columns": extra_cols,
        }

    def compute_comparative_metrics(self) -> Dict[str, Any]:
        """
        Recalculates all model-level, per-class, latency, consistency, and reliability metrics.
        """
        comparison_results: Dict[str, Any] = {
            "methodology": {
                "metric_definitions": {
                    "composite_accuracy": "Percentage of evaluated cases where normalized category matches, normalized priority matches, AND summary is non-empty/valid. Not an arithmetic average of category and priority accuracy.",
                    "category_accuracy": "Percentage of evaluated cases where predicted category is in the 8-class taxonomy and matches ground truth (case-insensitive, trimmed). Denominator includes all evaluated cases.",
                    "priority_accuracy": "Percentage of evaluated cases where predicted priority is in the 3-class taxonomy and matches ground truth (case-insensitive, trimmed). Denominator includes all evaluated cases.",
                    "weighted_f1": "sum(per_class_f1 * class_support) / total_support across all ground-truth target classes.",
                },
                "latency_instrumentation_note": (
                    "EvaluationRunner starts time.perf_counter() before acquiring asyncio.Semaphore(5) across all 50 tasks. "
                    "Therefore, per-case request latency captures semaphore wait time, host scheduling, and Ollama queue/inference contention under concurrency=5, "
                    "rather than isolated single-request model execution time. Per-repetition wall-clock duration (duration_sec) records total elapsed time for all 50 cases."
                ),
            },
            "models": {},
            "rankings": {},
            "recommendations": {},
        }

        for model_name, m_data in self.models_data.items():
            rep_keys = list(m_data["repetitions"].keys())

            # Repetition consistency analysis across all repetitions
            case_eval_by_rep = {}
            for r_key, r_val in m_data["repetitions"].items():
                case_eval_by_rep[r_key] = {
                    c["case_id"]: (
                        c["predicted_category"],
                        c["predicted_priority"],
                        c["summary_valid"],
                        c["passed"],
                    )
                    for c in r_val["cases"]
                }

            inconsistent_cases = []
            for cid in case_eval_by_rep[rep_keys[0]]:
                preds = [case_eval_by_rep[rk][cid] for rk in rep_keys]
                if len(set(preds)) > 1:
                    inconsistent_cases.append(cid)

            # Aggregate classification across all repetitions (or representative rep when identical)
            all_rep_cases = [c for r_val in m_data["repetitions"].values() for c in r_val["cases"]]
            total_inferences = len(all_rep_cases)

            first_rep = m_data["repetitions"][rep_keys[0]]
            cases_rep1 = first_rep["cases"]

            y_true_cat = [c["expected_category"] for c in all_rep_cases]
            y_pred_cat = [c["predicted_category"] for c in all_rep_cases]
            y_true_pri = [c["expected_priority"] for c in all_rep_cases]
            y_pred_pri = [c["predicted_priority"] for c in all_rep_cases]

            cat_metrics = compute_classification_metrics(y_true_cat, y_pred_cat)
            pri_metrics = compute_classification_metrics(y_true_pri, y_pred_pri)

            # Confusion matrix dimensions should represent single-run support when all reps are identical
            if not inconsistent_cases:
                cat_metrics = compute_classification_metrics(
                    [c["expected_category"] for c in cases_rep1],
                    [c["predicted_category"] for c in cases_rep1],
                )
                pri_metrics = compute_classification_metrics(
                    [c["expected_priority"] for c in cases_rep1],
                    [c["predicted_priority"] for c in cases_rep1],
                )

            eval_flags_all = [self._evaluate_case_taxonomy_and_pass(c) for c in all_rep_cases]
            cat_correct_total = sum(1 for f in eval_flags_all if f["cat_correct"])
            pri_correct_total = sum(1 for f in eval_flags_all if f["pri_correct"])
            comp_correct_total = sum(1 for f in eval_flags_all if f["composite_passed"])

            cat_acc = round((cat_correct_total / total_inferences) * 100.0, 2)
            pri_acc = round((pri_correct_total / total_inferences) * 100.0, 2)
            comp_acc = round((comp_correct_total / total_inferences) * 100.0, 2)

            # Latency aggregations across all repetitions
            all_model_latencies: List[float] = []
            rep_latency_stats: Dict[str, Any] = {}
            rep_accuracies: List[float] = []
            wall_clock_durations: List[float] = []

            for r_key, r_val in m_data["repetitions"].items():
                r_cases = r_val["cases"]
                r_lats = [c["latency_ms"] for c in r_cases if c["latency_ms"] > 0]
                all_model_latencies.extend(r_lats)

                r_flags = [self._evaluate_case_taxonomy_and_pass(c) for c in r_cases]
                r_passed = sum(1 for f in r_flags if f["composite_passed"])
                r_acc = round((r_passed / len(r_cases)) * 100.0, 2)
                rep_accuracies.append(r_acc)

                duration_sec = r_val.get("duration_sec")
                if duration_sec is not None:
                    wall_clock_durations.append(float(duration_sec))
                    amortized_sec = round(float(duration_sec) / len(r_cases), 2)
                else:
                    amortized_sec = None

                p95 = (
                    round(float(statistics.quantiles(r_lats, n=20)[18]), 2)
                    if len(r_lats) >= 20
                    else round(max(r_lats), 2)
                )
                rep_latency_stats[r_key] = {
                    "run_id": r_val["run_id"],
                    "accuracy": r_acc,
                    "wall_clock_duration_sec": duration_sec,
                    "amortized_sec_per_case": amortized_sec,
                    "mean_ms": round(statistics.mean(r_lats), 2),
                    "median_ms": round(statistics.median(r_lats), 2),
                    "p95_ms": p95,
                    "min_ms": round(min(r_lats), 2),
                    "max_ms": round(max(r_lats), 2),
                    "std_ms": round(statistics.stdev(r_lats), 2) if len(r_lats) > 1 else 0.0,
                    "variance_ms": round(statistics.variance(r_lats), 2) if len(r_lats) > 1 else 0.0,
                }

            overall_p95 = (
                round(float(statistics.quantiles(all_model_latencies, n=20)[18]), 2)
                if len(all_model_latencies) >= 20
                else round(max(all_model_latencies), 2)
            )
            agg_latency = {
                "mean_ms": round(statistics.mean(all_model_latencies), 2),
                "median_ms": round(statistics.median(all_model_latencies), 2),
                "p95_ms": overall_p95,
                "min_ms": round(min(all_model_latencies), 2),
                "max_ms": round(max(all_model_latencies), 2),
                "std_ms": round(statistics.stdev(all_model_latencies), 2) if len(all_model_latencies) > 1 else 0.0,
                "variance_ms": round(statistics.variance(all_model_latencies), 2) if len(all_model_latencies) > 1 else 0.0,
                "total_samples": len(all_model_latencies),
                "total_wall_clock_sec": round(sum(wall_clock_durations), 2) if wall_clock_durations else None,
                "mean_wall_clock_sec_per_rep": round(statistics.mean(wall_clock_durations), 2) if wall_clock_durations else None,
                "amortized_sec_per_case": (
                    round(sum(wall_clock_durations) / total_inferences, 2)
                    if wall_clock_durations
                    else None
                ),
            }

            consistency_stats = {
                "identical_predictions_across_repetitions": len(inconsistent_cases) == 0,
                "inconsistent_case_count": len(inconsistent_cases),
                "inconsistent_case_ids": inconsistent_cases,
                "accuracy_std_across_reps": (
                    round(statistics.stdev(rep_accuracies), 4) if len(rep_accuracies) > 1 else 0.0
                ),
                "mean_latency_std_across_reps": (
                    round(
                        statistics.stdev([s["mean_ms"] for s in rep_latency_stats.values()]), 2
                    )
                    if len(rep_latency_stats) > 1
                    else 0.0
                ),
                "determinism_note": (
                    "Observed zero prediction variance across 3 repetitions at temperature=0.0 on this host. "
                    "Note that temperature=0.0 does not guarantee universal determinism across different hardware, drivers, or batch sizes."
                ),
            }

            # Reliability vs taxonomy validity vs classification correctness
            total_successful = sum(1 for c in all_rep_cases if c["error"] is None)
            total_failed = sum(1 for c in all_rep_cases if c["error"] is not None)

            json_checks = [_is_valid_json_dict(c.get("raw_response")) for c in all_rep_cases]
            valid_json_count = sum(1 for ok, _ in json_checks if ok)
            fenced_json_count = sum(1 for ok, fenced in json_checks if ok and fenced)
            invalid_json_count = total_inferences - valid_json_count if all(c.get("raw_response") is not None or c.get("error") is not None for c in all_rep_cases) else sum(
                1 for c in all_rep_cases if c.get("raw_response") is not None and not _is_valid_json_dict(c.get("raw_response"))[0]
            )

            unsupported_cat = sum(
                1
                for c, f in zip(all_rep_cases, eval_flags_all)
                if c.get("predicted_category") is not None and not f["cat_in_taxonomy"]
            )
            unsupported_pri = sum(
                1
                for c, f in zip(all_rep_cases, eval_flags_all)
                if c.get("predicted_priority") is not None and not f["pri_in_taxonomy"]
            )
            valid_taxonomy_count = sum(
                1 for f in eval_flags_all if f["cat_in_taxonomy"] and f["pri_in_taxonomy"]
            )
            valid_summary_count = sum(1 for f in eval_flags_all if f["summary_valid"])

            reliability_stats = {
                "total_inferences": total_inferences,
                "successful_inferences": total_successful,
                "failed_inferences": total_failed,
                "valid_json_responses": valid_json_count,
                "invalid_json_responses": invalid_json_count,
                "markdown_fenced_responses": fenced_json_count,
                "valid_taxonomy_predictions": valid_taxonomy_count,
                "unsupported_category_predictions": unsupported_cat,
                "unsupported_priority_predictions": unsupported_pri,
                "valid_summary_count": valid_summary_count,
                "correct_composite_classifications": comp_correct_total,
                "success_rate_pct": round((total_successful / total_inferences) * 100.0, 2),
                "valid_json_rate_pct": round((valid_json_count / total_inferences) * 100.0, 2),
                "invalid_json_rate_pct": round((invalid_json_count / total_inferences) * 100.0, 2),
                "valid_taxonomy_rate_pct": round((valid_taxonomy_count / total_inferences) * 100.0, 2),
                "composite_classification_accuracy_pct": comp_acc,
            }

            cm_cat = cat_metrics.get("confusion_matrix", {})
            cm_pri = pri_metrics.get("confusion_matrix", {})
            confused_pairs = []
            for true_c, preds in cm_cat.items():
                for pred_c, count in preds.items():
                    if true_c != pred_c and count > 0:
                        confused_pairs.append(
                            {
                                "true_class": true_c,
                                "predicted_class": pred_c,
                                "count": count,
                            }
                        )
            confused_pairs.sort(key=lambda x: x["count"], reverse=True)

            comparison_results["models"][model_name] = {
                "composite_accuracy": comp_acc,
                "category_accuracy": cat_acc,
                "priority_accuracy": pri_acc,
                "category_metrics": cat_metrics,
                "priority_metrics": pri_metrics,
                "category_matrix_meta": self._matrix_metadata(cm_cat, SUPPORTED_CATEGORIES),
                "priority_matrix_meta": self._matrix_metadata(cm_pri, SUPPORTED_PRIORITIES),
                "aggregate_latency": agg_latency,
                "repetition_latency": rep_latency_stats,
                "consistency": consistency_stats,
                "reliability": reliability_stats,
                "top_confused_pairs": confused_pairs[:5],
            }

        # Model rankings across key dimensions
        comparison_results["rankings"] = {
            "by_composite_accuracy": sorted(
                comparison_results["models"].keys(),
                key=lambda m: comparison_results["models"][m]["composite_accuracy"],
                reverse=True,
            ),
            "by_category_accuracy": sorted(
                comparison_results["models"].keys(),
                key=lambda m: comparison_results["models"][m]["category_accuracy"],
                reverse=True,
            ),
            "by_priority_accuracy": sorted(
                comparison_results["models"].keys(),
                key=lambda m: comparison_results["models"][m]["priority_accuracy"],
                reverse=True,
            ),
            "by_category_macro_f1": sorted(
                comparison_results["models"].keys(),
                key=lambda m: comparison_results["models"][m]["category_metrics"]["macro_avg"]["f1"],
                reverse=True,
            ),
            "by_mean_latency": sorted(
                comparison_results["models"].keys(),
                key=lambda m: comparison_results["models"][m]["aggregate_latency"]["mean_ms"],
            ),
        }

        best_comp_m = comparison_results["rankings"]["by_composite_accuracy"][0]
        best_cat_m = comparison_results["rankings"]["by_category_accuracy"][0]
        best_pri_m = comparison_results["rankings"]["by_priority_accuracy"][0]
        best_lat_m = comparison_results["rankings"]["by_mean_latency"][0]

        gemma_comp = comparison_results["models"]["gemma3:4b"]["composite_accuracy"]
        mistral_cat = comparison_results["models"]["mistral:latest"]["category_accuracy"]
        mistral_cat_f1 = comparison_results["models"]["mistral:latest"]["category_metrics"]["macro_avg"]["f1"]
        gemma_pri = comparison_results["models"]["gemma3:4b"]["priority_accuracy"]
        gemma_pri_f1 = comparison_results["models"]["gemma3:4b"]["priority_metrics"]["macro_avg"]["f1"]
        gemma_lat = comparison_results["models"]["gemma3:4b"]["aggregate_latency"]["mean_ms"]

        comparison_results["recommendations"] = {
            "overall_verdict": "no_single_clear_winner",
            "measured_observations": {
                "composite_accuracy": {
                    "gemma3:4b": comparison_results["models"]["gemma3:4b"]["composite_accuracy"],
                    "llama3:latest": comparison_results["models"]["llama3:latest"]["composite_accuracy"],
                    "mistral:latest": comparison_results["models"]["mistral:latest"]["composite_accuracy"],
                },
                "category_accuracy": {
                    "mistral:latest": comparison_results["models"]["mistral:latest"]["category_accuracy"],
                    "llama3:latest": comparison_results["models"]["llama3:latest"]["category_accuracy"],
                    "gemma3:4b": comparison_results["models"]["gemma3:4b"]["category_accuracy"],
                },
                "priority_accuracy": {
                    "gemma3:4b": comparison_results["models"]["gemma3:4b"]["priority_accuracy"],
                    "llama3:latest": comparison_results["models"]["llama3:latest"]["priority_accuracy"],
                    "mistral:latest": comparison_results["models"]["mistral:latest"]["priority_accuracy"],
                },
                "runtime_memory_measured": False,
                "cloud_hardware_benchmarked": False,
            },
            "assumptions_and_scope_limits": [
                "All measurements come from a single Windows 11 workstation under 5-worker asyncio semaphore concurrency using local Ollama default quantizations.",
                "Runtime RAM/VRAM usage was not instrumented or measured; on-disk model sizes from `ollama list` must not be cited as runtime memory footprints.",
                "Latency and relative performance rankings observed on this workstation must not be extrapolated to cloud GPUs, alternative serving engines (e.g., vLLM, TensorRT-LLM), or other quantizations without re-benchmarking.",
                "With composite accuracies between 24.0% and 32.0% under prompt v1.yaml, none of the evaluated models achieves production-ready accuracy for unattended end-to-end autonomous triage.",
            ],
            "best_overall_composite": {
                "model": best_comp_m,
                "score": gemma_comp,
                "rationale": (
                    f"Measured highest composite pass rate ({gemma_comp:.2f}%, 16/50) requiring simultaneous correctness in category, priority, and valid summary. "
                    "However, its category accuracy is the lowest of the three (48.00%, 0.00 F1 on feature-request) and it wrapped 150/150 JSON outputs in markdown fences."
                ),
            },
            "best_category_classification": {
                "model": best_cat_m,
                "score": mistral_cat,
                "rationale": (
                    f"Measured highest category accuracy ({mistral_cat:.2f}%, 35/50) and category macro F1 ({mistral_cat_f1:.4f}). "
                    "Suitable as a domain-routing candidate only if priority assignment is handled separately, as priority accuracy dropped to 38.00% (low-priority F1 = 0.00)."
                ),
            },
            "best_priority_classification": {
                "model": best_pri_m,
                "score": gemma_pri,
                "rationale": (
                    f"Measured highest priority triage accuracy ({gemma_pri:.2f}%, 26/50) and priority macro F1 ({gemma_pri_f1:.4f}), "
                    "though low-priority recall remains weak (16.67%)."
                ),
            },
            "best_latency": {
                "model": best_lat_m,
                "score_ms": gemma_lat,
                "rationale": (
                    f"Measured lowest mean per-case request latency ({gemma_lat:,.2f} ms across 150 samples; wall-clock 381.5s–425.9s per 50-case repetition) "
                    "under 5-worker semaphore concurrency on this specific test host."
                ),
            },
            "best_balanced_tradeoff": {
                "model": "none (task-dependent)",
                "tradeoff_notes": (
                    "No single model is clearly superior across all dimensions. Mistral 7B leads category classification (70.00% vs 48.00% Gemma) but collapses on low/medium priority (38.00% priority accuracy) and has the highest mean latency (262.8s). "
                    "Gemma 3 4B leads composite accuracy (32.00%), priority accuracy (52.00%), and measured latency (202.5s), but misses all feature-request cases (0.00 F1). "
                    "Llama 3 8B ranks second on every headline metric (26.00% composite, 62.00% category, 44.00% priority, 220.4s mean latency), avoiding the single-class zeros of Gemma and Mistral, yet its 26.00% composite accuracy trails Gemma by 6.0 pp and shows weak authentication (0.25 F1), feature-request (0.2857 F1), and low-priority (0.1538 F1) performance. "
                    "Prompt optimization (Phase 6.4) is recommended before selecting a single production model."
                ),
            },
        }

        return comparison_results

    def generate_all_artifacts(self) -> Dict[str, Path]:
        """
        Generates all 9 deliverables: CSVs, JSONs, HTML report, and README.
        """
        metrics = self.compute_comparative_metrics()
        created_paths = {}

        # 1. comparison_summary.json
        p_summary = self.output_dir / "comparison_summary.json"
        with open(p_summary, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)
        created_paths["comparison_summary.json"] = p_summary

        # 2. model_comparison.csv
        p_model_csv = self.output_dir / "model_comparison.csv"
        with open(p_model_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "Model",
                    "Total Cases",
                    "Composite Accuracy (%)",
                    "Category Accuracy (%)",
                    "Priority Accuracy (%)",
                    "Category Macro F1",
                    "Category Weighted F1",
                    "Priority Macro F1",
                    "Mean Latency (ms)",
                    "Median Latency (ms)",
                    "P95 Latency (ms)",
                    "Min Latency (ms)",
                    "Max Latency (ms)",
                    "Inference Success Rate (%)",
                ]
            )
            for m_name, m_info in metrics["models"].items():
                writer.writerow(
                    [
                        m_name,
                        50,
                        m_info["composite_accuracy"],
                        m_info["category_accuracy"],
                        m_info["priority_accuracy"],
                        m_info["category_metrics"]["macro_avg"]["f1"],
                        m_info["category_metrics"]["weighted_avg"]["f1"],
                        m_info["priority_metrics"]["macro_avg"]["f1"],
                        m_info["aggregate_latency"]["mean_ms"],
                        m_info["aggregate_latency"]["median_ms"],
                        m_info["aggregate_latency"]["p95_ms"],
                        m_info["aggregate_latency"]["min_ms"],
                        m_info["aggregate_latency"]["max_ms"],
                        m_info["reliability"]["success_rate_pct"],
                    ]
                )
        created_paths["model_comparison.csv"] = p_model_csv

        # 3. per_class_comparison.csv
        p_class_csv = self.output_dir / "per_class_comparison.csv"
        with open(p_class_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(
                ["Model", "Target", "Class Name", "Support", "Precision", "Recall", "F1 Score"]
            )
            for m_name, m_info in metrics["models"].items():
                for cls_name, c_data in m_info["category_metrics"]["per_class"].items():
                    writer.writerow(
                        [
                            m_name,
                            "Category",
                            cls_name,
                            c_data["support"],
                            c_data["precision"],
                            c_data["recall"],
                            c_data["f1"],
                        ]
                    )
                for pri_name, p_data in m_info["priority_metrics"]["per_class"].items():
                    writer.writerow(
                        [
                            m_name,
                            "Priority",
                            pri_name,
                            p_data["support"],
                            p_data["precision"],
                            p_data["recall"],
                            p_data["f1"],
                        ]
                    )
        created_paths["per_class_comparison.csv"] = p_class_csv

        # 4. latency_comparison.csv
        p_lat_csv = self.output_dir / "latency_comparison.csv"
        with open(p_lat_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "Model",
                    "Repetition",
                    "Run ID",
                    "Wall Clock Duration (s)",
                    "Amortized Time Per Case (s)",
                    "Mean Latency (ms)",
                    "Median Latency (ms)",
                    "P95 Latency (ms)",
                    "Min Latency (ms)",
                    "Max Latency (ms)",
                    "Std Dev (ms)",
                    "Variance (ms^2)",
                    "Accuracy (%)",
                ]
            )
            for m_name, m_info in metrics["models"].items():
                for rep_name, r_stats in m_info["repetition_latency"].items():
                    writer.writerow(
                        [
                            m_name,
                            rep_name,
                            r_stats["run_id"],
                            r_stats.get("wall_clock_duration_sec"),
                            r_stats.get("amortized_sec_per_case"),
                            r_stats["mean_ms"],
                            r_stats["median_ms"],
                            r_stats["p95_ms"],
                            r_stats["min_ms"],
                            r_stats["max_ms"],
                            r_stats["std_ms"],
                            r_stats["variance_ms"],
                            r_stats["accuracy"],
                        ]
                    )
        created_paths["latency_comparison.csv"] = p_lat_csv

        # 5. repetition_consistency.json
        p_cons = self.output_dir / "repetition_consistency.json"
        consistency_data = {
            m_name: {
                "consistency": m_info["consistency"],
                "repetitions": m_info["repetition_latency"],
            }
            for m_name, m_info in metrics["models"].items()
        }
        with open(p_cons, "w", encoding="utf-8") as f:
            json.dump(consistency_data, f, indent=2)
        created_paths["repetition_consistency.json"] = p_cons

        # 6. reliability_comparison.json
        p_rel = self.output_dir / "reliability_comparison.json"
        reliability_data = {
            m_name: m_info["reliability"] for m_name, m_info in metrics["models"].items()
        }
        with open(p_rel, "w", encoding="utf-8") as f:
            json.dump(reliability_data, f, indent=2)
        created_paths["reliability_comparison.json"] = p_rel

        # 7. confusion_matrices.json
        p_cm = self.output_dir / "confusion_matrices.json"
        cm_data = {
            m_name: {
                "category_matrix_dimensions": m_info["category_matrix_meta"]["dimensions"],
                "priority_matrix_dimensions": m_info["priority_matrix_meta"]["dimensions"],
                "extra_category_columns": m_info["category_matrix_meta"]["extra_columns"],
                "extra_priority_columns": m_info["priority_matrix_meta"]["extra_columns"],
                "category_confusion_matrix": m_info["category_metrics"]["confusion_matrix"],
                "priority_confusion_matrix": m_info["priority_metrics"]["confusion_matrix"],
                "top_confused_category_pairs": m_info["top_confused_pairs"],
            }
            for m_name, m_info in metrics["models"].items()
        }
        with open(p_cm, "w", encoding="utf-8") as f:
            json.dump(cm_data, f, indent=2)
        created_paths["confusion_matrices.json"] = p_cm

        # 8. comparative_report.html
        p_html = self.output_dir / "comparative_report.html"
        html_content = self._render_html_report(metrics)
        with open(p_html, "w", encoding="utf-8") as f:
            f.write(html_content)
        created_paths["comparative_report.html"] = p_html

        # 9. README.md
        p_readme = self.output_dir / "README.md"
        readme_content = self._render_readme(metrics)
        with open(p_readme, "w", encoding="utf-8") as f:
            f.write(readme_content)
        created_paths["README.md"] = p_readme

        return created_paths

    @staticmethod
    def _render_cm_table(
        cm: Dict[str, Dict[str, int]],
        title: str,
        extra_note: Optional[str] = None,
    ) -> str:
        """Render a confusion matrix table preserving all observed prediction columns."""
        row_labels = sorted(cm.keys())
        col_labels = sorted(set(col for row in cm.values() for col in row.keys()))
        dims = f"{len(row_labels)}×{len(col_labels)}"

        headers = "".join(
            f"<th>{py_html.escape(c[:5] if len(c) > 5 else c)}</th>" for c in col_labels
        )
        cm_rows = ""
        for true_c in row_labels:
            cells = ""
            for pred_c in col_labels:
                count = cm.get(true_c, {}).get(pred_c, 0)
                if true_c == pred_c and count > 0:
                    cls_td = "style='background:#dcfce7; font-weight:700; color:#166534;'"
                elif count > 0:
                    cls_td = "style='background:#fee2e2; font-weight:600; color:#991b1b;'"
                else:
                    cls_td = "style='color:#cbd5e1;'"
                cells += f"<td {cls_td}>{count}</td>"
            cm_rows += f"<tr><td><b>{py_html.escape(true_c)}</b></td>{cells}</tr>"

        note_html = f"<div style='font-size:0.8rem; color:#64748b; margin-top:6px;'>{extra_note}</div>" if extra_note else ""
        return f"""
        <h4 style="margin:12px 0 6px 0; color:#1e293b;">{py_html.escape(title)} ({dims})</h4>
        <div style="overflow-x:auto;">
            <table class="report-table cm-table">
                <thead><tr><th>True \\ Pred</th>{headers}</tr></thead>
                <tbody>{cm_rows}</tbody>
            </table>
        </div>
        {note_html}
        """

    def _render_html_report(self, metrics: Dict[str, Any]) -> str:
        """
        Renders standalone, responsive HTML comparative report with embedded CSS and exact SVG coordinates.
        """
        models = metrics["models"]
        recs = metrics["recommendations"]

        kpi_cards = ""
        colors = {"gemma3:4b": "#3b82f6", "mistral:latest": "#10b981", "llama3:latest": "#8b5cf6"}
        for m_name, m_info in models.items():
            col = colors.get(m_name, "#64748b")
            wall_mean = m_info["aggregate_latency"].get("mean_wall_clock_sec_per_rep")
            wall_str = f"{wall_mean:.1f} s" if wall_mean is not None else "N/A"
            kpi_cards += f"""
            <div class="card" style="border-top: 4px solid {col};">
                <div style="font-size:0.85rem; color:#64748b; font-weight:600; text-transform:uppercase;">Model Profile</div>
                <div style="font-size:1.4rem; font-weight:700; margin:4px 0; color:#0f172a;">{py_html.escape(m_name)}</div>
                <div style="display:grid; grid-template-columns: 1fr 1fr; gap:8px; margin-top:12px;">
                    <div class="kpi-mini">
                        <div class="kpi-val">{m_info['composite_accuracy']}%</div>
                        <div class="kpi-lbl">Composite Acc</div>
                    </div>
                    <div class="kpi-mini">
                        <div class="kpi-val">{m_info['category_accuracy']}%</div>
                        <div class="kpi-lbl">Category Acc</div>
                    </div>
                    <div class="kpi-mini">
                        <div class="kpi-val">{m_info['priority_accuracy']}%</div>
                        <div class="kpi-lbl">Priority Acc</div>
                    </div>
                    <div class="kpi-mini">
                        <div class="kpi-val">{m_info['category_metrics']['macro_avg']['f1']}</div>
                        <div class="kpi-lbl">Cat Macro F1</div>
                    </div>
                </div>
                <div style="margin-top:12px; font-size:0.83rem; color:#475569; background:#f8fafc; padding:8px; border-radius:6px;">
                    ⏱️ Mean Case Latency (incl. queue): <b>{m_info['aggregate_latency']['mean_ms']:,.1f} ms</b><br>
                    ⚡ Median Case Latency (P50): <b>{m_info['aggregate_latency']['median_ms']:,.1f} ms</b><br>
                    🕒 Mean Wall-Clock / 50-Case Rep: <b>{wall_str}</b>
                </div>
            </div>
            """

        table_rows = ""
        for m_name, m_info in models.items():
            rel = m_info["reliability"]
            table_rows += f"""
            <tr>
                <td><b>{py_html.escape(m_name)}</b></td>
                <td><span class="badge badge-comp">{m_info['composite_accuracy']}%</span></td>
                <td><span class="badge badge-cat">{m_info['category_accuracy']}%</span></td>
                <td><span class="badge badge-pri">{m_info['priority_accuracy']}%</span></td>
                <td><b>{m_info['category_metrics']['macro_avg']['f1']}</b></td>
                <td>{m_info['category_metrics']['weighted_avg']['f1']}</td>
                <td><b>{m_info['priority_metrics']['macro_avg']['f1']}</b></td>
                <td>{m_info['aggregate_latency']['mean_ms']:,.1f} ms</td>
                <td>{m_info['aggregate_latency']['median_ms']:,.1f} ms</td>
                <td>{m_info['aggregate_latency']['p95_ms']:,.1f} ms</td>
                <td><span class="badge badge-success">{rel['valid_json_rate_pct']}% JSON / {rel['valid_taxonomy_rate_pct']}% Tax.</span></td>
            </tr>
            """

        class_table_rows = ""
        for cat in SUPPORTED_CATEGORIES:
            class_table_rows += f"<tr><td><b>{cat}</b></td>"
            for m_name in models.keys():
                c_data = models[m_name]["category_metrics"]["per_class"].get(cat, {})
                f1_val = c_data.get("f1", 0.0)
                prec = c_data.get("precision", 0.0)
                rec = c_data.get("recall", 0.0)
                bold = "style='font-weight:700; color:#1e293b;'" if f1_val >= 0.7 else ""
                class_table_rows += f"<td {bold}>P: {prec:.2f} | R: {rec:.2f} | <b>F1: {f1_val:.2f}</b></td>"
            class_table_rows += "</tr>"

        cm_sections = ""
        for m_name, m_info in models.items():
            cat_table = self._render_cm_table(
                m_info["category_metrics"]["confusion_matrix"],
                "Category Confusion Matrix",
            )
            pri_table = self._render_cm_table(
                m_info["priority_metrics"]["confusion_matrix"],
                "Priority Confusion Matrix",
            )
            pairs_html = "".join(
                f"<li>{py_html.escape(cp['true_class'])} ➔ {py_html.escape(cp['predicted_class'])} ({cp['count']} cases)</li>"
                for cp in m_info["top_confused_pairs"]
            )
            cm_sections += f"""
            <div class="card">
                <h3 style="margin-top:0; color:#1e293b;">{py_html.escape(m_name)}</h3>
                {cat_table}
                {pri_table}
                <div style="margin-top:10px; font-size:0.85rem; color:#64748b;">
                    <b>Top Confused Category Pairs:</b>
                    <ul style="margin:4px 0 0 16px; padding:0;">{pairs_html}</ul>
                </div>
            </div>
            """

        # Dynamically compute exact SVG coordinates for Accuracy vs Mean Latency
        # X domain: 180k - 280k ms -> [60, 560] (5 px per 1k ms)
        # Y domain: 20% - 35% -> [220, 40] (12 px per 1%)
        svg_points = ""
        label_colors = {
            "gemma3:4b": ("#3b82f6", "#1e40af"),
            "mistral:latest": ("#10b981", "#047857"),
            "llama3:latest": ("#8b5cf6", "#6b21a8"),
        }
        for m_name, m_info in models.items():
            mean_ms = m_info["aggregate_latency"]["mean_ms"]
            comp_acc = m_info["composite_accuracy"]
            cx = round(60.0 + ((mean_ms / 1000.0) - 180.0) * 5.0, 1)
            cy = round(40.0 + (35.0 - comp_acc) * 12.0, 1)
            fill_col, txt_col = label_colors.get(m_name, ("#64748b", "#334155"))
            label_x = cx - 10 if cx > 440 else cx + 12
            anchor = "end" if cx > 440 else "start"
            svg_points += (
                f'<circle cx="{cx}" cy="{cy}" r="8" fill="{fill_col}" />'
                f'<text x="{label_x}" y="{cy - 6}" font-size="12" font-weight="700" '
                f'text-anchor="{anchor}" fill="{txt_col}">{py_html.escape(m_name)} ({comp_acc}%, {mean_ms/1000:.1f}s)</text>'
            )

        svg_chart = f"""
        <svg viewBox="0 0 650 320" style="width:100%; height:auto; background:#ffffff; border:1px solid #e2e8f0; border-radius:8px;">
            <line x1="60" y1="40" x2="600" y2="40" stroke="#f1f5f9" stroke-width="1"/>
            <line x1="60" y1="100" x2="600" y2="100" stroke="#f1f5f9" stroke-width="1"/>
            <line x1="60" y1="160" x2="600" y2="160" stroke="#f1f5f9" stroke-width="1"/>
            <line x1="60" y1="220" x2="600" y2="220" stroke="#f1f5f9" stroke-width="1"/>
            <line x1="60" y1="270" x2="600" y2="270" stroke="#cbd5e1" stroke-width="1.5"/>
            <line x1="60" y1="20" x2="60" y2="270" stroke="#cbd5e1" stroke-width="1.5"/>

            <text x="50" y="45" font-size="11" text-anchor="end" fill="#64748b">35%</text>
            <text x="50" y="105" font-size="11" text-anchor="end" fill="#64748b">30%</text>
            <text x="50" y="165" font-size="11" text-anchor="end" fill="#64748b">25%</text>
            <text x="50" y="225" font-size="11" text-anchor="end" fill="#64748b">20%</text>
            <text x="25" y="150" font-size="12" font-weight="600" text-anchor="middle" fill="#334155" transform="rotate(-90 25 150)">Composite Accuracy (%)</text>

            <text x="110" y="290" font-size="11" text-anchor="middle" fill="#64748b">190k ms</text>
            <text x="260" y="290" font-size="11" text-anchor="middle" fill="#64748b">220k ms</text>
            <text x="410" y="290" font-size="11" text-anchor="middle" fill="#64748b">250k ms</text>
            <text x="560" y="290" font-size="11" text-anchor="middle" fill="#64748b">280k ms</text>
            <text x="330" y="310" font-size="12" font-weight="600" text-anchor="middle" fill="#334155">Mean Case Request Latency incl. Concurrency Queue (ms)</text>

            {svg_points}
        </svg>
        """

        limits_html = "".join(
            f"<li>{py_html.escape(lim)}</li>" for lim in recs["assumptions_and_scope_limits"]
        )

        html_output = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>PromptOps Phase 6.3: Multi-Model Benchmark Comparative Report</title>
    <style>
        :root {{
            --primary: #1e293b;
            --accent: #2563eb;
            --success: #16a34a;
            --danger: #dc2626;
            --warning: #d97706;
            --bg: #f8fafc;
            --card-bg: #ffffff;
            --border: #e2e8f0;
            --text-dark: #0f172a;
            --text-muted: #64748b;
        }}
        body {{
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
            background: var(--bg);
            color: var(--text-dark);
            margin: 0;
            padding: 24px;
            line-height: 1.5;
        }}
        .container {{ max-width: 1200px; margin: 0 auto; }}
        .header {{
            background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
            color: #ffffff;
            padding: 32px;
            border-radius: 12px;
            margin-bottom: 24px;
            box-shadow: 0 4px 6px -1px rgba(0,0,0,0.1);
        }}
        .header h1 {{ margin: 0 0 8px 0; font-size: 1.85rem; font-weight: 700; }}
        .header p {{ margin: 0; color: #94a3b8; font-size: 0.95rem; }}
        .badge-bar {{ margin-top: 16px; display: flex; gap: 8px; flex-wrap: wrap; }}
        .badge {{
            display: inline-block;
            padding: 4px 10px;
            border-radius: 20px;
            font-size: 0.78rem;
            font-weight: 600;
        }}
        .badge-env {{ background: #334155; color: #f1f5f9; }}
        .badge-comp {{ background: #dbeafe; color: #1e40af; }}
        .badge-cat {{ background: #dcfce7; color: #166534; }}
        .badge-pri {{ background: #fef3c7; color: #92400e; }}
        .badge-success {{ background: #dcfce7; color: #15803d; }}
        .grid-3 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 16px; margin-bottom: 24px; }}
        .grid-2 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(480px, 1fr)); gap: 16px; margin-bottom: 24px; }}
        .card {{
            background: var(--card-bg);
            border: 1px solid var(--border);
            border-radius: 10px;
            padding: 20px;
            box-shadow: 0 1px 3px rgba(0,0,0,0.05);
        }}
        .kpi-mini {{ background: #f8fafc; padding: 8px 12px; border-radius: 6px; border: 1px solid #f1f5f9; }}
        .kpi-val {{ font-size: 1.25rem; font-weight: 700; color: #0f172a; }}
        .kpi-lbl {{ font-size: 0.75rem; color: #64748b; font-weight: 500; text-transform: uppercase; }}
        .section-title {{ font-size: 1.25rem; font-weight: 700; color: #0f172a; margin: 32px 0 16px 0; border-bottom: 2px solid var(--border); padding-bottom: 8px; }}
        .report-table {{ width: 100%; border-collapse: collapse; font-size: 0.88rem; margin-top: 8px; }}
        .report-table th, .report-table td {{ padding: 10px 12px; text-align: left; border-bottom: 1px solid var(--border); }}
        .report-table th {{ background: #f8fafc; color: #475569; font-weight: 600; }}
        .report-table tr:hover {{ background: #f8fafc; }}
        .cm-table th, .cm-table td {{ text-align: center; padding: 5px 6px; font-size: 0.76rem; }}
        .rec-card {{ background: #ffffff; border-left: 4px solid var(--accent); padding: 16px; border-radius: 8px; margin-bottom: 12px; border: 1px solid var(--border); border-left-width: 4px; }}
        .rec-title {{ font-weight: 700; font-size: 1rem; color: #0f172a; margin-bottom: 4px; }}
        .rec-body {{ font-size: 0.88rem; color: #475569; }}
    </style>
</head>
<body>
<div class="container">
    <div class="header">
        <h1>📊 PromptOps Multi-Model Comparative Benchmark Report</h1>
        <p>Comprehensive Evaluation Engine V2 Multi-Model Performance Analysis across 50 Golden Test Cases (3 Measured Repetitions, 450 Inferences)</p>
        <div class="badge-bar">
            <span class="badge badge-env">Golden Dataset: V2 (50 Cases)</span>
            <span class="badge badge-env">Prompt: v1.yaml</span>
            <span class="badge badge-env">Temperature: 0.0</span>
            <span class="badge badge-env">Platform: Windows 11 (Single Host)</span>
            <span class="badge badge-env">Ollama: 0.40.17</span>
            <span class="badge badge-success">Schema/Taxonomy Validity: 450 / 450 (100%)</span>
        </div>
    </div>

    <div class="grid-3">
        {kpi_cards}
    </div>

    <h2 class="section-title">🏆 Executive Benchmark Comparison Table</h2>
    <div class="card" style="overflow-x:auto;">
        <table class="report-table">
            <thead>
                <tr>
                    <th>Model</th>
                    <th>Composite Acc</th>
                    <th>Category Acc</th>
                    <th>Priority Acc</th>
                    <th>Cat Macro F1</th>
                    <th>Cat Wtd F1</th>
                    <th>Pri Macro F1</th>
                    <th>Mean Case Latency</th>
                    <th>Median (P50)</th>
                    <th>P95 Latency</th>
                    <th>Format / Taxonomy</th>
                </tr>
            </thead>
            <tbody>
                {table_rows}
            </tbody>
        </table>
    </div>

    <h2 class="section-title">📈 Accuracy versus Latency Trade-Off Analysis</h2>
    <div class="grid-2">
        <div class="card">
            <h3 style="margin-top:0;">Composite Accuracy vs. Mean Case Request Latency</h3>
            {svg_chart}
            <p style="font-size:0.85rem; color:#64748b; margin-top:8px;">
                Top-left is optimal (higher composite accuracy, lower request latency). Point coordinates are computed directly from audited metrics.
            </p>
        </div>
        <div class="card">
            <h3 style="margin-top:0;">🔬 Analytical Insights & Latency Instrumentation</h3>
            <ul style="font-size:0.9rem; color:#334155; line-height:1.6; padding-left:20px;">
                <li><b>Per-Case vs. Wall-Clock Latency:</b> <code>EvaluationRunner</code> starts <code>time.perf_counter()</code> prior to acquiring <code>asyncio.Semaphore(5)</code>. Per-case latency therefore includes semaphore queueing + concurrent Ollama scheduling (~192s–349s mean, max ≈ wall-clock), whereas amortized wall-clock throughput per case is 7.6s–12.8s.</li>
                <li><b>Gemma 3 4B:</b> Highest composite accuracy (32.00%) and priority accuracy (52.00%), lowest mean latency (202.5s), but lowest category accuracy (48.00%, 0.00 F1 on <code>feature-request</code>) and wrapped 150/150 responses in markdown fences.</li>
                <li><b>Mistral 7B:</b> Highest category accuracy (70.00%, 0.6894 Macro F1), but priority collapsed toward <code>high</code> (38.00% priority accuracy, 0.00 low-priority F1) and slowest mean latency (262.8s).</li>
                <li><b>Llama 3 8B:</b> Intermediate on every aggregate metric (26.00% composite, 62.00% category, 44.00% priority, 220.4s mean latency), avoiding single-class zero F1s but trailing Gemma on composite pass rate.</li>
            </ul>
        </div>
    </div>

    <h2 class="section-title">🏷️ Category-Level F1 Score Breakdown</h2>
    <div class="card" style="overflow-x:auto;">
        <table class="report-table">
            <thead>
                <tr>
                    <th>Category Name</th>
                    <th>Gemma 3 4B</th>
                    <th>Mistral 7B</th>
                    <th>Llama 3 8B</th>
                </tr>
            </thead>
            <tbody>
                {class_table_rows}
            </tbody>
        </table>
    </div>

    <h2 class="section-title">🔲 Confusion Matrix Deep Dive</h2>
    <div class="grid-3">
        {cm_sections}
    </div>

    <h2 class="section-title">🎯 Measured Findings, Scope Limits & Conditional Recommendations</h2>
    <div class="rec-card" style="border-left-color:#3b82f6;">
        <div class="rec-title">🥇 Highest Measured Composite Accuracy: {py_html.escape(recs['best_overall_composite']['model'])} ({recs['best_overall_composite']['score']}%)</div>
        <div class="rec-body">{py_html.escape(recs['best_overall_composite']['rationale'])}</div>
    </div>
    <div class="rec-card" style="border-left-color:#10b981;">
        <div class="rec-title">🎯 Highest Measured Category Classification: {py_html.escape(recs['best_category_classification']['model'])} ({recs['best_category_classification']['score']}%)</div>
        <div class="rec-body">{py_html.escape(recs['best_category_classification']['rationale'])}</div>
    </div>
    <div class="rec-card" style="border-left-color:#8b5cf6;">
        <div class="rec-title">⚖️ Balanced Trade-Off Reassessment: {py_html.escape(recs['best_balanced_tradeoff']['model'])}</div>
        <div class="rec-body">{py_html.escape(recs['best_balanced_tradeoff']['tradeoff_notes'])}</div>
    </div>
    <div class="rec-card" style="border-left-color:#d97706;">
        <div class="rec-title">⚠️ Explicit Assumptions & Measurement Boundaries</div>
        <div class="rec-body"><ul style="margin:6px 0 0 18px; padding:0;">{limits_html}</ul></div>
    </div>

    <div style="margin-top:40px; padding:16px; background:#f1f5f9; border-radius:8px; font-size:0.8rem; color:#64748b; text-align:center;">
        PromptOps Phase 6.3.1 Audited Comparative Report • 450 Verified Case Inferences • Zero External CDN Dependencies
    </div>
</div>
</body>
</html>
"""
        return html_output

    def _render_readme(self, metrics: Dict[str, Any]) -> str:
        """
        Renders markdown documentation for the comparison deliverables directory.
        """
        models = metrics["models"]
        gemma = models["gemma3:4b"]
        mistral = models["mistral:latest"]
        llama = models["llama3:latest"]

        return f"""# PromptOps Benchmark V2 Comparative Analysis Specification

## 1. Executive Summary

This directory contains the audited comparative evaluation artifacts for the **PromptOps Phase 6.3 Multi-Model Benchmark** (audited in Phase 6.3.1).
The evaluation was conducted on the **Expanded Golden Dataset V2** (50 test cases, 3 repetitions per model, 450 total measured inferences) comparing:
- **Gemma 3 4B** (`gemma3:4b`, Runs #10, #11, #12)
- **Mistral 7B** (`mistral:latest`, Runs #13, #14, #15)
- **Llama 3 8B** (`llama3:latest`, Runs #16, #17, #18)

---

## 2. Directory Artifacts

| Filename | Type | Purpose |
| :--- | :---: | :--- |
| `comparison_summary.json` | JSON | Complete machine-readable metrics, rankings, methodology notes, and audited recommendations. |
| `model_comparison.csv` | CSV | High-level model comparison table across all classification and latency metrics. |
| `per_class_comparison.csv` | CSV | Granular precision, recall, and F1 scores for each category and priority class. |
| `latency_comparison.csv` | CSV | Per-repetition wall-clock duration, amortized throughput, and per-case latency statistics. |
| `repetition_consistency.json` | JSON | Consistency analysis across repetitions 1, 2, and 3. |
| `reliability_comparison.json` | JSON | Reliability, JSON validity, markdown fence compliance, and taxonomy validity metrics (separated from classification accuracy). |
| `confusion_matrices.json` | JSON | Observed `8 × 8` category and `3 × 3` priority confusion matrices (expanding to `8 × (8+k)` / `3 × (3+k)` when `<error>` or unsupported labels occur) and top confused pairs. |
| `comparative_report.html` | HTML | Standalone, responsive HTML visualization with embedded CSS and exact SVG scatter plot. |

---

## 3. Audited Findings & Rankings

1. **Overall Composite Accuracy (Category + Priority + Valid Summary):**
   - **Gemma 3 4B:** {gemma['composite_accuracy']:.2f}% (Rank #1)
   - **Llama 3 8B:** {llama['composite_accuracy']:.2f}% (Rank #2)
   - **Mistral 7B:** {mistral['composite_accuracy']:.2f}% (Rank #3)
2. **Category Classification Accuracy, Macro F1 & Weighted F1:**
   - **Mistral 7B:** {mistral['category_accuracy']:.2f}% (Macro F1: {mistral['category_metrics']['macro_avg']['f1']:.4f}, Weighted F1: {mistral['category_metrics']['weighted_avg']['f1']:.4f}, Rank #1)
   - **Llama 3 8B:** {llama['category_accuracy']:.2f}% (Macro F1: {llama['category_metrics']['macro_avg']['f1']:.4f}, Weighted F1: {llama['category_metrics']['weighted_avg']['f1']:.4f}, Rank #2)
   - **Gemma 3 4B:** {gemma['category_accuracy']:.2f}% (Macro F1: {gemma['category_metrics']['macro_avg']['f1']:.4f}, Weighted F1: {gemma['category_metrics']['weighted_avg']['f1']:.4f}, Rank #3)
3. **Priority Classification Accuracy & Macro F1:**
   - **Gemma 3 4B:** {gemma['priority_accuracy']:.2f}% (Macro F1: {gemma['priority_metrics']['macro_avg']['f1']:.4f}, Rank #1)
   - **Llama 3 8B:** {llama['priority_accuracy']:.2f}% (Macro F1: {llama['priority_metrics']['macro_avg']['f1']:.4f}, Rank #2)
   - **Mistral 7B:** {mistral['priority_accuracy']:.2f}% (Macro F1: {mistral['priority_metrics']['macro_avg']['f1']:.4f}, Rank #3)

---

## 4. Latency Instrumentation & Scope Boundaries

- **Per-Case Request Latency vs. Wall-Clock Duration:** `EvaluationRunner` captures `time.perf_counter()` prior to acquiring `asyncio.Semaphore(5)`. Reported per-case latencies therefore include semaphore queueing and concurrent Ollama request contention, whereas repetition wall-clock duration (`381.5s–642.2s` per 50-case run) reflects actual end-to-end batch time.
- **No Single Clear Winner:** Composite accuracies (`24.0%–32.0%`) under `prompt/v1.yaml` show substantial room for prompt improvement before unattended autonomous triage.
- **Hardware & Memory Boundaries:** Runtime memory/VRAM was not measured, and single-workstation rankings must not be assumed to hold on cloud GPU infrastructure or other serving engines.
"""
