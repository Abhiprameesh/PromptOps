# PromptOps Benchmark V2 Comparative Analysis Specification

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
   - **Gemma 3 4B:** 32.00% (Rank #1)
   - **Llama 3 8B:** 26.00% (Rank #2)
   - **Mistral 7B:** 24.00% (Rank #3)
2. **Category Classification Accuracy, Macro F1 & Weighted F1:**
   - **Mistral 7B:** 70.00% (Macro F1: 0.6894, Weighted F1: 0.6782, Rank #1)
   - **Llama 3 8B:** 62.00% (Macro F1: 0.5970, Weighted F1: 0.5926, Rank #2)
   - **Gemma 3 4B:** 48.00% (Macro F1: 0.4357, Weighted F1: 0.4303, Rank #3)
3. **Priority Classification Accuracy & Macro F1:**
   - **Gemma 3 4B:** 52.00% (Macro F1: 0.4505, Rank #1)
   - **Llama 3 8B:** 44.00% (Macro F1: 0.3271, Rank #2)
   - **Mistral 7B:** 38.00% (Macro F1: 0.2153, Rank #3)

---

## 4. Latency Instrumentation & Scope Boundaries

- **Per-Case Request Latency vs. Wall-Clock Duration:** `EvaluationRunner` captures `time.perf_counter()` prior to acquiring `asyncio.Semaphore(5)`. Reported per-case latencies therefore include semaphore queueing and concurrent Ollama request contention, whereas repetition wall-clock duration (`381.5s–642.2s` per 50-case run) reflects actual end-to-end batch time.
- **No Single Clear Winner:** Composite accuracies (`24.0%–32.0%`) under `prompt/v1.yaml` show substantial room for prompt improvement before unattended autonomous triage.
- **Hardware & Memory Boundaries:** Runtime memory/VRAM was not measured, and single-workstation rankings must not be assumed to hold on cloud GPU infrastructure or other serving engines.
