## ⛔ PromptOps Regression Gate: FAILED

- **Overall Status:** `REGRESSION` (Severity: `CRITICAL`, Strict Mode: `True`)
- **Baseline Run:** `#1` (2026-12-02T16:23:14.122015)
- **Candidate Run:** `#1` (2026-12-02T20:35:17.527117)
- **Model:** `gemma3:4b` | **Prompt Version:** `v1-degraded-bias`
- **Latency Included in Gate/Status:** `False`
- **Comparison Confidence:** `strict` (Digest Verified: `True`)
- **Baseline Provenance Status:** `strict_reproducible`
- **Baseline Prompt SHA-256:** `4a11bade4192f565...`
- **Candidate Prompt SHA-256:** `5ee582c62843ca31...` (Changed: `True`)
- **Dataset:** `v2` (`d22f8f0ea3f04574...`)

### Metrics Comparison

| Metric | Baseline | Candidate | Delta | Status |
| :--- | :---: | :---: | :---: | :---: |
| `accuracy` | 32.00 | 6.00 | -26.00 | `CRITICAL` |
| `category_accuracy` | 50.00 | 28.00 | -22.00 | `CRITICAL` |
| `priority_accuracy` | 52.00 | 24.00 | -28.00 | `CRITICAL` |
| `composite_accuracy` | 32.00 | 6.00 | -26.00 | `CRITICAL` |
| `avg_latency_ms` | 214445.40 | 250531.26 | +36085.86 | `IGNORED` |
| `category_macro_f1` | 0.4813 | 0.2610 | -0.2203 | `CRITICAL` |
| `category_weighted_f1` | 0.4740 | 0.2622 | -0.2118 | `CRITICAL` |
| `priority_macro_f1` | 0.4505 | 0.1290 | -0.3215 | `CRITICAL` |

### Case-Level Churn

- **Recovered:** 2 ['GH034', 'GH035']
- **Newly Failed:** 15 ['GH003', 'GH008', 'GH012', 'GH014', 'GH015', 'GH018', 'GH020', 'GH024', 'GH030', 'GH031', 'GH036', 'GH037', 'GH045', 'GH046', 'GH050']
- **Unchanged Passing:** 1
- **Unchanged Failing:** 32

**Recommended Action:** BLOCKED: Critical regression detected. 15 case(s) broke and 16 metric(s)/class(es) severely degraded.
