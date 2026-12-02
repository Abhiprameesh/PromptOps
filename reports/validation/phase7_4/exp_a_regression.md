## ✅ PromptOps Regression Gate: PASSED

- **Overall Status:** `UNCHANGED` (Severity: `NONE`, Strict Mode: `True`)
- **Baseline Run:** `#1` (2026-12-02T16:23:14.122015)
- **Candidate Run:** `#1` (2026-12-02T20:21:14.356008)
- **Model:** `gemma3:4b` | **Prompt Version:** `v1`
- **Latency Included in Gate/Status:** `False`
- **Comparison Confidence:** `strict` (Digest Verified: `True`)
- **Baseline Provenance Status:** `strict_reproducible`
- **Baseline Prompt SHA-256:** `4a11bade4192f565...`
- **Candidate Prompt SHA-256:** `4a11bade4192f565...` (Changed: `False`)
- **Dataset:** `v2` (`d22f8f0ea3f04574...`)

### Metrics Comparison

| Metric | Baseline | Candidate | Delta | Status |
| :--- | :---: | :---: | :---: | :---: |
| `accuracy` | 32.00 | 32.00 | 0.00 | `UNCHANGED` |
| `category_accuracy` | 50.00 | 50.00 | 0.00 | `UNCHANGED` |
| `priority_accuracy` | 52.00 | 52.00 | 0.00 | `UNCHANGED` |
| `composite_accuracy` | 32.00 | 32.00 | 0.00 | `UNCHANGED` |
| `avg_latency_ms` | 214445.40 | 200481.84 | -13963.56 | `IGNORED` |
| `category_macro_f1` | 0.4813 | 0.4813 | 0.0000 | `UNCHANGED` |
| `category_weighted_f1` | 0.4740 | 0.4740 | 0.0000 | `UNCHANGED` |
| `priority_macro_f1` | 0.4505 | 0.4505 | 0.0000 | `UNCHANGED` |

### Case-Level Churn

- **Recovered:** 0 
- **Newly Failed:** 0 
- **Unchanged Passing:** 16
- **Unchanged Failing:** 34

**Recommended Action:** UNCHANGED: Performance metrics are consistent with baseline.
