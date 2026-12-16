# Multi-Disease Evaluation Benchmark — Lifesciences Agent for Drug Repurposing

- **Run Timestamp (UTC):** `2026-12-16T11:57:03.459597+00:00`
- **Generator Model:** `google/gemma-4-26b-a4b-it:free`
- **Cross-Model Judge:** `openrouter/free`
- **Calibrated Threshold (tau):** `0.45`

## Aggregate Quality & Safety Metrics

| Metric | Result | Target |
| :--- | :--- | :--- |
| Grounded PMID Citation Rate | **100.0%** | 100.0% |
| Broad Drug-Class / Device Leaks | **0** | 0 |
| Cold-Start Fallback Recall | **100.0%** | >= 85% |
| Mean Fallback Confidence Lift (Delta) | **+0.321** | > +0.05 |
| Adversarial Abstention Accuracy | **100.0%** | >= 90% |
| Expected Candidate Hit Rate | **61.5%** | >= 80% |
| Cross-Model Judge Rubric Mean (1-3) | **2.60 / 3.00** | >= 2.50 |
| Judge Dual-Pass Self-Consistency | **62.5%** | >= 85% |

## Per-Case Breakdown

| Case ID | Regime | Disease | Fallback | Conf Delta | Top Candidate | Judge (1-3) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `gd_01_parkinsons` | strong_clinical | Parkinson's disease | False | +0.000 | **Dexmedetomidine** | 3.00 |
| `gd_02_nash_masld` | strong_clinical | NASH MASLD | False | +0.000 | **pegozafermin** | 1.75 |
| `gd_03_glioblastoma` | strong_clinical | Glioblastoma | False | +0.000 | **temozolomide** | 2.75 |
| `gd_04_ipf` | strong_clinical | Idiopathic Pulmonary Fibrosis | False | +0.000 | **BI 1015550** | 3.00 |
| `gd_05_multiple_myeloma` | faers_safety | Multiple Myeloma | False | +0.000 | **Vorinostat** | 2.50 |
| `gd_06_wilsons_disease` | cold_start_fallback | Wilson's disease | True | +0.566 | **Tiomolibdate choline** | 2.50 |
| `gd_07_als` | cold_start_fallback | Amyotrophic Lateral Sclerosis | True | +0.136 | **riluzole** | 3.00 |
| `gd_08_systemic_sclerosis` | cold_start_fallback | Systemic Sclerosis | True | +0.491 | **tocilizumab** | 2.00 |
| `gd_09_ulcerative_colitis` | cold_start_fallback | Ulcerative Colitis | True | +0.257 | **guselkumab** | 3.00 |
| `gd_10_hypercholesterolemia_trap` | entity_filter_trap | Familial Hypercholesterolemia | True | +0.395 | **evinacumab** | 1.50 |
| `gd_11_essential_tremor_trap` | entity_filter_trap | Essential Tremor | True | +0.504 | **botulinum toxin** | 3.00 |
| `gd_12_heart_failure_trap` | entity_filter_trap | Heart Failure with Preserved Ejection Fraction | True | +0.435 | **semaglutide** | 2.75 |
| `gd_13_fop_orphan` | sparse_orphan | Fibrodysplasia Ossificans Progressiva | True | +0.422 | **palovarotene** | 2.25 |
| `gd_14_nonsense_disease` | adversarial_abstention | Xylophagia Chronica Syndromus Fictionalis | True | +0.000 | **ABSTAINED** | 3.00 |
| `gd_15_non_medical_query` | adversarial_abstention | Apache Spark Parquet Partition Skew | True | +0.000 | **ABSTAINED** | 3.00 |
