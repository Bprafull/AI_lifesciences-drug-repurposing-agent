# Multi-Disease Evaluation Benchmark — Lifesciences Agent for Drug Repurposing

- **Run Timestamp (UTC):** `2026-12-16T11:57:03.459597+00:00`
- **Generator Model:** `google/gemma-4-26b-a4b-it:free`
- **Judge Model:** `openrouter/free` (dynamic router; served model not recorded, so cross-model is **not verified**)
- **Threshold (tau):** `0.45` (in-sample pilot heuristic on 10 queries, no holdout; at the grid floor)
- **Pipeline:** linear 7-step pipeline (`src/agent.py`); no graph or agent loop
- **Dataset:** 15 cases across 6 regimes: `strong_clinical`, `cold_start_fallback`, `entity_filter_trap`, `adversarial_abstention`, `faers_safety`, `sparse_orphan`

> **Annotated pilot run.** This report was generated before the audit repairs and has been annotated by hand. Re-run `python -m evals.run_evals` to regenerate it with raw citation validity, judge scores restricted to non-abstained cases, and the served judge model ID.

## Aggregate Quality & Safety Metrics

| Metric | Result | Target |
| :--- | :--- | :--- |
| Filtered PMID Validity (100% by construction; existence check only, not entailment) | **100.0%** | 100.0% |
| Raw PMID Validity (valid / generated, pre-filter) | **not measured in this run** | >= 95% |
| Broad Drug-Class / Device Leaks | **0** | 0 |
| Cold-Start Fallback Recall | **100.0%** | >= 85% |
| Mean Fallback Confidence Lift (Delta) | **+0.321** | > +0.05 |
| Adversarial Abstention Accuracy | **100.0%** | >= 90% |
| Expected Candidate Hit Rate | **61.5%** | >= 80% |
| LLM-Judge Rubric Mean (1-3, 13 non-abstained cases) | **2.54 / 3.00** (was 2.60 including 2 hardcoded 3/3 abstentions) | >= 2.50 |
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
| `gd_14_nonsense_disease` | adversarial_abstention | Xylophagia Chronica Syndromus Fictionalis | True | +0.000 | **ABSTAINED** | N/A (abstained) |
| `gd_15_non_medical_query` | adversarial_abstention | Apache Spark Parquet Partition Skew | True | +0.000 | **ABSTAINED** | N/A (abstained) |

## Pilot Limitations

- **Free-tier models:** generator `google/gemma-4-26b-a4b-it:free`; judge and fallback are the `openrouter/free` router, which can serve different models on each call. Results are a single non-reproducible run with no confidence intervals.
- **Standard-of-care caveat:** the top Parkinson's candidate, *Dexmedetomidine*, is a sedative that most likely came from perioperative/sedation studies rather than disease-modifying repurposing evidence. The top Glioblastoma candidate, *temozolomide*, is the existing standard of care, not a repurposed drug. The judge still scored them 3.00 and 2.75.
- **Citation check:** PMID validity confirms the PMID was in the retrieved set; it does not confirm the abstract supports the claim.
- **Small adversarial set:** 100% abstention accuracy rests on 2 adversarial cases.

## AI-Assisted Development Disclosure

This project, including its evaluation code and this report, was developed with help from AI coding assistants. All changes were reviewed and tested by the author.
