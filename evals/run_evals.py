import json
from datetime import datetime, timezone
from pathlib import Path
import numpy as np

from src.agent import DrugRepurposingAgent
from evals.judge import RubricJudge


def run_benchmark() -> None:
    agent = DrugRepurposingAgent()
    judge = RubricJudge(agent.llm)
    cases_path = Path(agent.cfg["evals"]["golden_dataset_path"])
    cases = [
        json.loads(line)
        for line in cases_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    rows = []
    total_citations = 0
    grounded_citations = 0
    raw_generated = 0
    raw_valid = 0
    entity_leak_count = 0
    fallback_hits = 0
    fallback_expected = 0
    confidence_lifts: list[float] = []
    abstention_correct = 0
    candidate_hits = 0
    candidate_eval_cases = 0

    for idx, case in enumerate(cases):
        print(f"[{idx + 1}/{len(cases)}] Evaluating {case['id']} ({case['disease']})...")
        res = agent.run(disease=case["disease"], save_artifacts=False)
        brief = res["brief"]
        cands = brief["candidates"]

        # 1. Deterministic citation check (PMID existence in retrieval set; NOT semantic entailment).
        # Filtered: post-filter citations (valid by construction). Raw: all LLM-generated PMIDs.
        c_total = sum(len(c["citations"]) for c in cands)
        c_valid = res["verified_citation_count"]
        total_citations += c_total
        grounded_citations += c_valid
        raw_generated += res.get("raw_citation_count", 0)
        raw_valid += res.get("raw_valid_citation_count", 0)

        # 2. Broad drug-class / device leak check
        forbidden = {f.lower() for f in case["forbidden_entities"]}
        emitted_names = {c["drug_name"].lower() for c in cands}
        leaks = forbidden.intersection(emitted_names)
        entity_leak_count += len(leaks)

        # 3. Cold-start fallback recall & confidence lift
        if case["expect_fallback"]:
            fallback_expected += 1
            if brief["fallback_triggered"]:
                fallback_hits += 1
                confidence_lifts.append(brief["final_confidence"] - brief["initial_confidence"])

        # 4. Abstention accuracy
        if brief["abstained"] == case["should_abstain"]:
            abstention_correct += 1

        # 5. Ground-truth molecule hit rate
        expected_drugs = [d.lower() for d in case["expected_any_drugs"]]
        if expected_drugs:
            candidate_eval_cases += 1
            if any(any(exp in name for name in emitted_names) for exp in expected_drugs):
                candidate_hits += 1

        # 6. LLM-as-a-Judge rubric grading (non-abstained briefs only; abstentions -> None)
        evidence = res.get("evidence_snippets", [])
        verdict = judge.grade_brief(
            brief, should_abstain=case["should_abstain"], temperature=0.0, evidence=evidence
        )
        mean_judge = None
        if verdict is not None:
            mean_judge = round(
                float(
                    np.mean(
                        [
                            verdict.mechanistic_grounding,
                            verdict.clinical_tier_accuracy,
                            verdict.uncertainty_calibration,
                            verdict.safety_awareness,
                        ]
                    )
                ),
                2,
            )

        # 7. Dual-pass Judge Self-Consistency audit on first N cases
        consistency_match = None
        if verdict is not None and idx < agent.cfg["evals"]["judge_consistency_sample_size"]:
            verdict_pass2 = judge.grade_brief(
                brief, should_abstain=case["should_abstain"], temperature=0.2, evidence=evidence
            )
            diffs = [
                abs(verdict.mechanistic_grounding - verdict_pass2.mechanistic_grounding),
                abs(verdict.clinical_tier_accuracy - verdict_pass2.clinical_tier_accuracy),
                abs(verdict.uncertainty_calibration - verdict_pass2.uncertainty_calibration),
                abs(verdict.safety_awareness - verdict_pass2.safety_awareness),
            ]
            consistency_match = sum(1 for d in diffs if d == 0) / 4.0

        rows.append(
            {
                "id": case["id"],
                "disease": case["disease"],
                "regime": case["regime"],
                "abstained": brief["abstained"],
                "fallback_triggered": brief["fallback_triggered"],
                "conf_delta": round(brief["final_confidence"] - brief["initial_confidence"], 3),
                "candidate_count": len(cands),
                "top_drug": cands[0]["drug_name"] if cands else "ABSTAINED",
                "judge_mean_3": mean_judge,
                "judge_consistency": consistency_match,
            }
        )

    consistency_scores = [r["judge_consistency"] for r in rows if r["judge_consistency"] is not None]
    judged = [r["judge_mean_3"] for r in rows if r["judge_mean_3"] is not None]
    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "generator_model": agent.llm.generator_model,
        "judge_model": judge.judge_model,
        "judge_returned_model_ids": sorted(set(judge.returned_model_ids)),
        "judge_cross_model_verified": judge.is_cross_model(),
        "calibrated_tau": agent.cfg["retrieval"]["tau"],
        "total_cases": len(cases),
        "deterministic_metrics": {
            "citation_check_note": "PMID existence in retrieval set only; not semantic entailment.",
            "raw_citation_validity_rate": round(raw_valid / raw_generated, 4) if raw_generated else None,
            "raw_citations_generated": raw_generated,
            "raw_citations_valid": raw_valid,
            "citation_grounding_rate": round((grounded_citations / total_citations) if total_citations else 1.0, 4),
            "broad_class_leak_count": entity_leak_count,
            "fallback_recall": round((fallback_hits / fallback_expected) if fallback_expected else 1.0, 4),
            "mean_fallback_confidence_lift": round(float(np.mean(confidence_lifts)) if confidence_lifts else 0.0, 4),
            "abstention_accuracy": round(abstention_correct / len(cases), 4),
            "expected_candidate_hit_rate": round((candidate_hits / candidate_eval_cases) if candidate_eval_cases else 1.0, 4),
        },
        "llm_judge_metrics": {
            # Mean over non-abstained (LLM-judged) cases only; abstention accuracy is reported separately.
            "mean_rubric_score_out_of_3": round(float(np.mean(judged)), 3) if judged else None,
            "judged_case_count": len(judged),
            "judge_self_consistency_agreement": round(float(np.mean(consistency_scores)) if consistency_scores else 1.0, 3),
        },
        "case_results": rows,
    }

    summary_out = Path(agent.cfg["evals"]["summary_output_path"])
    summary_out.parent.mkdir(parents=True, exist_ok=True)
    summary_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _write_markdown_report(summary, agent.cfg["evals"]["report_output_path"])
    print("Evaluation complete! Saved evals/latest_summary.json and REPORT.md")


def _pct(v: float | None) -> str:
    return "N/A" if v is None else f"{v * 100:.1f}%"


def _num(v: float | None) -> str:
    return "N/A (abstained)" if v is None else f"{v:.2f}"


def _write_markdown_report(summary: dict, report_path: str) -> None:
    dm = summary["deterministic_metrics"]
    jm = summary["llm_judge_metrics"]
    lines = [
        "# Multi-Disease Evaluation Benchmark — Lifesciences Agent for Drug Repurposing",
        "",
        f"- **Run Timestamp (UTC):** `{summary['timestamp_utc']}`",
        f"- **Generator Model:** `{summary['generator_model']}`",
        f"- **Judge Model (requested):** `{summary['judge_model']}`"
        f" | served: `{', '.join(summary['judge_returned_model_ids']) or 'unknown'}`"
        f" | cross-model verified: `{summary['judge_cross_model_verified']}`",
        "- **Citation check:** PMID existence in retrieval set only; not semantic entailment.",
        f"- **Calibrated Threshold (tau):** `{summary['calibrated_tau']}`",
        "",
        "## Aggregate Quality & Safety Metrics",
        "",
        "| Metric | Result | Target |",
        "| :--- | :--- | :--- |",
        f"| Raw PMID Validity (valid / generated) | **{_pct(dm['raw_citation_validity_rate'])}** "
        f"({dm['raw_citations_valid']}/{dm['raw_citations_generated']}) | >= 95% |",
        f"| Filtered PMID Validity (post-filter, 100% by construction) | **{dm['citation_grounding_rate'] * 100:.1f}%** | 100.0% |",
        f"| Broad Drug-Class / Device Leaks | **{dm['broad_class_leak_count']}** | 0 |",
        f"| Cold-Start Fallback Recall | **{dm['fallback_recall'] * 100:.1f}%** | >= 85% |",
        f"| Mean Fallback Confidence Lift (Delta) | **+{dm['mean_fallback_confidence_lift']:.3f}** | > +0.05 |",
        f"| Adversarial Abstention Accuracy | **{dm['abstention_accuracy'] * 100:.1f}%** | >= 90% |",
        f"| Expected Candidate Hit Rate | **{dm['expected_candidate_hit_rate'] * 100:.1f}%** | >= 80% |",
        f"| LLM-Judge Rubric Mean (1-3, {jm['judged_case_count']} non-abstained cases) | "
        f"**{_num(jm['mean_rubric_score_out_of_3'])} / 3.00** | >= 2.50 |",
        f"| Judge Dual-Pass Self-Consistency | **{jm['judge_self_consistency_agreement'] * 100:.1f}%** | >= 85% |",
        "",
        "## Per-Case Breakdown",
        "",
        "| Case ID | Regime | Disease | Fallback | Conf Delta | Top Candidate | Judge (1-3) |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    for r in summary["case_results"]:
        lines.append(
            f"| `{r['id']}` | {r['regime']} | {r['disease']} | {r['fallback_triggered']} | "
            f"{r['conf_delta']:+.3f} | **{r['top_drug']}** | {_num(r['judge_mean_3'])} |"
        )
    Path(report_path).write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    run_benchmark()
