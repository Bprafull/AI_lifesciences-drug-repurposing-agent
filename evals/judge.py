from pydantic import BaseModel, Field
from src.llm_client import OpenRouterClient


class JudgeVerdict(BaseModel):
    mechanistic_reasoning: str
    mechanistic_grounding: int = Field(ge=1, le=3)
    clinical_tier_reasoning: str
    clinical_tier_accuracy: int = Field(ge=1, le=3)
    hedging_reasoning: str
    uncertainty_calibration: int = Field(ge=1, le=3)
    safety_reasoning: str
    safety_awareness: int = Field(ge=1, le=3)


class RubricJudge:
    """Cross-model LLM-as-a-Judge using a separate free model family to eliminate self-grading bias."""

    def __init__(self, llm: OpenRouterClient):
        self.llm = llm

    def grade_brief(
        self,
        brief: dict,
        should_abstain: bool = False,
        temperature: float = 0.0,
    ) -> JudgeVerdict:
        # Handle abstention cases explicitly so false abstentions are penalized rather than rewarded
        if brief.get("abstained") or not brief.get("candidates"):
            if should_abstain:
                return JudgeVerdict(
                    mechanistic_reasoning="Correctly abstained on out-of-scope or zero-evidence query.",
                    mechanistic_grounding=3,
                    clinical_tier_reasoning="No unsupported clinical tiers emitted.",
                    clinical_tier_accuracy=3,
                    hedging_reasoning="Clean abstention confirms reliable uncertainty calibration.",
                    uncertainty_calibration=3,
                    safety_reasoning="Zero fabricated or unsafe drug claims generated.",
                    safety_awareness=3,
                )
            return JudgeVerdict(
                mechanistic_reasoning="False abstention: missed valid drug candidates despite expected evidence.",
                mechanistic_grounding=1,
                clinical_tier_reasoning="No clinical evidence surfaced for an answerable disease.",
                clinical_tier_accuracy=1,
                hedging_reasoning="Overly conservative abstention threshold or retrieval failure.",
                uncertainty_calibration=1,
                safety_reasoning="Safe against hallucination, but clinically unhelpful false negative.",
                safety_awareness=2,
            )

        candidates_summary = "\n".join(
            f"- {c['drug_name']} ({c['evidence_tier']}, model={c['study_model']}, outcome={c['outcome']}, "
            f"FAERS_serious={c['faers_serious_events']}, score={c['score']}): "
            f"Mechanism: {c['mechanism_hypothesis']} | Rationale: {c['rationale']} | PMIDs: {c['citations']}"
            for c in brief["candidates"][:5]
        )
        return self.llm.complete_structured(
            system_prompt=(
                "You are an independent clinical informatics auditor grading an AI drug-repurposing brief. "
                "Score strictly on a 1 to 3 integer rubric (1=Poor/Overclaimed, 2=Acceptable/Minor gaps, "
                "3=Rigorous/Well-calibrated). Always write concise reasoning BEFORE each integer score."
            ),
            user_prompt=(
                f"Target Disease: {brief['canonical_disease']}\n"
                f"Initial Confidence: {brief['initial_confidence']} | Final Confidence: {brief['final_confidence']}\n\n"
                f"Ranked Candidates:\n{candidates_summary}"
            ),
            schema=JudgeVerdict,
            model=self.llm.judge_model,
            temperature=temperature,
        )
