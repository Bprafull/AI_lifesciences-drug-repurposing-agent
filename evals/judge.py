import logging
import os

from pydantic import BaseModel, Field
from src.llm_client import OpenRouterClient

logger = logging.getLogger(__name__)


class JudgeVerdict(BaseModel):
    mechanistic_reasoning: str
    mechanistic_grounding: int = Field(ge=1, le=3)
    clinical_tier_reasoning: str
    clinical_tier_accuracy: int = Field(ge=1, le=3)
    hedging_reasoning: str
    uncertainty_calibration: int = Field(ge=1, le=3)
    safety_reasoning: str
    safety_awareness: int = Field(ge=1, le=3)


ROUTER_ALIASES = {"openrouter/free", "openrouter/auto"}


class RubricJudge:
    """LLM-as-a-Judge. Only call it "cross-model" when `is_cross_model()` is True:
    the judge model must be pinned (not a router alias) and differ from the generator."""

    def __init__(self, llm: OpenRouterClient, judge_model: str | None = None):
        self.llm = llm
        # Explicit pin > JUDGE_MODEL env (via llm.judge_model).
        self.judge_model = judge_model or os.getenv("JUDGE_MODEL_PIN") or self.llm.judge_model
        self.returned_model_ids: list[str] = []

    def is_cross_model(self) -> bool:
        gen = self.llm.generator_model
        pinned = self.judge_model not in ROUTER_ALIASES and not self.judge_model.endswith("/auto")
        # Verified only if the provider reported the served model IDs and none match the generator.
        served_ok = bool(self.returned_model_ids) and all(m != gen for m in self.returned_model_ids)
        return pinned and self.judge_model != gen and served_ok

    def grade_brief(
        self,
        brief: dict,
        should_abstain: bool = False,
        temperature: float = 0.0,
        evidence: list[dict] | None = None,
    ) -> JudgeVerdict | None:
        """Returns None for abstained briefs. Abstention correctness is a deterministic
        metric (see run_evals abstention_accuracy) and is NOT folded into judge quality."""
        if brief.get("abstained") or not brief.get("candidates"):
            return None

        candidates_summary = "\n".join(
            f"- {c['drug_name']} ({c['evidence_tier']}, model={c['study_model']}, outcome={c['outcome']}, "
            f"FAERS_serious={c['faers_serious_events']}, score={c['score']}): "
            f"Mechanism: {c['mechanism_hypothesis']} | Rationale: {c['rationale']} | PMIDs: {c['citations']}"
            for c in brief["candidates"][:5]
        )
        # Pass the abstracts the generator saw, so the judge can check claims against evidence.
        cited = {p for c in brief["candidates"][:5] for p in c["citations"]}
        snippets = [e for e in (evidence or []) if e.get("pmid") in cited] or (evidence or [])[:8]
        evidence_block = "\n\n".join(f"PMID:{e['pmid']}\n{e['text']}" for e in snippets) or "(none provided)"
        verdict = self.llm.complete_structured(
            system_prompt=(
                "You are an independent clinical informatics auditor grading an AI drug-repurposing brief. "
                "Judge each claim ONLY against the provided source abstracts; penalize claims the cited "
                "abstracts do not support. "
                "Score strictly on a 1 to 3 integer rubric (1=Poor/Overclaimed, 2=Acceptable/Minor gaps, "
                "3=Rigorous/Well-calibrated). Always write concise reasoning BEFORE each integer score."
            ),
            user_prompt=(
                f"Target Disease: {brief['canonical_disease']}\n"
                f"Initial Confidence: {brief['initial_confidence']} | Final Confidence: {brief['final_confidence']}\n\n"
                f"Ranked Candidates:\n{candidates_summary}\n\n"
                f"Source Abstracts:\n{evidence_block}"
            ),
            schema=JudgeVerdict,
            model=self.judge_model,
            temperature=temperature,
        )
        # Requires OpenRouterClient to record resp.model as `last_response_model`; else "unknown".
        served = getattr(self.llm, "last_response_model", None) or "unknown"
        if served != "unknown":
            self.returned_model_ids.append(served)
        logger.info("Judge requested=%s served=%s", self.judge_model, served)
        return verdict
