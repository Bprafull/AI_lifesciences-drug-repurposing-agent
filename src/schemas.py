from typing import Literal, Optional
from pydantic import BaseModel, Field

ApiStatus = Literal["ok", "empty", "error", "rate_limited"]


class UpstreamStatus(BaseModel):
    source: Literal["pubmed", "ctgov", "faers", "llm"]
    status: ApiStatus
    error: Optional[str] = None


class QueryExpansion(BaseModel):
    canonical_disease: str
    synonyms: list[str] = Field(default_factory=list)


class ExtractedCandidate(BaseModel):
    drug_name: str
    is_broad_class_or_device: bool = Field(
        description=(
            "True if entity is a broad drug class (e.g., statins, GLP-1 agonists), "
            "medical device, or non-pharmacological therapy rather than a specific molecule or fixed-dose combo."
        )
    )
    mechanism_hypothesis: str
    evidence_tier: Literal["preclinical", "phase-1", "phase-2", "phase-3"]
    study_model: Literal["human", "animal", "in_vitro"]
    outcome: Literal["benefit", "mixed", "no_effect", "harm"]
    rationale: str = Field(description="1-2 sentence rationale strictly grounded in retrieved abstracts.")
    supporting_pmids: list[str]
    extractor_confidence: float = Field(ge=0.0, le=1.0)


class ExtractionBatch(BaseModel):
    candidates: list[ExtractedCandidate] = Field(default_factory=list)


class ScoredCandidate(BaseModel):
    drug_name: str
    mechanism_hypothesis: str
    evidence_tier: Literal["preclinical", "phase-1", "phase-2", "phase-3"]
    study_model: Literal["human", "animal", "in_vitro"]
    outcome: Literal["benefit", "mixed", "no_effect", "harm"]
    rationale: str
    citations: list[str]
    nct_ids: list[str] = Field(default_factory=list)
    faers_serious_events: int = 0
    score: float = Field(ge=0.0, le=1.0)
    # Citation validity: raw = PMIDs the LLM proposed; citations = those verified
    # against retrieved abstracts; invalid = dropped (hallucinated / not retrieved).
    raw_citations: list[str] = Field(default_factory=list)
    invalid_citations: list[str] = Field(default_factory=list)
    citation_validity: Optional[float] = Field(
        default=None, ge=0.0, le=1.0, description="len(citations) / len(raw_citations)"
    )
    # Upstream status so failures are not mistaken for genuine zero counts.
    ctgov_status: ApiStatus = "ok"
    faers_status: ApiStatus = "ok"


class RepurposingBrief(BaseModel):
    disease: str
    canonical_disease: str
    initial_confidence: float
    final_confidence: float
    fallback_triggered: bool
    abstained: bool
    candidates: list[ScoredCandidate] = Field(default_factory=list)
    filtered_out_entities: list[str] = Field(default_factory=list)
    raw_citation_count: int = 0
    valid_citation_count: int = 0
    upstream_status: list[UpstreamStatus] = Field(default_factory=list)
    limitations: str = (
        "Research triage tool only — not medical advice. Evidence is restricted to retrieved "
        "PubMed abstracts, ClinicalTrials.gov metadata, and openFDA FAERS serious-event counts."
    )
