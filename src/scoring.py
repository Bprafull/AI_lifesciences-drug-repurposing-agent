import math
import re
from typing import Any

from src.schemas import ExtractedCandidate, ScoredCandidate

# Deterministic blocklist catching broad pharmacological classes & non-drug interventions
BROAD_CLASS_PATTERNS = [
    r"\bstatins?\b",
    r"\bbeta[- ]blockers?\b",
    r"\bace inhibitors?\b",
    r"\bglp-?1 (?:receptor )?agonists?\b",
    r"\bssris?\b",
    r"\bnsaids?\b",
    r"\bcorticosteroids?\b",
    r"\bimmunosuppressants?\b",
    r"\bbiologics?\b",
    r"\bantibiotics?\b",
    r"\bimmunotherapy\b",
    r"\bchemotherapy\b",
    r"\bdeep brain stimulation\b",
    r"\bradiotherapy\b",
    r"\bgene therapy\b",
    r"\bstem cell\b",
    r"\bplacebo\b",
]

TIER_SCORES = {"preclinical": 0.25, "phase-1": 0.50, "phase-2": 0.80, "phase-3": 1.00}
MODEL_SCORES = {"in_vitro": 0.30, "animal": 0.55, "human": 1.00}
OUTCOME_SCORES = {"harm": 0.0, "no_effect": 0.15, "mixed": 0.55, "benefit": 1.00}


def is_valid_single_drug(candidate: ExtractedCandidate) -> bool:
    if candidate.is_broad_class_or_device:
        return False
    name = candidate.drug_name.strip().lower()
    if len(name) < 3:
        return False
    return not any(re.search(pat, name) for pat in BROAD_CLASS_PATTERNS)


def split_citations(
    candidate: ExtractedCandidate, valid_pmids: set[str]
) -> tuple[list[str], list[str]]:
    """Return (raw normalized PMIDs as generated, PMIDs not present in retrieval set)."""
    raw = sorted({p.upper().replace("PMID:", "").strip() for p in candidate.supporting_pmids if p.strip()})
    return raw, [p for p in raw if p not in valid_pmids]


def validate_and_score_candidate(
    candidate: ExtractedCandidate,
    valid_pmids: set[str],
    trial_info: dict[str, Any],
    faers_info: dict[str, Any],
    weights: dict[str, float],
) -> ScoredCandidate | None:
    """Enforces PMID cache grounding, upgrades evidence tier via CT.gov, and applies FAERS safety penalty."""
    if not is_valid_single_drug(candidate):
        return None

    # Normalize PMID strings (handles 'PMID:12345' or '12345').
    # NOTE: this only checks that a PMID exists in the retrieval set; it is NOT a
    # semantic entailment check that the abstract supports the claim.
    raw_pmids, invalid_pmids = split_citations(candidate, valid_pmids)
    grounded_pmids = [p for p in raw_pmids if p in valid_pmids]
    if not grounded_pmids:
        return None

    # Upgrade evidence tier if ClinicalTrials.gov confirms a higher registered phase
    tier = candidate.evidence_tier
    # Failed upstream calls return None (unknown); treat as no boost rather than crash.
    ct_phase = trial_info.get("highest_phase") or 0
    if ct_phase >= 3:
        tier = "phase-3"
    elif ct_phase == 2 and tier in {"preclinical", "phase-1"}:
        tier = "phase-2"
    elif ct_phase == 1 and tier == "preclinical":
        tier = "phase-1"

    tier_val = TIER_SCORES[tier]
    model_outcome_val = MODEL_SCORES[candidate.study_model] * OUTCOME_SCORES[candidate.outcome]
    ct_boost = min(1.0, (trial_info.get("trial_count") or 0) / 5.0)
    mech_val = 1.0 if len(candidate.mechanism_hypothesis.strip()) >= 15 else 0.4
    vol_val = min(1.0, len(set(grounded_pmids)) / 3.0)

    raw_score = (
        weights["evidence_tier"] * tier_val
        + weights["model_outcome"] * model_outcome_val
        + weights["clinical_trial_boost"] * ct_boost
        + weights["mechanism_coverage"] * mech_val
        + weights["evidence_volume"] * vol_val
    )

    # Logarithmic pharmacovigilance penalty for elevated serious adverse event volume in openFDA FAERS
    serious_events = faers_info.get("serious_event_count") or 0
    penalty = 0.0
    if serious_events > 1000:
        penalty = min(
            weights["faers_max_penalty"],
            weights["faers_max_penalty"] * (math.log10(serious_events) - 3.0) / 3.0,
        )

    final_score = round(max(0.0, min(1.0, raw_score - penalty)), 4)

    return ScoredCandidate(
        drug_name=candidate.drug_name.strip(),
        mechanism_hypothesis=candidate.mechanism_hypothesis.strip(),
        evidence_tier=tier,
        study_model=candidate.study_model,
        outcome=candidate.outcome,
        rationale=candidate.rationale.strip(),
        citations=sorted(set(grounded_pmids)),
        nct_ids=trial_info.get("nct_ids", []),
        faers_serious_events=serious_events,
        score=final_score,
        raw_citations=raw_pmids,
        invalid_citations=invalid_pmids,
        citation_validity=round(len(set(grounded_pmids)) / len(raw_pmids), 4),
        ctgov_status=trial_info.get("status", "ok"),
        faers_status=faers_info.get("status", "ok"),
    )
