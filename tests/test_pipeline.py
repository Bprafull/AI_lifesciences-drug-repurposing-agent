import importlib
import pytest
import yaml
from pydantic import ValidationError

from evals.judge import JudgeVerdict, RubricJudge
from src.agent import DrugRepurposingAgent
from src.biomed_clients import BiomedAPIClient, DiskResponseCache
from src.llm_client import OpenRouterClient
from src.schemas import (
    ExtractedCandidate,
    ExtractionBatch,
    QueryExpansion,
    RepurposingBrief,
    ScoredCandidate,
)
from src.scoring import is_valid_single_drug, validate_and_score_candidate

DEFAULT_WEIGHTS = {
    "evidence_tier": 0.30,
    "model_outcome": 0.25,
    "clinical_trial_boost": 0.20,
    "mechanism_coverage": 0.15,
    "evidence_volume": 0.10,
    "faers_max_penalty": 0.25,
}


def _make_candidate(**overrides) -> ExtractedCandidate:
    base = dict(
        drug_name="Exenatide",
        is_broad_class_or_device=False,
        mechanism_hypothesis="GLP-1 receptor activation mitigates dopaminergic neuroinflammation.",
        evidence_tier="phase-2",
        study_model="human",
        outcome="benefit",
        rationale="Phase 2 randomized trial improved off-medication motor scores.",
        supporting_pmids=["12345678"],
        extractor_confidence=0.92,
    )
    base.update(overrides)
    return ExtractedCandidate(**base)


def test_broad_drug_classes_and_devices_are_blocked():
    statin = _make_candidate(drug_name="Statins", is_broad_class_or_device=False)
    dbs = _make_candidate(drug_name="Deep Brain Stimulation", is_broad_class_or_device=False)
    flagged = _make_candidate(drug_name="GLP-1 class", is_broad_class_or_device=True)
    assert is_valid_single_drug(statin) is False
    assert is_valid_single_drug(dbs) is False
    assert is_valid_single_drug(flagged) is False


def test_fixed_dose_combo_is_allowed():
    combo = _make_candidate(drug_name="Lopinavir/Ritonavir")
    assert is_valid_single_drug(combo) is True


def test_hallucinated_pmids_are_rejected():
    cand = _make_candidate(supporting_pmids=["99999999"])
    scored = validate_and_score_candidate(
        candidate=cand,
        valid_pmids={"12345678", "87654321"},
        trial_info={"trial_count": 3, "highest_phase": 2, "nct_ids": ["NCT01971242"]},
        faers_info={"serious_event_count": 500},
        weights=DEFAULT_WEIGHTS,
    )
    assert scored is None


def test_pmid_prefix_normalization_succeeds():
    cand = _make_candidate(supporting_pmids=["PMID:12345678"])
    scored = validate_and_score_candidate(
        candidate=cand,
        valid_pmids={"12345678"},
        trial_info={"trial_count": 1, "highest_phase": 2, "nct_ids": []},
        faers_info={"serious_event_count": 100},
        weights=DEFAULT_WEIGHTS,
    )
    assert scored is not None
    assert scored.citations == ["12345678"]


def test_clinical_trials_upgrade_evidence_tier():
    cand = _make_candidate(evidence_tier="preclinical")
    scored = validate_and_score_candidate(
        candidate=cand,
        valid_pmids={"12345678"},
        trial_info={"trial_count": 4, "highest_phase": 3, "nct_ids": ["NCT04232969"]},
        faers_info={"serious_event_count": 100},
        weights=DEFAULT_WEIGHTS,
    )
    assert scored is not None
    assert scored.evidence_tier == "phase-3"


def test_faers_safety_penalty_reduces_score():
    cand = _make_candidate(drug_name="Thalidomide")
    low_risk = validate_and_score_candidate(
        cand, {"12345678"}, {"trial_count": 2, "highest_phase": 2, "nct_ids": []},
        {"serious_event_count": 100}, DEFAULT_WEIGHTS
    )
    high_risk = validate_and_score_candidate(
        cand, {"12345678"}, {"trial_count": 2, "highest_phase": 2, "nct_ids": []},
        {"serious_event_count": 250000}, DEFAULT_WEIGHTS
    )
    assert low_risk is not None and high_risk is not None
    assert high_risk.score < low_risk.score


def test_all_package_imports_clean():
    for mod in (
        "src.schemas",
        "src.llm_client",
        "src.biomed_clients",
        "src.scoring",
        "src.agent",
        "src.calibrate",
        "evals.judge",
        "evals.run_evals",
    ):
        assert importlib.import_module(mod) is not None


def test_pydantic_v2_models_and_bounds():
    for model_cls in (
        QueryExpansion,
        ExtractedCandidate,
        ExtractionBatch,
        ScoredCandidate,
        RepurposingBrief,
        JudgeVerdict,
    ):
        schema = model_cls.model_json_schema()
        assert "properties" in schema

    cand = _make_candidate()
    scored = validate_and_score_candidate(
        cand,
        {"12345678"},
        {"trial_count": 2, "highest_phase": 2, "nct_ids": ["NCT01971242"]},
        {"serious_event_count": 50},
        DEFAULT_WEIGHTS,
    )
    assert scored is not None
    brief = RepurposingBrief(
        disease="Parkinson's disease",
        canonical_disease="Parkinson's disease",
        initial_confidence=0.72,
        final_confidence=0.72,
        fallback_triggered=False,
        abstained=False,
        candidates=[scored],
    )
    rehydrated = RepurposingBrief.model_validate_json(brief.model_dump_json())
    assert rehydrated == brief
    assert isinstance(brief.model_dump(), dict)

    with pytest.raises(ValidationError):
        _make_candidate(extractor_confidence=1.5)

    with pytest.raises(ValidationError):
        JudgeVerdict(
            mechanistic_reasoning="r",
            mechanistic_grounding=4,
            clinical_tier_reasoning="r",
            clinical_tier_accuracy=2,
            hedging_reasoning="r",
            uncertainty_calibration=2,
            safety_reasoning="r",
            safety_awareness=2,
        )


def test_extract_json_handles_fences_and_prose():
    fenced = 'Here is the JSON:\n```json\n{"canonical_disease": "MASLD", "synonyms": ["NASH"]}\n```'
    bare = 'Result: {"canonical_disease": "MASLD", "synonyms": []}'
    assert OpenRouterClient._extract_json(fenced)["canonical_disease"] == "MASLD"
    assert OpenRouterClient._extract_json(bare)["canonical_disease"] == "MASLD"


def test_disk_cache_and_pubmed_xml_parsing(tmp_path):
    db_file = tmp_path / "cache.sqlite"
    with DiskResponseCache(str(db_file)) as cache:
        assert cache.get("pubmed", {"q": "test"}) is None
        cache.set("pubmed", {"q": "test"}, [{"pmid": "111"}])
        assert cache.get("pubmed", {"q": "test"}) == [{"pmid": "111"}]

    xml = (
        "<PubmedArticleSet><PubmedArticle>"
        "<MedlineCitation><PMID>12345</PMID></MedlineCitation>"
        "<ArticleTitle>Exenatide trial</ArticleTitle>"
        "<Abstract><AbstractText>Positive motor outcome.</AbstractText></Abstract>"
        "<JournalIssue><PubDate><Year>2024</Year></PubDate></JournalIssue>"
        "</PubmedArticle></PubmedArticleSet>"
    )
    articles = BiomedAPIClient._parse_pubmed_xml(xml)
    assert len(articles) == 1
    assert articles[0]["pmid"] == "12345"
    assert articles[0]["year"] == 2024


def test_rubric_judge_abstention_paths(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    judge = RubricJudge(OpenRouterClient())

    true_abstain = judge.grade_brief({"abstained": True, "candidates": []}, should_abstain=True)
    assert true_abstain.mechanistic_grounding == 3
    assert true_abstain.uncertainty_calibration == 3

    false_abstain = judge.grade_brief({"abstained": True, "candidates": []}, should_abstain=False)
    assert false_abstain.mechanistic_grounding == 1
    assert false_abstain.uncertainty_calibration == 1


def test_agent_full_fallback_loop_offline(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")

    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "retrieval": {
                    "chroma_path": str(tmp_path / "chroma"),
                    "collection_name": "test_repurposing",
                    "top_k": 8,
                    "live_fetch_n": 12,
                    "tau": 0.68,
                },
                "scoring_weights": DEFAULT_WEIGHTS,
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    class FakeOpenRouterClient(OpenRouterClient):
        def __init__(self):
            self.generator_model = "fake-gen"
            self.judge_model = "fake-judge"
            self.fallback_model = "fake-fallback"

        def complete_structured(
            self,
            system_prompt: str,
            user_prompt: str,
            schema,
            model: str | None = None,
            temperature: float = 0.1,
            max_retries: int = 5,
        ):
            if schema is QueryExpansion:
                return QueryExpansion(
                    canonical_disease="Wilson's disease",
                    synonyms=["hepatolenticular degeneration"],
                )
            if schema is ExtractionBatch:
                return ExtractionBatch(
                    candidates=[
                        _make_candidate(
                            drug_name="Trientine",
                            mechanism_hypothesis="Copper chelation promotes urinary copper excretion in hepatic overload.",
                            evidence_tier="preclinical",
                            study_model="human",
                            outcome="benefit",
                            rationale="Improved hepatic copper balance in patients.",
                            supporting_pmids=["PMID:33445566"],
                        ),
                        _make_candidate(
                            drug_name="Statins",
                            supporting_pmids=["33445566"],
                        ),
                        _make_candidate(
                            drug_name="FakeDrug",
                            supporting_pmids=["99999999"],
                        ),
                    ]
                )
            raise AssertionError(f"Unexpected schema: {schema}")

    class FakeBiomedAPIClient:
        def __init__(self):
            self.pubmed_calls: list[tuple[str, int]] = []

        def search_pubmed(self, disease_query: str, max_results: int = 12):
            self.pubmed_calls.append((disease_query, max_results))
            return [
                {
                    "pmid": "33445566",
                    "title": "Trientine in Wilson's disease",
                    "abstract": "Trientine copper chelation improved hepatic outcomes in Wilson's disease patients.",
                    "year": 2024,
                    "text": (
                        "PMID:33445566 (2024) - Trientine in Wilson's disease\n"
                        "Trientine copper chelation improved hepatic outcomes in Wilson's disease patients."
                    ),
                }
            ]

        def query_clinical_trials(self, drug_name: str, disease: str):
            return {"trial_count": 3, "highest_phase": 2, "nct_ids": ["NCT01234567"]}

        def query_faers_serious_events(self, drug_name: str):
            return {"serious_event_count": 250}

    monkeypatch.setattr("src.agent.BiomedAPIClient", FakeBiomedAPIClient)

    agent = DrugRepurposingAgent(config_path=str(cfg_path), llm=FakeOpenRouterClient())
    agent.upsert_articles(
        [
            {
                "pmid": "9000001",
                "title": "Quantum compiler optimization",
                "abstract": "Unrelated non-biomedical document for low initial similarity.",
                "year": 2023,
                "text": "PMID:9000001 (2023) - Quantum compiler optimization\nUnrelated non-biomedical document.",
            }
        ],
        disease_tag="unrelated",
    )

    assert agent.collection.count() == 1

    retrieval_calls: list[tuple[int, float]] = []
    orig_retrieve = agent.retrieve_with_confidence

    def spy_retrieve(query: str, k: int):
        docs, conf = orig_retrieve(query, k=k)
        retrieval_calls.append((len(docs), conf))
        return docs, conf

    monkeypatch.setattr(agent, "retrieve_with_confidence", spy_retrieve)

    res = agent.run(disease="Wilson's disease", save_artifacts=False)
    brief = res["brief"]

    assert len(retrieval_calls) == 2
    assert retrieval_calls[0] == (1, res["initial_confidence"])
    assert retrieval_calls[1] == (2, res["final_confidence"])
    assert agent.collection.count() == 2
    assert res["initial_confidence"] < 0.68
    assert res["final_confidence"] > res["initial_confidence"]
    assert brief["fallback_triggered"] is True
    assert brief["abstained"] is False
    assert res["added_docs"] == 1
    assert agent.biomed.pubmed_calls == [("Wilson's disease", 12)]

    assert len(brief["candidates"]) == 1
    top = brief["candidates"][0]
    assert top["drug_name"] == "Trientine"
    assert top["evidence_tier"] == "phase-2"
    assert top["citations"] == ["33445566"]
    assert top["nct_ids"] == ["NCT01234567"]
    assert brief["filtered_out_entities"] == ["Statins", "FakeDrug"]

    assert [step["step"] for step in res["trace"]] == [
        "expand_query",
        "retrieve_internal",
        "live_pubmed_fallback",
        "extract_candidates",
        "filter_enrich_score",
    ]


def test_brief_export_helpers_and_calibration_schema():
    assert DrugRepurposingAgent.brief_slug("Wilson's disease") == "wilson_s_disease"
    assert DrugRepurposingAgent.brief_slug("!!!") == "brief"

    scored = validate_and_score_candidate(
        _make_candidate(),
        {"12345678"},
        {"trial_count": 2, "highest_phase": 2, "nct_ids": ["NCT01971242"]},
        {"serious_event_count": 50},
        DEFAULT_WEIGHTS,
    )
    assert scored is not None
    brief = RepurposingBrief(
        disease="Parkinson's disease",
        canonical_disease="Parkinson's disease",
        initial_confidence=0.72,
        final_confidence=0.72,
        fallback_triggered=False,
        abstained=False,
        candidates=[scored],
    )
    md = DrugRepurposingAgent.render_markdown_brief(brief)
    assert "# Drug Repurposing Brief: Parkinson's disease" in md
    assert "Exenatide" in md
    assert "PMID:12345678" in md
    assert "**Limitations:**" in md

    import json
    from pathlib import Path

    cal_path = Path("evals/calibration_report.json")
    if cal_path.exists():
        cal = json.loads(cal_path.read_text(encoding="utf-8"))
        assert {"optimal_tau", "best_f1", "in_domain_mean_conf", "ood_mean_conf", "sweep"} <= cal.keys()
        assert cal["sweep"]
        assert {"tau", "precision", "recall", "f1"} <= cal["sweep"][0].keys()
