"""Offline regression tests for the audit repairs (no network, no API keys)."""
import pytest
import requests

from evals.judge import JudgeVerdict, RubricJudge
from src.biomed_clients import BiomedAPIClient, DiskResponseCache
from src.llm_client import OpenRouterClient
from src.schemas import ExtractedCandidate
from src.scoring import split_citations, validate_and_score_candidate

WEIGHTS = {
    "evidence_tier": 0.30,
    "model_outcome": 0.25,
    "clinical_trial_boost": 0.20,
    "mechanism_coverage": 0.15,
    "evidence_volume": 0.10,
    "faers_max_penalty": 0.25,
}
OK_TRIALS = {"trial_count": 0, "highest_phase": 0, "nct_ids": [], "status": "empty"}
OK_FAERS = {"serious_event_count": 0, "status": "empty"}


def _cand(pmids):
    return ExtractedCandidate(
        drug_name="Exenatide",
        is_broad_class_or_device=False,
        mechanism_hypothesis="GLP-1 receptor activation reduces neuroinflammation.",
        evidence_tier="phase-2",
        study_model="human",
        outcome="benefit",
        rationale="Phase 2 RCT improved motor scores.",
        supporting_pmids=pmids,
        extractor_confidence=0.9,
    )


class _Resp:
    def __init__(self, status_code, payload=None):
        self.status_code = status_code
        self._payload = payload or {}

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}", response=self)


@pytest.fixture
def client(tmp_path):
    c = BiomedAPIClient(cache_path=str(tmp_path / "cache.sqlite"))
    yield c
    c.cache.close()


# --- raw vs filtered citation validity -------------------------------------

def test_raw_vs_filtered_citation_validity():
    valid = {"111", "222"}
    cand = _cand(["PMID:111", "222", "999", "888"])  # 2 real, 2 hallucinated

    raw, invalid = split_citations(cand, valid)
    assert raw == ["111", "222", "888", "999"]
    assert invalid == ["888", "999"]

    scored = validate_and_score_candidate(cand, valid, OK_TRIALS, OK_FAERS, WEIGHTS)
    assert scored.citations == ["111", "222"]          # filtered: 100% by construction
    assert scored.raw_citations == raw
    assert scored.invalid_citations == ["888", "999"]
    assert scored.citation_validity == 0.5              # raw: valid / generated


def test_all_hallucinated_candidate_is_dropped():
    assert validate_and_score_candidate(_cand(["999"]), {"111"}, OK_TRIALS, OK_FAERS, WEIGHTS) is None


# --- API outage vs true zero ------------------------------------------------

def test_ctgov_outage_is_not_a_zero_count(client, monkeypatch):
    def boom(*a, **k):
        raise requests.ConnectionError("network down")

    monkeypatch.setattr("src.biomed_clients.requests.get", boom)
    res = client.query_clinical_trials("metformin", "glioblastoma")
    assert res["status"] == "error"
    assert res["trial_count"] is None and res["highest_phase"] is None
    assert "ConnectionError" in res["error"]


def test_ctgov_true_zero_is_empty(client, monkeypatch):
    monkeypatch.setattr("src.biomed_clients.requests.get", lambda *a, **k: _Resp(200, {"studies": []}))
    res = client.query_clinical_trials("metformin", "glioblastoma")
    assert res["status"] == "empty"
    assert res["trial_count"] == 0


def test_faers_rate_limit_vs_no_match(client, monkeypatch):
    monkeypatch.setattr("src.biomed_clients.requests.get", lambda *a, **k: _Resp(429))
    limited = client.query_faers_serious_events("drug_a")
    assert limited["status"] == "rate_limited"
    assert limited["serious_event_count"] is None

    monkeypatch.setattr("src.biomed_clients.requests.get", lambda *a, **k: _Resp(404))
    nomatch = client.query_faers_serious_events("drug_b")
    assert nomatch["status"] == "empty"
    assert nomatch["serious_event_count"] == 0


def test_scoring_tolerates_outage_none_counts():
    trials = {"trial_count": None, "highest_phase": None, "nct_ids": [], "status": "error"}
    faers = {"serious_event_count": None, "status": "rate_limited"}
    scored = validate_and_score_candidate(_cand(["111"]), {"111"}, trials, faers, WEIGHTS)
    assert scored is not None
    assert scored.ctgov_status == "error"
    assert scored.faers_status == "rate_limited"


# --- cache non-persistence on errors ---------------------------------------

def test_failed_calls_are_not_cached(client, monkeypatch):
    calls = {"n": 0}

    def flaky(*a, **k):
        calls["n"] += 1
        if calls["n"] == 1:
            raise requests.Timeout("slow")
        return _Resp(200, {"meta": {"results": {"total": 42}}})

    monkeypatch.setattr("src.biomed_clients.requests.get", flaky)
    assert client.query_faers_serious_events("aspirin")["status"] == "error"
    assert client.cache.get("faers", {"drug": "aspirin"}) is None

    second = client.query_faers_serious_events("aspirin")   # retried, not served from cache
    assert calls["n"] == 2
    assert second == {"serious_event_count": 42, "status": "ok", "error": None}
    assert client.cache.get("faers", {"drug": "aspirin"}) == second


def test_cache_ttl_and_version(tmp_path, monkeypatch):
    path = str(tmp_path / "c.sqlite")
    with DiskResponseCache(path, ttl_seconds=10, version=1) as c:
        c.set("ns", {"k": 1}, {"v": 1})
        assert c.get("ns", {"k": 1}) == {"v": 1}
        real_time = __import__("time").time
        monkeypatch.setattr("src.biomed_clients.time.time", lambda: real_time() + 11)
        assert c.get("ns", {"k": 1}) is None          # expired
    monkeypatch.undo()
    with DiskResponseCache(path, ttl_seconds=10, version=2) as c2:
        assert c2.get("ns", {"k": 1}) is None         # version mismatch


# --- judge abstention separation -------------------------------------------

def test_judge_does_not_score_abstentions(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    llm = OpenRouterClient()

    def must_not_call(*a, **k):
        raise AssertionError("LLM judge must not be called for abstentions")

    monkeypatch.setattr(llm, "complete_structured", must_not_call)
    judge = RubricJudge(llm)
    for expected in (True, False):
        assert judge.grade_brief({"abstained": True, "candidates": []}, should_abstain=expected) is None


def test_judge_receives_evidence_and_cross_model_needs_verification(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    llm = OpenRouterClient()
    seen = {}

    def fake(system_prompt, user_prompt, schema, model=None, temperature=0.0):
        seen["prompt"], seen["model"] = user_prompt, model
        return JudgeVerdict(
            mechanistic_reasoning="r", mechanistic_grounding=2,
            clinical_tier_reasoning="r", clinical_tier_accuracy=2,
            hedging_reasoning="r", uncertainty_calibration=2,
            safety_reasoning="r", safety_awareness=2,
        )

    monkeypatch.setattr(llm, "complete_structured", fake)
    judge = RubricJudge(llm, judge_model="vendor/pinned-judge")
    brief = {
        "abstained": False, "canonical_disease": "PD",
        "initial_confidence": 0.7, "final_confidence": 0.7,
        "candidates": [{
            "drug_name": "Exenatide", "evidence_tier": "phase-2", "study_model": "human",
            "outcome": "benefit", "faers_serious_events": 0, "score": 0.8,
            "mechanism_hypothesis": "m", "rationale": "r", "citations": ["111"],
        }],
    }
    verdict = judge.grade_brief(brief, evidence=[{"pmid": "111", "text": "UNIQUE_ABSTRACT_TEXT"}])
    assert verdict is not None
    assert "UNIQUE_ABSTRACT_TEXT" in seen["prompt"]
    assert seen["model"] == "vendor/pinned-judge"
    # No served model ID reported -> cross-model is NOT claimed.
    assert judge.is_cross_model() is False

    llm.last_response_model = "vendor/pinned-judge"
    judge.grade_brief(brief, evidence=[])
    assert judge.is_cross_model() is (llm.generator_model != "vendor/pinned-judge")

    assert RubricJudge(llm, judge_model="openrouter/free").is_cross_model() is False
