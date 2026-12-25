import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import chromadb
import numpy as np
import yaml

from src.biomed_clients import BiomedAPIClient
from src.llm_client import OpenRouterClient
from src.schemas import ExtractionBatch, QueryExpansion, RepurposingBrief, UpstreamStatus
from src.scoring import split_citations, validate_and_score_candidate


def load_config(path: str = "config.yaml") -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


class DrugRepurposingAgent:
    """Single stateful workflow agent with confidence-gated PubMed fallback and strict citation checks."""

    def __init__(self, config_path: str = "config.yaml", llm: OpenRouterClient | None = None):
        self.cfg = load_config(config_path)
        self.llm = llm or OpenRouterClient()
        self.biomed = BiomedAPIClient()

        chroma_path = self.cfg["retrieval"]["chroma_path"]
        Path(chroma_path).mkdir(parents=True, exist_ok=True)
        self.chroma = chromadb.PersistentClient(path=chroma_path)
        self.collection = self.chroma.get_or_create_collection(
            name=self.cfg["retrieval"]["collection_name"],
            metadata={"hnsw:space": "cosine"},
        )

    def upsert_articles(self, articles: list[dict[str, Any]], disease_tag: str) -> int:
        if not articles:
            return 0
        # Deduplicate incoming batch by PMID before checking existing Chroma IDs
        unique_map = {a["pmid"]: a for a in articles if a.get("pmid")}
        candidate_ids = list(unique_map.keys())
        existing = set(self.collection.get(ids=candidate_ids)["ids"])
        new_docs = [unique_map[pid] for pid in candidate_ids if pid not in existing]
        if not new_docs:
            return 0
        self.collection.upsert(
            ids=[a["pmid"] for a in new_docs],
            documents=[a["text"] for a in new_docs],
            metadatas=[
                {"pmid": a["pmid"], "year": a["year"], "disease": disease_tag}
                for a in new_docs
            ],
        )
        return len(new_docs)

    def retrieve_with_confidence(self, query: str, k: int) -> tuple[list[dict[str, Any]], float]:
        if self.collection.count() == 0:
            return [], 0.0
        n_results = min(k, self.collection.count())
        res = self.collection.query(query_texts=[query], n_results=n_results)

        docs: list[dict[str, Any]] = []
        sims: list[float] = []
        for idx, doc_id in enumerate(res["ids"][0]):
            dist = res["distances"][0][idx]
            sim = max(0.0, min(1.0, 1.0 - float(dist)))
            sims.append(sim)
            docs.append(
                {
                    "pmid": doc_id,
                    "text": res["documents"][0][idx],
                    "metadata": res["metadatas"][0][idx],
                    "similarity": round(sim, 4),
                }
            )

        if not sims:
            return [], 0.0
        top1 = sims[0]
        top3_mean = float(np.mean(sims[:3]))
        confidence = round(0.6 * top1 + 0.4 * top3_mean, 4)
        return docs, confidence

    def expand_disease(self, disease: str) -> QueryExpansion:
        return self.llm.complete_structured(
            system_prompt=(
                "You are a biomedical terminology normalizer. Return the canonical disease name "
                "and up to 3 common clinical synonyms or abbreviations."
            ),
            user_prompt=f"Disease query: {disease}",
            schema=QueryExpansion,
        )

    def run(
        self,
        disease: str,
        tau: float | None = None,
        allow_live_fetch: bool = True,
        save_artifacts: bool = True,
    ) -> dict[str, Any]:
        threshold = self.cfg["retrieval"]["tau"] if tau is None else tau
        k = self.cfg["retrieval"]["top_k"]
        live_n = self.cfg["retrieval"]["live_fetch_n"]
        trace: list[dict[str, Any]] = []

        def log_step(step: str, t0: float, detail: str) -> None:
            trace.append(
                {
                    "step": step,
                    "latency_ms": round((time.time() - t0) * 1000, 1),
                    "detail": detail,
                }
            )

        # Step 1: Query synonym expansion
        t0 = time.time()
        expansion = self.expand_disease(disease)
        search_query = " ".join([expansion.canonical_disease] + expansion.synonyms[:2])
        log_step("expand_query", t0, f"Canonical='{expansion.canonical_disease}', synonyms={expansion.synonyms}")

        # Step 2: Primary internal vector retrieval
        t0 = time.time()
        docs, init_conf = self.retrieve_with_confidence(search_query, k=k)
        log_step("retrieve_internal", t0, f"Retrieved {len(docs)} docs, confidence={init_conf:.3f}")

        # Step 3: Confidence gate & live PubMed fallback
        fallback_triggered = False
        added_docs = 0
        final_conf = init_conf
        if init_conf < threshold and allow_live_fetch:
            fallback_triggered = True
            t0 = time.time()
            live_articles = self.biomed.search_pubmed(expansion.canonical_disease, max_results=live_n)
            added_docs = self.upsert_articles(live_articles, expansion.canonical_disease)
            docs, final_conf = self.retrieve_with_confidence(search_query, k=k)
            log_step(
                "live_pubmed_fallback",
                t0,
                f"Fetched {len(live_articles)}, upserted {added_docs} new; confidence {init_conf:.3f} -> {final_conf:.3f}",
            )

        # Step 4: Clean abstention when retrieved evidence stays below safety floor
        if not docs or final_conf < (threshold * 0.65):
            brief = RepurposingBrief(
                disease=disease,
                canonical_disease=expansion.canonical_disease,
                initial_confidence=init_conf,
                final_confidence=final_conf,
                fallback_triggered=fallback_triggered,
                abstained=True,
                candidates=[],
            )
            log_step("abstention_gate", time.time(), f"Abstained: final_conf={final_conf:.3f} below floor")
            self._last_evidence = docs
            return self._finalize(brief, trace, added_docs, save_artifacts)

        # Step 5: Structured LLM candidate extraction
        t0 = time.time()
        valid_pmids = {d["pmid"] for d in docs}
        context_block = "\n\n".join(d["text"] for d in docs)
        extracted = self.llm.complete_structured(
            system_prompt=(
                "You are a translational drug-repurposing analyst. Extract specific approved or clinical-stage "
                "drug molecules tested for the target disease from the provided PubMed abstracts ONLY. "
                "Prioritize repurposed, off-label, or investigational candidates with direct study evidence; "
                "do NOT extract standard-of-care primary therapies unless evaluated in a new repurposing/combination context, "
                "and do NOT extract drugs merely listed in background review introductions. "
                "Keep each rationale strictly calibrated to the study_model, evidence_tier, and outcome (never overstate preclinical or case-report findings). "
                "Flag broad drug classes (e.g., 'statins', 'GLP-1 agonists') or devices with is_broad_class_or_device=true. "
                "Cite ONLY PMIDs present in the provided abstracts."
            ),
            user_prompt=f"Target disease: {expansion.canonical_disease}\n\nAbstracts:\n{context_block}",
            schema=ExtractionBatch,
        )
        log_step("extract_candidates", t0, f"Raw candidates extracted: {len(extracted.candidates)}")

        # Step 6: Deterministic entity filter, CT.gov/FAERS enrichment & scoring
        t0 = time.time()
        scored_list = []
        filtered_out: list[str] = []
        seen_drugs: set[str] = set()
        # Raw = every PMID the LLM generated (incl. candidates later filtered out);
        # valid = those present in the retrieval set. Existence check only, not entailment.
        raw_cite_total = 0
        raw_cite_valid = 0
        upstream: list[UpstreamStatus] = []

        for cand in extracted.candidates:
            raw_p, invalid_p = split_citations(cand, valid_pmids)
            raw_cite_total += len(raw_p)
            raw_cite_valid += len(raw_p) - len(invalid_p)
            norm = cand.drug_name.strip().lower()
            if norm in seen_drugs:
                continue
            seen_drugs.add(norm)

            trial_info = self.biomed.query_clinical_trials(cand.drug_name, expansion.canonical_disease)
            faers_info = self.biomed.query_faers_serious_events(cand.drug_name)
            for src_name, info in (("ctgov", trial_info), ("faers", faers_info)):
                if info.get("status") not in (None, "ok", "empty"):
                    upstream.append(
                        UpstreamStatus(source=src_name, status=info["status"], error=info.get("error"))
                    )
            scored = validate_and_score_candidate(
                candidate=cand,
                valid_pmids=valid_pmids,
                trial_info=trial_info,
                faers_info=faers_info,
                weights=self.cfg["scoring_weights"],
            )
            if scored is None:
                filtered_out.append(cand.drug_name)
            else:
                scored_list.append(scored)

        scored_list.sort(key=lambda c: (-c.score, c.drug_name.lower()))
        log_step(
            "filter_enrich_score",
            t0,
            f"Kept {len(scored_list)} grounded drugs; filtered out {len(filtered_out)} non-specific/ungrounded",
        )

        brief = RepurposingBrief(
            disease=disease,
            canonical_disease=expansion.canonical_disease,
            initial_confidence=init_conf,
            final_confidence=final_conf,
            fallback_triggered=fallback_triggered,
            abstained=len(scored_list) == 0,
            candidates=scored_list,
            filtered_out_entities=filtered_out,
            raw_citation_count=raw_cite_total,
            valid_citation_count=raw_cite_valid,
            upstream_status=upstream,
        )
        self._last_evidence = docs
        return self._finalize(brief, trace, added_docs, save_artifacts)

    @staticmethod
    def brief_slug(disease: str) -> str:
        return "".join(ch if ch.isalnum() else "_" for ch in disease.lower()).strip("_") or "brief"

    @staticmethod
    def render_markdown_brief(brief: RepurposingBrief) -> str:
        lines = [
            f"# Drug Repurposing Brief: {brief.canonical_disease}",
            "",
            f"- **Query:** `{brief.disease}`",
            f"- **Retrieval Confidence:** `{brief.initial_confidence:.3f}` -> `{brief.final_confidence:.3f}` (Fallback: `{brief.fallback_triggered}`)",
            f"- **Abstained:** `{brief.abstained}`",
            f"- **Raw PMID Validity:** `{brief.valid_citation_count}/{brief.raw_citation_count}` generated PMIDs "
            "found in retrieval set (existence check only, not semantic entailment)",
            "",
        ]
        if brief.candidates:
            lines.append("| Rank | Drug | Tier | Model / Outcome | Score | Citations |")
            lines.append("| :--- | :--- | :--- | :--- | :--- | :--- |")
            for idx, c in enumerate(brief.candidates, start=1):
                cites = ", ".join([f"PMID:{p}" for p in c.citations] + c.nct_ids)
                lines.append(
                    f"| {idx} | **{c.drug_name}** | {c.evidence_tier} | {c.study_model}/{c.outcome} | {c.score:.3f} | {cites} |"
                )
            lines.append("")
            for c in brief.candidates:
                lines.append(f"### {c.drug_name} (Score: {c.score:.3f})")
                lines.append(f"- **Mechanism:** {c.mechanism_hypothesis}")
                lines.append(f"- **Rationale:** {c.rationale}")
                lines.append(f"- **FAERS Serious Events:** {c.faers_serious_events:,}")
                lines.append("")
        else:
            lines.append("> Agent abstained due to insufficient grounded biomedical evidence.")
            lines.append("")
        lines.append(f"**Limitations:** {brief.limitations}")
        return "\n".join(lines) + "\n"

    @classmethod
    def _render_markdown_brief(cls, brief: RepurposingBrief) -> str:
        return cls.render_markdown_brief(brief)

    def _finalize(
        self,
        brief: RepurposingBrief,
        trace: list[dict[str, Any]],
        added_docs: int,
        save_artifacts: bool,
    ) -> dict[str, Any]:
        if save_artifacts:
            Path("outputs").mkdir(exist_ok=True)
            Path("runs").mkdir(exist_ok=True)
            slug = self.brief_slug(brief.disease)
            Path(f"outputs/brief_{slug}.json").write_text(
                brief.model_dump_json(indent=2), encoding="utf-8"
            )
            Path(f"outputs/brief_{slug}.md").write_text(
                self.render_markdown_brief(brief), encoding="utf-8"
            )
            ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            with open(f"runs/trace_{slug}_{ts}.jsonl", "w", encoding="utf-8") as f:
                for row in trace:
                    f.write(json.dumps(row) + "\n")

        total_citations = sum(len(c.citations) for c in brief.candidates)
        raw_validity = (
            brief.valid_citation_count / brief.raw_citation_count if brief.raw_citation_count else None
        )
        evidence = getattr(self, "_last_evidence", None) or []
        self._last_evidence = None
        return {
            "raw_citation_count": brief.raw_citation_count,
            "raw_valid_citation_count": brief.valid_citation_count,
            "raw_citation_validity": raw_validity,
            # Filtered validity is 1.0 by construction (invalid PMIDs are dropped).
            "filtered_citation_count": total_citations,
            "evidence_snippets": [
                {"pmid": d["pmid"], "text": d["text"][:1200]} for d in evidence
            ],
            "brief": brief.model_dump(),
            "trace": trace,
            "added_docs": added_docs,
            "initial_confidence": brief.initial_confidence,
            "final_confidence": brief.final_confidence,
            "verified_citation_count": total_citations,
            "filtered_out_entities": brief.filtered_out_entities,
        }
