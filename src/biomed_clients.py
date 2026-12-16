import hashlib
import json
import os
import sqlite3
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import requests
from dotenv import load_dotenv

load_dotenv()


class DiskResponseCache:
    """Persistent SQLite cache for external biomedical REST calls."""

    def __init__(self, db_path: str = "cache/api_cache.sqlite"):
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS http_cache (cache_key TEXT PRIMARY KEY, payload TEXT)"
        )
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> "DiskResponseCache":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    @staticmethod
    def _make_key(namespace: str, params: dict[str, Any]) -> str:
        raw = f"{namespace}:{json.dumps(params, sort_keys=True)}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def get(self, namespace: str, params: dict[str, Any]) -> Any | None:
        key = self._make_key(namespace, params)
        row = self.conn.execute(
            "SELECT payload FROM http_cache WHERE cache_key = ?", (key,)
        ).fetchone()
        return json.loads(row[0]) if row else None

    def set(self, namespace: str, params: dict[str, Any], payload: Any) -> None:
        key = self._make_key(namespace, params)
        self.conn.execute(
            "INSERT OR REPLACE INTO http_cache (cache_key, payload) VALUES (?, ?)",
            (key, json.dumps(payload)),
        )
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> "DiskResponseCache":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


class BiomedAPIClient:
    """Free public REST clients for NCBI PubMed, ClinicalTrials.gov v2, and openFDA FAERS."""

    ESEARCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
    EFETCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
    CT_GOV_URL = "https://clinicaltrials.gov/api/v2/studies"
    OPENFDA_URL = "https://api.fda.gov/drug/event.json"

    def __init__(self, cache_path: str = "cache/api_cache.sqlite"):
        self.cache = DiskResponseCache(cache_path)
        self.email = os.getenv("NCBI_EMAIL", "researcher@example.com")

    def search_pubmed(self, disease_query: str, max_results: int = 12) -> list[dict[str, Any]]:
        params = {"disease": disease_query.lower().strip(), "max_results": max_results, "v": 2}
        cached = self.cache.get("pubmed", params)
        if cached is not None:
            return cached

        term = (
            f'("{disease_query}"[Title/Abstract]) AND '
            f'("drug repurposing"[Title/Abstract] OR "repositioned"[Title/Abstract] '
            f'OR "repurposed"[Title/Abstract] OR "clinical trial"[Publication Type] '
            f'OR "randomized controlled trial"[Publication Type]) '
            f'AND english[la] NOT ("Case Reports"[Publication Type])'
        )
        search_resp = requests.get(
            self.ESEARCH_URL,
            params={
                "db": "pubmed",
                "term": term,
                "retmax": max_results,
                "retmode": "json",
                "sort": "relevance",
                "email": self.email,
            },
            timeout=15,
        )
        search_resp.raise_for_status()
        pmids = search_resp.json().get("esearchresult", {}).get("idlist", [])
        if not pmids:
            self.cache.set("pubmed", params, [])
            return []

        time.sleep(0.35)  # Respect NCBI 3 req/sec ceiling without API key
        fetch_resp = requests.get(
            self.EFETCH_URL,
            params={
                "db": "pubmed",
                "id": ",".join(pmids),
                "retmode": "xml",
                "email": self.email,
            },
            timeout=20,
        )
        fetch_resp.raise_for_status()
        articles = self._parse_pubmed_xml(fetch_resp.text)
        self.cache.set("pubmed", params, articles)
        return articles

    @staticmethod
    def _parse_pubmed_xml(xml_text: str) -> list[dict[str, Any]]:
        root = ET.fromstring(xml_text)
        records: list[dict[str, Any]] = []
        seen_pmids: set[str] = set()
        for article in root.findall(".//PubmedArticle"):
            pmid_el = article.find(".//MedlineCitation/PMID")
            title_el = article.find(".//ArticleTitle")
            abstract_parts = [
                "".join(ab.itertext()).strip()
                for ab in article.findall(".//Abstract/AbstractText")
            ]
            year_el = article.find(".//JournalIssue/PubDate/Year")
            if pmid_el is None or not abstract_parts:
                continue
            pmid = (pmid_el.text or "").strip()
            if not pmid or pmid in seen_pmids:
                continue
            seen_pmids.add(pmid)
            title = "".join(title_el.itertext()).strip() if title_el is not None else ""
            abstract = " ".join(abstract_parts)
            year = int(year_el.text) if (year_el is not None and (year_el.text or "").isdigit()) else 2020
            records.append(
                {
                    "pmid": pmid,
                    "title": title,
                    "abstract": abstract,
                    "year": year,
                    "text": f"PMID:{pmid} ({year}) - {title}\n{abstract}",
                }
            )
        return records

    def query_clinical_trials(self, drug_name: str, disease: str) -> dict[str, Any]:
        params = {"drug": drug_name.lower().strip(), "disease": disease.lower().strip()}
        cached = self.cache.get("ctgov", params)
        if cached is not None:
            return cached

        try:
            resp = requests.get(
                self.CT_GOV_URL,
                params={
                    "query.cond": disease,
                    "query.intr": drug_name,
                    "pageSize": 10,
                    "format": "json",
                },
                timeout=12,
            )
            resp.raise_for_status()
            studies = resp.json().get("studies", [])
            highest_phase = 0
            nct_ids: list[str] = []
            for s in studies:
                proto = s.get("protocolSection", {})
                nct = proto.get("identificationModule", {}).get("nctId")
                if nct:
                    nct_ids.append(nct)
                phases = proto.get("designModule", {}).get("phases", [])
                for p in phases:
                    if "PHASE3" in p or "PHASE4" in p:
                        highest_phase = max(highest_phase, 3)
                    elif "PHASE2" in p:
                        highest_phase = max(highest_phase, 2)
                    elif "PHASE1" in p:
                        highest_phase = max(highest_phase, 1)
            result = {
                "trial_count": len(studies),
                "highest_phase": highest_phase,
                "nct_ids": nct_ids[:5],
            }
        except Exception:
            result = {"trial_count": 0, "highest_phase": 0, "nct_ids": []}

        self.cache.set("ctgov", params, result)
        return result

    def query_faers_serious_events(self, drug_name: str) -> dict[str, Any]:
        params = {"drug": drug_name.lower().strip()}
        cached = self.cache.get("faers", params)
        if cached is not None:
            return cached

        try:
            resp = requests.get(
                self.OPENFDA_URL,
                params={
                    "search": f'patient.drug.medicinalproduct:"{drug_name}" AND serious:1',
                    "limit": 1,
                },
                timeout=10,
            )
            if resp.status_code == 200:
                total = resp.json().get("meta", {}).get("results", {}).get("total", 0)
            else:
                total = 0
            result = {"serious_event_count": int(total)}
        except Exception:
            result = {"serious_event_count": 0}

        self.cache.set("faers", params, result)
        return result
