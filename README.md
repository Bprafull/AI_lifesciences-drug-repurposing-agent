# Lifesciences Agent for Drug Repurposing

> **Research Disclaimer:** This project is a translational informatics research triage prototype and software engineering demonstration built on open public biomedical abstracts and clinical registries. **It is not medical advice** and must never be used for clinical diagnosis, prescribing, or patient treatment decisions.

An evidence-gated, linear-pipeline AI research agent that identifies and ranks potential **drug-repurposing candidates** for any target disease. It retrieves scientific abstracts from a local **ChromaDB** vector store, triggers **live NCBI PubMed fallback** when retrieval confidence drops below an empirically calibrated threshold ($\tau$), enriches extracted molecules with **ClinicalTrials.gov v2** trial phase data and **openFDA FAERS** pharmacovigilance safety counts, blocks broad drug classes and unverified citations deterministically, and benchmarks end-to-end reliability across a **15-case multi-disease golden dataset** with an **LLM-as-a-Judge** (pilot scale; see [Known Limitations](#known-limitations--engineering-trade-offs)).

https://ai-lifesciences-repurposing-agent.streamlit.app/
---

## Table of Contents
1. [Plain-English Lifesciences & AI Glossary](#plain-english-lifesciences--ai-glossary)
2. [System Architecture](#system-architecture)
3. [Interactive Streamlit UI & Metrics Guide](#interactive-streamlit-ui--metrics-guide)
4. [Verified 5-Layer Evaluation Benchmark](#verified-5-layer-evaluation-benchmark)
5. [Tech Stack & $0 Cost Architecture](#tech-stack--0-cost-architecture)
6. [Quickstart & Runbook](#quickstart--runbook)
7. [Repository Layout](#repository-layout)
8. [Known Limitations & Engineering Trade-Offs](#known-limitations--engineering-trade-offs)
9. [AI-Assisted Development Disclosure](#ai-assisted-development-disclosure)
10. [License](#license)

---

## Plain-English Lifesciences & AI Glossary

This project sits at the intersection of biomedical research and applied AI engineering. Below are simple, jargon-free explanations of every domain and technical term used across the codebase and dashboard:

### Lifesciences & Clinical Terms
* **Drug Repurposing (Drug Repositioning):** Finding a *new medical use* for an existing medicine that has already been tested or approved for a different disease. Because the drug's human safety profile is already known, repurposing can save years and hundreds of millions of dollars off traditional drug development.
* **Translational Informatics:** Using software, databases, and statistical models to bridge the gap between early lab research ("bench") and real-world human clinical trials ("bedside").
* **Mechanism of Action (Mechanism Hypothesis):** *How* a drug is believed to work inside the body at the biological level (for example, blocking a specific receptor, reducing brain inflammation, or binding excess copper).
* **Evidence Tier (Clinical Trial Phases):** How far a drug has progressed in testing for a specific disease:
  * **Preclinical:** Tested only in lab dishes (*in vitro*) or animal models—not yet tested in humans for this condition.
  * **Phase 1:** First small human studies (typically 20–80 people) focused primarily on safety and dosing.
  * **Phase 2:** Medium-sized human trials (dozens to hundreds of patients) testing whether the drug actually improves disease symptoms or biomarkers.
  * **Phase 3:** Large-scale human trials (hundreds to thousands of patients) comparing the drug against placebo or current standard treatment before regulatory approval.
* **Study Model (`in_vitro` / `animal` / `human`):** Where the cited paper's experiment took place—cells in a lab dish (`in_vitro`), animal disease models (`animal`), or human patients (`human`).
* **PubMed & PMID (PubMed Identifier):** PubMed is the free, official U.S. National Library of Medicine search engine covering millions of peer-reviewed biomedical papers. Every paper has a unique numeric ID called a **PMID** (e.g., `PMID:41161293`).
* **ClinicalTrials.gov & NCT ID:** The U.S. government's public registry of clinical studies worldwide. Every registered human trial receives a unique identifier starting with `NCT` (e.g., `NCT02168842`).
* **Pharmacovigilance & openFDA FAERS:** Pharmacovigilance is the science of monitoring drug safety *after* medicines reach the public. **FAERS** (*FDA Adverse Event Reporting System*) is a public U.S. FDA database tracking reported side effects. In this app, **FAERS Serious Events** counts how many serious adverse event reports mention a drug—higher counts trigger a safety score penalty so riskier drugs don't blindly outrank safer ones. *(Note: Raw FAERS counts reflect reporting volume and do not prove causation.)*
* **Single Molecule / Fixed-Dose Combo vs. Broad Drug Class:** A **single molecule** (e.g., *isradipine*, *metformin*) or **fixed-dose combination** (e.g., *L-dopa/benserazide*, *lopinavir/ritonavir*) is an actionable drug candidate. A **broad drug class** (e.g., *"statins"*, *"beta-blockers"*, *"GLP-1 agonists"*) or **device/procedure** (e.g., *"deep brain stimulation"*) is too vague for repurposing triage and is deterministically filtered out.
* **Common Disease Abbreviations in the Benchmark:**
  * **MASLD / NASH:** *Metabolic dysfunction-Associated Steatotic Liver Disease* (formerly NAFLD) and its inflammatory stage *NASH* (fatty liver disease).
  * **IPF:** *Idiopathic Pulmonary Fibrosis*—progressive scarring of the lungs with no single known cause.
  * **ALS:** *Amyotrophic Lateral Sclerosis* (Lou Gehrig's disease)—progressive nerve cell degeneration affecting muscle control.
  * **HFpEF:** *Heart Failure with Preserved Ejection Fraction*—a form of heart failure where the heart muscle pumps normally but is too stiff to fill properly.
  * **FOP:** *Fibrodysplasia Ossificans Progressiva*—an ultra-rare genetic disorder where soft tissue gradually turns into bone.

### Applied AI & Evaluation Terms
* **RAG (Retrieval-Augmented Generation):** Searching a local database of real documents (**ChromaDB**) first and giving those exact papers to an AI model so it answers from evidence instead of guessing from memory.
* **Confidence Threshold ($\tau$ / `tau`):** A numeric cutoff between `0.0` and `1.0` measuring how closely the retrieved local papers match the user's disease query. If confidence is **above or equal to $\tau$**, the agent answers directly from local memory; if **below $\tau$**, it automatically fetches fresh papers from live PubMed.
* **Grounded Citation Gate (Zero-Hallucination Check):** A deterministic Python rule that rejects any drug candidate whose cited PMID did not actually appear in the retrieved documents for that run.
* **Abstention:** Deliberately refusing to emit drug recommendations when retrieved evidence falls below the safety floor (e.g., fictional diseases or non-medical queries), rather than hallucinating plausible-sounding answers.
* **Cross-Model LLM-as-a-Judge:** Using a *different* AI model family to grade the generator's output on a structured 1–3 rubric, avoiding self-grading bias.

---

## System Architecture

Rather than using a complex multi-agent framework (such as CrewAI or LangGraph), this system uses a **linear 7-step pipeline in plain Python** (`src/agent.py`): each step runs once, in a fixed order, with a single conditional branch (the live PubMed fallback in step 3) and an early-exit abstention in step 4. There is no graph, router, or agent loop. In biomedical triage, validation gates—PMID verification, broad-class blocking, registry phase checks, and safety penalties—must execute in a guaranteed sequence that an LLM cannot skip.

```text
User Query (Any Disease)
   │
   ▼
[1] Query Synonym Expansion (OpenRouter LLM -> Canonical Disease + Clinical Synonyms)
   │
   ▼
[2] Primary Vector Retrieval (Local ChromaDB Cosine Search -> Scalar Confidence Score)
   │
   ▼
[3] Confidence Gate (conf >= tau ?)
   ├── YES ──────────────────────────────────────────────┐
   └── NO ─► [3b] Live PubMed E-utilities Fetch          │
                  -> Deduplicate & Upsert into ChromaDB  │
                  -> Re-query & Recompute Confidence     │
                                                         ▼
[4] Abstention Safety Floor (final_conf < 0.65 * tau ? ─► Clean Abstention)
   │
   ▼
[5] Structured Candidate Extraction (Pydantic v2 ExtractionBatch from Retrieved Abstracts ONLY)
   │
   ▼
[6] Deterministic Filter, Enrichment & Scoring
   ├── Block broad drug classes & medical devices (LLM flag + regex blocklist)
   ├── Enforce strict PMID grounding against retrieval cache (rejects fabricated PMIDs)
   ├── Query ClinicalTrials.gov API v2 (upgrade evidence tier + attach NCT IDs)
   ├── Query openFDA FAERS API (apply logarithmic safety penalty for serious events > 1,000)
   └── Compute deterministic weighted [0, 1] score & alphabetical tie-break
   │
   ▼
[7] Output Artifacts & Audit Trail
   ├── outputs/brief_<disease>.json  (Schema-validated RepurposingBrief)
   ├── outputs/brief_<disease>.md    (Human-readable cited brief)
   └── runs/trace_<disease>_<ts>.jsonl (Step-by-step latency & decision log)
```

### Deterministic Scoring Formula (`src/scoring.py`)
Every surviving candidate receives a reproducible score in $[0.0, 1.0]$ defined by `config.yaml`:

$$\text{Score} = \text{clip}_{[0, 1]}\Big(0.30\,T + 0.25\,(M \times O) + 0.20\,C + 0.15\,H + 0.10\,V - P_{\text{FAERS}}\Big)$$

* **$T$ (Evidence Tier, 30%):** `preclinical=0.25`, `phase-1=0.50`, `phase-2=0.80`, `phase-3=1.00` (auto-upgraded if ClinicalTrials.gov confirms a higher registered human phase).
* **$M \times O$ (Study Model $\times$ Outcome, 25%):** Rewards human clinical benefit (`human=1.0 * benefit=1.0`) over early or mixed preclinical work (`in_vitro=0.30 * mixed=0.55`).
* **$C$ (Clinical Trial Density, 20%):** Scales up to `1.0` based on registered ClinicalTrials.gov study count (`min(1.0, trial_count / 5)`).
* **$H$ (Mechanism Coverage, 15%):** Rewards explicit biological pathway hypotheses ($\ge 15$ characters).
* **$V$ (Evidence Volume, 10%):** Scales with unique grounded PMIDs (`min(1.0, unique_pmids / 3)`).
* **$P_{\text{FAERS}}$ (Pharmacovigilance Penalty, up to `-0.25`):** Logarithmic deduction applied when openFDA FAERS serious adverse event reports exceed 1,000, preventing high-toxicity compounds from dominating solely on trial count.

---

## Interactive Streamlit UI & Metrics Guide

Launch the 3-tab interface locally via `streamlit run app.py`. The left sidebar lets you **pick a pre-indexed disease or type any arbitrary disease**, adjust the confidence threshold ($\tau$) live, toggle live PubMed fallback, and inspect how many abstracts are persisted in local ChromaDB.

### 1. Tab 1 — Repurposing Brief (Primary Output & Controls)
![Repurposing Brief Overview](docs/screenshots/01_brief_overview.png)
![Repurposing Brief FAERS Scores and Citations](docs/screenshots/02_brief_scores_citations.png)

**What each metric and element tells you:**
* **Status Banner (Green vs. Yellow):** Confirms whether local vector retrieval met the confidence gate (`Confidence 0.57 >= tau (0.45)` — green, fast local RAG) or dropped below $\tau$ and triggered a live PubMed fetch (yellow).
* **Top Candidate:** Highest-scoring single molecule or fixed-dose combination after deterministic filtering, trial-phase upgrading, and safety penalization, paired with its confirmed evidence tier badge (e.g., `phase-3`).
* **Grounded PMIDs (`100%`):** Percentage of cited PubMed IDs verified to exist verbatim inside that run's retrieved abstract cache. Any hallucinated citation is dropped before reaching this table.
* **Filtered Non-Drug Entities:** Count of broad pharmacological classes (e.g., *statins*, *beta-blockers*), devices, or ungrounded mentions blocked by the deterministic filter during the run.
* **Ranked Candidates Table:** Displays **Rank**, **Candidate Drug**, **Evidence Tier**, **Model / Outcome**, **Mechanism Hypothesis**, **Rationale**, **FAERS Serious** (raw FDA serious adverse event count driving the safety penalty—note how `montelukast` with `57,450` serious reports is penalized down to `0.153`), deterministic **Score**, and clickable/traceable **Citations** (both `PMID` papers and `NCT` clinical trial IDs).
* **Download Brief (JSON / Markdown):** Exports the exact schema-validated `RepurposingBrief` JSON or formatted Markdown report for downstream workflows.

---

### 2. Tab 2 — Execution Trace (Full Auditability & Latency Breakdown)
![Pipeline Execution Trace](docs/screenshots/03_execution_trace.png)

**Purpose of this view:**
* Makes every pipeline step transparent for debugging and compliance review (mirroring `runs/trace_<disease>_<timestamp>.jsonl`).
* Shows exact **step latency (`latency_ms`)** so operators can separate fast local operations (`retrieve_internal` at ~1.1s, `filter_enrich_score` at ~3.2s with cached APIs) from LLM inference (`expand_query` at ~4.4s, `extract_candidates` at ~29s on free-tier OpenRouter models).
* Logs exact synonym expansions (`['Parkinson disease', 'PD', "Idiopathic Parkinson's disease"]`), document counts, retrieval confidence, and how many non-specific entities were filtered out.

---

### 3. Long-Term Vector Memory Persistence (Learning Across Queries)
![Wilson Disease Persisted Memory](docs/screenshots/04_long_term_memory.png)

**Purpose of this view:**
* Demonstrates that the vector store **grows and remembers** across sessions (`Indexed Chroma Abstracts: 155` in the sidebar).
* During the initial cold-start benchmark (`gd_06_wilsons_disease`), *Wilson's disease* was absent from the seed index, triggered live PubMed fallback, and lifted retrieval confidence by **`+0.566`**. On subsequent runs in the UI, the agent retrieves those persisted abstracts directly at **`Confidence 0.85 >= tau (0.45)`** without redundant PubMed calls—surfacing *Tiomolibdate choline* with verified Phase 2 human trial rationale.

---

### 4. Tab 3 — Multi-Disease Eval Benchmark & Threshold Calibration Curve
![Multi-Disease Eval Benchmark](docs/screenshots/05_eval_benchmark.png)
![Threshold Calibration Curve](docs/screenshots/06_calibration_curve.png)

**What each benchmark metric and chart measures:**
* **PMID Grounding (`100.0%`):** Confirms zero fabricated citations across all 15 golden disease evaluations.
* **Class Leaks (`0`):** Confirms zero forbidden broad drug classes or devices slipped past the entity filter across all entity-trap cases.
* **Abstention Acc. (`100.0%`):** Confirms the agent answered valid diseases while cleanly refusing both adversarial out-of-scope traps (*Xylophagia Chronica Syndromus Fictionalis* and *Apache Spark Parquet Partition Skew*).
* **Judge Score (`2.60 / 3.00`):** Mean cross-model rubric score across four clinical informatics dimensions (*Mechanistic Grounding*, *Clinical Tier Accuracy*, *Uncertainty Calibration*, and *Safety Awareness*).
* **Threshold Calibration Curve (`tau` Sweep):** Plots **Precision** (light blue), **Recall** (red), and **F1** (dark blue) across $\tau \in [0.45, 0.84]$ comparing in-domain seeded queries (`In-Domain Mean Conf. = 0.641`) against out-of-domain queries (`OOD Mean Conf. = 0.424`). This visual explains the engineering trade-off behind picking $\tau$: setting $\tau$ too low risks skipping helpful PubMed fetches on unseen diseases, while setting $\tau$ too high wastes latency and API quota fetching PubMed for diseases already well-covered in ChromaDB.

---

## Verified 5-Layer Evaluation Benchmark

Full machine-generated results live in [`REPORT.md`](REPORT.md) and [`evals/latest_summary.json`](evals/latest_summary.json).

| Evaluation Layer | Module | Verified Result | Target |
| :--- | :--- | :--- | :--- |
| **1. Offline Unit & Mocked Integration Tests** | `tests/` (CI: `.github/workflows/ci.yml`, Python 3.12) | **23 / 23 Passed** (`$0`, all LLM/API calls mocked) | 100% Pass |
| **2. Pilot Threshold Heuristic** | `src/calibrate.py` | **`tau = 0.45`** (In-domain `0.641` vs. OOD `0.424`), chosen in-sample on 10 queries with no holdout; 0.45 is the **grid floor** | Pilot only |
| **3. Multi-Disease Golden Dataset** | `evals/golden_cases.jsonl` | **15 Cases across 6 Regimes** (`strong_clinical`, `cold_start_fallback`, `entity_filter_trap`, `adversarial_abstention`, `faers_safety`, `sparse_orphan`) | 6 Regimes |
| **4. Deterministic Safety & Grounding Gates** | `evals/run_evals.py` | **100.0% filtered PMID validity** (by construction: unverified PMIDs are dropped; raw pre-filter validity is now reported separately and was not measured in this run), **0 Class Leaks**, **100.0% Fallback Recall** (`+0.321` mean lift), **100.0% Abstention Acc.** (2 adversarial cases), **61.5% Expected Hit Rate**\* | 0 Leaks |
| **5. LLM-as-a-Judge Rubric** | `evals/judge.py` | **2.54 / 3.00** over the 13 non-abstained cases (the earlier 2.60 counted 2 hardcoded 3/3 abstention scores), **62.5% Dual-Pass Consistency**\*; judge was the `openrouter/free` router, so cross-model is **not verified** | >= 2.50 / 3.00 |

PMID validity is an existence check (the cited PMID is in the retrieved set). It does not check that the abstract actually supports the claim.

*\*See [Known Limitations & Engineering Trade-Offs](#known-limitations--engineering-trade-offs) below for why live PubMed novelty lowers static candidate hit rate (`61.5%`) and why dynamic `:free` routing affects dual-pass judge consistency (`62.5%`).*

---

## Tech Stack & $0 Cost Architecture

| Component | Technology | Cost |
| :--- | :--- | :--- |
| **Orchestration** | Plain Python 3.12 linear 7-step pipeline + Pydantic v2 | `$0` |
| **Generator & Judge LLMs** | OpenRouter (`google/gemma-4-26b-a4b-it:free` + `openrouter/free` router) via OpenAI SDK | `$0` |
| **Vector Store & Embeddings** | Local ChromaDB with local CPU `all-MiniLM-L6-v2` embeddings | `$0` |
| **Biomedical Data APIs** | NCBI PubMed E-utilities, ClinicalTrials.gov API v2, openFDA FAERS + local SQLite response cache | `$0` |
| **UI & Testing** | Streamlit (`>=1.45.0` with searchable `accept_new_options=True`), Pandas, Pytest | `$0` |

---

## Quickstart & Runbook

### 1. Clone & Set Up Virtual Environment
```bash
git clone [https://github.com/Bprafull/lifesciences-drug-repurposing-agent.git](https://github.com/Bprafull/lifesciences-drug-repurposing-agent.git)
cd lifesciences-drug-repurposing-agent
python -m venv .venv
```

Activate the virtual environment:
* **Windows (PowerShell):** `.\.venv\Scripts\Activate.ps1`
* **macOS / Linux:** `source .venv/bin/activate`

Install dependencies (note: pin `tokenizers<1.0.0` if installing alongside `chromadb` ONNX MiniLM):
```bash
pip install -r requirements.txt
```

### 2. Configure `.env`
Copy `.env.example` to `.env` and insert a free API key from [openrouter.ai/keys](https://openrouter.ai/keys):
```env
OPENROUTER_API_KEY=sk-or-v1-your-key-here
OPENROUTER_BASE_URL=[https://openrouter.ai/api/v1](https://openrouter.ai/api/v1)
GENERATOR_MODEL=google/gemma-4-26b-a4b-it:free
JUDGE_MODEL=openrouter/free
FALLBACK_MODEL=openrouter/free
NCBI_EMAIL=your_email@example.com
```

### 3. Run Tests, Seed, Calibrate, Evaluate & Launch UI
```bash
# 1. Fast offline unit + mocked integration tests (0 API calls)
pytest -v

# 2. Seed initial local ChromaDB index from live PubMed
python seed.py

# 3. Empirically sweep tau and persist optimal value to config.yaml
python -m src.calibrate

# 4. Run full 15-case multi-disease benchmark & regenerate REPORT.md
python -u -m evals.run_evals

# 5. Launch the interactive 3-tab Streamlit dashboard
streamlit run app.py
```

---

## Repository Layout

```text
lifesciences-drug-repurposing-agent/
├── .env.example                # Safe environment variable template (.env is gitignored)
├── .gitignore                  # Excludes .env, data/, cache/, runs/, outputs/
├── README.md                   # Project overview, glossary, UI walkthrough & runbook
├── REPORT.md                   # Auto-generated 15-case golden & cross-model judge report
├── requirements.txt            # Lean dependencies (no heavy agent frameworks)
├── pytest.ini                  # Sets pythonpath = . for clean test discovery
├── config.yaml                 # Seed diseases, calibrated tau, scoring weights, eval paths
├── seed.py                     # Dynamically populates local ChromaDB via live PubMed
├── app.py                      # 3-tab Streamlit UI (Brief + Trace + Eval & Calibration)
├── docs/screenshots/           # Streamlit dashboard screenshots referenced in README
├── src/
│   ├── llm_client.py           # Rate-paced OpenRouter wrapper (timeout, JSON mode, fallback)
│   ├── biomed_clients.py       # PubMed, ClinicalTrials.gov v2, openFDA FAERS + SQLite cache
│   ├── schemas.py              # Strict Pydantic v2 input/output contracts
│   ├── scoring.py              # Class/device filter, PMID gate, CT.gov boost, FAERS penalty
│   ├── agent.py                # Linear 7-step pipeline + JSON/MD/JSONL artifact export
│   └── calibrate.py            # Empirical tau sweep -> config.yaml & calibration_report.json
├── evals/
│   ├── golden_cases.jsonl      # 15 curated test cases spanning 6 evaluation regimes
│   ├── judge.py                # Rubric judge (1-3 CoT, evidence-grounded; abstentions scored separately)
│   ├── run_evals.py            # Benchmark runner -> latest_summary.json & REPORT.md
│   ├── latest_summary.json     # Structured benchmark telemetry consumed by Streamlit Tab 3
│   └── calibration_report.json # Precision/Recall/F1 sweep points plotted in Streamlit Tab 3
└── tests/
    └── test_pipeline.py        # 13 offline unit & mocked end-to-end tests
```

---

## Known Limitations & Engineering Trade-Offs

1. **Standard-of-Care Overlap in PubMed Results:** Because `search_pubmed` broadens recall with `"clinical trial"[Publication Type]`, established standard-of-care therapies (e.g., *L-dopa/benserazide* in Parkinson's or *temozolomide* in Glioblastoma) can rank alongside truly repurposed non-native molecules (e.g., *dexmedetomidine*, *isradipine*, *rifaximin*). A future improvement would filter out drugs whose primary FDA-approved indication already matches the target disease via openFDA drug labeling.
2. **Static Golden Shortlist vs. Live Literature Novelty (`61.5%` Hit Rate):** Live PubMed relevance sorting frequently surfaces newer clinical candidates (such as *pegozafermin* for MASLD, *BI 1015550* / nerandomilast for IPF, *evinacumab* for FH, and *guselkumab* for UC) that are clinically valid but absent from the small static drug list in `evals/golden_cases.jsonl`.
3. **Dynamic Router Variance in Dual-Pass Judge Consistency (`62.5%`):** Setting `JUDGE_MODEL=openrouter/free` avoids 550B reasoning-model read timeouts on congested free tiers, but because `openrouter/free` dynamically routes requests across different underlying free models between Pass 1 and Pass 2, self-consistency agreement drops compared to pinning a single deterministic judge endpoint.
4. **Vector Store Growth Shifts Calibration Baselines:** Because ChromaDB persists newly fetched abstracts long-term, re-running `src/calibrate.py` *after* benchmarking cold-start diseases treats previously fetched OOD diseases (such as *Wilson's disease* and *FOP*) as in-domain. Calibration should always be run against a freshly seeded index before benchmarking cold-start queries.
5. **Abstract-Only Scope & Unadjusted FAERS Counts:** Extraction relies on PubMed abstracts rather than full-text PDFs (so dosing nuances or subgroup failures may be missed), and raw openFDA FAERS serious-event counts are not normalized by total prescription volume.
6. **Pilot Scale on Free-Tier Models:** All numbers come from a single 15-case run using free OpenRouter models (`google/gemma-4-26b-a4b-it:free` as generator, the `openrouter/free` router as judge and fallback). Free-tier routing, rate limits, and silent model swaps mean results are not reproducible run-to-run, the judge may be served by the same model family as the generator, and no confidence intervals are reported. Treat every metric as a pilot signal, not a benchmark.
7. **Top-Ranked Candidates Are Not Always Repurposing Hits:** In the reported run, the top Parkinson's candidate was *dexmedetomidine*, a sedative that most likely surfaced from perioperative or sedation studies in Parkinson's patients (e.g., during deep brain stimulation surgery) rather than as a disease-modifying repurposing candidate. The top Glioblastoma candidate was *temozolomide*, which is the existing standard of care, not a repurposed drug. Both were scored highly by the judge, showing that the rubric does not yet penalize standard-of-care or off-target-context results.
8. **Calibration Is an In-Sample Heuristic:** `tau = 0.45` was picked on the same 10 queries it was scored on (no holdout), and it sits at the lowest value of the searched grid, so the true optimum may be lower.

---

## AI-Assisted Development Disclosure

Parts of this codebase, its tests, and its documentation were written with help from AI coding assistants. All AI-generated changes were reviewed, edited, and tested by the author, who is responsible for the final content. The runtime system also uses LLMs (for query expansion, candidate extraction, and judging), as described above.

---

## License

Released under the [MIT License](LICENSE). Copyright (c) 2026 Prafull B.
