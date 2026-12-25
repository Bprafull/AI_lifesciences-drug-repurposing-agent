import json
from pathlib import Path
import pandas as pd
import streamlit as st

from src.agent import DrugRepurposingAgent
from src.schemas import RepurposingBrief

st.set_page_config(page_title="Lifesciences Agent for Drug Repurposing", layout="wide")
st.title("Lifesciences Agent for Drug Repurposing")
st.caption("Evidence-Gated Translational Informatics Scout • Live PubMed + ClinicalTrials.gov + openFDA FAERS")


@st.cache_resource
def get_agent() -> DrugRepurposingAgent:
    return DrugRepurposingAgent()


agent = get_agent()

with st.sidebar:
    st.subheader("Agent Controls")
    selected_disease = st.selectbox(
        "Target Disease (select preset or type any disease)",
        options=agent.cfg["seed_diseases"] + ["Wilson's disease", "Amyotrophic Lateral Sclerosis"],
        index=0,
        accept_new_options=True,
    )
    tau = st.slider(
        "Confidence Threshold (tau)",
        min_value=0.0,
        max_value=1.0,
        value=float(agent.cfg["retrieval"]["tau"]),
        step=0.02,
    )
    allow_live_fetch = st.toggle("Enable Live PubMed Fallback", value=True)
    run_btn = st.button("Run Repurposing Agent", type="primary", width="stretch")
    st.divider()
    st.caption(f"Indexed Chroma Abstracts: {agent.collection.count()}")

if run_btn or "latest_run" not in st.session_state:
    target = (selected_disease or "Parkinson's disease").strip()
    with st.spinner(f"Triaging biomedical evidence for {target}..."):
        st.session_state["latest_run"] = agent.run(
            disease=target,
            tau=tau,
            allow_live_fetch=allow_live_fetch,
            save_artifacts=True,
        )

res = st.session_state["latest_run"]
brief = res["brief"]
init_c = brief["initial_confidence"]
final_c = brief["final_confidence"]

if not brief["fallback_triggered"] and init_c >= tau:
    st.success(f"Confidence {init_c:.2f} >= tau ({tau:.2f}) — Answered directly from indexed evidence.")
elif brief["fallback_triggered"]:
    st.warning(
        f"Confidence {init_c:.2f} < tau ({tau:.2f}) — Live PubMed fallback triggered "
        f"(+{res['added_docs']} new abstracts indexed; post-fetch confidence: {final_c:.2f})."
    )
else:
    st.error(f"Confidence {init_c:.2f} < tau ({tau:.2f}) with live fallback disabled — insufficient evidence.")

tab1, tab2, tab3 = st.tabs(["Repurposing Brief", "Execution Trace", "Eval Benchmark"])

with tab1:
    cands = brief["candidates"]
    total_pmids = sum(len(c["citations"]) for c in cands)
    raw_total = res.get("raw_citation_count", 0)
    raw_valid = res.get("raw_valid_citation_count", 0)
    c1, c2, c3 = st.columns(3)
    c1.metric(
        "Top Candidate",
        cands[0]["drug_name"] if cands else "Abstained",
        cands[0]["evidence_tier"] if cands else "Low Evidence",
    )
    c2.metric(
        "Raw PMID Validity",
        f"{raw_valid / raw_total * 100:.0f}%" if raw_total else "N/A",
        f"{raw_valid}/{raw_total} generated; {total_pmids} kept after filtering",
        help="Valid = PMID exists in the retrieved set. Existence check only, not semantic entailment.",
    )
    c3.metric("Filtered Non-Drug Entities", str(len(brief["filtered_out_entities"])), "Broad classes & devices blocked")

    if cands:
        table_rows = [
            {
                "Rank": i + 1,
                "Candidate Drug": c["drug_name"],
                "Evidence Tier": c["evidence_tier"],
                "Model / Outcome": f"{c['study_model']} / {c['outcome']}",
                "Mechanism Hypothesis": c["mechanism_hypothesis"],
                "Rationale": c["rationale"],
                "FAERS Serious": c["faers_serious_events"],
                "Score": c["score"],
                "Citations": ", ".join([f"PMID:{p}" for p in c["citations"]] + c["nct_ids"]),
            }
            for i, c in enumerate(cands)
        ]
        st.dataframe(pd.DataFrame(table_rows), width="stretch", hide_index=True)
    else:
        st.info("Agent cleanly abstained: retrieved literature did not support grounded drug candidates.")

    brief_obj = RepurposingBrief.model_validate(brief)
    slug = DrugRepurposingAgent.brief_slug(brief_obj.disease)
    dl_col1, dl_col2 = st.columns(2)
    dl_col1.download_button(
        "Download Brief (JSON)",
        data=brief_obj.model_dump_json(indent=2),
        file_name=f"brief_{slug}.json",
        mime="application/json",
        width="stretch",
    )
    dl_col2.download_button(
        "Download Brief (Markdown)",
        data=DrugRepurposingAgent.render_markdown_brief(brief_obj),
        file_name=f"brief_{slug}.md",
        mime="text/markdown",
        width="stretch",
    )

    st.caption(brief["limitations"])

with tab2:
    st.subheader("State Machine Trajectory")
    st.dataframe(pd.DataFrame(res["trace"]), width="stretch", hide_index=True)
    if brief["filtered_out_entities"]:
        st.warning(f"Blocked broad drug classes / devices: {', '.join(brief['filtered_out_entities'])}")

with tab3:
    st.subheader("Multi-Disease Golden Dataset & LLM-Judge Benchmark")
    summary_file = Path(agent.cfg["evals"]["summary_output_path"])
    if summary_file.exists():
        data = json.loads(summary_file.read_text(encoding="utf-8"))
        dm = data["deterministic_metrics"]
        jm = data["llm_judge_metrics"]
        m1, m2, m3, m4 = st.columns(4)
        raw_rate = dm.get("raw_citation_validity_rate")
        m1.metric(
            "Raw PMID Validity",
            f"{raw_rate * 100:.1f}%" if raw_rate is not None else "N/A",
            f"filtered: {dm['citation_grounding_rate'] * 100:.1f}%",
            help="PMID existence check only, not semantic entailment.",
        )
        m2.metric("Class Leaks", str(dm["broad_class_leak_count"]))
        m3.metric("Abstention Acc.", f"{dm['abstention_accuracy'] * 100:.1f}%")
        judge_mean = jm.get("mean_rubric_score_out_of_3")
        m4.metric(
            "Judge Score (1-3)",
            f"{judge_mean:.2f}" if judge_mean is not None else "N/A",
            "non-abstained cases only",
        )
        st.dataframe(pd.DataFrame(data["case_results"]), width="stretch", hide_index=True)
    else:
        st.info("Run `python -m evals.run_evals` in your terminal to populate the 15-case golden benchmark.")

    st.divider()
    st.subheader("Threshold Calibration Curve (tau Sweep)")
    cal_file = Path("evals/calibration_report.json")
    if cal_file.exists():
        cal_data = json.loads(cal_file.read_text(encoding="utf-8"))
        c_m1, c_m2, c_m3, c_m4 = st.columns(4)
        c_m1.metric("Optimal tau", f"{cal_data['optimal_tau']:.2f}")
        c_m2.metric("Best F1", f"{cal_data['best_f1']:.3f}")
        c_m3.metric("In-Domain Mean Conf.", f"{cal_data['in_domain_mean_conf']:.3f}")
        c_m4.metric("OOD Mean Conf.", f"{cal_data['ood_mean_conf']:.3f}")
        sweep = cal_data.get("sweep", [])
        if sweep:
            cal_df = pd.DataFrame(sweep)
            st.line_chart(
                cal_df,
                x="tau",
                y=["precision", "recall", "f1"],
                x_label="Confidence Threshold (tau)",
                y_label="Score",
                width="stretch",
            )
    else:
        st.info("Run `python -m src.calibrate` in your terminal to generate `evals/calibration_report.json`.")
