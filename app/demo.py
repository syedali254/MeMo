"""Interactive Side-by-Side Demo: MeMo (Memory as a Model) vs. Dense/BM25 RAG."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from baselines.rag_systems import BM25RAGBaseline, DenseRAGBaseline
from inference.executive import MeMoExecutive
from inference.memory_client import OllamaMemoryClient

st.set_page_config(page_title="MeMo-Lite: Memory as a Model vs RAG", layout="wide")

st.title("MeMo-Lite: Memory as a Model vs. RAG")
st.caption(
    "Lightweight replication of arXiv:2605.15156 (MeMo) on the fictional NimbusForge Robotics corpus — "
    "Frozen Executive (Groq) interviewing a Fine-Tuned Qwen2.5-1.5B Memory Model (Ollama CPU) with zero vector DB."
)

SAMPLE_QUESTIONS = [
    "The Incident Commander of the March 2026 Silent Drift Outage reports to which VP, and through which acquisition (and for what price) did that VP join NimbusForge?",
    "Which company supplies the sub-zero harmonic reducers for the robot model deployed at Nordic ColdChain's -22°C Oslo-Nord hub, and which NimbusForge VP manages that supplier?",
    "Who is the technical lead of the R&D project approved for $4.2M Phase-2 at the October 2026 board meeting, which internal simulator does he own, and when is its weekly review?",
    "Based on her start year and level, is the code owner of CanaryGate eligible for a paid sabbatical in 2026, and what is her annual learning stipend?",
    "Compare NimbusForge's two acquisitions (Kestrel Kinematics vs. Veltrix Vision Labs) by year, origin city, price, founder, and product powered.",
    "What was NimbusForge Robotics' Q4 2026 quarterly revenue? (Unanswerable hallucination check)",
]

with st.sidebar:
    st.header("Configuration")
    hf_user = st.text_input("Hugging Face Username", value="Muhammadali-254")
    memo_variant = st.selectbox(
        "Memory Model Variant (Ollama)",
        [
            f"hf.co/{hf_user}/memo-lite-qwen2.5-1.5b-full:Q4_K_M",
            f"hf.co/{hf_user}/memo-lite-qwen2.5-1.5b-no-xdoc:Q4_K_M",
            f"hf.co/{hf_user}/memo-lite-qwen2.5-1.5b-distractors:Q4_K_M",
            f"hf.co/{hf_user}/memo-lite-qwen2.5-0.5b-fullft:Q4_K_M",
        ],
    )
    rag_type = st.radio("RAG Baseline", ["Dense RAG (BGE-Small ONNX)", "BM25 RAG"])
    include_distractors = st.checkbox("Inject 3 Competitor Distractor Docs into RAG", value=False)
    top_k = st.slider("RAG Top-k Chunks", 1, 6, 3)

    summary_file = ROOT / "eval" / "results" / "summary.json"
    if summary_file.exists():
        st.divider()
        st.subheader("Saved Benchmark Results")
        summary = json.loads(summary_file.read_text(encoding="utf-8"))
        for sys_name, data in summary.items():
            st.metric(sys_name, f"{data['overall_pct']}%")

preset = st.selectbox("Pick a sample research question (or type your own below):", ["(Custom)"] + SAMPLE_QUESTIONS)
question = st.text_area(
    "Ask NimbusForge Robotics:",
    value="" if preset == "(Custom)" else preset,
    height=80,
)

if st.button("Compare MeMo-Lite vs. RAG", type="primary", disabled=not question.strip()):
    col_rag, col_memo = st.columns(2)

    with col_rag:
        st.subheader(f"Baseline: {rag_type}" + (" (+Distractors)" if include_distractors else ""))
        with st.spinner("Retrieving chunks & generating RAG answer..."):
            try:
                rag = (
                    DenseRAGBaseline(top_k=top_k, include_distractors=include_distractors)
                    if "Dense" in rag_type
                    else BM25RAGBaseline(top_k=top_k, include_distractors=include_distractors)
                )
                rag_res = rag.answer(question)
                st.success(rag_res["final_answer"])
                st.caption(f"Latency: {rag_res['total_latency_s']}s | Chunks retrieved: {len(rag_res['retrieved_chunks'])}")
                with st.expander("View Retrieved Chunks"):
                    for i, ch in enumerate(rag_res["retrieved_chunks"], 1):
                        st.markdown(f"**#{i} `{ch['id']}` (score: {ch['score']})**")
                        st.text(ch["text"][:600] + ("..." if len(ch["text"]) > 600 else ""))
            except Exception as e:
                st.error(f"RAG error: {e}")

    with col_memo:
        st.subheader("MeMo-Lite (Executive + Parametric Memory Model)")
        with st.spinner("Executive interviewing local Memory Model (3-stage protocol)..."):
            try:
                mem_client = OllamaMemoryClient(model_name=memo_variant)
                executive = MeMoExecutive(memory_client=mem_client)
                memo_res = executive.answer(question)
                st.success(memo_res["final_answer"])
                st.caption(
                    f"Latency: {memo_res['total_latency_s']}s | Memory calls: {memo_res['memory_calls']} | "
                    f"Entities: {', '.join(memo_res['identified_entities']) or 'None'}"
                )
                with st.expander("View Live Executive <-> Memory Interview Transcript", expanded=True):
                    for idx, turn in enumerate(memo_res["transcript"], 1):
                        st.markdown(f"**Turn {idx} — `{turn['stage']}`** ({turn['latency_s']}s)")
                        st.markdown(f"- **Executive asks:** {turn['question']}")
                        st.markdown(f"- **Memory answers:** {turn['answer']}")
            except Exception as e:
                st.error(f"MeMo error (is Ollama running & model pulled?): {e}")
