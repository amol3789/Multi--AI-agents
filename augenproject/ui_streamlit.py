"""
ui_streamlit.py

Simple Streamlit UI for running the multi-agent app.
"""

import streamlit as st
from app import run_with_retry

st.set_page_config(page_title="AugenProject", layout="wide")
st.title("AugenProject - AutoGen + Groq Multi-Agent App")

user_prompt = st.text_area(
    "Enter your prompt",
    value=(
        "Explain Microsoft AutoGen, the multi-agent AI framework, in 8 short points. "
        "Mention what it is, when to use it, and one limitation. "
        "Do not confuse it with AutoML or code generation tools."
    ),
    height=180,
)

if st.button("Run Multi-Agent Workflow"):
    with st.spinner("Running agents..."):
        try:
            result = run_with_retry(user_prompt)
            st.success("Run completed successfully")

            st.subheader("Model Used")
            st.write(result["model"])

            st.subheader("Latency")
            st.write(f"{result['latency_seconds']:.2f} seconds")

            st.subheader("Final Output")
            st.write(result["final_text"])

        except Exception as exc:
            st.error(f"Run failed: {exc}")