import streamlit as st

from app import run_pipeline
from config import DEFAULT_USER_TASK

st.set_page_config(page_title="Google ADK + Ollama Multi-Agent", layout="wide")

st.title("Google ADK + Ollama Multi-Agent System")
st.caption("Planner → Analyst → Reviewer → Safety Guard")

user_prompt = st.text_area(
    "Enter your prompt",
    value=DEFAULT_USER_TASK,
    height=180,
)

if st.button("Run Agents"):
    with st.spinner("Running multi-agent pipeline..."):
        result = run_pipeline(user_prompt)

    if result.get("success"):
        st.success("Pipeline completed successfully")
        st.write(f"**Latency:** {result.get('latency_seconds', 0):.2f} sec")
        st.subheader("Final Answer")
        st.write(result.get("final_output", ""))

        with st.expander("Raw Agent State"):
            st.json(result.get("raw_state", {}))
    else:
        st.error(result.get("error", "Pipeline failed"))