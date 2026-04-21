import sys
import os

# ✅ Fix import path issue
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import asyncio
import streamlit as st

from app.graph import build_graph


# ---------- Async runner ----------
async def run_agent(query: str):
    graph = build_graph()

    result = await graph.ainvoke({
        "user_query": query,
        "history": [],
        "errors": [],
        "metadata": {"source": "streamlit"}
    })

    return result


# ---------- Streamlit UI ----------
st.set_page_config(page_title="Multi-Agent AI", layout="wide")

st.title("🤖 Multi-Agent AI System (LangGraph + Ollama)")

st.markdown("---")

# Input
user_query = st.text_area(
    "Enter your query:",
    placeholder="e.g. Build AI system for customer support",
    height=150
)

# Button
if st.button("🚀 Run Agents"):
    if not user_query.strip():
        st.warning("Please enter a query.")
    else:
        with st.spinner("Running multi-agent system..."):
            try:
                result = asyncio.run(run_agent(user_query))

                # ---------- Output ----------
                st.success("Execution completed")

                st.subheader("📌 Final Answer")
                st.write(result.get("final_answer", ""))

                st.subheader("✅ Validation Status")
                st.write(result.get("validation_status", "unknown"))

                st.subheader("⚠️ Errors")
                st.write(result.get("errors", []))

                st.subheader("🧠 Agent History")
                for item in result.get("history", []):
                    with st.expander(f"{item['agent']}"):
                        st.write(item["content"])

            except Exception as e:
                st.error(f"Error occurred: {str(e)}")