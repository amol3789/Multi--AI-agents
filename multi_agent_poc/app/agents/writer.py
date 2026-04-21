from app.llm import ollama_client
from app.state import append_history, AgentState


async def writer_node(state: AgentState):
    prompt = f"""
Write final answer using:

Plan: {state.get('plan')}
Research: {state.get('research')}
Critique: {state.get('critique')}
"""

    result = await ollama_client.ainvoke_with_retry(prompt, "writer")

    return {
        "final_answer": result,
        "history": append_history(state, "writer", result)
    }