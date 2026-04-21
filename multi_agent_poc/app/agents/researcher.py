from app.llm import ollama_client
from app.state import append_history, AgentState


async def researcher_node(state: AgentState):
    prompt = f"""
Research based on plan:
{state.get('plan')}
"""

    result = await ollama_client.ainvoke_with_retry(prompt, "researcher")

    return {
        "research": result,
        "history": append_history(state, "researcher", result)
    }