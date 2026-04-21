from app.llm import ollama_client
from app.state import append_history, AgentState


async def planner_node(state: AgentState):
    prompt = f"""
Create a structured plan for:
{state['user_query']}
"""

    result = await ollama_client.ainvoke_with_retry(prompt, "planner")

    return {
        "plan": result,
        "history": append_history(state, "planner", result)
    }