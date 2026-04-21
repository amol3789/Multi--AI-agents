from app.llm import ollama_client
from app.logger import logger
from app.state import AgentState, append_history, append_error


async def supervisor_node(state: AgentState) -> AgentState:
    agent_name = "supervisor"

    try:
        logger.info(f"[{agent_name}] started")

        prompt = f"""
You are a supervisor agent in a production-style multi-agent system.

User query:
{state["user_query"]}

Choose the best route:
- simple
- standard
- deep

Rules:
- simple: direct and small request
- standard: normal multi-step task
- deep: complex task requiring richer reasoning and validation

Return only one word:
simple
standard
deep
"""

        result = await ollama_client.ainvoke_with_retry(prompt, agent_name)
        route = result.strip().lower()

        if route not in {"simple", "standard", "deep"}:
            route = "standard"

        logger.info(f"[{agent_name}] selected route={route}")

        return {
            "route": route,
            "history": append_history(state, agent_name, route),
        }

    except Exception as exc:
        logger.exception(f"[{agent_name}] failed")
        error_message = f"{agent_name} failed: {str(exc)}"

        return {
            "route": "standard",
            "errors": append_error(state, error_message),
            "history": append_history(state, agent_name, error_message),
        }