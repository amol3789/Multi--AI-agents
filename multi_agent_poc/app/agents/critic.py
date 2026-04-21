from app.llm import ollama_client
from app.logger import logger
from app.state import AgentState, append_history, append_error


async def critic_node(state: AgentState) -> AgentState:
    agent_name = "critic"

    try:
        logger.info(f"[{agent_name}] started")

        prompt = f"""
You are a critic agent.

Review the following:

Plan:
{state.get("plan", "")}

Research:
{state.get("research", "")}

Risks:
{state.get("risks", "")}

Identify only the top 5 issues:
- missing production concerns
- weak assumptions
- design flaws
- important improvements

Return a short bullet list only.
Keep the answer under 120 words.
"""

        result = await ollama_client.ainvoke_with_retry(prompt, agent_name)

        logger.info(f"[{agent_name}] completed")

        return {
            "critique": result,
            "history": append_history(state, agent_name, result),
        }

    except Exception as exc:
        logger.exception(f"[{agent_name}] failed")
        error_message = f"{agent_name} failed: {str(exc)}"

        return {
            "critique": "Fallback critique: strengthen validation, error handling, observability, and modularity.",
            "errors": append_error(state, error_message),
            "history": append_history(state, agent_name, error_message),
        }