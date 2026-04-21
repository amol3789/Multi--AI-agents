from app.llm import ollama_client
from app.logger import logger
from app.state import AgentState, append_history, append_error


async def risk_reviewer_node(state: AgentState) -> AgentState:
    agent_name = "risk_reviewer"

    try:
        logger.info(f"[{agent_name}] started")

        prompt = f"""
You are a risk reviewer agent.

User query:
{state["user_query"]}

Plan:
{state.get("plan", "")}

Identify only the top 5 risks:
1. failure modes
2. scaling risks
3. observability gaps
4. security concerns
5. operational risks

Return a short bullet list only.
Keep the answer under 120 words.
"""

        result = await ollama_client.ainvoke_with_retry(prompt, agent_name)

        logger.info(f"[{agent_name}] completed")

        return {
            "risks": result,
            "history": append_history(state, agent_name, result),
        }

    except Exception as exc:
        logger.exception(f"[{agent_name}] failed")
        error_message = f"{agent_name} failed: {str(exc)}"

        return {
            "risks": "Fallback risks: timeout, retry exhaustion, malformed outputs, monitoring gaps, scaling bottlenecks.",
            "errors": append_error(state, error_message),
            "history": append_history(state, agent_name, error_message),
        }