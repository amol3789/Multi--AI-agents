from app.logger import logger
from app.state import AgentState, append_history, append_error


async def validator_node(state: AgentState) -> AgentState:
    agent_name = "validator"

    try:
        logger.info(f"[{agent_name}] started")

        final_answer = state.get("final_answer", "").strip()
        errors = state.get("errors", [])

        validation_issues = []

        if not final_answer:
            validation_issues.append("final_answer is empty")

        if len(final_answer) < 30:
            validation_issues.append("final_answer is too short")

        if "Fallback" in final_answer:
            validation_issues.append("final_answer contains fallback content")

        if errors:
            validation_issues.append("upstream errors detected")

        if validation_issues:
            status = "failed"
            content = f"Validation failed: {', '.join(validation_issues)}"
        else:
            status = "passed"
            content = "Validation passed"

        logger.info(f"[{agent_name}] completed with status={status}")

        return {
            "validation_status": status,
            "history": append_history(state, agent_name, content),
        }

    except Exception as exc:
        logger.exception(f"[{agent_name}] failed")
        error_message = f"{agent_name} failed: {str(exc)}"

        return {
            "validation_status": "failed",
            "errors": append_error(state, error_message),
            "history": append_history(state, agent_name, error_message),
        }