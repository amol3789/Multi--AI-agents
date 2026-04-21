from typing import TypedDict, List, Dict, Any


class AgentState(TypedDict, total=False):
    user_query: str

    route: str
    plan: str
    research: str
    risks: str
    critique: str
    final_answer: str
    validation_status: str

    errors: List[str]
    history: List[Dict[str, Any]]
    metadata: Dict[str, Any]


def append_history(state: "AgentState", agent: str, content: str) -> List[Dict[str, Any]]:
    history = state.get("history", [])
    history.append({"agent": agent, "content": content})
    return history


def append_error(state: "AgentState", error_msg: str) -> List[str]:
    errors = state.get("errors", [])
    errors.append(error_msg)
    return errors