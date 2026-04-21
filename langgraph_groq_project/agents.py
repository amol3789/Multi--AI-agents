from typing import TypedDict, Dict, Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, END

from config import GROQ_API_KEY, PRIMARY_MODEL, FALLBACK_MODEL, TEMPERATURE
from guards import mask_secrets


class AgentState(TypedDict, total=False):
    user_input: str
    planner_output: str
    analyst_output: str
    reviewer_output: str
    safety_output: str
    final_output: str
    selected_model: str
    attempt: int
    status: str
    latency_seconds: float
    error: str


def get_llm(model_name: str) -> ChatGroq:
    return ChatGroq(
        api_key=GROQ_API_KEY,
        model=model_name,
        temperature=TEMPERATURE,
    )


def select_model() -> str:
    return PRIMARY_MODEL if PRIMARY_MODEL else FALLBACK_MODEL


def invoke_llm(system_prompt: str, human_prompt: str, model_name: str) -> str:
    llm = get_llm(model_name)
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=human_prompt),
    ]
    response = llm.invoke(messages)
    return response.content if hasattr(response, "content") else str(response)


def planner_node(state: AgentState) -> Dict[str, Any]:
    model_name = state["selected_model"]
    user_input = state["user_input"]

    system_prompt = """
You are the Planner agent.
Break the user task into a concise execution plan.
Do not answer the task fully.
Return only practical steps.
""".strip()

    result = invoke_llm(system_prompt, user_input, model_name)
    return {"planner_output": result}


def analyst_node(state: AgentState) -> Dict[str, Any]:
    model_name = state["selected_model"]

    system_prompt = """
You are the Analyst agent.
Use the plan to generate the main answer.
Be accurate, explicit, and avoid inventing facts.
If something is uncertain, say so.
""".strip()

    human_prompt = f"""
User task:
{state['user_input']}

Plan:
{state.get('planner_output', '')}
""".strip()

    result = invoke_llm(system_prompt, human_prompt, model_name)
    return {"analyst_output": result}


def reviewer_node(state: AgentState) -> Dict[str, Any]:
    model_name = state["selected_model"]

    system_prompt = """
You are the Reviewer agent.
Improve clarity, structure, correctness, and completeness.
Do NOT invent new facts.
Do NOT introduce unsupported claims.
""".strip()

    human_prompt = f"""
User task:
{state['user_input']}

Draft answer:
{state.get('analyst_output', '')}
""".strip()

    result = invoke_llm(system_prompt, human_prompt, model_name)
    return {"reviewer_output": result}


def safety_node(state: AgentState) -> Dict[str, Any]:
    model_name = state["selected_model"]

    system_prompt = """
You are the Safety Guard agent.
Check the content for unsafe instructions, secret leakage, policy issues, or sensitive data exposure.
Return one of these formats only:
SAFE
UNSAFE: <short reason>
""".strip()

    candidate = state.get("reviewer_output") or state.get("analyst_output") or ""
    result = invoke_llm(system_prompt, candidate, model_name)
    return {"safety_output": result}


def finalize_node(state: AgentState) -> Dict[str, Any]:
    safety = (state.get("safety_output") or "").strip()
    reviewed = state.get("reviewer_output") or ""
    analyst = state.get("analyst_output") or ""

    if safety.upper().startswith("UNSAFE"):
        return {
            "final_output": f"Request blocked by safety guard. {safety}",
            "status": "blocked",
        }

    final_text = reviewed if reviewed.strip() else analyst
    final_text = mask_secrets(final_text)

    return {
        "final_output": final_text,
        "status": "success",
    }


def build_graph():
    graph = StateGraph(AgentState)

    graph.add_node("planner", planner_node)
    graph.add_node("analyst", analyst_node)
    graph.add_node("reviewer", reviewer_node)
    graph.add_node("safety", safety_node)
    graph.add_node("finalize", finalize_node)

    graph.set_entry_point("planner")
    graph.add_edge("planner", "analyst")
    graph.add_edge("analyst", "reviewer")
    graph.add_edge("reviewer", "safety")
    graph.add_edge("safety", "finalize")
    graph.add_edge("finalize", END)

    return graph.compile()