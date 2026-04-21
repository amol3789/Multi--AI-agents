from langgraph.graph import StateGraph, START, END

from app.state import AgentState
from app.agents.supervisor import supervisor_node
from app.agents.planner import planner_node
from app.agents.researcher import researcher_node
from app.agents.risk_reviewer import risk_reviewer_node
from app.agents.critic import critic_node
from app.agents.writer import writer_node
from app.agents.validator import validator_node


def build_graph():
    builder = StateGraph(AgentState)

    builder.add_node("supervisor", supervisor_node)
    builder.add_node("planner", planner_node)
    builder.add_node("researcher", researcher_node)
    builder.add_node("risk_reviewer", risk_reviewer_node)
    builder.add_node("critic", critic_node)
    builder.add_node("writer", writer_node)
    builder.add_node("validator", validator_node)

    builder.add_edge(START, "supervisor")
    builder.add_edge("supervisor", "planner")
    builder.add_edge("planner", "researcher")
    builder.add_edge("researcher", "risk_reviewer")
    builder.add_edge("risk_reviewer", "critic")
    builder.add_edge("critic", "writer")
    builder.add_edge("writer", "validator")
    builder.add_edge("validator", END)

    return builder.compile()