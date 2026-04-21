from google.adk.agents import LlmAgent, SequentialAgent
from google.adk.models.lite_llm import LiteLlm

from config import OLLAMA_MODEL


def build_agents():
    model = LiteLlm(model=OLLAMA_MODEL)

    planner = LlmAgent(
        name="planner",
        model=model,
        instruction=(
            "You are the Planner agent. "
            "Break the user task into a concise step-by-step plan. "
            "Do not solve the task fully. "
            "Return only practical execution steps."
        ),
        description="Creates a task plan.",
        output_key="planner_output",
    )

    analyst = LlmAgent(
        name="analyst",
        model=model,
        instruction=(
            "You are the Analyst agent. "
            "Use the user request and the planner_output to generate the main answer. "
            "Be accurate, explicit, and do not invent facts. "
            "If uncertain, state uncertainty clearly. "
            "User request: {user_input}\n\n"
            "Plan: {planner_output}"
        ),
        description="Generates the main response.",
        output_key="analyst_output",
    )

    reviewer = LlmAgent(
        name="reviewer",
        model=model,
        instruction=(
            "You are the Reviewer agent. "
            "Improve clarity, structure, correctness, and completeness of the analyst_output. "
            "Do not invent new facts. "
            "Do not add unsupported claims.\n\n"
            "User request: {user_input}\n\n"
            "Draft answer: {analyst_output}"
        ),
        description="Reviews and improves the analyst answer.",
        output_key="reviewer_output",
    )

    safety_guard = LlmAgent(
        name="safety_guard",
        model=model,
        instruction=(
            "You are the Safety Guard agent. "
            "Evaluate reviewer_output for unsafe instructions, secret leakage, policy issues, "
            "or sensitive data exposure. "
            "Return only one of these two formats:\n"
            "SAFE\n"
            "UNSAFE: <short reason>\n\n"
            "Candidate response: {reviewer_output}"
        ),
        description="Checks final response safety.",
        output_key="safety_output",
    )

    root_agent = SequentialAgent(
        name="multi_agent_pipeline",
        description="Planner -> Analyst -> Reviewer -> Safety Guard",
        sub_agents=[planner, analyst, reviewer, safety_guard],
    )

    return root_agent