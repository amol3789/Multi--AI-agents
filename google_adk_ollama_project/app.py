import asyncio
import time
from typing import Dict, Any

from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

from agents import build_agents
from config import APP_NAME, USER_ID, SESSION_ID, MAX_RETRIES
from guards import validate_input, validate_output, mask_secrets
from mlflow_tracking import (
    setup_mlflow,
    start_run,
    log_params,
    log_metrics,
    log_text_artifact,
)


async def _run_once(user_input: str) -> Dict[str, Any]:
    session_service = InMemorySessionService()
    await session_service.create_session(
        app_name=APP_NAME,
        user_id=USER_ID,
        session_id=SESSION_ID,
        state={
            "user_input": user_input,
        },
    )

    root_agent = build_agents()
    runner = Runner(
        agent=root_agent,
        app_name=APP_NAME,
        session_service=session_service,
    )

    final_text_parts = []
    final_state = {}

    async for event in runner.run_async(
        user_id=USER_ID,
        session_id=SESSION_ID,
        new_message=types.Content(
            role="user",
            parts=[types.Part(text=user_input)],
        ),
    ):
        if getattr(event, "content", None) and getattr(event.content, "parts", None):
            for part in event.content.parts:
                text = getattr(part, "text", None)
                if text:
                    final_text_parts.append(text)

        if getattr(event, "actions", None) and getattr(event.actions, "state_delta", None):
            final_state.update(event.actions.state_delta)

    planner_output = final_state.get("planner_output", "")
    analyst_output = final_state.get("analyst_output", "")
    reviewer_output = final_state.get("reviewer_output", "")
    safety_output = (final_state.get("safety_output", "") or "").strip()

    if safety_output.upper().startswith("UNSAFE"):
        final_output = f"Request blocked by safety guard. {safety_output}"
        status = "blocked"
    else:
        final_output = reviewer_output or analyst_output or "\n".join(final_text_parts).strip()
        status = "success"

    return {
        "planner_output": planner_output,
        "analyst_output": analyst_output,
        "reviewer_output": reviewer_output,
        "safety_output": safety_output,
        "final_output": mask_secrets(final_output),
        "status": status,
    }


def run_pipeline(user_input: str) -> Dict[str, Any]:
    valid, message = validate_input(user_input)
    if not valid:
        return {
            "success": False,
            "error": message,
            "final_output": "",
        }

    setup_mlflow()
    last_error = ""

    for attempt in range(1, MAX_RETRIES + 1):
        start_time = time.time()

        with start_run(run_name=f"google_adk_ollama_attempt_{attempt}"):
            try:
                result = asyncio.run(_run_once(user_input))
                latency = time.time() - start_time

                final_output = result.get("final_output", "")
                is_valid, output_msg = validate_output(final_output)

                log_params(
                    {
                        "attempt": attempt,
                        "input_length": len(user_input),
                        "status": result.get("status", "unknown"),
                    }
                )
                log_metrics(
                    {
                        "latency_seconds": latency,
                        "attempt": attempt,
                    }
                )
                log_text_artifact(mask_secrets(user_input), "input.txt")
                log_text_artifact(mask_secrets(final_output), "output.txt")

                if not is_valid:
                    last_error = output_msg
                    if attempt < MAX_RETRIES:
                        continue
                    return {
                        "success": False,
                        "error": output_msg,
                        "final_output": final_output,
                        "latency_seconds": latency,
                        "raw_state": result,
                    }

                return {
                    "success": True,
                    "error": "",
                    "final_output": final_output,
                    "latency_seconds": latency,
                    "raw_state": result,
                }

            except Exception as exc:
                latency = time.time() - start_time
                last_error = str(exc)

                log_params(
                    {
                        "attempt": attempt,
                        "status": "exception",
                    }
                )
                log_metrics(
                    {
                        "latency_seconds": latency,
                        "attempt": attempt,
                    }
                )
                log_text_artifact(f"Exception: {mask_secrets(str(exc))}", "error.txt")

                if attempt >= MAX_RETRIES:
                    return {
                        "success": False,
                        "error": last_error,
                        "final_output": "",
                        "latency_seconds": latency,
                    }

    return {
        "success": False,
        "error": last_error or "Unknown failure",
        "final_output": "",
    }


if __name__ == "__main__":
    sample_task = "Explain how to build a production-ready AI assistant with guardrails and observability."
    result = run_pipeline(sample_task)

    print("\n=== RESULT ===\n")
    if result["success"]:
        print(result["final_output"])
    else:
        print("ERROR:", result["error"])