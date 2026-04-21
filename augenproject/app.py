"""
app.py

Main runner for AutoGen + Groq multi-agent flow.
"""

import time
import logging
from typing import Dict, Any, Optional

from config import DEFAULT_USER_TASK, MAX_RETRIES, RETRY_BACKOFF_SECONDS, get_api_key
from guards import validate_input, validate_output, mask_secret
from agents import (
    choose_model,
    direct_health_check,
    build_group_chat,
    extract_final_text,
    now_iso,
)
from mlflow_tracking import setup_mlflow, start_run, log_config, log_metrics, log_text_artifact

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("augenproject")


def run_multi_agent_task(user_message: str, attempt: int = 1) -> Dict[str, Any]:
    """
    Main workflow:
    1. Validate input
    2. Read API key
    3. Choose model
    4. Health check
    5. Run agents
    6. Extract final answer
    7. Validate final answer
    8. Track with MLflow
    """
    validate_input(user_message)

    api_key = get_api_key()
    model_name = choose_model(api_key)
    direct_health_check(api_key, model_name)

    logger.info("Starting multi-agent run at %s", now_iso())
    logger.info("Using model: %s", model_name)
    logger.info("Using key: %s", mask_secret(api_key))

    user_proxy, manager = build_group_chat(api_key, model_name)

    wrapped_prompt = f"""
User request:
{user_message}

Process requirements:
- Planner should create a short plan first
- Analyst should draft the answer carefully
- Reviewer should rewrite weak or generic content
- Safety Guard should check the final answer
- Final output should be concise, correct, and safe
"""

    start_time = time.time()

    chat_result = user_proxy.initiate_chat(
        manager,
        message=wrapped_prompt,
    )

    latency = time.time() - start_time

    final_text = extract_final_text(chat_result)
    validate_output(final_text)

    logger.info("Run completed at %s", now_iso())

    return {
        "model": model_name,
        "final_text": final_text,
        "raw_result": chat_result,
        "latency_seconds": latency,
        "attempt": attempt,
    }


def run_with_retry(user_message: str) -> Dict[str, Any]:
    """
    Retry wrapper for full workflow.
    """
    setup_mlflow("augenproject")
    last_error: Optional[Exception] = None

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            logger.info("Full workflow attempt %d", attempt)

            with start_run(run_name=f"autogen-run-attempt-{attempt}"):
                result = run_multi_agent_task(user_message, attempt=attempt)

                log_config({
                    "model": result["model"],
                    "attempt": result["attempt"],
                })
                log_metrics(result["latency_seconds"], result["attempt"])
                log_text_artifact(user_message, "input_prompt.txt")
                log_text_artifact(result["final_text"], "final_output.txt")

                return result

        except Exception as exc:
            last_error = exc
            logger.warning("Workflow attempt %d failed: %s", attempt, str(exc))
            if attempt < MAX_RETRIES:
                time.sleep(RETRY_BACKOFF_SECONDS * attempt)

    raise RuntimeError(f"Workflow failed after {MAX_RETRIES} attempts: {last_error}")


def main():
    """
    Console entry point.
    """
    try:
        result = run_with_retry(DEFAULT_USER_TASK)

        print("\n" + "=" * 80)
        print("FINAL RESULT")
        print("=" * 80)
        print(f"MODEL USED: {result['model']}")
        print(f"LATENCY: {result['latency_seconds']:.2f}s")
        print()
        print(result["final_text"])
        print("=" * 80)

    except Exception as exc:
        logger.error("Application failed: %s", str(exc))
        raise


if __name__ == "__main__":
    main()