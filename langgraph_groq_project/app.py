import time
from typing import Dict, Any

from agents import build_graph, select_model
from config import DEFAULT_USER_TASK, GROQ_API_KEY, MAX_RETRIES
from guards import validate_input, validate_output, mask_secrets
from mlflow_tracking import setup_mlflow, start_run, log_params, log_metrics, log_text_artifact


def run_pipeline(user_input: str) -> Dict[str, Any]:
    valid, message = validate_input(user_input)
    if not valid:
        return {
            "success": False,
            "error": message,
            "final_output": "",
        }

    if not GROQ_API_KEY:
        return {
            "success": False,
            "error": "Missing GROQ_API_KEY in environment.",
            "final_output": "",
        }

    setup_mlflow()
    graph = build_graph()
    selected_model = select_model()

    last_error = ""

    for attempt in range(1, MAX_RETRIES + 1):
        start_time = time.time()

        with start_run(run_name=f"langgraph_attempt_{attempt}"):
            try:
                state = {
                    "user_input": user_input,
                    "selected_model": selected_model,
                    "attempt": attempt,
                }

                result = graph.invoke(state)
                latency = time.time() - start_time

                final_output = result.get("final_output", "")
                is_valid, output_msg = validate_output(final_output)

                log_params(
                    {
                        "model": selected_model,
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
                        "model": selected_model,
                        "latency_seconds": latency,
                    }

                return {
                    "success": True,
                    "error": "",
                    "final_output": final_output,
                    "model": selected_model,
                    "latency_seconds": latency,
                    "raw_state": result,
                }

            except Exception as exc:
                latency = time.time() - start_time
                last_error = str(exc)

                log_params(
                    {
                        "model": selected_model,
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
                        "model": selected_model,
                        "latency_seconds": latency,
                    }

    return {
        "success": False,
        "error": last_error or "Unknown failure",
        "final_output": "",
    }


if __name__ == "__main__":
    task = DEFAULT_USER_TASK
    result = run_pipeline(task)
    print("\n=== RESULT ===\n")
    if result["success"]:
        print(result["final_output"])
    else:
        print("ERROR:", result["error"])