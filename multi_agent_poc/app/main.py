import asyncio

from app.graph import build_graph
from app.logger import logger


async def main():
    try:
        logger.info("[main] starting graph execution")

        graph = build_graph()

        result = await graph.ainvoke({
            "user_query": "Build a production-style multi-agent AI system for customer support",
            "history": [],
            "errors": [],
            "metadata": {
                "source": "local_cli"
            }
        })

        logger.info("[main] graph execution completed")

        print("\n===== FINAL ANSWER =====\n")
        print(result.get("final_answer", ""))

        print("\n===== VALIDATION STATUS =====\n")
        print(result.get("validation_status", "unknown"))

        print("\n===== ERRORS =====\n")
        print(result.get("errors", []))

        print("\n===== HISTORY =====\n")
        for item in result.get("history", []):
            print(f"[{item['agent'].upper()}]")
            print(item["content"])
            print("-" * 60)

    except Exception as exc:
        logger.exception(f"[main] execution failed: {str(exc)}")
        raise


if __name__ == "__main__":
    asyncio.run(main())