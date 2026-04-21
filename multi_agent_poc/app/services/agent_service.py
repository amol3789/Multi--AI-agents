from app.graph import build_graph
from app.logger import logger
from app.exceptions import GraphExecutionError
from app.schemas import RunAgentRequest, RunAgentResponse


class AgentService:
    def __init__(self) -> None:
        self.graph = build_graph()

    async def run(self, request: RunAgentRequest) -> RunAgentResponse:
        try:
            logger.info("[agent_service] graph execution started")

            result = await self.graph.ainvoke({
                "user_query": request.user_query,
                "history": [],
                "errors": [],
                "metadata": request.metadata or {},
            })

            logger.info("[agent_service] graph execution completed")

            return RunAgentResponse(
                user_query=request.user_query,
                final_answer=result.get("final_answer", ""),
                validation_status=result.get("validation_status", "unknown"),
                errors=result.get("errors", []),
                history=result.get("history", []),
            )

        except Exception as exc:
            logger.exception("[agent_service] graph execution failed")
            raise GraphExecutionError(str(exc)) from exc


agent_service = AgentService()