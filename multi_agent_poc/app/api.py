from fastapi import FastAPI, HTTPException

from app.config import settings
from app.logger import logger
from app.schemas import RunAgentRequest, RunAgentResponse, HealthResponse
from app.services.agent_service import agent_service
from app.exceptions import GraphExecutionError


app = FastAPI(
    title=settings.APP_NAME,
    version="2.0.0",
    description="Production-shaped PoC multi-agent system using LangGraph + Ollama"
)


@app.get("/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    return HealthResponse(
        status="ok",
        app_name=settings.APP_NAME,
        env=settings.APP_ENV,
    )


@app.post("/run", response_model=RunAgentResponse)
async def run_agents(request: RunAgentRequest) -> RunAgentResponse:
    try:
        logger.info("[api] /run called")
        return await agent_service.run(request)

    except GraphExecutionError as exc:
        logger.exception("[api] graph execution error")
        raise HTTPException(status_code=500, detail=f"Graph execution failed: {str(exc)}")

    except Exception as exc:
        logger.exception("[api] unexpected error")
        raise HTTPException(status_code=500, detail=f"Unexpected server error: {str(exc)}")