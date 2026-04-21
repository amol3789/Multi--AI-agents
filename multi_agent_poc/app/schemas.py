from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field


class RunAgentRequest(BaseModel):
    user_query: str = Field(
        ...,
        min_length=3,
        description="User task or input for the multi-agent workflow"
    )
    metadata: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Optional metadata passed with the request"
    )


class HistoryItem(BaseModel):
    agent: str
    content: str


class RunAgentResponse(BaseModel):
    user_query: str
    final_answer: str
    validation_status: str
    errors: List[str] = []
    history: List[HistoryItem] = []


class HealthResponse(BaseModel):
    status: str
    app_name: str
    env: str