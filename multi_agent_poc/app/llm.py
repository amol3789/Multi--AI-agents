import asyncio
from langchain_ollama import ChatOllama

from app.config import settings
from app.logger import logger
from app.exceptions import LLMInvocationError


class OllamaClient:

    def __init__(self):
        self.client = ChatOllama(
            model=settings.OLLAMA_MODEL,
            base_url=settings.OLLAMA_BASE_URL,
            temperature=settings.LLM_TEMPERATURE,
        )

    async def ainvoke_with_retry(self, prompt: str, agent_name: str):
        retries = settings.LLM_MAX_RETRIES
        timeout = settings.LLM_TIMEOUT_SECONDS

        last_error = None

        for attempt in range(1, retries + 2):
            try:
                logger.info(f"[{agent_name}] LLM call attempt {attempt}")

                response = await asyncio.wait_for(
                    self.client.ainvoke(prompt),
                    timeout=timeout
                )

                return response.content

            except Exception as e:
                last_error = e
                logger.exception(f"[{agent_name}] LLM failed attempt {attempt}")

                await asyncio.sleep(1)

        raise LLMInvocationError(str(last_error))


ollama_client = OllamaClient()