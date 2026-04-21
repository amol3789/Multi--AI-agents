import os
from dotenv import load_dotenv

load_dotenv()

APP_NAME = os.getenv("APP_NAME", "google-adk-ollama-multi-agent")
USER_ID = os.getenv("USER_ID", "default-user")
SESSION_ID = os.getenv("SESSION_ID", "default-session")

# Ollama settings
# Official ADK docs recommend using LiteLLM with provider `ollama_chat`
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "ollama_chat/llama3.1:8b")
OLLAMA_API_BASE = os.getenv("OLLAMA_API_BASE", "http://localhost:11434")

TEMPERATURE = float(os.getenv("TEMPERATURE", "0.2"))
MAX_RETRIES = int(os.getenv("MAX_RETRIES", "3"))

DEFAULT_USER_TASK = os.getenv(
    "DEFAULT_USER_TASK",
    "Explain how to build a production-ready AI assistant with guardrails and observability."
)

MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "")
MLFLOW_EXPERIMENT_NAME = os.getenv(
    "MLFLOW_EXPERIMENT_NAME",
    "google-adk-ollama-multi-agent"
)