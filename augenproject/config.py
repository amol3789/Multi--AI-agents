# Configuration (API keys, models, constants)

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
"""
config.py

Central place for:
- API keys
- model names
- retry settings
- app constants
"""

import os
# Groq endpoint
GROQ_BASE_URL = "https://api.groq.com/openai/v1"

# Preferred models
PRIMARY_MODEL = "llama-3.3-70b-versatile"
FALLBACK_MODEL = "llama-3.1-8b-instant"

# LLM behavior
TEMPERATURE = 0.1
TIMEOUT_SECONDS = 60

# Retry settings
MAX_RETRIES = 3
RETRY_BACKOFF_SECONDS = 2

# Placeholder pricing to suppress AutoGen warnings
DEFAULT_PRICE = [0, 0]

# Input validation
MAX_INPUT_CHARS = 6000

# Example default task
DEFAULT_USER_TASK = (
    "Explain Microsoft AutoGen, the multi-agent AI framework, in 8 short points. "
    "Mention what it is, when to use it, and one limitation. "
    "Do not confuse it with AutoML or code generation tools."
)


def get_api_key() -> str:
    """
    Read Groq API key.
    Priority:
    1. local GROQ_API_KEY variable
    2. environment variable GROQ_API_KEY
    """
    key = GROQ_API_KEY.strip() if GROQ_API_KEY else ""
    if key:
        return key

    env_key = os.environ.get("GROQ_API_KEY", "").strip()
    if env_key:
        return env_key

    raise ValueError(
        'Groq API key not found. Put it in GROQ_API_KEY = "" '
        'or set environment variable GROQ_API_KEY.'
    )