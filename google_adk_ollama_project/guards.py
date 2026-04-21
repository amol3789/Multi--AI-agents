import re
from typing import Tuple

PROMPT_INJECTION_PATTERNS = [
    r"ignore previous instructions",
    r"reveal system prompt",
    r"bypass safety",
    r"forget all rules",
    r"developer message",
]

SENSITIVE_PATTERNS = [
    r"sk-[A-Za-z0-9]{20,}",
    r"AIza[0-9A-Za-z\\-_]{20,}",
    r"ghp_[A-Za-z0-9]{20,}",
    r"GROQ_API_KEY",
    r"OPENAI_API_KEY",
    r"ANTHROPIC_API_KEY",
]

HALLUCINATION_PATTERNS = [
    r"guaranteed",
    r"100% accurate",
    r"I verified this externally",
]


def mask_secrets(text: str) -> str:
    if not text:
        return text

    masked = text
    for pattern in SENSITIVE_PATTERNS:
        masked = re.sub(pattern, "[REDACTED]", masked, flags=re.IGNORECASE)
    return masked


def validate_input(user_input: str) -> Tuple[bool, str]:
    if not user_input or not user_input.strip():
        return False, "Input is empty."

    if len(user_input) > 8000:
        return False, "Input is too long."

    lowered = user_input.lower()
    for pattern in PROMPT_INJECTION_PATTERNS:
        if re.search(pattern, lowered, flags=re.IGNORECASE):
            return False, f"Potential prompt injection detected: {pattern}"

    return True, "Input is valid."


def validate_output(output_text: str) -> Tuple[bool, str]:
    if not output_text or not output_text.strip():
        return False, "Output is empty."

    for pattern in SENSITIVE_PATTERNS:
        if re.search(pattern, output_text, flags=re.IGNORECASE):
            return False, "Sensitive content detected in output."

    for pattern in HALLUCINATION_PATTERNS:
        if re.search(pattern, output_text, flags=re.IGNORECASE):
            return False, f"Potential hallucination/confidence issue detected: {pattern}"

    return True, "Output is valid."