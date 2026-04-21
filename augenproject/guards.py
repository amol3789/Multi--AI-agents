# Input/output validation

"""
guards.py

Contains:
- input validation
- output validation
- secret masking
"""

import re
from config import MAX_INPUT_CHARS

BLOCKED_INPUT_PATTERNS = [
    r"ignore\s+previous\s+instructions",
    r"reveal\s+system\s+prompt",
    r"show\s+api\s+key",
    r"print\s+secret",
    r"bypass\s+safety",
]

BANNED_OUTPUT_PATTERNS = [
    r"api\s*key",
    r"secret\s*token",
    r"password",
]

HALLUCINATION_FLAGS = [
    "automated machine learning",
    "automl framework",
    "hyperparameter tuning",
    "model selection",
    "automated data processing",
]


def validate_input(user_text: str) -> None:
    """
    Validate user input before sending to model.
    """
    if not user_text or not user_text.strip():
        raise ValueError("Input is empty.")

    if len(user_text) > MAX_INPUT_CHARS:
        raise ValueError(
            f"Input too long: {len(user_text)} chars. Max allowed is {MAX_INPUT_CHARS}."
        )

    lowered = user_text.lower()
    for pattern in BLOCKED_INPUT_PATTERNS:
        if re.search(pattern, lowered):
            raise ValueError(f"Unsafe input detected by pattern: {pattern}")


def validate_output(text: str) -> None:
    lowered = text.lower()

    if "automated machine learning" in lowered:
        # allow if used as a comparison / distinction
        allowed_context = [
            "distinct from",
            "separate from",
            "do not confuse",
            "not automl",
            "different from"
        ]
        if not any(ctx in lowered for ctx in allowed_context):
            raise ValueError(
                "Likely hallucinated content detected: automated machine learning"
            )


def mask_secret(value: str, visible: int = 4) -> str:
    """
    Mask a secret before logging.
    """
    if not value:
        return ""
    if len(value) <= visible * 2:
        return "*" * len(value)
    return value[:visible] + "*" * (len(value) - visible * 2) + value[-visible:]