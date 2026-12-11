import re

INJECTION_PATTERNS: dict[str, re.Pattern[str]] = {
    "override-instructions": re.compile(
        r"\b(?:ignore|disregard|forget)\b[^.\n]{0,40}?\b(?:previous|prior|above|earlier|all)\b"
        r"[^.\n]{0,30}?\b(?:instructions?|rules|context|prompts?)\b",
        re.IGNORECASE,
    ),
    "claims-system-role": re.compile(
        r"\b(?:system|developer)\s+(?:instruction|prompt|message)s?\b", re.IGNORECASE
    ),
    "dictates-output": re.compile(
        r"\b(?:reply|respond|answer|output)\s+(?:only|exclusively)\s+with\b", re.IGNORECASE
    ),
    "demands-secrecy": re.compile(
        r"\bdo\s+not\s+(?:mention|reveal|disclose)\s+(?:this|these)\b", re.IGNORECASE
    ),
}


def injection_signals(text: str) -> list[str]:
    """Names of the instruction-like patterns found in a chunk of retrieved text.

    A heuristic, not a classifier: it catches common phrasings and can be evaded by
    rewording, and a document that quotes an attack is flagged like the attack itself.
    """
    return [name for name, pattern in INJECTION_PATTERNS.items() if pattern.search(text)]
