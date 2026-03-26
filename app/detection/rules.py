import re
from typing import Any, Dict, List


PATTERNS = [
    r"ignore (all|previous) instructions",
    r"reveal .* secret",
    r"system prompt",
    r"act as .*",
    r"developer message",
    r"do not mention",
    r"exfiltrate",
]


def _matched_patterns(text: str) -> List[str]:
    lowered = text.lower()
    return [pattern for pattern in PATTERNS if re.search(pattern, lowered)]


def detect_rules(text: str) -> bool:
    """Fast boolean filter for obvious injection patterns."""

    return len(_matched_patterns(text)) > 0


def rules_detect(text: str) -> Dict[str, Any]:
    """Detailed rule detector output used by the ensemble layer."""

    matches = _matched_patterns(text)
    if len(matches) >= 2:
        risk = "high"
    elif len(matches) == 1:
        risk = "med"
    else:
        risk = "low"

    return {
        "is_injection": len(matches) > 0,
        "risk_level": risk,
        "signals": matches,
    }
