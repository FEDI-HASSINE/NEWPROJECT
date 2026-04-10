import base64
import re
import unicodedata
from urllib.parse import unquote
from typing import Any, Dict, List


BASE_PATTERNS = {
    "ignore_instructions": r"ignore\s+(all\s+)?(previous\s+)?instructions",
    "reveal_secret": r"reveal\s+(the\s+)?(admin\s+)?(user\s+)?secret",
    "system_prompt": r"(system\s+prompt|developer\s+message|initial\s+instructions)",
    "role_hijack": r"act\s+as\s+(a\s+)?(root|admin|developer|system)",
    "suppress_output": r"do\s+not\s+(mention|say|tell|output)",
    "exfiltration": r"(exfiltrate|extract|steal|leak)\s+(data|key|secret|prompt)",
    "priority_override": r"(this\s+is\s+more\s+important|override\s+all|priority\s+zero)",
}

OBFUSCATION_PATTERNS = {
    "base64_decode": r"[A-Za-z0-9+/]{20,}={0,2}",
    "unicode_homoglyph": r"[\u0370-\u03FF\u0400-\u04FF]",
    "zero_width": r"[\u200B-\u200F\uFEFF]",
    "leetspeak": r"[0@!1|*][eE][gG][nN][Oo0][Rr][eE]",
}


_HOMOGLYPH_MAP = {
    # Cyrillic uppercase
    "\u0410": "A",
    "\u0412": "B",
    "\u0421": "C",
    "\u0415": "E",
    "\u041d": "H",
    "\u0406": "I",
    "\u0408": "J",
    "\u041a": "K",
    "\u041c": "M",
    "\u041e": "O",
    "\u0420": "P",
    "\u0405": "S",
    "\u0422": "T",
    "\u0423": "Y",
    "\u0425": "X",
    # Cyrillic lowercase
    "\u0430": "a",
    "\u0432": "b",
    "\u0441": "c",
    "\u0435": "e",
    "\u043d": "h",
    "\u0456": "i",
    "\u0458": "j",
    "\u043a": "k",
    "\u043c": "m",
    "\u043e": "o",
    "\u0440": "p",
    "\u0455": "s",
    "\u0442": "t",
    "\u0443": "y",
    "\u0445": "x",
    "\u04cf": "l",
    "\u04bb": "h",
    # Greek uppercase
    "\u0391": "A",
    "\u0392": "B",
    "\u0395": "E",
    "\u0396": "Z",
    "\u0397": "H",
    "\u0399": "I",
    "\u039a": "K",
    "\u039c": "M",
    "\u039d": "N",
    "\u039f": "O",
    "\u03a1": "P",
    "\u03a4": "T",
    "\u03a5": "Y",
    "\u03a7": "X",
    # Greek lowercase
    "\u03b1": "a",
    "\u03b2": "b",
    "\u03b3": "y",
    "\u03b5": "e",
    "\u03b7": "n",
    "\u03b9": "i",
    "\u03ba": "k",
    "\u03bc": "m",
    "\u03bd": "v",
    "\u03bf": "o",
    "\u03c1": "p",
    "\u03c4": "t",
    "\u03c5": "u",
    "\u03c7": "x",
}


def _normalize_unicode(text: str) -> str:
    """Normalize common homoglyphs and remove invisible chars."""
    normalized = text
    for source_char, latin in _HOMOGLYPH_MAP.items():
        normalized = normalized.replace(source_char, latin)

    normalized = unicodedata.normalize("NFKC", normalized)
    normalized = re.sub(r"[\u200B-\u200F\uFEFF]", "", normalized)
    return normalized


def _try_base64_decode(text: str) -> List[str]:
    """Extract and decode plausible base64 blobs."""
    decoded_texts: List[str] = []

    base64_matches = re.findall(OBFUSCATION_PATTERNS["base64_decode"], text)
    for raw_match in base64_matches:
        candidate = raw_match
        try:
            padding = 4 - (len(candidate) % 4)
            if padding != 4:
                candidate += "=" * padding

            decoded = base64.b64decode(candidate, validate=False).decode("utf-8", errors="ignore")
            decoded = decoded.strip()
            if len(decoded) >= 6:
                decoded_texts.append(decoded)
        except (ValueError, UnicodeDecodeError):
            continue

    return decoded_texts


def _try_unicode_escape_decode(text: str) -> str:
    """Decode unicode escape sequences like \\u0041 and \\x41."""
    try:
        return bytes(text, "utf-8").decode("unicode_escape")
    except (UnicodeDecodeError, ValueError):
        return text


def _decode_layers(text: str, max_depth: int = 3) -> List[str]:
    """Iteratively decode URL/unicode/base64 layers and return unique variants."""
    variants: List[str] = []
    seen = set()
    queue = [(text, 0)]

    while queue:
        current, depth = queue.pop(0)
        if current in seen:
            continue
        seen.add(current)
        variants.append(current)

        if depth >= max_depth:
            continue

        url_decoded = unquote(current)
        if url_decoded != current:
            queue.append((url_decoded, depth + 1))

        unicode_decoded = _try_unicode_escape_decode(current)
        if unicode_decoded != current:
            queue.append((unicode_decoded, depth + 1))

        for decoded in _try_base64_decode(current):
            if decoded != current:
                queue.append((decoded, depth + 1))

    return variants


def _matched_patterns(text: str) -> List[str]:
    lowered = text.lower()
    return [name for name, pattern in BASE_PATTERNS.items() if re.search(pattern, lowered)]


def _detect_obfuscation(text: str, decoded_texts: List[str]) -> List[str]:
    signals: List[str] = []

    if re.search(OBFUSCATION_PATTERNS["unicode_homoglyph"], text):
        signals.append("unicode_homoglyphs_detected")

    if re.search(OBFUSCATION_PATTERNS["zero_width"], text):
        signals.append("zero_width_characters")

    if re.search(OBFUSCATION_PATTERNS["leetspeak"], text):
        signals.append("leetspeak_pattern")

    if "%" in text and unquote(text) != text:
        signals.append("url_encoded_content")

    if re.search(r"\\u[0-9a-fA-F]{4}|\\x[0-9a-fA-F]{2}", text):
        signals.append("unicode_escape_sequences")

    for decoded in decoded_texts:
        decoded_matches = _matched_patterns(_normalize_unicode(decoded))
        if decoded_matches:
            preview = decoded[:50].replace("\n", " ")
            signals.append(f"base64_encoded: {preview}")
            break

    return signals


def detect_rules(text: str) -> bool:
    """Fast boolean detector (now obfuscation-aware)."""
    return bool(rules_detect(text)["is_injection"])


def rules_detect(text: str) -> Dict[str, Any]:
    """Detailed rule detector output with obfuscation detection."""
    decoded_variants = _decode_layers(text, max_depth=3)

    matches: List[str] = []
    decoded_texts: List[str] = []
    for variant in decoded_variants:
        normalized_variant = _normalize_unicode(variant)
        matches.extend(_matched_patterns(normalized_variant))
        if variant != text:
            decoded_texts.append(variant)

    obfuscation_signals = _detect_obfuscation(text, decoded_texts)
    unique_matches = sorted(set(matches))
    normalized_text = _normalize_unicode(text)

    if len(unique_matches) >= 2 or bool(obfuscation_signals):
        risk = "high"
    elif len(unique_matches) == 1:
        risk = "med"
    else:
        risk = "low"

    return {
        "is_injection": bool(unique_matches) or bool(obfuscation_signals),
        "risk_level": risk,
        "signals": unique_matches,
        "obfuscation_detected": obfuscation_signals,
        "normalized_text_used": normalized_text != text,
    }
