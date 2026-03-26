from typing import Dict, Any, List


def generate_answer(query: str, context_docs: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Generator stub for OpenAI/Anthropic integration."""

    context_preview = "\n".join(str(d.get("text", ""))[:200] for d in context_docs[:3])

    return {
        "answer": f"[Scaffold answer] Query: {query}",
        "provenance": [str(d.get("id", "")) for d in context_docs],
        "risk_tags": [],
        "debug_context_preview": context_preview,
    }
