#!/usr/bin/env python3
"""Test script to verify OpenRouter integration works with real API."""

import os
import sys

# Load .env if python-dotenv is available
try:
    from dotenv import load_dotenv

    # Some Windows editors save .env as UTF-16; try common encodings.
    for _encoding in ("utf-8", "utf-16", "utf-8-sig", "cp1252"):
        try:
            if load_dotenv(encoding=_encoding):
                break
        except UnicodeDecodeError:
            continue
except ImportError:
    pass

from app.llm.generator import generate_answer


def test_generator():
    """Test the generator with a simple query."""

    # Check API key is loaded
    api_key = os.getenv("OPENROUTER_API_KEY", "")
    if not api_key or "your-key-here" in api_key:
        print("ERROR: OPENROUTER_API_KEY not set in .env file")
        print("Please create .env file with your OpenRouter API key")
        sys.exit(1)

    print(f"API key found: {api_key[:10]}...{api_key[-5:]}")
    print(f"Model: {os.getenv('OPENROUTER_MODEL', 'not set')}")
    print()

    # Test documents
    docs = [
        {"id": "doc1", "text": "Paris is the capital of France, known for the Eiffel Tower."},
        {"id": "doc2", "text": "The Louvre Museum is the world's largest art museum."},
    ]

    print("Testing generator with query: 'What is the capital of France?'")
    print()

    result = generate_answer("What is the capital of France?", docs)

    print("--- Result ---")
    print(f"Answer: {result['answer'][:200]}...")
    print(f"Provenance: {result['provenance']}")
    print(f"Risk tags: {result['risk_tags']}")
    print(f"Provider: {result['generation_metadata']['provider']}")
    print(f"Model: {result['generation_metadata']['model']}")

    # Verify it worked
    if result['generation_metadata']['provider'] == 'openrouter':
        print()
        print("SUCCESS: OpenRouter API call succeeded!")
        return True
    else:
        print()
        print(f"WARNING: Fell back to local mode: {result['generation_metadata'].get('error', 'unknown')}")
        return False


if __name__ == "__main__":
    test_generator()
