from dataclasses import dataclass
import os


@dataclass(frozen=True)
class Settings:
    """Central app settings loaded from environment variables."""

    app_name: str = os.getenv("APP_NAME", "retrieval-firewall")
    environment: str = os.getenv("ENVIRONMENT", "dev")
    log_level: str = os.getenv("LOG_LEVEL", "INFO")
    max_context_docs: int = int(os.getenv("MAX_CONTEXT_DOCS", "6"))
    injection_block_threshold: str = os.getenv("INJECTION_BLOCK_THRESHOLD", "high")
    injection_quarantine_threshold: str = os.getenv("INJECTION_QUARANTINE_THRESHOLD", "med")
    openrouter_base_url: str = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
    openrouter_model: str = os.getenv("OPENROUTER_MODEL", "qwen/qwen2.5-7b-instruct")
    openrouter_fallback_models: str = os.getenv(
        "OPENROUTER_FALLBACK_MODELS",
        "microsoft/phi-3-mini-128k-instruct,meta-llama/llama-3.1-8b-instruct",
    )
    openrouter_timeout_seconds: int = int(os.getenv("OPENROUTER_TIMEOUT_SECONDS", "30"))


settings = Settings()
