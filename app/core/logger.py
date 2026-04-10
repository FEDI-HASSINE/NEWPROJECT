import logging
import json
from datetime import datetime, timezone
from typing import Any, Dict
from typing import Optional


def get_logger(name: str, level: Optional[str] = None) -> logging.Logger:
    """Create or retrieve a configured logger."""

    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)

    logger.setLevel(level or "INFO")
    return logger


class SecurityLogger:
    """Dedicated logger for structured security events."""

    def __init__(self, name: str = "retrieval-firewall-security"):
        self.logger = logging.getLogger(name)
        self.logger.setLevel(logging.INFO)

        if not self.logger.handlers:
            handler = logging.StreamHandler()
            handler.setLevel(logging.INFO)
            formatter = logging.Formatter(
                "%(asctime)s | %(levelname)s | %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            )
            handler.setFormatter(formatter)
            self.logger.addHandler(handler)

    def _log(self, level: str, event_type: str, data: Dict[str, Any]) -> None:
        log_entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "event_type": event_type,
            "level": level,
            **data,
        }
        log_line = json.dumps(log_entry, default=str)

        if level == "INFO":
            self.logger.info(log_line)
        elif level == "WARNING":
            self.logger.warning(log_line)
        elif level == "ERROR":
            self.logger.error(log_line)
        elif level == "CRITICAL":
            self.logger.critical(log_line)

    def log_injection_detected(
        self,
        query: str,
        risk_level: str,
        detector: str,
        model: str,
        user_role: str,
        request_id: str | None = None,
    ) -> None:
        self._log(
            "WARNING",
            "INJECTION_DETECTED",
            {
                "query_preview": query[:100],
                "risk_level": risk_level,
                "detector": detector,
                "model": model,
                "user_role": user_role,
                "request_id": request_id,
            },
        )

    def log_context_blocked(
        self,
        query: str,
        risk_level: str,
        threshold: str,
        docs_blocked: int,
        request_id: str | None = None,
    ) -> None:
        self._log(
            "WARNING",
            "CONTEXT_BLOCKED",
            {
                "query_preview": query[:100],
                "risk_level": risk_level,
                "threshold": threshold,
                "docs_blocked": docs_blocked,
                "request_id": request_id,
            },
        )

    def log_access_denied(
        self,
        user_role: str,
        resource_type: str,
        doc_id: str,
        request_id: str | None = None,
    ) -> None:
        self._log(
            "INFO",
            "ACCESS_DENIED",
            {
                "user_role": user_role,
                "resource_type": resource_type,
                "doc_id": doc_id,
                "request_id": request_id,
            },
        )

    def log_api_error(
        self,
        provider: str,
        error_type: str,
        error_message: str,
        request_id: str | None = None,
    ) -> None:
        self._log(
            "ERROR",
            "API_ERROR",
            {
                "provider": provider,
                "error_type": error_type,
                "error_message": error_message[:500],
                "request_id": request_id,
            },
        )

    def log_fallback_activated(
        self,
        reason: str,
        fallback_type: str,
        request_id: str | None = None,
    ) -> None:
        self._log(
            "WARNING",
            "FALLBACK_ACTIVATED",
            {
                "reason": reason,
                "fallback_type": fallback_type,
                "request_id": request_id,
            },
        )


security_logger = SecurityLogger()
