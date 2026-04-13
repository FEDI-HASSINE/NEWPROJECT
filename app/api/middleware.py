import base64
import hashlib
import hmac
import json
import logging
import os
import time
import uuid
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Dict, Optional

try:
    import redis
except ImportError:  # pragma: no cover - optional dependency
    redis = None


VALID_ROLES = {"user", "admin", "moderator", "service"}
AUTH_TOKEN_SECRET_ENV = "AUTH_TOKEN_SECRET"

logger = logging.getLogger("retrieval-firewall-rate-limit")


@dataclass(frozen=True)
class VerifiedIdentity:
    sub: str
    role: str
    capabilities: list[str]
    exp: int


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode("ascii").rstrip("=")


def _b64url_decode(data: str) -> bytes:
    padded = data + "=" * ((4 - len(data) % 4) % 4)
    try:
        return base64.urlsafe_b64decode(padded.encode("ascii"))
    except (ValueError, base64.binascii.Error) as exc:
        raise ValueError("Token payload is not valid base64url") from exc


def _sign_payload(payload_bytes: bytes, secret: str) -> str:
    return hmac.new(secret.encode("utf-8"), payload_bytes, hashlib.sha256).hexdigest()


def create_signed_identity_token(
    sub: str,
    role: str = "user",
    capabilities: list[str] | None = None,
    expires_in_seconds: int = 3600,
    secret: str | None = None,
) -> str:
    """Create a signed Bearer token for API identity (used by tests and tooling)."""

    effective_secret = secret if secret is not None else os.getenv(AUTH_TOKEN_SECRET_ENV, "")
    if not effective_secret:
        raise ValueError(f"{AUTH_TOKEN_SECRET_ENV} is not configured")

    now = int(time.time())
    payload = {
        "sub": str(sub),
        "role": str(role),
        "capabilities": [str(x) for x in (capabilities or [])],
        "exp": now + max(1, int(expires_in_seconds)),
    }

    payload_bytes = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    signature = _sign_payload(payload_bytes, effective_secret)
    return f"{_b64url_encode(payload_bytes)}.{signature}"


def extract_bearer_token(authorization_header: str | None) -> tuple[str | None, str]:
    if not authorization_header:
        return None, "Missing Authorization header"

    parts = authorization_header.strip().split(" ", 1)
    if len(parts) != 2 or parts[0].lower() != "bearer" or not parts[1].strip():
        return None, "Invalid Authorization header format. Expected: Bearer <token>"

    return parts[1].strip(), ""


def verify_identity_token(token: str, secret: str | None = None) -> tuple[VerifiedIdentity | None, str]:
    effective_secret = secret if secret is not None else os.getenv(AUTH_TOKEN_SECRET_ENV, "")
    if not effective_secret:
        return None, f"Server auth secret is not configured ({AUTH_TOKEN_SECRET_ENV})"

    try:
        payload_part, signature_part = token.split(".", 1)
    except ValueError:
        return None, "Invalid token format"

    try:
        payload_bytes = _b64url_decode(payload_part)
    except ValueError as exc:
        return None, str(exc)

    expected_signature = _sign_payload(payload_bytes, effective_secret)
    if not hmac.compare_digest(signature_part, expected_signature):
        return None, "Invalid token signature"

    try:
        payload = json.loads(payload_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None, "Invalid token payload"

    sub = str(payload.get("sub", "")).strip()
    role = str(payload.get("role", "")).strip()
    capabilities_raw = payload.get("capabilities", [])
    exp_raw = payload.get("exp", 0)

    if not sub:
        return None, "Token is missing subject"

    role_valid, role_error = validate_role(role)
    if not role_valid:
        return None, role_error

    if not isinstance(capabilities_raw, list):
        return None, "Token capabilities must be a list"
    capabilities = [str(x) for x in capabilities_raw]

    try:
        exp = int(exp_raw)
    except (TypeError, ValueError):
        return None, "Token expiration is invalid"

    now = int(time.time())
    if now >= exp:
        return None, "Token has expired"

    return VerifiedIdentity(sub=sub, role=role, capabilities=capabilities, exp=exp), ""


def authenticate_request_identity(authorization_header: str | None) -> tuple[VerifiedIdentity | None, str]:
    token, token_error = extract_bearer_token(authorization_header)
    if token is None:
        return None, token_error
    return verify_identity_token(token)


def fingerprint_api_key(api_key: str | None) -> str:
    """Return a stable non-reversible fingerprint for API key based throttling."""
    if not api_key:
        return "no-key"
    return hashlib.sha256(api_key.encode("utf-8")).hexdigest()[:16]


def build_rate_limit_key(subject: str, client_ip: str | None, api_key: str | None) -> str:
    """Build non-falsifiable identity key: signed subject + ip + API key fingerprint."""
    normalized_subject = (subject or "anonymous-sub").strip() or "anonymous-sub"
    normalized_ip = (client_ip or "unknown-ip").strip() or "unknown-ip"
    api_fingerprint = fingerprint_api_key(api_key)
    return f"sub:{normalized_subject}|ip:{normalized_ip}|key:{api_fingerprint}"


class _RateLimiterBase:
    def is_allowed(self, client_ip: Optional[str] = None, user_id: Optional[str] = None) -> tuple[bool, int]:
        raise NotImplementedError

    def get_remaining(self, client_ip: Optional[str] = None, user_id: Optional[str] = None) -> int:
        raise NotImplementedError


class InMemoryRateLimiter(_RateLimiterBase):
    """In-memory fixed-window limiter used as fallback or local mode."""

    def __init__(
        self,
        requests_per_minute: int = 60,
        window_seconds: int = 60,
    ):
        self.requests_per_minute = requests_per_minute
        self.window_seconds = window_seconds
        self._requests: Dict[str, list[float]] = defaultdict(list)

    def _get_client_id(self, client_ip: Optional[str], user_id: Optional[str]) -> str:
        identifier = user_id or client_ip or "anonymous"
        return hashlib.sha256(identifier.encode("utf-8")).hexdigest()[:16]

    def is_allowed(self, client_ip: Optional[str] = None, user_id: Optional[str] = None) -> tuple[bool, int]:
        """Return (allowed, retry_after_seconds)."""
        client_id = self._get_client_id(client_ip, user_id)
        now = time.time()

        cutoff = now - self.window_seconds
        self._requests[client_id] = [t for t in self._requests[client_id] if t > cutoff]

        if len(self._requests[client_id]) >= self.requests_per_minute:
            oldest = min(self._requests[client_id])
            retry_after = int(oldest + self.window_seconds - now) + 1
            return False, max(1, retry_after)

        self._requests[client_id].append(now)
        return True, 0

    def get_remaining(self, client_ip: Optional[str] = None, user_id: Optional[str] = None) -> int:
        client_id = self._get_client_id(client_ip, user_id)
        now = time.time()
        cutoff = now - self.window_seconds

        active = len([t for t in self._requests[client_id] if t > cutoff])
        return max(0, self.requests_per_minute - active)


class RedisRateLimiter(_RateLimiterBase):
    """Redis sliding-window limiter compatible with multi-process and multi-pod deployments."""

    # Return tuple: [allowed(0|1), retry_after_seconds]
    _ALLOW_SCRIPT = """
local key = KEYS[1]
local now = tonumber(ARGV[1])
local window = tonumber(ARGV[2])
local limit = tonumber(ARGV[3])
local member = ARGV[4]

redis.call('ZREMRANGEBYSCORE', key, 0, now - window)
local count = redis.call('ZCARD', key)

if count >= limit then
  local oldest = redis.call('ZRANGE', key, 0, 0, 'WITHSCORES')
  local retry_after = 1
  if oldest[2] then
    retry_after = math.floor((tonumber(oldest[2]) + window - now) + 1)
    if retry_after < 1 then
      retry_after = 1
    end
  end
  redis.call('EXPIRE', key, math.ceil(window))
  return {0, retry_after}
end

redis.call('ZADD', key, now, member)
redis.call('EXPIRE', key, math.ceil(window))
return {1, 0}
"""

    def __init__(
        self,
        redis_client: Any,
        requests_per_minute: int = 60,
        window_seconds: int = 60,
        key_prefix: str = "rf:rate_limit",
    ):
        self.redis_client = redis_client
        self.requests_per_minute = requests_per_minute
        self.window_seconds = window_seconds
        self.key_prefix = key_prefix

    def _get_client_id(self, client_ip: Optional[str], user_id: Optional[str]) -> str:
        identifier = user_id or client_ip or "anonymous"
        return hashlib.sha256(identifier.encode("utf-8")).hexdigest()[:16]

    def _key(self, client_ip: Optional[str], user_id: Optional[str]) -> str:
        return f"{self.key_prefix}:{self._get_client_id(client_ip, user_id)}"

    def is_allowed(self, client_ip: Optional[str] = None, user_id: Optional[str] = None) -> tuple[bool, int]:
        key = self._key(client_ip, user_id)
        now = time.time()
        member = f"{now:.6f}:{uuid.uuid4().hex}"

        result = self.redis_client.eval(
            self._ALLOW_SCRIPT,
            1,
            key,
            now,
            float(self.window_seconds),
            int(self.requests_per_minute),
            member,
        )

        allowed = bool(int(result[0]))
        retry_after = int(result[1])
        return allowed, retry_after

    def get_remaining(self, client_ip: Optional[str] = None, user_id: Optional[str] = None) -> int:
        key = self._key(client_ip, user_id)
        now = time.time()
        cutoff = now - self.window_seconds

        pipe = self.redis_client.pipeline()
        pipe.zremrangebyscore(key, 0, cutoff)
        pipe.zcard(key)
        _, active = pipe.execute()
        return max(0, self.requests_per_minute - int(active))


# Backward-compatible alias used by tests/imports.
RateLimiter = InMemoryRateLimiter


def _build_rate_limiter() -> _RateLimiterBase:
    requests_per_minute = int(os.getenv("RATE_LIMIT_REQUESTS_PER_MINUTE", "60"))
    window_seconds = int(os.getenv("RATE_LIMIT_WINDOW_SECONDS", "60"))

    redis_url = os.getenv("RATE_LIMIT_REDIS_URL", "").strip()
    if not redis_url:
        return InMemoryRateLimiter(
            requests_per_minute=requests_per_minute,
            window_seconds=window_seconds,
        )

    if redis is None:
        logger.warning("RATE_LIMIT_REDIS_URL is set but redis package is not installed. Falling back to in-memory limiter.")
        return InMemoryRateLimiter(
            requests_per_minute=requests_per_minute,
            window_seconds=window_seconds,
        )

    redis_prefix = os.getenv("RATE_LIMIT_REDIS_PREFIX", "rf:rate_limit")
    try:
        redis_client = redis.Redis.from_url(redis_url, decode_responses=False)
        redis_client.ping()
        logger.info("Redis-backed rate limiter enabled.")
        return RedisRateLimiter(
            redis_client=redis_client,
            requests_per_minute=requests_per_minute,
            window_seconds=window_seconds,
            key_prefix=redis_prefix,
        )
    except Exception as exc:  # pragma: no cover - environment-dependent
        logger.warning("Failed to initialize Redis rate limiter (%s). Falling back to in-memory limiter.", exc)
        return InMemoryRateLimiter(
            requests_per_minute=requests_per_minute,
            window_seconds=window_seconds,
        )


rate_limiter = _build_rate_limiter()


def validate_role(user_role: str) -> tuple[bool, str]:
    if not user_role:
        return False, "user_role is required"

    if user_role not in VALID_ROLES:
        valid = ", ".join(sorted(VALID_ROLES))
        return False, f"Invalid role. Must be one of: {valid}"

    return True, ""
