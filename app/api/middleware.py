import hashlib
import logging
import os
import time
import uuid
from collections import defaultdict
from typing import Any, Dict, Optional

try:
    import redis
except ImportError:  # pragma: no cover - optional dependency
    redis = None


VALID_ROLES = {"user", "admin", "moderator", "service"}

logger = logging.getLogger("retrieval-firewall-rate-limit")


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
