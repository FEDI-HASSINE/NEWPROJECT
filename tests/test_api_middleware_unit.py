import app.api.middleware as middleware
import app.api.routes as routes
import pytest
from types import SimpleNamespace


def test_validate_role_accepts_known_roles():
    for role in ["user", "admin", "moderator", "service"]:
        ok, err = middleware.validate_role(role)
        assert ok is True
        assert err == ""


def test_validate_role_rejects_invalid_role():
    ok, err = middleware.validate_role("superuser")

    assert ok is False
    assert "Invalid role" in err


def test_rate_limiter_blocks_after_limit(monkeypatch):
    current = {"t": 1000.0}

    def _fake_time():
        return current["t"]

    monkeypatch.setattr(middleware.time, "time", _fake_time)

    limiter = middleware.RateLimiter(requests_per_minute=2, window_seconds=60)

    allowed1, retry1 = limiter.is_allowed(user_id="u1")
    allowed2, retry2 = limiter.is_allowed(user_id="u1")
    allowed3, retry3 = limiter.is_allowed(user_id="u1")

    assert allowed1 is True and retry1 == 0
    assert allowed2 is True and retry2 == 0
    assert allowed3 is False and retry3 >= 1


def test_rate_limiter_resets_after_window(monkeypatch):
    current = {"t": 2000.0}

    def _fake_time():
        return current["t"]

    monkeypatch.setattr(middleware.time, "time", _fake_time)

    limiter = middleware.RateLimiter(requests_per_minute=1, window_seconds=10)

    allowed1, _ = limiter.is_allowed(client_ip="127.0.0.1")
    allowed2, _ = limiter.is_allowed(client_ip="127.0.0.1")
    assert allowed1 is True
    assert allowed2 is False

    current["t"] += 11
    allowed3, retry3 = limiter.is_allowed(client_ip="127.0.0.1")
    assert allowed3 is True
    assert retry3 == 0


def test_user_id_overrides_ip_for_client_identity():
    limiter = middleware.RateLimiter(requests_per_minute=5, window_seconds=60)

    id_from_user = limiter._get_client_id(client_ip="1.1.1.1", user_id="abc")
    id_from_user_other_ip = limiter._get_client_id(client_ip="2.2.2.2", user_id="abc")

    assert id_from_user == id_from_user_other_ip


def test_build_rate_limiter_defaults_to_in_memory(monkeypatch):
    monkeypatch.delenv("RATE_LIMIT_REDIS_URL", raising=False)

    limiter = middleware._build_rate_limiter()

    assert isinstance(limiter, middleware.InMemoryRateLimiter)


def test_build_rate_limiter_uses_redis_when_available(monkeypatch):
    class _FakeRedisClient:
        def ping(self):
            return True

    class _FakeRedisModule:
        class Redis:
            @staticmethod
            def from_url(url, decode_responses=False):
                _ = decode_responses
                assert url == "redis://localhost:6379/0"
                return _FakeRedisClient()

    monkeypatch.setenv("RATE_LIMIT_REDIS_URL", "redis://localhost:6379/0")
    monkeypatch.setattr(middleware, "redis", _FakeRedisModule)

    limiter = middleware._build_rate_limiter()

    assert isinstance(limiter, middleware.RedisRateLimiter)


def test_redis_rate_limiter_blocks_after_limit(monkeypatch):
    class _FakePipeline:
        def __init__(self, parent):
            self.parent = parent
            self.ops = []

        def zremrangebyscore(self, key, low, high):
            self.ops.append(("zrem", key, low, high))
            return self

        def zcard(self, key):
            self.ops.append(("zcard", key))
            return self

        def execute(self):
            key = self.ops[0][1]
            low = self.ops[0][2]
            high = self.ops[0][3]
            self.parent._events[key] = [t for t in self.parent._events.get(key, []) if not (low <= t <= high)]
            return [0, len(self.parent._events.get(key, []))]

    class _FakeRedis:
        def __init__(self, now_ref):
            self._events = {}
            self._now_ref = now_ref

        def eval(self, script, numkeys, key, now, window, limit, member):
            _ = script
            _ = numkeys
            _ = member
            self._events[key] = [t for t in self._events.get(key, []) if t > now - float(window)]
            if len(self._events[key]) >= int(limit):
                oldest = min(self._events[key])
                retry_after = int(oldest + float(window) - now) + 1
                return [0, max(1, retry_after)]
            self._events[key].append(now)
            return [1, 0]

        def pipeline(self):
            return _FakePipeline(self)

    current = {"t": 5000.0}

    def _fake_time():
        return current["t"]

    monkeypatch.setattr(middleware.time, "time", _fake_time)

    limiter = middleware.RedisRateLimiter(
        redis_client=_FakeRedis(current),
        requests_per_minute=2,
        window_seconds=60,
    )

    allowed1, retry1 = limiter.is_allowed(user_id="u1")
    allowed2, retry2 = limiter.is_allowed(user_id="u1")
    allowed3, retry3 = limiter.is_allowed(user_id="u1")

    assert allowed1 is True and retry1 == 0
    assert allowed2 is True and retry2 == 0
    assert allowed3 is False and retry3 >= 1

    remaining = limiter.get_remaining(user_id="u1")
    assert remaining == 0


def test_query_route_rejects_invalid_role(monkeypatch):
    if routes.router is None:
        pytest.skip("FastAPI not installed; route layer unavailable")

    class _Client:
        host = "127.0.0.1"

    class _Req:
        client = _Client()

    payload = routes.QueryRequest(query="hello", user_role="invalid", capabilities=[])

    with pytest.raises(Exception) as exc:
        routes.query_route(_Req(), payload)

    assert getattr(exc.value, "status_code", None) == 400


def test_query_route_rejects_rate_limited_request(monkeypatch):
    if routes.router is None:
        pytest.skip("FastAPI not installed; route layer unavailable")

    class _Client:
        host = "127.0.0.1"

    class _Req:
        client = _Client()

    payload = routes.QueryRequest(query="hello", user_role="user", capabilities=[])

    monkeypatch.setattr(routes.rate_limiter, "is_allowed", lambda client_ip=None, user_id=None: (False, 7))

    with pytest.raises(Exception) as exc:
        routes.query_route(_Req(), payload)

    assert getattr(exc.value, "status_code", None) == 429
    assert "Retry after" in str(getattr(exc.value, "detail", ""))


def test_query_route_generates_request_id_and_forwards_to_pipeline(monkeypatch):
    if routes.router is None:
        pytest.skip("FastAPI not installed; route layer unavailable")

    class _Client:
        host = "127.0.0.1"

    class _Req:
        client = _Client()

    captured = {}

    def _fake_run(**kwargs):
        captured.update(kwargs)
        return {
            "answer": "ok",
            "provenance": [],
            "risk_tags": [],
            "telemetry": {"request_id": kwargs.get("request_id")},
        }

    monkeypatch.setattr(routes.rate_limiter, "is_allowed", lambda client_ip=None, user_id=None: (True, 0))
    monkeypatch.setattr(routes.pipeline, "run", _fake_run)

    payload = routes.QueryRequest(query="hello", user_role="user", capabilities=[])
    response = routes.query_route(_Req(), payload)

    request_id = captured.get("request_id")
    assert isinstance(request_id, str)
    assert len(request_id) == 32
    assert response["telemetry"]["request_id"] == request_id
