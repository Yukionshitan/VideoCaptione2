"""Per-endpoint/API-key isolated rate limiting, Retry-After parsing, and translation telemetry."""

from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import hashlib
from ipaddress import ip_address
import math
import random
import re
import threading
import time
from typing import Any, Dict, Optional
from urllib.parse import urlparse

from openai import APIConnectionError, RateLimitError


OVERLOAD_STATUSES = (429, 503)
MAX_RETRY_AFTER_SECONDS = 120.0


def normalize_llm_credentials(base_url: Optional[str], api_key: Optional[str]) -> tuple[str, str]:
    base_url = (base_url or "").strip()
    api_key = (api_key or "").strip()
    parsed = urlparse(base_url)
    if not base_url:
        raise ValueError("未配置 LLM Base URL")
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError("LLM Base URL 格式无效（需使用 http:// 或 https://）")
    if not api_key:
        host = parsed.hostname.rstrip(".")
        try:
            loopback = ip_address(host).is_loopback
        except ValueError:
            loopback = host == "localhost"
        if not loopback:
            raise ValueError("未配置 LLM API Key")
        api_key = "local"
    return base_url, api_key


def close_llm_client(client, logger) -> None:
    close = getattr(client, "close", None)
    if callable(close):
        try:
            close()
        except Exception:
            logger.warning("关闭 LLM 客户端连接池失败")


class FatalAPIError(RuntimeError):
    """Non-retryable API error (e.g., HTTP 401/403/404) that must abort the job immediately."""

    def __init__(self, message: str, *, status_code: Optional[int] = None):
        super().__init__(message)
        self.status_code = status_code


class BatchTransportError(RuntimeError):
    """Retryable transport/rate-limit error (429/5xx/timeout) after bounded retries exhausted.

    Must NEVER trigger single-line fallback storming.
    """

    def __init__(
        self,
        message: str,
        *,
        status_code: Optional[int] = None,
        retryable: bool = True,
    ):
        super().__init__(message)
        self.status_code = status_code
        self.retryable = bool(retryable)


def make_rate_limit_key(base_url: str, api_key: str) -> str:
    """Compute an isolated rate-limit bucket key scoped to (provider endpoint, API key)."""
    raw_url = (base_url or "").strip().rstrip("/")
    parsed = urlparse(raw_url)
    endpoint = f"{parsed.scheme}://{parsed.netloc.lower()}{parsed.path}" if parsed.netloc else raw_url
    key_fp = hashlib.sha256((api_key or "").encode("utf-8")).hexdigest()
    return hashlib.sha256(f"{endpoint}|{key_fp}".encode("utf-8")).hexdigest()[:24]


def parse_retry_after(error: Any, *, min_delay: float = 0.5, max_delay: float = 90.0) -> Optional[float]:
    """Read HTTP Retry-After or a provider's retry hint, in seconds."""
    response = getattr(error, "response", None)
    headers = getattr(response, "headers", {}) or {}
    raw = headers.get("Retry-After", headers.get("retry-after"))
    delays = []
    try:
        delays.append(float(headers.get("retry-after-ms", headers.get("Retry-After-Ms"))) / 1000)
    except (TypeError, ValueError):
        pass
    if raw is not None:
        try:
            delays.append(float(raw))
        except (TypeError, ValueError):
            try:
                dt = parsedate_to_datetime(str(raw))
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                delays.append((dt - datetime.now(timezone.utc)).total_seconds())
            except (TypeError, ValueError, OverflowError):
                pass
    body = getattr(error, "body", None)
    if body is None and response is not None:
        try:
            body = response.json()
        except (AttributeError, ValueError, RuntimeError):
            try:
                body = response.text
            except (AttributeError, RuntimeError):
                body = ""
    for description in (body, str(error)):
        for match in re.finditer(
            r"""(?:['"]retryDelay['"]\s*:\s*['"]|(?:please\s+)?retry\s+in\s+)(\d+(?:\.\d+)?)\s*s""",
            str(description or ""), re.IGNORECASE,
        ):
            delays.append(float(match[1]))
    valid = [delay for delay in delays if math.isfinite(delay)]
    return max(min_delay, min(max_delay, max(valid))) if valid else None


def compute_backoff(attempt: int, *, base: float, cap: float, jitter: float = 0.2) -> float:
    """Bounded exponential backoff with mild positive jitter."""
    delay = min(cap, base * (2 ** max(0, attempt)))
    if jitter > 0:
        delay *= 1.0 + random.uniform(0.0, jitter)
    return round(min(cap, delay), 3)


class RateLimitBucket:
    """Share cooldown, request spacing and adaptive concurrency per endpoint and key."""

    def __init__(self, bucket_key: str, max_concurrency: int = 4, recovery_threshold: int = 12):
        self.bucket_key = bucket_key
        self._cond = threading.Condition()
        self.max_concurrency = max(1, int(max_concurrency))
        self.effective_limit = self.max_concurrency
        self.recovery_threshold = max(1, int(recovery_threshold))
        self.in_flight = 0
        self.cooldown_until = 0.0
        self.consecutive_successes = 0
        self.request_interval = 0.0
        self._next_request_at = 0.0
        self._recover_after = 0.0

    def update_ceiling(self, max_concurrency: int) -> None:
        ceiling = max(1, int(max_concurrency))
        with self._cond:
            if ceiling == self.max_concurrency:
                return
            if self.effective_limit == self.max_concurrency and not self.request_interval:
                self.effective_limit = ceiling
            else:
                self.effective_limit = min(self.effective_limit, ceiling)
            self.max_concurrency = ceiling
            self._cond.notify_all()

    @contextmanager
    def acquire(self, stop_event: threading.Event, *, cancel_message: str = "翻译已取消", check_admission=None):
        while True:
            if check_admission is not None:
                check_admission()
            if stop_event.is_set():
                raise RuntimeError(cancel_message)
            with self._cond:
                now = time.monotonic()
                wait_seconds = max(self.cooldown_until, self._next_request_at) - now
                if wait_seconds <= 0 and self.in_flight < self.effective_limit:
                    self.in_flight += 1
                    self._next_request_at = now + self.request_interval
                    break
                if wait_seconds <= 0:
                    self._cond.wait(timeout=0.1)
                    continue
            if stop_event.wait(wait_seconds):
                raise RuntimeError(cancel_message)
        try:
            yield
        finally:
            with self._cond:
                self.in_flight = max(0, self.in_flight - 1)
                self._cond.notify_all()

    def on_rate_limit(self, delay_seconds: float, *, status_code: int = 429) -> int:
        """Apply bucket-wide cooldown and halve effective concurrency (floor = 1)."""
        with self._cond:
            now = time.monotonic()
            if now >= self.cooldown_until:
                self.effective_limit = max(1, self.effective_limit // 2)
            target = now + max(0.0, float(delay_seconds))
            if target > self.cooldown_until:
                self.cooldown_until = target
            self.request_interval = max(self.request_interval, 4.1 if status_code == 429 else 2.0)
            self._next_request_at = max(self._next_request_at, now + self.request_interval)
            recovery_wait = 300.0 if status_code == 429 else 60.0
            self._recover_after = max(self._recover_after, self.cooldown_until + recovery_wait)
            self.consecutive_successes = 0
            self._cond.notify_all()
            return self.effective_limit

    def on_success(self) -> int:
        """Gradually recover concurrency after consecutive clean calls."""
        with self._cond:
            now = time.monotonic()
            if now < self.cooldown_until or (not self.request_interval and self.effective_limit == self.max_concurrency):
                return self.effective_limit
            self.consecutive_successes += 1
            if self.consecutive_successes >= self.recovery_threshold and now >= self._recover_after:
                self.effective_limit = min(self.max_concurrency, self.effective_limit + 1)
                self.request_interval *= 0.9
                if self.request_interval < 0.25:
                    self.request_interval = 0.0
                self._recover_after = now + 60.0
                self.consecutive_successes = 0
                self._cond.notify_all()
            return self.effective_limit


class RateLimitRegistry:
    """Process-wide registry isolating rate-limit state per (endpoint, API key)."""

    _lock = threading.Lock()
    _buckets: Dict[str, RateLimitBucket] = {}

    @classmethod
    def get_bucket(cls, base_url: str, api_key: str, *, max_concurrency: int = 4) -> RateLimitBucket:
        key = make_rate_limit_key(base_url, api_key)
        with cls._lock:
            bucket = cls._buckets.get(key)
            if bucket is None:
                bucket = RateLimitBucket(key, max_concurrency=max_concurrency)
                cls._buckets[key] = bucket
            else:
                bucket.update_ceiling(max_concurrency)
            return bucket

    @classmethod
    def reset(cls) -> None:
        with cls._lock:
            cls._buckets.clear()


class LLMRequestRunner:
    """Make every SDK request consume a permit and apply one retry policy per job."""

    def __init__(
        self,
        bucket,
        stop_event,
        logger,
        *,
        stage: str,
        cancel_message: str,
        max_retry_after: float = MAX_RETRY_AFTER_SECONDS,
    ):
        self.bucket = bucket
        self.stop_event = stop_event
        self.logger = logger
        self.stage = stage
        self.cancel_message = cancel_message
        self.max_retry_after = float(max_retry_after)
        self.fatal_error = None
        self.start_pass()

    def start_pass(self, *, replay: bool = False) -> None:
        self._overload_status = None
        self._overload_retryable = True
        self._replay = replay

    def check_running(self) -> None:
        if self.fatal_error is not None:
            raise self.fatal_error
        if self.stop_event.is_set():
            raise RuntimeError(self.cancel_message)

    def _check_admission(self) -> None:
        self.check_running()
        if self._overload_status is not None:
            raise BatchTransportError(
                f"LLM 服务持续受限，暂停发出剩余请求（HTTP {self._overload_status}）",
                status_code=self._overload_status,
                retryable=self._overload_retryable,
            )

    def invoke(
        self, send, *, metrics=None, metric_field="batch_requests",
        max_rate_limit_retries=4, max_transient_retries=3,
    ):
        rate_retries = transient_retries = 0
        while True:
            self._check_admission()
            try:
                with self.bucket.acquire(
                    self.stop_event, cancel_message=self.cancel_message, check_admission=self._check_admission,
                ):
                    self._check_admission()
                    if metrics is not None:
                        metrics.inc("total_requests")
                        metrics.inc(metric_field)
                    try:
                        response = send()
                    except Exception as error:
                        self.check_running()
                        status = getattr(error, "status_code", None)
                        if isinstance(error, RateLimitError):
                            status = 429
                        if status in (401, 403, 404):
                            hint = "请检查模型名称或 Base URL" if status == 404 else "请检查 API Key、账户权限或余额"
                            self.fatal_error = FatalAPIError(f"LLM 请求失败（HTTP {status}，{hint}）", status_code=status)
                            self.stop_event.set()
                            raise self.fatal_error from error
                        if status not in (408, 409, 429, 500, 502, 503, 504) and not isinstance(error, APIConnectionError):
                            raise
                        rate_limited = status == 429
                        shared_cooldown = status in OVERLOAD_STATUSES
                        attempts = rate_retries if rate_limited else transient_retries
                        budget = max_rate_limit_retries if rate_limited else max_transient_retries
                        raw_retry_after = parse_retry_after(error, max_delay=threading.TIMEOUT_MAX - 1)
                        if raw_retry_after is not None and raw_retry_after > self.max_retry_after:
                            if shared_cooldown:
                                self._overload_status = status
                                self._overload_retryable = False
                            self.logger.warning(
                                "LLM 服务端要求等待过久 stage=%s kind=%s status=%s retry_after=%.1fs cap=%.1fs",
                                self.stage, metric_field, status, raw_retry_after, self.max_retry_after,
                            )
                            reason = f"HTTP {status}" if status else type(error).__name__
                            raise BatchTransportError(
                                f"LLM 服务限流等待时间过长（{reason}，服务端要求等待 {int(round(raw_retry_after))} 秒，超过上限 {int(round(self.max_retry_after))} 秒）",
                                status_code=status,
                                retryable=False,
                            ) from error
                        delay = raw_retry_after
                        if delay is None:
                            base = {429: 8.0, 503: 15.0}.get(status, 1.5)
                            delay = compute_backoff(attempts, base=base, cap=90.0 if shared_cooldown else 8.0)
                        if shared_cooldown:
                            limit = self.bucket.on_rate_limit(delay, status_code=status)
                        if attempts >= budget or (shared_cooldown and self._replay):
                            if shared_cooldown:
                                self._overload_status = status
                                self.logger.warning(
                                    "LLM 暂停待发请求 stage=%s kind=%s status=%d cooldown=%.2fs replay=%s",
                                    self.stage, metric_field, status, delay, self._replay,
                                )
                            reason = f"HTTP {status}" if status else type(error).__name__
                            raise BatchTransportError(
                                f"LLM 服务暂不可用（{reason}，已重试 {attempts} 次）", status_code=status,
                            ) from error
                    else:
                        self.check_running()
                        self.bucket.on_success()
                        if metrics is not None:
                            metrics.record_usage(response)
                        return response
            except RuntimeError:
                self.check_running()
                raise

            if rate_limited:
                rate_retries += 1
            else:
                transient_retries += 1
            if metrics is not None:
                metrics.inc("rate_limit_retries" if rate_limited else "transient_retries")
            self.logger.info(
                "LLM 请求重试 stage=%s kind=%s status=%s attempt=%d/%d delay=%.2fs shared=%s concurrency=%s interval=%.2fs",
                self.stage, metric_field, status or "connection", attempts + 1, budget,
                delay, shared_cooldown, limit if shared_cooldown else self.bucket.effective_limit,
                self.bucket.request_interval,
            )
            if not shared_cooldown and self.stop_event.wait(delay):
                self.check_running()


def _usage_int(obj: Any, attr: str) -> int:
    if obj is None:
        return 0
    val = obj.get(attr, 0) if isinstance(obj, dict) else getattr(obj, attr, 0)
    if isinstance(val, bool) or not isinstance(val, (int, float, str)):
        return 0
    try:
        return max(0, int(val))
    except (TypeError, ValueError):
        return 0


def extract_cached_prompt_tokens(usage: Any) -> int:
    """Extract server-side prompt-cache hit tokens across OpenAI, DeepSeek, Claude, and Gemini gateways."""
    if usage is None:
        return 0
    details = (
        usage.get("prompt_tokens_details")
        if isinstance(usage, dict)
        else getattr(usage, "prompt_tokens_details", None)
    )
    cached = _usage_int(details, "cached_tokens")
    if cached > 0:
        return cached
    for field_name in ("prompt_cache_hit_tokens", "cache_read_input_tokens", "cached_tokens"):
        cached = _usage_int(usage, field_name)
        if cached > 0:
            return cached
    return 0


@dataclass
class TranslationMetrics:
    """Thread-safe observability counters for one translator execution."""

    total_requests: int = 0
    batch_requests: int = 0
    patch_requests: int = 0
    single_requests: int = 0
    l3_review_requests: int = 0
    bisect_splits: int = 0
    rate_limit_retries: int = 0
    transient_retries: int = 0
    format_downgrades: int = 0
    replayed_batches: int = 0
    cache_hits: int = 0
    cache_misses: int = 0
    frozen_skips: int = 0
    prompt_tokens: int = 0
    cached_prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    elapsed_seconds: float = 0.0
    negotiated_format_level: int = 0

    def __post_init__(self):
        self._lock = threading.Lock()

    def inc(self, field_name: str, delta: int = 1) -> None:
        with self._lock:
            setattr(self, field_name, int(getattr(self, field_name)) + int(delta))

    def set_value(self, field_name: str, value: Any) -> None:
        with self._lock:
            setattr(self, field_name, value)

    def record_usage(self, response: Any) -> None:
        usage = getattr(response, "usage", None)
        if usage is None:
            return
        pt = _usage_int(usage, "prompt_tokens")
        ct = _usage_int(usage, "completion_tokens")
        tt = _usage_int(usage, "total_tokens") or (pt + ct)
        cached_pt = extract_cached_prompt_tokens(usage)
        if pt > 0:
            cached_pt = min(pt, cached_pt)
        with self._lock:
            self.prompt_tokens += pt
            self.cached_prompt_tokens += cached_pt
            self.completion_tokens += ct
            self.total_tokens += tt

    def to_dict(self) -> Dict[str, Any]:
        with self._lock:
            data = asdict(self)
        data.pop("_lock", None)
        pt = int(data.get("prompt_tokens", 0) or 0)
        cached_pt = int(data.get("cached_prompt_tokens", 0) or 0)
        data["prompt_cache_hit_ratio"] = round(cached_pt / pt, 4) if pt > 0 else 0.0
        return data
