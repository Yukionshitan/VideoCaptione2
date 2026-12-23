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

from openai import APIConnectionError, APITimeoutError, RateLimitError


OVERLOAD_STATUSES = (429, 503)
MAX_RETRY_AFTER_SECONDS = 120.0


def retry_time_hint(seconds: float) -> str:
    """Show the earliest local resume time without shortening the shared cooldown."""
    try:
        earliest = datetime.fromtimestamp(math.ceil(time.time() + seconds))
    except (ValueError, OSError, OverflowError):
        return ""
    return f"。最早可于本机时间 {earliest:%Y-%m-%d %H:%M:%S} 重试"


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
    """Non-retryable API error (e.g., HTTP 401/403/404 or global 400 precondition) that must abort the job immediately."""

    def __init__(self, message: str, *, status_code: Optional[int] = None):
        super().__init__(message)
        self.status_code = status_code


_FORMAT_DOWNGRADE_ERR_RE = re.compile(
    r"response[. ]?(?:format|schema)|json[. ]?(?:schema|object)|structured output|"
    r"anyOf|nullable|\bstrict\b|additionalProperties",
    re.I,
)
# Specific phrases name the actual failure. Bare gRPC status names (FAILED_PRECONDITION,
# PERMISSION_DENIED, UNAUTHENTICATED) are generic and only decide when nothing more
# specific is present, so "FAILED_PRECONDITION: too many tokens" stays a per-batch error.
_SPECIFIC_REGION_ERR_RE = re.compile(
    r"location is not supported|unsupported\s*(?:country|region|location)|"
    r"(?:region|country)\s*not\s*supported|"
    r"not available in your country|country,\s*region,\s*or\s*territory\s*not\s*supported",
    re.I,
)
_GENERIC_PRECONDITION_ERR_RE = re.compile(r"\bFAILED\sPRECONDITION\b", re.I)
_GLOBAL_REGION_ERR_RE = re.compile(
    rf"{_SPECIFIC_REGION_ERR_RE.pattern}|{_GENERIC_PRECONDITION_ERR_RE.pattern}",
    re.I,
)
_SPECIFIC_AUTH_ERR_RE = re.compile(
    r"api\s*key\s*(?:not\s*valid|invalid|expired|missing|revoked)|"
    r"invalid\s*api\s*key|incorrect api key",
    re.I,
)
_GENERIC_AUTH_ERR_RE = re.compile(r"\bPERMISSION\sDENIED\b|\bUNAUTHENTICATED\b", re.I)
_GLOBAL_BILLING_ERR_RE = re.compile(
    r"billing\s*(?:(?:has not been |not\s*)enabled|disabled|inactive|required|account|hard limit)|"
    r"payment required|"
    r"account\s*(?:suspended|disabled|not\s*active|deactivated)|"
    r"insufficient\s*(?:quota|balance)",
    re.I,
)
_GLOBAL_MODEL_ERR_RE = re.compile(
    r"model\s*(?:not\s*found|is\s*not\s*supported|does not exist|has been deprecated)|"
    r"(?:invalid|unsupported) model\b",
    re.I,
)
_SINGLE_INPUT_400_RE = re.compile(
    r"context\s*(?:length|window)|maximum context|too many tokens|token limit|max tokens|"
    r"content\s*filter|safety|invalid\s*(?:message|prompt|input|argument)|malformed",
    re.I,
)


def classify_fatal_api_error(error: Any) -> Optional[FatalAPIError]:
    """Return a FatalAPIError for non-retryable global API failures, preserving format/single-input 400s."""
    if isinstance(error, FatalAPIError):
        return error
    status = getattr(error, "status_code", None)
    if isinstance(error, RateLimitError) or status is None:
        return None
    # The SDK may only expose the specific code in the response body.
    # Match it internally without copying provider details to user-facing errors.
    msg = f"{error} {getattr(error, 'body', '')}".replace("_", " ").replace("-", " ")
    if status == 401:
        return FatalAPIError("LLM 请求失败（HTTP 401，请检查 API Key、账户权限或余额）", status_code=401)
    if status == 402:
        return FatalAPIError("LLM 请求失败（HTTP 402，账户余额不足或计费未启用）", status_code=402)
    if status == 403:
        hint = (
            "当前地区或网络节点不支持此 API，请检查代理地区设置"
            if _GLOBAL_REGION_ERR_RE.search(msg)
            else "请检查 API Key、账户权限或余额"
        )
        return FatalAPIError(f"LLM 请求失败（HTTP 403，{hint}）", status_code=403)
    if status == 404:
        return FatalAPIError("LLM 请求失败（HTTP 404，请检查模型名称或 Base URL）", status_code=404)
    if status == 400:
        region_fatal = FatalAPIError(
            "LLM 请求失败（HTTP 400，当前地区不支持此 API 或前置条件未满足，请检查代理节点或计费设置）",
            status_code=400,
        )
        auth_fatal = FatalAPIError("LLM 请求失败（HTTP 400，API Key 无效或无权访问）", status_code=400)
        # 1. Specific global causes win over any per-request wording in the same message.
        if _SPECIFIC_AUTH_ERR_RE.search(msg):
            return auth_fatal
        if _SPECIFIC_REGION_ERR_RE.search(msg):
            return region_fatal
        if _GLOBAL_BILLING_ERR_RE.search(msg):
            return FatalAPIError("LLM 请求失败（HTTP 400，账户计费未启用或余额不足）", status_code=400)
        if _GLOBAL_MODEL_ERR_RE.search(msg):
            return FatalAPIError("LLM 请求失败（HTTP 400，模型不可用或名称错误）", status_code=400)
        # 2. Specific per-request causes (context length, content filter, malformed input).
        if _SINGLE_INPUT_400_RE.search(msg) or _FORMAT_DOWNGRADE_ERR_RE.search(msg):
            return None
        # 3. Bare status names carry no detail; treat them as global only when alone.
        if _GENERIC_PRECONDITION_ERR_RE.search(msg):
            return region_fatal
        if _GENERIC_AUTH_ERR_RE.search(msg):
            return auth_fatal
    return None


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


@dataclass(frozen=True)
class AcquirePermit:
    """Permit metadata bound to one `RateLimitBucket.acquire()` invocation."""

    is_probe: bool = False
    circuit_generation: int = 0


class RateLimitBucket:
    """Share cooldown, pacing, AIMD adaptive concurrency, and circuit-breaker probing per endpoint/key.

    Separates three concerns:
    1. Concurrency control (`effective_limit`, AIMD additive increase / multiplicative decrease,
       plus circuit-breaker single-probe admission after sustained overload).
    2. Request pacing & shared cooldown (`request_interval`, `_next_request_at`, `cooldown_until`,
       plus fail-fast server `blocked_until` for excessive `Retry-After` deadlines).
    3. Single-request transient retry (handled by `LLMRequestRunner` without global downgrade
       on an isolated HTTP 503 lacking explicit `Retry-After`).
    """

    def __init__(
        self,
        bucket_key: str,
        max_concurrency: int = 4,
        recovery_threshold: int = 12,
        *,
        overload_recovery_threshold: int = 5,
        circuit_breaker_threshold: int = 5,
        circuit_cooldown_seconds: float = 30.0,
    ):
        self.bucket_key = bucket_key
        self._cond = threading.Condition()
        self.max_concurrency = max(1, int(max_concurrency))
        self.effective_limit = self.max_concurrency
        self.recovery_threshold = max(1, int(recovery_threshold))
        self.overload_recovery_threshold = max(1, min(self.recovery_threshold, int(overload_recovery_threshold)))
        self.circuit_breaker_threshold = max(2, int(circuit_breaker_threshold))
        self.circuit_cooldown_seconds = max(5.0, float(circuit_cooldown_seconds))
        self.in_flight = 0
        self.cooldown_until = 0.0
        self.blocked_until = 0.0
        self.blocked_status: Optional[int] = None
        self.consecutive_successes = 0
        self.consecutive_503 = 0
        self.consecutive_overloads = 0
        self.request_interval = 0.0
        self._next_request_at = 0.0
        self._recover_after = 0.0
        self._halve_cooldown_until = 0.0
        self._pressure_mode: Optional[str] = None  # None | "overload" | "quota"
        self._circuit_state: str = "closed"        # "closed" | "open" | "half_open"
        self._circuit_generation: int = 0
        self._circuit_open_count: int = 0
        self._probe_in_flight: bool = False

    @property
    def circuit_state(self) -> str:
        with self._cond:
            return self._circuit_state

    def recovery_deadline(self) -> float:
        with self._cond:
            return max(self.cooldown_until, self.blocked_until)

    def blocked_remaining(self) -> tuple[float, Optional[int]]:
        with self._cond:
            remaining = self.blocked_until - time.monotonic()
            if remaining <= 0:
                self.blocked_until = 0.0
                self.blocked_status = None
                return 0.0, None
            return remaining, self.blocked_status

    def snapshot(self) -> Dict[str, Any]:
        with self._cond:
            now = time.monotonic()
            return {
                "bucket_key": self.bucket_key,
                "max_concurrency": self.max_concurrency,
                "effective_limit": self.effective_limit,
                "in_flight": self.in_flight,
                "request_interval": round(self.request_interval, 3),
                "cooldown_remaining": round(max(0.0, self.cooldown_until - now), 3),
                "blocked_remaining": round(max(0.0, self.blocked_until - now), 3),
                "consecutive_503": self.consecutive_503,
                "consecutive_overloads": self.consecutive_overloads,
                "consecutive_successes": self.consecutive_successes,
                "pressure_mode": self._pressure_mode,
                "circuit_state": self._circuit_state,
                "circuit_generation": self._circuit_generation,
            }

    def dispatch_limit(self) -> int:
        """Bound queued translation work. Actual API calls still require a permit."""
        with self._cond:
            return self.effective_limit if self._circuit_state == "closed" else 1

    def update_ceiling(self, max_concurrency: int) -> None:
        ceiling = max(1, int(max_concurrency))
        with self._cond:
            if ceiling == self.max_concurrency:
                return
            if (
                self._circuit_state == "closed"
                and self.effective_limit == self.max_concurrency
                and not self.request_interval
            ):
                self.effective_limit = ceiling
            else:
                self.effective_limit = min(self.effective_limit, ceiling)
            self.max_concurrency = ceiling
            self._cond.notify_all()

    @contextmanager
    def acquire(
        self,
        stop_event: threading.Event,
        *,
        cancel_message: str = "翻译已取消",
        check_admission=None,
        max_wait_seconds: Optional[float] = None,
        abort_event: Optional[threading.Event] = None,
    ):
        permit = AcquirePermit()
        while True:
            if check_admission is not None:
                check_admission()
            if stop_event.is_set():
                raise RuntimeError(cancel_message)
            with self._cond:
                now = time.monotonic()
                blocked_remaining = self.blocked_until - now
                if blocked_remaining > 0:
                    if max_wait_seconds is not None and blocked_remaining > max_wait_seconds:
                        status = self.blocked_status or 429
                        raise BatchTransportError(
                            f"LLM 服务限流等待时间过长（HTTP {status}，共享桶禁发剩余 {int(round(blocked_remaining))} 秒，超过上限 {int(round(max_wait_seconds))} 秒）" + retry_time_hint(blocked_remaining),
                            status_code=status,
                            retryable=False,
                        )
                elif self.blocked_until > 0:
                    self.blocked_until = 0.0
                    self.blocked_status = None

                wait_seconds = max(self.cooldown_until, self.blocked_until, self._next_request_at) - now
                other_in_flight = self.in_flight > 0
                if wait_seconds <= 0:
                    if self._circuit_state == "open":
                        self._circuit_state = "half_open"
                        self._probe_in_flight = False
                    if self._circuit_state == "half_open":
                        if not self._probe_in_flight and self.in_flight == 0:
                            self._probe_in_flight = True
                            self.in_flight += 1
                            self._next_request_at = now + self.request_interval
                            permit = AcquirePermit(
                                is_probe=True,
                                circuit_generation=self._circuit_generation,
                            )
                            break
                        self._cond.wait(timeout=0.1)
                        continue
                    if self.in_flight < self.effective_limit:
                        self.in_flight += 1
                        self._next_request_at = now + self.request_interval
                        permit = AcquirePermit(
                            is_probe=False,
                            circuit_generation=self._circuit_generation,
                        )
                        break
                    self._cond.wait(timeout=0.1)
                    continue
            if abort_event is not None and abort_event.is_set():
                if check_admission is not None:
                    check_admission()
                continue
            if abort_event is None or not other_in_flight:
                if stop_event.wait(wait_seconds):
                    if check_admission is not None:
                        check_admission()
                    raise RuntimeError(cancel_message)
            else:
                deadline = time.monotonic() + wait_seconds
                while True:
                    if abort_event.is_set():
                        if check_admission is not None:
                            check_admission()
                        break
                    rem = deadline - time.monotonic()
                    if rem <= 0:
                        break
                    if stop_event.wait(min(rem, 0.1)):
                        if check_admission is not None:
                            check_admission()
                        raise RuntimeError(cancel_message)
        try:
            yield permit
        finally:
            with self._cond:
                self.in_flight = max(0, self.in_flight - 1)
                if permit.is_probe and permit.circuit_generation == self._circuit_generation:
                    self._probe_in_flight = False
                self._cond.notify_all()

    def _set_pressure_locked(self, mode: str, now: float, *, recovery_wait: Optional[float] = None) -> None:
        if mode == "quota":
            self._pressure_mode = "quota"
        elif self._pressure_mode != "quota":
            self._pressure_mode = "overload"
        if recovery_wait is None:
            recovery_wait = 180.0 if self._pressure_mode == "quota" else 20.0
        self._recover_after = max(self._recover_after, max(now, self.cooldown_until) + recovery_wait)

    def _is_matching_probe_locked(self, permit: Optional[AcquirePermit]) -> bool:
        if self._circuit_state != "half_open":
            return False
        if permit is None:
            return True
        return permit.is_probe and permit.circuit_generation == self._circuit_generation

    def _apply_windowed_halve_locked(self, now: float, delay: float) -> None:
        already_halved_in_window = now < self._halve_cooldown_until
        target = now + delay
        if target > self.cooldown_until:
            self.cooldown_until = target
        if already_halved_in_window:
            self._halve_cooldown_until = max(self._halve_cooldown_until, self.cooldown_until)
        else:
            self.effective_limit = max(1, self.effective_limit // 2)
            self._halve_cooldown_until = max(self._halve_cooldown_until, self.cooldown_until)

    def _open_circuit_locked(self, now: float, delay_seconds: float, *, status_code: int) -> None:
        self._circuit_state = "open"
        self._circuit_generation += 1
        self._probe_in_flight = False
        self.effective_limit = 1
        probe_step = min(60.0, self.circuit_cooldown_seconds * (2 ** min(1, self._circuit_open_count)))
        self._circuit_open_count += 1
        target = now + max(max(0.0, float(delay_seconds)), probe_step)
        if target > self.cooldown_until:
            self.cooldown_until = target
        self._halve_cooldown_until = max(self._halve_cooldown_until, self.cooldown_until)
        min_interval = 4.1 if status_code == 429 else 2.0
        self.request_interval = max(self.request_interval, min_interval)
        self._next_request_at = max(self._next_request_at, now + self.request_interval)
        self._set_pressure_locked("quota" if status_code == 429 else "overload", now)

    def on_excessive_retry_after(
        self,
        retry_after_seconds: float,
        *,
        status_code: Optional[int] = 429,
        permit: Optional[AcquirePermit] = None,
    ) -> None:
        """Record a server-mandated long Retry-After deadline on the shared bucket without locking `cooldown_until`."""
        with self._cond:
            now = time.monotonic()
            delay = max(0.0, float(retry_after_seconds))
            deadline = now + delay
            if deadline > self.blocked_until:
                self.blocked_until = deadline
                self.blocked_status = status_code or 429
            self.effective_limit = 1
            self.consecutive_successes = 0
            if self._is_matching_probe_locked(permit):
                self._circuit_state = "open"
                self._circuit_generation += 1
                self._probe_in_flight = False
            self._cond.notify_all()

    def on_probe_failure(
        self,
        delay_seconds: float,
        *,
        status_code: Optional[int] = None,
        permit: Optional[AcquirePermit] = None,
    ) -> tuple[bool, int]:
        """Reopen the circuit with escalated cooldown when a half-open probe fails with any 5xx/connection error."""
        with self._cond:
            if not self._is_matching_probe_locked(permit):
                return False, self.effective_limit
            now = time.monotonic()
            self.consecutive_overloads += 1
            self.consecutive_successes = 0
            self._open_circuit_locked(now, max(0.0, float(delay_seconds)), status_code=status_code or 503)
            self._cond.notify_all()
            return True, self.effective_limit

    def on_transient_503(
        self,
        delay_seconds: float,
        *,
        has_retry_after: bool = False,
        permit: Optional[AcquirePermit] = None,
    ) -> tuple[bool, int]:
        """Handle HTTP 503 with AIMD escalation:
        - Isolated 1st 503 without Retry-After: request-level retry only (no global downgrade).
        - Isolated 1st 503 with explicit Retry-After: share server-requested cooldown without halving concurrency.
        - Consecutive 503s (>= 2): halve concurrency (floor 1), short shared cooldown, mild pacing, fast recovery.
        - Sustained overload (>= circuit_breaker_threshold or failed probe): open circuit with single-probe recovery.
        Returns `(applied_shared_cooldown, effective_limit)`.
        """
        with self._cond:
            now = time.monotonic()
            delay = max(0.0, float(delay_seconds))
            self.consecutive_503 += 1
            self.consecutive_overloads += 1

            if self._is_matching_probe_locked(permit) or (
                self._circuit_state == "closed" and self.consecutive_overloads >= self.circuit_breaker_threshold
            ):
                self.consecutive_successes = 0
                self._open_circuit_locked(now, delay, status_code=503)
                self._cond.notify_all()
                return True, self.effective_limit

            if self._circuit_state != "closed":
                # Stale pre-circuit failure while open/half_open: do not clobber active circuit state
                return True, self.effective_limit

            if self.consecutive_503 == 1:
                if has_retry_after:
                    self.consecutive_successes = 0
                    target = now + delay
                    if target > self.cooldown_until:
                        self.cooldown_until = target
                    self.request_interval = max(self.request_interval, 2.0)
                    self._next_request_at = max(self._next_request_at, now + self.request_interval)
                    self._set_pressure_locked("overload", now, recovery_wait=15.0)
                    self._cond.notify_all()
                    return True, self.effective_limit
                return False, self.effective_limit

            self.consecutive_successes = 0
            self._apply_windowed_halve_locked(now, delay)
            self.request_interval = max(self.request_interval, 1.5)
            self._next_request_at = max(self._next_request_at, now + self.request_interval)
            self._set_pressure_locked("overload", now, recovery_wait=20.0)
            self._cond.notify_all()
            return True, self.effective_limit

    def on_rate_limit(
        self,
        delay_seconds: float,
        *,
        status_code: int = 429,
        has_retry_after: bool = False,
        permit: Optional[AcquirePermit] = None,
    ) -> int:
        """Apply quota/overload backoff and multiplicative concurrency decrease (floor = 1)."""
        if status_code == 503:
            _, limit = self.on_transient_503(
                delay_seconds, has_retry_after=has_retry_after, permit=permit
            )
            return limit
        with self._cond:
            now = time.monotonic()
            delay = max(0.0, float(delay_seconds))
            self.consecutive_overloads += 1
            self.consecutive_successes = 0
            if self._is_matching_probe_locked(permit) or (
                self._circuit_state == "closed" and self.consecutive_overloads >= self.circuit_breaker_threshold
            ):
                self._open_circuit_locked(now, delay, status_code=status_code)
            elif self._circuit_state == "closed":
                self._apply_windowed_halve_locked(now, delay)
                self.request_interval = max(self.request_interval, 4.1)
                self._next_request_at = max(self._next_request_at, now + self.request_interval)
                self._set_pressure_locked("quota", now, recovery_wait=180.0)
            self._cond.notify_all()
            return self.effective_limit

    def on_success(self, *, permit: Optional[AcquirePermit] = None) -> int:
        """Reset transient streaks, close half-open circuit only on matching probe, and recover via AIMD."""
        with self._cond:
            now = time.monotonic()
            if self._circuit_state == "open":
                # Pre-open in-flight requests completing after the circuit opened MUST NOT close it
                return self.effective_limit
            if self._circuit_state == "half_open":
                valid_probe = (
                    (permit is not None and permit.is_probe and permit.circuit_generation == self._circuit_generation)
                    or (permit is None and self._probe_in_flight)
                )
                if not valid_probe:
                    return self.effective_limit
                self._circuit_state = "closed"
                self._circuit_open_count = 0
                self._probe_in_flight = False
                self.consecutive_503 = 0
                self.consecutive_overloads = 0
                step_wait = 60.0 if self._pressure_mode == "quota" else 15.0
                self._recover_after = max(self._recover_after, now + step_wait)
                self._cond.notify_all()
                return self.effective_limit

            self.consecutive_503 = 0
            self.consecutive_overloads = 0
            if now < self.cooldown_until:
                return self.effective_limit
            if not self.request_interval and self.effective_limit == self.max_concurrency:
                self._pressure_mode = None
                return self.effective_limit
            self.consecutive_successes += 1
            is_quota = self._pressure_mode == "quota"
            threshold = self.recovery_threshold if is_quota else self.overload_recovery_threshold
            step_wait = 60.0 if is_quota else 15.0
            if self.consecutive_successes >= threshold and now >= self._recover_after:
                self.effective_limit = min(self.max_concurrency, self.effective_limit + 1)
                self.request_interval *= 0.5
                if self.request_interval < 0.25:
                    self.request_interval = 0.0
                if self.effective_limit == self.max_concurrency and self.request_interval == 0.0:
                    self._pressure_mode = None
                    self._recover_after = 0.0
                else:
                    self._recover_after = now + step_wait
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
    def blocked_remaining(cls, base_url: str, api_key: str) -> tuple[float, Optional[int]]:
        """Inspect an existing server deadline without creating a bucket or changing concurrency."""
        key = make_rate_limit_key(base_url, api_key)
        with cls._lock:
            bucket = cls._buckets.get(key)
        return bucket.blocked_remaining() if bucket else (0.0, None)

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
        self._abort_event = threading.Event()
        self.logger = logger
        self.stage = stage
        self.cancel_message = cancel_message
        self.max_retry_after = float(max_retry_after)
        self.fatal_error = None
        self.on_retry = None
        self.start_pass()

    def _report_retry(self, message: str) -> None:
        if self.on_retry is not None and not self.stop_event.is_set():
            try:
                self.on_retry(message)
            except Exception:
                self.logger.warning("无法更新请求重试进度")

    def _wait_delay(self, seconds: float) -> bool:
        """Wait up to `seconds`, waking early on either runner abort or caller cancellation."""
        delay = max(0.0, float(seconds))
        if self._abort_event.is_set() or self.stop_event.is_set():
            return True
        if delay <= 0:
            return False
        if self.bucket.in_flight <= 0:
            return self.stop_event.wait(delay) or self._abort_event.is_set()
        deadline = time.monotonic() + delay
        while True:
            if self._abort_event.is_set() or self.stop_event.is_set():
                return True
            rem = deadline - time.monotonic()
            if rem <= 0:
                return False
            if self.stop_event.wait(min(rem, 0.1)):
                return True

    def start_pass(self, *, replay: bool = False) -> None:
        self._overload_status = None
        self._overload_retryable = True
        self._replay = replay
        self._resume_at = 0.0

    @property
    def overload_status(self):
        return self._overload_status

    @property
    def can_defer_overload(self) -> bool:
        return self._overload_status in OVERLOAD_STATUSES and self._overload_retryable

    def wait_for_replay(self, remaining: float):
        """Wait for a single recovery probe. Never shorten another caller's shared cooldown."""
        self.check_running()
        if not self._overload_retryable:
            return None
        started = time.monotonic()
        while True:
            now = time.monotonic()
            ready = max(self._resume_at, self.bucket.recovery_deadline())
            if ready <= now:
                return max(0.0, remaining - (now - started))
            if ready - started > remaining:
                return None
            status = f" {self._overload_status}" if self._overload_status else ""
            self._report_retry(f"服务受限{status}，约 {math.ceil(ready - now)} 秒后试发一批")
            if self._wait_delay(ready - now):
                self.check_running()

    def check_running(self) -> None:
        if self.fatal_error is not None:
            raise self.fatal_error
        if self.stop_event.is_set():
            raise RuntimeError(self.cancel_message)

    def _check_admission(self) -> None:
        self.check_running()
        if self._overload_status is not None:
            wait, _ = self.bucket.blocked_remaining()
            raise BatchTransportError(
                f"LLM 服务持续受限，暂停发出剩余请求（HTTP {self._overload_status}）"
                + (retry_time_hint(wait) if wait else ""),
                status_code=self._overload_status,
                retryable=self._overload_retryable,
            )
        blocked_remaining, blocked_status = self.bucket.blocked_remaining()
        if blocked_remaining > self.max_retry_after:
            status = blocked_status or 429
            self._overload_status = status
            self._overload_retryable = False
            raise BatchTransportError(
                f"LLM 服务限流等待时间过长（HTTP {status}，共享桶禁发剩余 {int(round(blocked_remaining))} 秒，超过上限 {int(round(self.max_retry_after))} 秒）" + retry_time_hint(blocked_remaining),
                status_code=status,
                retryable=False,
            )

    def invoke(
        self, send, *, metrics=None, metric_field="batch_requests",
        max_rate_limit_retries=4, max_transient_retries=3, max_timeout_retries=None,
    ):
        rate_retries = transient_retries = timeout_retries = 0
        retry_status = None
        while True:
            self._check_admission()
            try:
                with self.bucket.acquire(
                    self.stop_event,
                    cancel_message=self.cancel_message,
                    check_admission=self._check_admission,
                    max_wait_seconds=self.max_retry_after,
                    abort_event=self._abort_event,
                ) as permit:
                    self._check_admission()
                    if retry_status:
                        self._report_retry(retry_status)
                    elif self._replay:
                        self._report_retry("正在试发一批字幕")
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
                        fatal = classify_fatal_api_error(error)
                        if fatal is not None:
                            self.fatal_error = fatal
                            self._abort_event.set()
                            if fatal is error:
                                raise
                            # Provider exceptions can echo credentials or the submitted text.
                            # Do not let logger.exception reattach them to the safe message.
                            raise fatal from None
                        timed_out = isinstance(error, (TimeoutError, APITimeoutError))
                        if status not in (408, 409, 429, 500, 502, 503, 504) and not (
                            timed_out or isinstance(error, APIConnectionError)
                        ):
                            raise
                        if timed_out and metrics is not None:
                            metrics.inc("request_timeouts")
                        rate_limited = status == 429
                        is_overload = status in OVERLOAD_STATUSES
                        attempts = rate_retries if rate_limited else transient_retries
                        budget = max_rate_limit_retries if rate_limited else max_transient_retries
                        # A timeout also consumes a transient retry. Alternating 5xx
                        # and timeouts must not create a second independent budget.
                        if timed_out and max_timeout_retries is not None:
                            remaining = max_transient_retries - transient_retries
                            attempts = timeout_retries
                            budget = min(max_timeout_retries, attempts + remaining)
                        raw_retry_after = parse_retry_after(error, max_delay=threading.TIMEOUT_MAX - 1)
                        has_retry_after = raw_retry_after is not None
                        if raw_retry_after is not None and raw_retry_after > self.max_retry_after:
                            self.bucket.on_excessive_retry_after(
                                raw_retry_after, status_code=status, permit=permit
                            )
                            if is_overload:
                                self._overload_status = status
                                self._overload_retryable = False
                            self.logger.warning(
                                "LLM 服务端要求等待过久 stage=%s kind=%s status=%s retry_after=%.1fs cap=%.1fs",
                                self.stage, metric_field, status, raw_retry_after, self.max_retry_after,
                            )
                            reason = f"HTTP {status}" if status else type(error).__name__
                            raise BatchTransportError(
                                f"LLM 服务限流等待时间过长（{reason}，服务端要求等待 {int(round(raw_retry_after))} 秒，超过上限 {int(round(self.max_retry_after))} 秒）" + retry_time_hint(raw_retry_after),
                                status_code=status,
                                retryable=False,
                            ) from None
                        delay = raw_retry_after
                        if delay is None:
                            if status == 429:
                                delay = compute_backoff(attempts, base=8.0, cap=90.0)
                            elif status == 503:
                                base_503 = 2.0 if self.bucket.consecutive_503 == 0 else 4.0
                                delay = compute_backoff(attempts, base=base_503, cap=30.0, jitter=0.25)
                            else:
                                delay = compute_backoff(attempts, base=1.5, cap=8.0)
                        shared_cooldown = False
                        limit = self.bucket.effective_limit
                        if status == 429:
                            limit = self.bucket.on_rate_limit(
                                delay, status_code=429, has_retry_after=has_retry_after, permit=permit
                            )
                            shared_cooldown = True
                        elif status == 503:
                            shared_cooldown, limit = self.bucket.on_transient_503(
                                delay, has_retry_after=has_retry_after, permit=permit
                            )
                        elif permit.is_probe:
                            shared_cooldown, limit = self.bucket.on_probe_failure(
                                delay, status_code=status, permit=permit
                            )
                        if attempts >= budget or (is_overload and self._replay):
                            if is_overload:
                                self._overload_status = status
                                self._resume_at = max(self._resume_at, time.monotonic() + delay)
                                self.logger.warning(
                                    "LLM 暂停待发请求 stage=%s kind=%s status=%d cooldown=%.2fs replay=%s circuit=%s",
                                    self.stage, metric_field, status, delay, self._replay, self.bucket.circuit_state,
                                )
                            reason = "请求超时" if timed_out else (f"HTTP {status}" if status else type(error).__name__)
                            raise BatchTransportError(
                                f"LLM 服务暂不可用（{reason}，已重试 {attempts} 次）", status_code=status,
                            ) from None
                    else:
                        self.check_running()
                        self.bucket.on_success(permit=permit)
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
                if timed_out:
                    timeout_retries += 1
            if metrics is not None:
                metrics.inc("rate_limit_retries" if rate_limited else "transient_retries")
            self.logger.info(
                "LLM 请求重试 stage=%s kind=%s status=%s attempt=%d/%d delay=%.2fs shared=%s concurrency=%s interval=%.2fs circuit=%s",
                self.stage, metric_field, status or ("timeout" if timed_out else "connection"), attempts + 1, budget,
                delay, shared_cooldown, limit, self.bucket.request_interval, self.bucket.circuit_state,
            )
            if timed_out:
                reason = "请求超时"
            elif is_overload:
                reason = "服务限流 429" if rate_limited else "服务繁忙 503"
            else:
                reason = f"服务异常 {status}" if status else "连接失败"
            retry_status = f"{reason}，正在重试 {attempts + 1}/{budget}"
            if delay > 0:
                self._report_retry(f"{reason}，约 {math.ceil(delay)} 秒后重试")
            if not shared_cooldown and self._wait_delay(delay):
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
    request_timeouts: int = 0
    format_downgrades: int = 0
    replayed_batches: int = 0
    recovery_probes: int = 0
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
