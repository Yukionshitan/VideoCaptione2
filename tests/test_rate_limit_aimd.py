"""Unit tests for AIMD rate limiter, 503/429 separation, and circuit-breaker probing."""

from contextlib import ExitStack, contextmanager
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.core.subtitle_processor.rate_limit import (
    BatchTransportError,
    LLMRequestRunner,
    RateLimitBucket,
    RateLimitRegistry,
)


class Bare503(Exception):
    status_code = 503
    response = SimpleNamespace(headers={})


class RetryAfter503(Exception):
    status_code = 503
    response = SimpleNamespace(headers={"Retry-After": "6"})


class Quota429(Exception):
    status_code = 429
    response = SimpleNamespace(headers={"Retry-After": "10"})


@contextmanager
def virtual_clock(*events):
    clock = SimpleNamespace(now=100.0)

    def _wait(seconds):
        clock.now += max(0.0, float(seconds))
        return False

    with ExitStack() as stack:
        stack.enter_context(
            patch("app.core.subtitle_processor.rate_limit.time.monotonic", side_effect=lambda: clock.now)
        )
        for ev in events:
            stack.enter_context(patch.object(ev, "wait", side_effect=_wait))
        yield clock


class RateLimitAIMDTests(unittest.TestCase):
    def setUp(self):
        RateLimitRegistry.reset()
        self.addCleanup(RateLimitRegistry.reset)

    def test_single_isolated_503_without_retry_after_does_not_downgrade_global_bucket(self):
        bucket = RateLimitBucket("isolated-503", max_concurrency=4)
        stop = threading.Event()
        runner = LLMRequestRunner(bucket, stop, MagicMock(), stage="translate", cancel_message="cancelled")
        attempts = []

        def send():
            attempts.append(clock.now)
            if len(attempts) == 1:
                raise Bare503("transient high demand")
            return "ok"

        with virtual_clock(stop) as clock:
            result = runner.invoke(send, max_transient_retries=3)

        self.assertEqual(result, "ok")
        self.assertEqual(len(attempts), 2)
        # Short request-level backoff (~2.0-2.5s), NOT old 15-18s stall
        self.assertGreaterEqual(attempts[1] - attempts[0], 2.0)
        self.assertLessEqual(attempts[1] - attempts[0], 3.0)
        # Global bucket concurrency, pacing, and cooldown were never degraded
        self.assertEqual(bucket.effective_limit, 4)
        self.assertEqual(bucket.request_interval, 0.0)
        self.assertEqual(bucket.cooldown_until, 0.0)
        self.assertEqual(bucket.consecutive_503, 0)
        self.assertEqual(bucket.circuit_state, "closed")

    def test_consecutive_503s_halve_concurrency_and_recover_fast_with_aimd(self):
        bucket = RateLimitBucket("burst-503", max_concurrency=4, recovery_threshold=12, overload_recovery_threshold=5)
        stop = threading.Event()

        with virtual_clock(stop) as clock:
            shared1, lim1 = bucket.on_transient_503(2.0, has_retry_after=False)
            self.assertFalse(shared1)
            self.assertEqual(lim1, 4)

            shared2, lim2 = bucket.on_transient_503(4.0, has_retry_after=False)
            self.assertTrue(shared2)
            self.assertEqual(lim2, 2)
            self.assertAlmostEqual(bucket.request_interval, 1.5)
            self.assertAlmostEqual(bucket.cooldown_until, 104.0)

            # Advance past cooldown (104) + short overload recovery wait (20s -> 124)
            clock.now = 124.0
            for _ in range(5):
                bucket.on_success()
            # First AIMD step: +1 concurrency (2 -> 3), interval halved (1.5 -> 0.75)
            self.assertEqual(bucket.effective_limit, 3)
            self.assertAlmostEqual(bucket.request_interval, 0.75)

            # Second AIMD step after 15s + 5 successes: 3 -> 4, 0.75 -> 0.375
            clock.now = 139.0
            for _ in range(5):
                bucket.on_success()
            self.assertEqual(bucket.effective_limit, 4)
            self.assertAlmostEqual(bucket.request_interval, 0.375)

            # Third AIMD step after 15s + 5 successes: 0.375 * 0.5 < 0.25 -> cleared to 0.0!
            clock.now = 154.0
            for _ in range(5):
                bucket.on_success()
            self.assertEqual(bucket.effective_limit, 4)
            self.assertEqual(bucket.request_interval, 0.0)
            self.assertIsNone(bucket.snapshot()["pressure_mode"])

    def test_429_quota_backoff_is_conservative_and_recovers_via_aimd(self):
        bucket = RateLimitBucket("quota-429", max_concurrency=4, recovery_threshold=12)
        stop = threading.Event()

        with virtual_clock(stop) as clock:
            lim = bucket.on_rate_limit(10.0, status_code=429, has_retry_after=True)
            self.assertEqual(lim, 2)
            self.assertAlmostEqual(bucket.cooldown_until, 110.0)
            self.assertGreaterEqual(bucket.request_interval, 4.1)

            # Before 180s conservative quota recovery wait (t=200 < 290), 12 successes do NOT recover yet
            clock.now = 200.0
            for _ in range(12):
                bucket.on_success()
            self.assertEqual(bucket.effective_limit, 2)
            self.assertGreaterEqual(bucket.request_interval, 4.1)

            # Once past 110 + 180 = 290, clean call triggers AIMD step (2 -> 3, interval halved)
            clock.now = 290.0
            bucket.on_success()
            self.assertEqual(bucket.effective_limit, 3)
            self.assertAlmostEqual(bucket.request_interval, 2.05)

    def test_retry_after_503_followed_by_second_503_halves_concurrency_once_per_window(self):
        bucket = RateLimitBucket("retry-after-burst", max_concurrency=4)
        stop = threading.Event()
        with virtual_clock(stop) as clock:
            # 1st 503 with explicit Retry-After shares cooldown without halving concurrency
            shared1, lim1 = bucket.on_transient_503(6.0, has_retry_after=True)
            self.assertTrue(shared1)
            self.assertEqual(lim1, 4)

            # 2nd concurrent 503 within same cooldown window MUST halve concurrency (4 -> 2)
            clock.now = 100.5
            shared2, lim2 = bucket.on_transient_503(4.0, has_retry_after=False)
            self.assertTrue(shared2)
            self.assertEqual(lim2, 2)

            # 3rd 503 still in same window does NOT double-halve
            clock.now = 101.0
            shared3, lim3 = bucket.on_transient_503(4.0, has_retry_after=False)
            self.assertTrue(shared3)
            self.assertEqual(lim3, 2)

    def test_circuit_breaker_opens_and_admits_single_probe_before_closing(self):
        bucket = RateLimitBucket(
            "circuit-breaker",
            max_concurrency=4,
            circuit_breaker_threshold=5,
            circuit_cooldown_seconds=30.0,
        )
        stop = threading.Event()
        clock = SimpleNamespace(now=100.0)

        with patch("app.core.subtitle_processor.rate_limit.time.monotonic", side_effect=lambda: clock.now):
            for _ in range(4):
                bucket.on_transient_503(2.0, has_retry_after=False)
                self.assertEqual(bucket.circuit_state, "closed")
            # 5th consecutive overload opens the circuit breaker
            bucket.on_transient_503(2.0, has_retry_after=False)
            self.assertEqual(bucket.circuit_state, "open")
            self.assertEqual(bucket.effective_limit, 1)
            self.assertGreaterEqual(bucket.cooldown_until, 130.0)

            # Advance past circuit cooldown; enter probe on thread 1, verify thread 2 blocks until probe completes
            clock.now = 131.0
            probe_entered = threading.Event()
            release_probe = threading.Event()
            second_entered = threading.Event()

            def probe_worker():
                with bucket.acquire(stop):
                    self.assertEqual(bucket.circuit_state, "half_open")
                    probe_entered.set()
                    release_probe.wait(timeout=3.0)
                    bucket.on_success()

            def waiting_worker():
                with bucket.acquire(stop):
                    second_entered.set()

            t1 = threading.Thread(target=probe_worker)
            t2 = threading.Thread(target=waiting_worker)
            t1.start()

            self.assertTrue(probe_entered.wait(timeout=2.0))
            # Advance clock past request_interval pacing before starting thread 2 so ONLY the half-open single-probe gate blocks it
            clock.now = 135.0
            t2.start()
            time.sleep(0.15)
            self.assertFalse(second_entered.is_set())

            release_probe.set()
            t1.join(timeout=3.0)
            t2.join(timeout=3.0)
            self.assertTrue(second_entered.is_set())
            self.assertEqual(bucket.circuit_state, "closed")
            self.assertEqual(bucket.consecutive_overloads, 0)

    def test_failed_half_open_probe_reopens_circuit_with_escalated_cooldown(self):
        bucket = RateLimitBucket(
            "circuit-reopen",
            max_concurrency=4,
            circuit_breaker_threshold=3,
            circuit_cooldown_seconds=30.0,
        )
        stop = threading.Event()
        with virtual_clock(stop) as clock:
            for _ in range(3):
                bucket.on_transient_503(2.0, has_retry_after=False)
            self.assertEqual(bucket.circuit_state, "open")
            self.assertAlmostEqual(bucket.cooldown_until, 130.0)

            clock.now = 131.0
            with bucket.acquire(stop):
                self.assertEqual(bucket.circuit_state, "half_open")
                # Probe fails again -> reopens with 60s escalated cooldown
                bucket.on_transient_503(2.0, has_retry_after=False)
            self.assertEqual(bucket.circuit_state, "open")
            self.assertAlmostEqual(bucket.cooldown_until, 191.0)

    def test_long_retry_after_protects_subsequent_runners_on_same_bucket(self):
        class Long429(Exception):
            status_code = 429
            response = SimpleNamespace(headers={"Retry-After": "300"})

        bucket = RateLimitBucket("long-retry-after", max_concurrency=4)
        stop = threading.Event()
        runner1 = LLMRequestRunner(bucket, stop, MagicMock(), stage="translate", cancel_message="cancelled", max_retry_after=120.0)
        runner2 = LLMRequestRunner(bucket, stop, MagicMock(), stage="translate", cancel_message="cancelled", max_retry_after=120.0)
        runner3 = LLMRequestRunner(bucket, stop, MagicMock(), stage="translate", cancel_message="cancelled", max_retry_after=120.0)

        with virtual_clock(stop) as clock:
            # Runner 1 fails fast on 300s > 120s cap and records shared deadline (t=400)
            with self.assertRaises(BatchTransportError) as ctx1:
                runner1.invoke(lambda: (_ for _ in ()).throw(Long429("quota")))
            self.assertFalse(ctx1.exception.retryable)
            self.assertAlmostEqual(clock.now, 100.0)
            self.assertAlmostEqual(bucket.blocked_until, 400.0)

            # Runner 2 at same instant fails fast WITHOUT calling send()
            sent2 = []
            with self.assertRaises(BatchTransportError) as ctx2:
                runner2.invoke(lambda: sent2.append(1) or "ok")
            self.assertFalse(ctx2.exception.retryable)
            self.assertEqual(sent2, [])
            self.assertAlmostEqual(clock.now, 100.0)

            # Once remaining block drops within max_retry_after (t=350 -> 50s left), runner 3 waits until deadline and succeeds
            clock.now = 350.0
            self.assertEqual(runner3.invoke(lambda: "ok"), "ok")
            self.assertGreaterEqual(clock.now, 400.0)

    def test_pre_open_inflight_success_cannot_close_open_or_half_open_circuit(self):
        bucket = RateLimitBucket(
            "stale-inflight",
            max_concurrency=6,
            circuit_breaker_threshold=5,
            circuit_cooldown_seconds=30.0,
        )
        stop = threading.Event()
        with virtual_clock(stop) as clock:
            # Acquire 6 concurrent permits BEFORE circuit opens
            cms = [bucket.acquire(stop) for _ in range(6)]
            permits = [cm.__enter__() for cm in cms]
            try:
                # First 5 fail with 503 -> circuit opens (generation=1)
                for p in permits[:5]:
                    bucket.on_transient_503(2.0, has_retry_after=False, permit=p)
                self.assertEqual(bucket.circuit_state, "open")

                # 6th stale pre-open request succeeds -> MUST NOT close open circuit!
                bucket.on_success(permit=permits[5])
                self.assertEqual(bucket.circuit_state, "open")
                self.assertGreaterEqual(bucket.consecutive_overloads, 5)
            finally:
                for cm in cms:
                    cm.__exit__(None, None, None)

            # After cooldown expires, enter half_open probe; stale permit STILL cannot close it
            clock.now = 131.0
            with bucket.acquire(stop) as probe_permit:
                self.assertEqual(bucket.circuit_state, "half_open")
                self.assertTrue(probe_permit.is_probe)
                bucket.on_success(permit=permits[5])
                self.assertEqual(bucket.circuit_state, "half_open")
                # Only matching-generation probe success closes the circuit
                bucket.on_success(permit=probe_permit)
                self.assertEqual(bucket.circuit_state, "closed")

    def test_half_open_probe_http_500_reopens_circuit_with_escalated_cooldown(self):
        class Server500(Exception):
            status_code = 500
            response = SimpleNamespace(headers={})

        bucket = RateLimitBucket(
            "probe-500",
            max_concurrency=4,
            circuit_breaker_threshold=3,
            circuit_cooldown_seconds=30.0,
        )
        stop = threading.Event()
        runner = LLMRequestRunner(bucket, stop, MagicMock(), stage="translate", cancel_message="cancelled")

        with virtual_clock(stop) as clock:
            for _ in range(3):
                bucket.on_transient_503(2.0, has_retry_after=False)
            self.assertEqual(bucket.circuit_state, "open")
            self.assertAlmostEqual(bucket.cooldown_until, 130.0)

            clock.now = 131.0
            with self.assertRaises(BatchTransportError):
                runner.invoke(lambda: (_ for _ in ()).throw(Server500("internal error")), max_transient_retries=0)
            self.assertEqual(bucket.circuit_state, "open")
            self.assertAlmostEqual(bucket.cooldown_until, 191.0)

    def test_extended_shared_cooldown_does_not_double_halve_concurrency(self):
        bucket = RateLimitBucket("extended-window", max_concurrency=8, circuit_breaker_threshold=10)
        stop = threading.Event()
        with virtual_clock(stop) as clock:
            # 1st 503 with Retry-After=6 sets cooldown to 106 without halving
            bucket.on_transient_503(6.0, has_retry_after=True)
            self.assertEqual(bucket.effective_limit, 8)
            self.assertAlmostEqual(bucket.cooldown_until, 106.0)

            # 2nd 503 at t=101 halves 8 -> 4 once for this window
            clock.now = 101.0
            bucket.on_transient_503(5.0, has_retry_after=False)
            self.assertEqual(bucket.effective_limit, 4)

            # 3rd 503 at t=104 extends cooldown from 106 to 114
            clock.now = 104.0
            bucket.on_transient_503(10.0, has_retry_after=False)
            self.assertEqual(bucket.effective_limit, 4)
            self.assertAlmostEqual(bucket.cooldown_until, 114.0)

            # 4th 503 at t=107 (past old 106, STILL inside extended 114 window) MUST NOT halve again!
            clock.now = 107.0
            bucket.on_transient_503(4.0, has_retry_after=False)
            self.assertEqual(bucket.effective_limit, 4)

            # Same guard on 429 extended window
            bucket429 = RateLimitBucket("extended-429", max_concurrency=8, circuit_breaker_threshold=10)
            clock.now = 200.0
            bucket429.on_rate_limit(6.0, status_code=429)
            self.assertEqual(bucket429.effective_limit, 4)
            clock.now = 204.0
            bucket429.on_rate_limit(10.0, status_code=429)  # extends to 214
            self.assertEqual(bucket429.effective_limit, 4)
            clock.now = 207.0
            bucket429.on_rate_limit(4.0, status_code=429)   # still inside [200, 214]
            self.assertEqual(bucket429.effective_limit, 4)


if __name__ == "__main__":
    unittest.main(verbosity=2)
