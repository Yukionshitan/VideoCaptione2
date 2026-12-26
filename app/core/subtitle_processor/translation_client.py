"""Synchronous chat completions with a cancellable deadline per HTTP attempt."""

from contextlib import ExitStack
from types import SimpleNamespace

import anyio
from anyio.from_thread import start_blocking_portal
from app.core.utils.openai_compat import AsyncOpenAI


class TranslationClient:
    """Keep one connection pool and event loop for all of a translator's workers.

    The SDK's read timeout restarts on each received chunk. Cancel the actual
    HTTP operation on deadline, before the worker releases its rate-limit permit.
    """

    def __init__(self, **kwargs):
        self._client = AsyncOpenAI(**kwargs)
        self._resources = ExitStack()
        self._portal = self._resources.enter_context(start_blocking_portal())
        self._resources.callback(self._portal.call, self._shutdown)
        self._active = set()
        self._closed = False
        # Expose the synchronous subset of the SDK used by OpenAITranslator.
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **options):
        return self._portal.call(self._request, options)

    async def _request(self, options):
        if self._closed:
            raise RuntimeError("翻译已取消")
        with anyio.fail_after(options["timeout"]) as scope:
            self._active.add(scope)
            try:
                response = await self._client.chat.completions.create(**options)
                # A transport can finish without yielding to the deadline timer.
                if anyio.current_time() >= scope.deadline:
                    raise TimeoutError
                if not scope.cancel_called:
                    return response
            finally:
                self._active.discard(scope)
        raise RuntimeError("翻译已取消")

    async def _shutdown(self):
        self._closed = True
        for scope in tuple(self._active):
            scope.cancel()
        await self._client.close()

    def close(self):
        self._resources.close()
