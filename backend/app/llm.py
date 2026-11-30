"""Chat model construction and warm-up."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterator

import httpx
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_openai import AzureChatOpenAI, ChatOpenAI
from loguru import logger

from .config import settings

PREWARM_INTERVAL_S = 20.0
PREWARM_TIMEOUT_S = 5.0
# Most a cut-short response body is read to keep its connection reusable.
_DRAIN_LIMIT_BYTES = 64 * 1024


class _DrainOnClose(httpx.SyncByteStream):
    """Reads the rest of a cut-short body on close, keeping the connection.

    The OpenAI SDK stops reading a streamed reply at its `[DONE]` event and
    closes the response with the stream terminator still unread, so httpx
    drops the connection. The next model call then pays a new TLS handshake,
    which is slow behind a TLS-inspecting proxy. Bodies that were read to
    the end are not touched: reading them again would block.
    """

    def __init__(self, stream: httpx.SyncByteStream) -> None:
        self._stream = stream
        self._finished = False

    def __iter__(self) -> Iterator[bytes]:
        yield from self._stream
        self._finished = True

    def close(self) -> None:
        try:
            if not self._finished:
                drained = 0
                for chunk in self._stream:
                    drained += len(chunk)
                    if drained > _DRAIN_LIMIT_BYTES:
                        break
        except httpx.HTTPError:
            pass  # The connection is dropped, as it would have been anyway.
        finally:
            self._stream.close()


class _KeepAliveTransport(httpx.HTTPTransport):
    """The default transport, with streamed bodies drained on close."""

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        response = super().handle_request(request)
        assert isinstance(response.stream, httpx.SyncByteStream)
        return httpx.Response(
            status_code=response.status_code,
            headers=response.headers,
            stream=_DrainOnClose(response.stream),
            extensions=response.extensions,
        )

_clock: Callable[[], float] = time.monotonic
_lock = threading.Lock()
_http_client: httpx.Client | None = None
_http_async_client: httpx.AsyncClient | None = None
_last_prewarm: float | None = None


def _limits() -> httpx.Limits:
    return httpx.Limits(keepalive_expiry=settings.llm_keepalive_s)


def shared_http_client() -> httpx.Client:
    """Returns the process-wide sync client used by every chat model.

    Reusing one client keeps the TLS connection to the LLM host alive between
    turns, including after a streamed reply (see `_DrainOnClose`). It trusts
    the environment (`trust_env=True`) for certificates and proxies, so a
    corporate proxy from the environment still applies. It follows
    redirects, as the OpenAI SDK's default client did.
    """
    global _http_client
    with _lock:
        if _http_client is None:
            _http_client = httpx.Client(
                transport=_KeepAliveTransport(limits=_limits(), trust_env=True),
                trust_env=True,
                follow_redirects=True,
            )
        return _http_client


def shared_http_async_client() -> httpx.AsyncClient:
    """Returns the process-wide async client (see `shared_http_client`)."""
    global _http_async_client
    with _lock:
        if _http_async_client is None:
            _http_async_client = httpx.AsyncClient(
                limits=_limits(),
                trust_env=True,
                follow_redirects=True,
            )
        return _http_async_client


def get_chat_model(max_tokens: int = 280) -> BaseChatModel:
    """Builds the chat model for the configured LLM backend.

    Callers must check `settings.llm_credentials_configured` first.

    Args:
        max_tokens: Maximum number of tokens in one completion.

    Returns:
        A LangChain chat model for Azure OpenAI, OpenAI, or Sarvam.
    """
    clients = {
        "http_client": shared_http_client(),
        "http_async_client": shared_http_async_client(),
    }
    if settings.llm_backend == "azure_openai":
        return AzureChatOpenAI(
            azure_deployment=settings.azure_openai_chat_deployment,
            azure_endpoint=settings.azure_openai_endpoint,
            api_version=settings.azure_openai_api_version,
            api_key=settings.azure_openai_api_key,
            reasoning_effort="none",
            temperature=0,
            max_tokens=max_tokens,
            timeout=20,
            max_retries=1,
            **clients,
        )
    if settings.llm_backend == "openai":
        return ChatOpenAI(
            model=settings.openai_model or settings.llm_model,
            api_key=settings.openai_api_key or settings.llm_api_key,
            base_url=settings.llm_base_url or None,
            temperature=0,
            max_tokens=max_tokens,
            timeout=20,
            max_retries=1,
            **clients,
        )
    return ChatOpenAI(
        model=settings.llm_model,
        api_key=settings.sarvam_api_key,
        base_url=settings.llm_base_url or "https://api.sarvam.ai/v1",
        temperature=0,
        max_tokens=max_tokens,
        timeout=20,
        max_retries=1,
        **clients,
    )


def _warm_url() -> str:
    """Returns the endpoint to connect to for the configured backend."""
    if settings.llm_backend == "azure_openai":
        return settings.azure_openai_endpoint
    if settings.llm_backend == "openai":
        return settings.llm_base_url or "https://api.openai.com"
    return settings.llm_base_url or "https://api.sarvam.ai/v1"


def prewarm() -> None:
    """Opens the LLM connection ahead of a turn, at most once per 20 s.

    Sends a cheap HEAD request to the endpoint on the shared client, so DNS,
    TCP and TLS are ready when the real completion starts. No chat completion
    is sent. Any failure is logged and ignored: warm-up is best effort.
    """
    global _last_prewarm
    if not settings.llm_prewarm_on_partial:
        return
    if not settings.llm_credentials_configured:
        return
    url = _warm_url()
    if not url:
        return
    with _lock:
        now = _clock()
        if (
            _last_prewarm is not None
            and now - _last_prewarm < PREWARM_INTERVAL_S
        ):
            return
        _last_prewarm = now
    try:
        shared_http_client().head(url, timeout=PREWARM_TIMEOUT_S)
    except httpx.HTTPError as error:
        logger.debug("LLM prewarm failed: {}", error)
