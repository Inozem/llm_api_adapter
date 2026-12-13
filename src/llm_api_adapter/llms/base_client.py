"""Internal generation contract shared by prepared provider clients."""

from collections.abc import Iterable
from typing import Any, AsyncIterator, Iterator, TypeVar

from ..errors.error_rule import ErrorRule
from ..errors.llm_api_error import LLMAPIClientError, LLMAPIError, ProviderError
from .error_mapping import ErrorRules, select_error


TClient = TypeVar("TClient", bound="LLMClientBase")


class LLMClientBase:
    """Common contract for prepared synchronous and asynchronous clients.

    An adapter calls the provider's sync or async client class factory to create
    and return the client used for a generation operation. That factory owns
    creation or reuse of the native client and any private binding needed by
    its provider. The returned client accepts one prepared ``request`` in
    ``_generate`` and ``_generate_stream``. Async ``_generate`` awaits the
    operation; async ``_generate_stream`` returns an async iterator. Provider
    request formats remain private, and provider-specific ancillary operations
    remain available on the client.
    """

    error_rules = ErrorRules()

    @classmethod
    def _create_sync_client(
        cls: type[TClient],
        *args: Any,
        **kwargs: Any,
    ) -> TClient:
        """Return a prepared client for synchronous generation."""
        return cls._create_client(*args, **kwargs)

    @classmethod
    def _create_async_client(
        cls: type[TClient],
        *args: Any,
        **kwargs: Any,
    ) -> TClient:
        """Return a prepared client for asynchronous generation."""
        return cls._create_client(*args, **kwargs)

    @classmethod
    def _create_client(cls: type[TClient], *args: Any, **kwargs: Any) -> TClient:
        """Construct a native client, then bind its compiled connection policy."""
        policy = kwargs.pop("error_rules", None)
        if policy is not None and not isinstance(policy, ErrorRules):
            raise TypeError("error_rules must be an ErrorRules instance or None")
        client = cls(*args, **kwargs)
        if policy is not None and isinstance(client, LLMClientBase):
            client.error_rules = policy
        return client

    def _generate(self, request: Any) -> Any:
        """Execute one provider-prepared completion request."""
        raise NotImplementedError

    def _generate_stream(
        self,
        request: Any,
    ) -> Iterator[Any] | AsyncIterator[Any]:
        """Return the raw provider-event iterator for a prepared stream request.

        Synchronous clients return an iterator; asynchronous clients return an
        async iterator directly, without awaiting it. The HTTP source is opened
        on the iterator's first read. Closing an unread stream opens no HTTP
        source. The client releases each opened source on exhaustion, failure,
        or close.
        """
        raise NotImplementedError

    def _select_provider_error(
        self,
        rules: Iterable[ErrorRule],
        *,
        http_status: int | None = None,
        code: str | int | None = None,
        error_type: str | None = None,
        matching_message: str | None = None,
        detail: str | None = None,
        provider_error: ProviderError | None = None,
        fallback: type[LLMAPIError] = LLMAPIClientError,
    ) -> LLMAPIError:
        """Select an SDK error from normalized provider failure signals.

        Missing matching signals are ``None``. Classification values remain
        separate from public detail and safe diagnostic metadata.
        """
        return select_error(
            rules,
            http_status=http_status,
            code=code,
            error_type=error_type,
            matching_message=matching_message,
            detail=detail,
            provider_error=provider_error,
            fallback=fallback,
        )


__all__ = ["LLMClientBase"]
