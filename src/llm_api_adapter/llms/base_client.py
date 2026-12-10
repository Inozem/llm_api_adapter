"""Internal generation contract shared by prepared provider clients."""

from typing import Any, TypeVar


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

    @classmethod
    def _create_sync_client(
        cls: type[TClient],
        *args: Any,
        **kwargs: Any,
    ) -> TClient:
        """Return a prepared client for synchronous generation."""
        return cls(*args, **kwargs)

    @classmethod
    def _create_async_client(
        cls: type[TClient],
        *args: Any,
        **kwargs: Any,
    ) -> TClient:
        """Return a prepared client for asynchronous generation."""
        return cls(*args, **kwargs)

    def _generate(self, request: Any) -> Any:
        """Execute one provider-prepared completion request."""
        raise NotImplementedError

    def _generate_stream(self, request: Any) -> Any:
        """Execute one provider-prepared stream request.

        Async implementations return an async iterator of provider events.
        """
        raise NotImplementedError


__all__ = ["LLMClientBase"]
