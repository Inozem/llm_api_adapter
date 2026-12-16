"""Internal generation contract shared by prepared provider clients."""

from typing import Any, AsyncIterator, Iterator, TypeVar

from .error_mapping import ErrorRules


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

__all__ = ["LLMClientBase"]
