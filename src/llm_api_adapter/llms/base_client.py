"""Internal generation contract shared by prepared provider clients."""

from typing import Any, TypeVar


TClient = TypeVar("TClient", bound="LLMClientBase")


class LLMClientBase:
    """Common interface for synchronous and asynchronous generation clients."""

    @classmethod
    def _create_sync_client(
        cls: type[TClient],
        *args: Any,
        **kwargs: Any,
    ) -> TClient:
        """Construct this concrete client class for synchronous use."""
        return cls(*args, **kwargs)

    @classmethod
    def _create_async_client(
        cls: type[TClient],
        *args: Any,
        **kwargs: Any,
    ) -> TClient:
        """Construct this concrete client class for asynchronous use."""
        return cls(*args, **kwargs)

    def _generate(self, request: Any) -> Any:
        """Execute a prepared completion request."""
        raise NotImplementedError

    def _generate_stream(self, request: Any) -> Any:
        """Execute a prepared streaming request."""
        raise NotImplementedError


__all__ = ["LLMClientBase"]
