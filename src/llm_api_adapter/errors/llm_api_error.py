from dataclasses import dataclass, field
from collections.abc import Iterable
from typing import Optional

from .error_rule import ErrorRule


@dataclass(frozen=True)
class ProviderError:
    """Safe, scalar diagnostics associated with one provider failure."""

    http_status: int | None = None
    code: str | int | None = None
    error_type: str | None = None

    def __post_init__(self):
        if not isinstance(self.http_status, int) or isinstance(self.http_status, bool):
            object.__setattr__(self, "http_status", None)
        if isinstance(self.code, bool) or not isinstance(self.code, (str, int, type(None))):
            object.__setattr__(self, "code", None)
        if not isinstance(self.error_type, (str, type(None))):
            object.__setattr__(self, "error_type", None)


@dataclass
class LLMAPIError(Exception):
    """Base class for API-related errors."""
    message: str = "An API error occurred."
    detail: Optional[str] = None
    provider_error: ProviderError | None = field(
        default=None, kw_only=True, repr=False, compare=False
    )

    @classmethod
    def rule(
        cls,
        *,
        http_statuses: Iterable[int] = (),
        codes: Iterable[str | int] = (),
        error_types: Iterable[str] = (),
        message: str | None = None,
    ) -> ErrorRule:
        """Declare an immutable matching rule that constructs this error class."""
        from .config_errors import LLMConfigError

        try:
            return ErrorRule(
                cls,
                http_statuses=http_statuses,
                codes=codes,
                error_types=error_types,
                message=message,
            )
        except (TypeError, ValueError) as exc:
            raise LLMConfigError(
                message=f"Invalid error rule for {cls.__name__}: {exc}"
            ) from exc

    def __post_init__(self):
        if self.provider_error is not None and not isinstance(self.provider_error, ProviderError):
            raise TypeError("provider_error must be a ProviderError or None")

        full_message = self.message
        if self.detail:
            full_message = f"{self.message} Detail: {self.detail}"
        super().__init__(full_message)


@dataclass
class LLMAPIAuthorizationError(LLMAPIError):
    """Raised when authentication or authorization fails."""
    message: str = "Authentication or authorization failed."


@dataclass
class LLMAPIRateLimitError(LLMAPIError):
    """Raised when rate limits are exceeded."""
    message: str = "Rate limit exceeded."


@dataclass
class LLMAPITokenLimitError(LLMAPIError):
    """Raised when token limits are exceeded."""
    message: str = "Token limit exceeded."


@dataclass
class LLMAPIClientError(LLMAPIError):
    """Raised when the client makes an invalid request."""
    message: str = "Client error occurred."


@dataclass
class LLMAPIServerError(LLMAPIError):
    """Raised when the server encounters an error."""
    message: str = "Server error occurred."


@dataclass
class LLMAPITimeoutError(LLMAPIError):
    """Raised when a request times out."""
    message: str = "Request timed out."


@dataclass
class LLMAPIUsageLimitError(LLMAPIError):
    """Raised when usage limits are exceeded."""
    message: str = "Usage limit exceeded."


@dataclass
class InvalidToolSchemaError(LLMAPIClientError):
    """Raised when a provided tool schema is invalid."""
    message: str = "Invalid tool schema."


@dataclass
class InvalidToolArgumentsError(LLMAPIClientError):
    """Raised when tool arguments cannot be parsed or validated."""
    message: str = "Invalid tool arguments."


@dataclass
class ToolChoiceError(LLMAPIClientError):
    """Raised when tool_choice is invalid or references unknown tool."""
    message: str = "Invalid tool_choice configuration."


@dataclass
class JSONSchemaError(LLMAPIClientError):
    """Raised when json_schema usage is invalid or the model response fails schema validation."""
    message: str = "JSON schema error."
