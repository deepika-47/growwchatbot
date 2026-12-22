from __future__ import annotations

from http import HTTPStatus
from typing import Any, ClassVar


class AppError(Exception):
    """Base for all typed application errors.

    HTTP codes use http.HTTPStatus so no status literal is duplicated in source.
    """

    code: ClassVar[str] = "INTERNAL"
    http_status: ClassVar[int] = int(HTTPStatus.INTERNAL_SERVER_ERROR)
    retryable: ClassVar[bool] = False

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details: dict[str, Any] = details or {}

    def to_dict(self) -> dict[str, Any]:
        body: dict[str, Any] = {
            "code": self.code,
            "message": self.message,
            "retryable": self.retryable,
        }
        if self.details:
            body["details"] = self.details
        return body


class ConfigurationError(AppError):
    code = "CONFIGURATION_ERROR"


class BadRequestError(AppError):
    code = "BAD_REQUEST"
    http_status = int(HTTPStatus.BAD_REQUEST)


class RateLimitedError(AppError):
    code = "RATE_LIMITED"
    http_status = int(HTTPStatus.TOO_MANY_REQUESTS)
    retryable = True


class IndexNotReadyError(AppError):
    code = "INDEX_NOT_READY"
    http_status = int(HTTPStatus.SERVICE_UNAVAILABLE)
    retryable = True


class LLMUnavailableError(AppError):
    code = "LLM_UNAVAILABLE"
    http_status = int(HTTPStatus.SERVICE_UNAVAILABLE)
    retryable = True


class LLMTimeoutError(AppError):
    """A timeout is a product response (the fallback answers it), not a 5xx."""

    code = "LLM_TIMEOUT"
    http_status = int(HTTPStatus.OK)
    retryable = True


class ValidationFailureError(AppError):
    code = "VALIDATION_FAILED"
    http_status = int(HTTPStatus.OK)


class CorpusError(AppError):
    code = "CORPUS_ERROR"
