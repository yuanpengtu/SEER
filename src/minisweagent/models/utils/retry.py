"""Retry utility for model queries."""

import logging
import os

from tenacity import Retrying, before_sleep_log, retry_if_not_exception_type, stop_after_attempt, wait_exponential


def retry(
    *,
    logger: logging.Logger,
    abort_exceptions: list[type[Exception]],
    attempts: int | None = None,
) -> Retrying:
    """Thin wrapper around tenacity.Retrying to make use of global config etc.

    Args:
        logger: Logger to use for reporting retries
        abort_exceptions: Exceptions to abort on.
        attempts: Explicit total attempt count. ``None`` preserves the legacy
            environment-controlled default.

    Returns:
        A tenacity.Retrying object.
    """
    max_attempts = int(os.getenv("MSWEA_MODEL_RETRY_STOP_AFTER_ATTEMPT", "10")) if attempts is None else int(attempts)
    if max_attempts < 1:
        raise ValueError("retry attempts must be at least 1")
    return Retrying(
        reraise=True,
        stop=stop_after_attempt(max_attempts),
        wait=wait_exponential(multiplier=1, min=4, max=60),
        before_sleep=before_sleep_log(logger, logging.WARNING),
        retry=retry_if_not_exception_type(tuple(abort_exceptions)),
    )
