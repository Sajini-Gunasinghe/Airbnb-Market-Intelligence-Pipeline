
import functools
import logging
import time

logger = logging.getLogger("retry")


def with_retry(max_attempts: int = 3, initial_backoff: float = 1.0,
                backoff_multiplier: float = 2.0, exceptions: tuple = (Exception,)):
    """
    Decorator that retries a function call on failure with exponential backoff.

    max_attempts: total attempts including the first (e.g. 3 = 1 try + 2 retries)
    initial_backoff: seconds to wait before the first retry
    backoff_multiplier: multiply the wait time by this after each failed attempt
    exceptions: tuple of exception types that should trigger a retry. Anything
        else propagates immediately -- we don't want to silently retry on a
        programming error (e.g. a KeyError from a config typo), only on
        genuinely transient problems (network, I/O).
    """
    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            attempt = 1
            delay = initial_backoff
            last_exc = None
            while attempt <= max_attempts:
                try:
                    return func(*args, **kwargs)
                except exceptions as e:
                    last_exc = e
                    if attempt == max_attempts:
                        logger.error(f"{func.__name__} failed after {attempt} attempt(s): {e}")
                        raise
                    logger.warning(
                        f"{func.__name__} failed on attempt {attempt}/{max_attempts} "
                        f"({e.__class__.__name__}: {e}) -- retrying in {delay:.1f}s"
                    )
                    time.sleep(delay)
                    delay *= backoff_multiplier
                    attempt += 1
            raise last_exc  # pragma: no cover -- unreachable, loop always returns or raises
        return wrapper
    return decorator
