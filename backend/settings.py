"""Configuration that belongs to the HTTP layer and to nothing else.

A second :class:`~pydantic_settings.BaseSettings` class, reading the same
``.env`` as :mod:`ppassist.config`, and the split is deliberate.

``CHANGELOG.md`` §2 forbids reading ``os.environ`` outside a settings module; this
is a settings module, so the rule holds. What it also says is that dependencies
flow ``backend`` -> ``ppassist`` and never the reverse, and a list of allowed
browser origins sitting in :class:`ppassist.config.Settings` would make the
core's configuration object describe a web server the core is not allowed to
know exists.

There is a second, more practical line in the same place. Settings in
:mod:`ppassist.config` change *results* -- the seed, the provider, the raw-text
gate -- and :func:`ppassist.logging_store.store.run_metadata` records them on
every logged row so a number can be traced to the configuration that produced
it. Nothing here changes a result; these values decide who may talk to the
server, not what it computes. That is why they are not in the row.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Annotated

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

__all__ = ["ApiSettings", "get_api_settings"]

DEFAULT_CORS_ORIGINS: tuple[str, ...] = (
    "http://localhost:5173",
    "http://127.0.0.1:5173",
)
"""Vite's dev server, on both spellings of the loopback address.

Both are needed because a browser treats them as different origins and which
one a developer types is not predictable.
"""


class ApiSettings(BaseSettings):
    """Runtime configuration for the FastAPI application."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    cors_origins: Annotated[tuple[str, ...], NoDecode] = Field(
        default=DEFAULT_CORS_ORIGINS,
        description=(
            "Browser origins allowed to call this API, comma-separated in the "
            "environment. Never '*': this server holds placeholder mappings in "
            "memory and a log of real queries on disk, so a wildcard would let "
            "any page the user has open drive it and read them back."
        ),
    )
    session_ttl_seconds: float = Field(
        default=1800.0,
        gt=0.0,
        description=(
            "How long an idle session's pseudonym mapping is kept in memory. "
            "The mapping is the artifact that undoes sanitization, so its "
            "safest lifetime is a short one."
        ),
    )
    max_sessions: int = Field(
        default=200,
        gt=0,
        description=(
            "Most sessions held at once; the least recently used is evicted "
            "beyond it. An unbounded dictionary of real personal values is a "
            "disclosure that grows with uptime."
        ),
    )

    @field_validator("cors_origins", mode="before")
    @classmethod
    def _split_origins(cls, value: object) -> object:
        """Accept ``a,b`` from the environment as well as a JSON array.

        pydantic-settings JSON-decodes a complex field (this ``tuple``) at the
        source stage, *before* any validator runs, so the natural
        ``CORS_ORIGINS=http://a,http://b`` line in ``.env`` raised a
        ``SettingsError`` and stopped the server from starting -- the exact
        failure a fresh ``cp .env.example .env`` produced. The ``NoDecode``
        marker on the field disables that pre-decode so this validator receives
        the raw environment string and can split it on commas, which is the
        documented ``.env`` spelling. A value that is already a sequence -- the
        tuple default, or a list/tuple passed in code -- is not a string and so
        passes through untouched.
        """
        if isinstance(value, str):
            return tuple(origin.strip() for origin in value.split(",") if origin.strip())
        return value


@lru_cache(maxsize=1)
def get_api_settings() -> ApiSettings:
    """Return the process-wide API settings singleton.

    Cached like :func:`ppassist.config.get_settings`, and cleared the same way
    with ``get_api_settings.cache_clear()``.

    Returns
    -------
    ApiSettings
        Validated settings for this process.
    """
    return ApiSettings()
