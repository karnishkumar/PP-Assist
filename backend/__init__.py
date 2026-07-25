"""HTTP adapter over the PP-Assist core.

A FastAPI application exposing :mod:`ppassist` over REST, and nothing more:
detection, scoring, policy and sanitization all live in the core, where the
benchmarks can reach them. Dependencies flow one way -- ``backend`` imports
``ppassist``, never the reverse.

Modules
-------
``app``
    The application and its routes. :func:`~backend.app.create_app` builds one;
    :data:`~backend.app.app` is the instance ``uvicorn`` serves.
``schemas``
    Request and response bodies, written out field by field so the wire format
    is an explicit list rather than whatever the core types happen to hold.
``sessions``
    In-memory pseudonym mappings, bounded in size and lifetime.
``settings``
    Configuration that belongs to the HTTP layer and affects no result.

Importing this package does not open a database, load spaCy or contact a
provider; all of that happens when the application's lifespan runs.
"""

from __future__ import annotations

__all__: list[str] = []
