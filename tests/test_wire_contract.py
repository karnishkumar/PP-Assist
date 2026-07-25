"""The browser's view of the wire format, checked against the server's.

``frontend/src/api/types.ts`` hand-writes TypeScript mirrors of the response
bodies rather than generating them from the OpenAPI schema. That is a deliberate
trade -- a short, readable list a reviewer can hold in their head, for the same
reason :mod:`backend.schemas` writes :class:`~backend.schemas.QueryResponse` out
field by field instead of deriving it from
:class:`~ppassist.types.PipelineResult` -- and the cost of hand-writing is
exactly what this module pays back: generated types cannot drift, hand-written
ones can.

Two different things are checked here, and only one of them is about
convenience.

*Field-name agreement* is the ordinary half. A field added to a response model
without a corresponding entry in the interface would reach the browser as
``undefined`` at the first property access, which in a React tree surfaces as a
blank panel rather than an error.

*The absence of a mapping* is the half that matters. No interface may declare a
``mapping`` field, because a frontend type that named one would be evidence
somebody intended the server to send it. The Python suite already proves the
server does not; this asserts the client never learned to expect it.

The parser here is deliberately crude -- a regex over ``export interface``
blocks. A real TypeScript parser would be a dependency, in Python, to read a
file whose relevant content is one identifier per line. If the file's formatting
changes enough to defeat this, :func:`test_every_declared_interface_was_found`
fails rather than the checks silently passing over nothing.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from pydantic import BaseModel

from backend.schemas import (
    AcceptedSuggestion,
    AnalyzeRequest,
    AnalyzeResponse,
    DeleteParticipantResponse,
    DeleteSessionResponse,
    HealthResponse,
    QueryRequest,
    QueryResponse,
    ReformulateRequest,
    ReformulateResponse,
    SetupProviderRequest,
    SetupStatusResponse,
    StudyConsentRequest,
    StudyEventRequest,
    StudyEventResponse,
    Suggestion,
)
from ppassist.types import EntityLabel, RiskScore, Span

TYPES_FILE = Path(__file__).resolve().parents[1] / "frontend" / "src" / "api" / "types.ts"

_INTERFACE = re.compile(r"^export interface (?P<name>\w+) \{(?P<body>[^}]*)\}", re.MULTILINE)
_FIELD = re.compile(r"^\s{2}(?P<name>\w+)\??:", re.MULTILINE)

#: Interface name -> the pydantic model it mirrors.
MIRRORED: dict[str, type[BaseModel]] = {
    "Span": Span,
    "RiskScore": RiskScore,
    "HealthResponse": HealthResponse,
    "AnalyzeRequest": AnalyzeRequest,
    "AnalyzeResponse": AnalyzeResponse,
    "Suggestion": Suggestion,
    "ReformulateRequest": ReformulateRequest,
    "ReformulateResponse": ReformulateResponse,
    "QueryRequest": QueryRequest,
    "QueryResponse": QueryResponse,
    "SetupStatusResponse": SetupStatusResponse,
    "SetupProviderRequest": SetupProviderRequest,
    "DeleteSessionResponse": DeleteSessionResponse,
    "AcceptedSuggestion": AcceptedSuggestion,
    "StudyConsentRequest": StudyConsentRequest,
    "StudyEventRequest": StudyEventRequest,
    "StudyEventResponse": StudyEventResponse,
    "DeleteParticipantResponse": DeleteParticipantResponse,
}


def parse_interfaces() -> dict[str, set[str]]:
    """Return ``{interface name: field names}`` from the TypeScript source."""
    source = TYPES_FILE.read_text(encoding="utf-8")
    return {
        match.group("name"): set(_FIELD.findall(match.group("body")))
        for match in _INTERFACE.finditer(source)
    }


def test_the_frontend_types_file_exists() -> None:
    """Fail loudly rather than skipping, so a move cannot disable this module."""
    assert TYPES_FILE.is_file(), f"expected the frontend wire types at {TYPES_FILE}"


def test_every_declared_interface_was_found() -> None:
    """Guard the crude parser: if it stops matching, these tests must not pass vacuously."""
    parsed = parse_interfaces()
    missing = sorted(set(MIRRORED) - set(parsed))
    assert not missing, f"the parser found no interface for: {missing}"
    for name in MIRRORED:
        assert parsed[name], f"{name} parsed with no fields at all"


@pytest.mark.parametrize("interface", sorted(MIRRORED))
def test_the_interface_matches_the_model_field_for_field(interface: str) -> None:
    """The browser expects exactly the fields the server declares -- no more, no fewer."""
    parsed = parse_interfaces()[interface]
    expected = set(MIRRORED[interface].model_fields)

    assert parsed == expected, (
        f"{interface} in {TYPES_FILE.name} has drifted from "
        f"{MIRRORED[interface].__name__}.\n"
        f"  only in TypeScript: {sorted(parsed - expected)}\n"
        f"  only in Python:     {sorted(expected - parsed)}"
    )


def test_no_frontend_type_declares_a_mapping() -> None:
    """The strong form. A client type naming a mapping would mean somebody meant to send one.

    Checked across *every* interface in the file rather than only the mirrored
    ones, so a new type added later is covered without this list being updated.
    """
    for name, fields in parse_interfaces().items():
        assert "mapping" not in fields, (
            f"{name} declares a `mapping` field. The placeholder-to-original "
            f"lookup must never cross the API boundary; see backend/schemas.py."
        )


def test_the_frontend_knows_every_entity_label_the_core_models() -> None:
    """The educational copy has to cover the vocabulary, or a tooltip falls back to generic text.

    A label the interface has no descriptor for still renders -- it is treated
    cautiously rather than dropped, which is the same choice the scorer makes
    for an unmodelled label. This asserts the *modelled* vocabulary is complete,
    so the fallback stays reserved for genuinely unanticipated labels.
    """
    source = TYPES_FILE.read_text(encoding="utf-8")
    listed = set(re.findall(r'^  "(?P<label>[A-Z_]+)",$', source, re.MULTILINE))
    expected = {label.value for label in EntityLabel}
    assert listed == expected, (
        f"KNOWN_ENTITY_LABELS has drifted from EntityLabel.\n"
        f"  only in TypeScript: {sorted(listed - expected)}\n"
        f"  only in Python:     {sorted(expected - listed)}"
    )
