"""A backend that answers without a network, for tests, demos and ablations.

Not a test fixture living in the wrong place. It is selectable as
``LLM_PROVIDER=mock`` because three things in this project need a working
pipeline and no provider: the offline test suite, a demo on a machine with no
key and no local model, and any phase-10 measurement of the non-model stages
(detection, scoring, sanitisation, and the latency of each) where a real call
would only add variance to a number it cannot influence.

It cannot be mistaken for a model
---------------------------------
Every canned reply contains :data:`MOCK_NOTICE` verbatim, and
:meth:`~ppassist.llm.base.BaseClient.describe` reports the provider as
``mock``, which :attr:`ppassist.types.PipelineResult.provider` records. A
transcript, a log row and a results table therefore each carry the fact
independently. That redundancy is the point: the failure this guards against is
a mock run reaching the dissertation as evidence about a model, and one marker
in one place would not survive being copied into a table.

Recording what it was sent
--------------------------
:attr:`MockClient.calls` keeps every prompt. That is what lets a test assert the
strongest privacy property this project has -- that with ``privacy_on`` the raw
query never reached the client -- against the actual argument, rather than
against the pipeline's own account of what it sent.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable

from ppassist.llm.base import BaseClient, LLMResponseError

__all__ = ["MOCK_NOTICE", "MockCall", "MockClient"]

MOCK_NOTICE = "no model was called"
"""Marker present in every canned reply. See the module docstring."""

_PLACEHOLDER_RE = re.compile(r"\[[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)*_\d+\]")
"""Matches the placeholders :func:`ppassist.reformulation.strategies.redact` emits.

Reproduced from the shape of
:data:`~ppassist.reformulation.strategies.PLACEHOLDER_TEMPLATE` rather than
imported: :mod:`ppassist.llm` must not depend on the reformulation module, and a
mock that quoted placeholders back only because it shared code with the thing
that made them would not be testing the round trip at all.
"""


class MockCall(tuple[str, str | None]):
    """One recorded call: the prompt, and the system instruction if there was one.

    A named tuple subclass so ``call.prompt`` reads clearly in a test assertion
    while ``prompt, system = call`` still works.
    """

    __slots__ = ()

    def __new__(cls, prompt: str, system: str | None = None) -> MockCall:
        """Record one call."""
        return super().__new__(cls, (prompt, system))

    @property
    def prompt(self) -> str:
        """The prompt the client was given."""
        return self[0]

    @property
    def system(self) -> str | None:
        """The system instruction, if any."""
        return self[1]


class MockClient(BaseClient):
    """Deterministic offline backend.

    Parameters
    ----------
    responses
        Replies to return in order, one per call. When the list runs out the
        client raises rather than silently repeating itself -- a scripted test
        that makes an unexpected extra call should fail loudly, and a silent
        repeat would hide exactly the case
        :meth:`~ppassist.llm.base.BaseClient.complete_json` exists to bound.
    handler
        A function of ``(prompt, system)`` used instead of a script, for a mock
        whose reply depends on what it was asked.
    model
        Recorded in :meth:`describe`. Defaults to ``canned``, which is not a
        model anyone has.

    Attributes
    ----------
    calls
        Every call made, in order.

    Examples
    --------
    With no script it echoes the placeholders it was sent, which is what makes
    an end-to-end re-hydration test meaningful:

    >>> client = MockClient()
    >>> reply = client.complete("Summarise the contract for [PERSON_1].")
    >>> "[PERSON_1]" in reply, MOCK_NOTICE in reply
    (True, True)
    """

    provider = "mock"

    def __init__(
        self,
        responses: Iterable[str] | None = None,
        handler: Callable[[str, str | None], str] | None = None,
        model: str = "canned",
    ) -> None:
        super().__init__(model=model, max_retries=0)
        self._responses = list(responses) if responses is not None else None
        self._handler = handler
        self.calls: list[MockCall] = []

    def _generate(self, prompt: str, system: str | None) -> str:
        """Return the next scripted reply, the handler's reply, or a canned one."""
        self.calls.append(MockCall(prompt, system))

        if self._handler is not None:
            return self._handler(prompt, system)

        if self._responses is not None:
            if not self._responses:
                msg = f"mock client ran out of scripted responses after {len(self.calls)} call(s)"
                raise LLMResponseError(msg)
            return self._responses.pop(0)

        return canned_reply(prompt)


def canned_reply(prompt: str) -> str:
    """Build the default reply for ``prompt``.

    Quotes back every placeholder in the prompt, so that de-pseudonymisation has
    something real to restore, and states that no model was involved.

    Parameters
    ----------
    prompt
        The prompt the client was given.

    Returns
    -------
    str
        A reply containing every placeholder found, in order of appearance,
        without duplicates.

    Examples
    --------
    >>> canned_reply("Contact [EMAIL_1] and [EMAIL_1] again")
    'Mock reply regarding [EMAIL_1]. This is canned text: no model was called.'
    """
    seen: list[str] = []
    for match in _PLACEHOLDER_RE.findall(prompt):
        if match not in seen:
            seen.append(match)

    subject = f" regarding {', '.join(seen)}" if seen else ""
    return f"Mock reply{subject}. This is canned text: {MOCK_NOTICE}."
