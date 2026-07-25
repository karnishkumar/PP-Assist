"""One trip through PP-Assist: detect, score, sanitize, send, re-hydrate.

The four stages already exist and are already tested in isolation. This module
does nothing they cannot; what it adds is the ordering, the timing, and the one
decision none of them can make alone -- **what text is allowed to leave the
machine**.

Baseline mode is a control, not a bypass
----------------------------------------
``privacy_on=False`` sends the raw query, which is the point: it is the control
arm the privacy-versus-utility comparison in phase 10 is measured against. What
it does *not* do is skip detection and scoring. Those still run, so a baseline
record says exactly what would have been protected had the feature been on, and
the two arms become comparable query by query rather than only in aggregate. A
baseline that saved nothing but the answer would leave the comparison with no
denominator.

The semantic layer is off by default here too
---------------------------------------------
``use_semantic`` defaults to ``False``, the same as
:func:`ppassist.detection.detect`. The phase-5 brief specified ``True``, and it
was built that way first; the consequence was that a plain ``run_pipeline(query)``
on a machine with a hosted provider configured sent the raw query to that
provider *before* sanitization ran, so the protection this tool exists to provide
did not apply to the call that mattered. A default that contradicts the project's
headline invariant is not a defensible thing to explain in a dissertation, and
two entry points disagreeing about the same flag is worse: a reader would have to
know which one they were looking at to know whether their data left the machine.
Enabling it is now an explicit argument *and* an explicit setting -- see
:func:`ppassist.llm.get_raw_text_client`.

What is caught, and what is not
-------------------------------
Only the provider call is caught. A detector or a sanitizer raising propagates,
because the alternative is worse than an error: an exception swallowed in stage
one yields zero spans, which sanitization would faithfully honour by sending the
raw query onward with ``privacy_on=True`` still set. A broken privacy tool must
never look like a clean query -- the same rule
:func:`ppassist.detection.detect` states for its own layers. A provider being
down has no such failure mode: there is simply no answer, the risk analysis is
still worth showing, and the result says why.

The boundary check
------------------
After sanitization, any detected value still present in the outgoing text is a
value this system *knew about* and is about to disclose. Its only cause, once
sanitization's own preconditions hold, is a detector finding a value in one
place and missing a repeat of it elsewhere. The sanitizer warns rather than
raises -- correctly, since it is a library and a recall gap should not become an
outage. Here, at the boundary itself, the default is to decline the call: the
user asked for privacy, and this is the last point at which honouring that is
still possible. It is a refusal recorded in
:attr:`~ppassist.types.PipelineResult.blocked`, not an exception, and
``block_on_leak=False`` turns it into a warning for the ablation that needs to
measure what would have leaked.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Sequence
from typing import TypeVar

from ppassist.detection import Detector, SemanticDetector, default_detectors, detect
from ppassist.llm import LLMClient, LLMError, get_client
from ppassist.reformulation import Sanitizer, de_pseudonymize, residual_leaks, sanitize
from ppassist.scoring import score_detection
from ppassist.types import PipelineResult, ReformulationStrategy

__all__ = ["DEFAULT_SYSTEM_PROMPT", "Pipeline", "run_pipeline"]

logger = logging.getLogger(__name__)

T = TypeVar("T")

DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful assistant. Answer the user's question directly and "
    "concisely. Some details may have been replaced with placeholders such as "
    "[PERSON_1] or with general descriptions such as 'an address in the UK'. "
    "Treat them as given, answer around them, and do not ask for the real "
    "values."
)
"""System instruction sent with every query.

Its second half is doing privacy work rather than prompt-engineering work. A
model shown ``[EMAIL_1]`` with no explanation frequently replies asking for the
real address, which converts a successful sanitization into a failed
interaction and would show up in a utility measurement as the sanitizer's fault.

It is a **guess**, not a tuned prompt. Nothing in this repository has yet
measured whether it helps, by how much, or whether a different wording helps
more; that is phase-10 work, and until it is done this string must not be
described as validated.
"""


def _timed(work: Callable[[], T]) -> tuple[T, float]:
    """Run ``work`` and return its result with the elapsed milliseconds."""
    started = time.perf_counter()
    value = work()
    return value, (time.perf_counter() - started) * 1000.0


class Pipeline:
    """Runs queries through every stage, holding the pieces that are reusable.

    Use this over :func:`run_pipeline` whenever more than one query is coming:
    it keeps one client, so a connection pool is reused, and one detector stack,
    so Presidio and spaCy load once instead of per query. On a corpus that is
    the difference between seconds and minutes.

    What it does **not** share by default is the reformulation session. Each
    query is sanitized in its own, exactly as
    :func:`~ppassist.reformulation.sanitizer.sanitize` documents, so one row of
    an evaluation cannot influence the next through accumulated placeholder
    numbering. A conversation wants the opposite -- the same person named the
    same way in every turn -- and asks for it explicitly by passing a
    ``sanitizer``.

    Parameters
    ----------
    client
        LLM backend. Defaults to :func:`ppassist.llm.get_client`, resolved on
        first use so that constructing a pipeline never touches the network or
        requires a key. Pass one explicitly in tests.
    policy
        Label-to-strategy table for sanitization. Defaults to
        :data:`~ppassist.reformulation.strategies.DEFAULT_POLICY`. Ignored when
        ``sanitizer`` is given, which carries its own.
    seed
        Seed for surrogates. Defaults to the global ``SEED``.
    system_prompt
        Instruction sent with every query. See :data:`DEFAULT_SYSTEM_PROMPT`.
    detectors
        Detection layers to run instead of the standard stack. Injection point
        for ablations and for tests that must not load spaCy.
    sanitizer
        A :class:`~ppassist.reformulation.sanitizer.Sanitizer` whose session
        persists across queries, for a conversation.
    block_on_leak
        Decline the provider call when a detected value would still cross the
        boundary. See the module docstring; turn it off only to measure what
        would have leaked.
    """

    def __init__(
        self,
        client: LLMClient | None = None,
        policy: dict[str, ReformulationStrategy] | None = None,
        *,
        seed: int | None = None,
        system_prompt: str | None = DEFAULT_SYSTEM_PROMPT,
        detectors: Sequence[Detector] | None = None,
        sanitizer: Sanitizer | None = None,
        block_on_leak: bool = True,
    ) -> None:
        self.policy = policy
        self.seed = seed
        self.system_prompt = system_prompt
        self.detectors = None if detectors is None else list(detectors)
        self.sanitizer = sanitizer
        self.block_on_leak = block_on_leak
        self._client = client
        self._client_resolved = client is not None

    def _resolve_client(self) -> LLMClient | None:
        """Return the client, building the configured one on first use.

        Returns ``None`` when no client can be built -- no API key, no local
        server configured, an unknown provider. That is a supported way to run:
        detection, scoring and sanitization all still happen, and the result
        carries the reason there is no answer.
        """
        if self._client_resolved:
            return self._client
        self._client_resolved = True
        try:
            self._client = get_client()
        except LLMError as exc:
            logger.warning("no LLM client available; running detection only: %s", exc)
            self._client = None
        return self._client

    def _layers(self, use_semantic: bool) -> tuple[list[Detector], bool]:
        """Build the detector stack and report whether the semantic layer is live.

        The second value is not merely ``use_semantic``. The semantic layer
        fails open, so an enabled layer with no client behaves exactly like one
        that found nothing, and a result claiming the raw query went to a
        provider when it did not -- or the reverse -- would misreport the single
        most important fact about the run.
        """
        if self.detectors is not None:
            layers = list(self.detectors)
        else:
            layers = default_detectors(use_semantic)
        live = any(isinstance(layer, SemanticDetector) and layer.available for layer in layers)
        return layers, live

    def run(
        self,
        query: str,
        *,
        privacy_on: bool = True,
        use_semantic: bool = False,
    ) -> PipelineResult:
        """Run one query through every stage.

        Parameters
        ----------
        query
            The raw query, exactly as the user typed it.
        privacy_on
            Sanitize before sending. ``False`` is the baseline control: the raw
            query goes to the provider, while detection and scoring still run so
            the record says what was disclosed.
        use_semantic
            Enable the LLM detection layer. Off by default, matching
            :func:`ppassist.detection.detect`.

            .. warning::
               This layer sends the **raw** query to a provider *before*
               sanitization, so enabling it moves the network boundary in front
               of the thing that protects it. Asking for it here is necessary
               but not sufficient: the layer also needs
               ``ALLOW_RAW_QUERY_TO_PROVIDER``, without which it stays
               unavailable and contributes nothing. See
               :func:`ppassist.llm.get_raw_text_client`.
               :attr:`~ppassist.types.PipelineResult.semantic_used` records what
               actually happened, which is not the same question as what was
               asked for.

        Returns
        -------
        PipelineResult
            Every stage's output, with per-stage timings.

        Raises
        ------
        Exception
            Whatever detection or sanitization raises. Only the provider call is
            caught -- see the module docstring.
        """
        timings: dict[str, float] = {}
        overall = time.perf_counter()

        layers, semantic_used = self._layers(use_semantic)
        detection, timings["detect"] = _timed(lambda: detect(query, detectors=layers))
        risk, timings["score"] = _timed(lambda: score_detection(detection))

        result = PipelineResult(
            raw_query=query,
            privacy_on=privacy_on,
            spans=list(detection.spans),
            risk=risk,
            semantic_used=semantic_used,
        )

        if privacy_on:
            sanitization, timings["sanitize"] = _timed(
                lambda: (
                    self.sanitizer.sanitize(query, detection)
                    if self.sanitizer is not None
                    else sanitize(query, detection, self.policy, seed=self.seed)
                )
            )
            result.sanitized_query = sanitization.sanitized_query
            result.mapping = sanitization.mapping
            result.reformulations = sanitization.reformulations
            result.residual_leaks = residual_leaks(
                sanitization.sanitized_query, sanitization.reformulations
            )

        self._send(result, timings)

        timings["total"] = (time.perf_counter() - overall) * 1000.0
        result.timings_ms = timings
        return result

    def _send(self, result: PipelineResult, timings: dict[str, float]) -> None:
        """Call the provider and re-hydrate the answer, or record why neither happened.

        Mutates ``result`` in place: it already holds everything the caller
        wants even when this stage produces nothing, and returning a second
        object would invite the two drifting apart.
        """
        if result.residual_leaks and self.block_on_leak:
            labels = sorted({span.entity_type for span in result.residual_leaks})
            result.blocked = True
            result.error = (
                f"not sent: {len(result.residual_leaks)} detected value(s) "
                f"({', '.join(labels)}) would still have crossed the boundary; "
                "the usual cause is an undetected repeat of a flagged value"
            )
            logger.warning("%s", result.error)
            return

        if result.residual_leaks:
            logger.warning(
                "sending %d detected value(s) because block_on_leak is off",
                len(result.residual_leaks),
            )

        client = self._resolve_client()
        if client is None:
            result.error = "no LLM client configured; ran detection, scoring and sanitization only"
            return

        described = client.describe()
        result.provider = described.get("provider")
        result.model = described.get("model")

        try:
            response, timings["llm"] = _timed(
                lambda: client.complete(result.sent_query, self.system_prompt)
            )
        except LLMError as exc:
            result.error = f"{type(exc).__name__}: {exc}"
            logger.warning("provider call failed: %s", result.error)
            return

        result.llm_response = response
        result.display_response, timings["rehydrate"] = _timed(
            lambda: de_pseudonymize(response, result.mapping)
        )


def run_pipeline(
    query: str,
    privacy_on: bool = True,
    use_semantic: bool = False,
    policy: dict[str, ReformulationStrategy] | None = None,
    *,
    client: LLMClient | None = None,
    seed: int | None = None,
    system_prompt: str | None = DEFAULT_SYSTEM_PROMPT,
    detectors: Sequence[Detector] | None = None,
    block_on_leak: bool = True,
) -> PipelineResult:
    """Run one query end to end.

    The project's top-level entry point, and a thin wrapper over
    :class:`Pipeline`. Each call builds its own pipeline, so pseudonym
    consistency spans this query and no further and the detector stack is
    rebuilt; use :class:`Pipeline` directly for a conversation or a corpus.

    Parameters
    ----------
    query
        The raw query, exactly as the user typed it.
    privacy_on
        Sanitize before sending. ``False`` is the baseline control arm.
    use_semantic
        Enable the LLM detection layer, which sends the raw query to a provider.
        Off by default, and gated by ``ALLOW_RAW_QUERY_TO_PROVIDER`` even when
        asked for. See :meth:`Pipeline.run`.
    policy
        Label-to-strategy table for sanitization.
    client
        LLM backend. Defaults to the configured provider.
    seed
        Seed for surrogates. Defaults to the global ``SEED``.
    system_prompt
        Instruction sent with the query.
    detectors
        Detection layers to run instead of the standard stack.
    block_on_leak
        Decline the provider call when a detected value would still cross the
        boundary.

    Returns
    -------
    PipelineResult
        Every stage's output. :attr:`~ppassist.types.PipelineResult.mapping` and
        :attr:`~ppassist.types.PipelineResult.display_response` hold real values
        and must not be returned by a public API endpoint.

    Examples
    --------
    Offline, with the canned backend, so the round trip is visible end to end:

    >>> from ppassist.detection import PatternDetector
    >>> from ppassist.llm.mock import MockClient
    >>> result = run_pipeline(
    ...     "Email ada@example.com about the invoice.",
    ...     client=MockClient(),
    ...     detectors=[PatternDetector()],
    ... )
    >>> result.sanitized_query
    'Email [EMAIL_1] about the invoice.'
    >>> result.display_response
    'Mock reply regarding ada@example.com. This is canned text: no model was called.'

    The baseline arm sends the query as typed, and still records what was in it:

    >>> baseline = run_pipeline(
    ...     "Email ada@example.com about the invoice.",
    ...     privacy_on=False,
    ...     client=MockClient(),
    ...     detectors=[PatternDetector()],
    ... )
    >>> baseline.sent_query, [s.entity_type for s in baseline.spans]
    ('Email ada@example.com about the invoice.', ['EMAIL'])

    Neither call sent anything anywhere before sanitizing: the semantic layer is
    off unless asked for, and asking is not enough on its own.

    >>> result.semantic_used, baseline.semantic_used
    (False, False)
    """
    pipeline = Pipeline(
        client=client,
        policy=policy,
        seed=seed,
        system_prompt=system_prompt,
        detectors=detectors,
        block_on_leak=block_on_leak,
    )
    return pipeline.run(query, privacy_on=privacy_on, use_semantic=use_semantic)
