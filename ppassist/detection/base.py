"""The contract every detection layer implements.

Keeping the contract this narrow -- text in, spans out -- is what lets the
layers be unit-tested in isolation and injected into
:func:`ppassist.detection.detect` rather than hard-wired into it. A layer that
needs configuration takes it in ``__init__``; :meth:`Detector.detect` itself is
a pure function of the text so that a test can call it without arranging any
surrounding state.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from ppassist.types import Span

__all__ = ["Detector"]


@runtime_checkable
class Detector(Protocol):
    """One detection layer: raw text in, candidate spans out.

    Implementations must satisfy three properties, because
    :mod:`ppassist.detection.merge` and the evaluation harness both rely on
    them:

    1. **Offsets index the original text.** ``text[span.start:span.end] ==
       span.text`` for every span returned. :class:`~ppassist.types.Span`
       enforces the length half of this; the layer is responsible for the rest.
    2. **Every span is stamped with :attr:`name`.** Evaluation compares layers
       against each other, which is impossible if a span cannot be attributed.
    3. **Deterministic.** The same text yields the same spans in the same
       order. Layers that call a stochastic model must pin its sampling
       parameters.

    Overlapping and duplicate spans are expected and are *not* a layer's
    problem to solve -- resolving them across layers is what
    :func:`ppassist.detection.merge.merge_spans` is for.
    """

    @property
    def name(self) -> str:
        """Stable identifier stamped onto every span this layer produces."""
        ...

    def detect(self, text: str) -> list[Span]:
        """Find candidate sensitive spans in ``text``.

        Parameters
        ----------
        text
            The raw query, exactly as the user typed it.

        Returns
        -------
        list[Span]
            Candidate spans, which may overlap one another and may repeat
            spans found by other layers.
        """
        ...
