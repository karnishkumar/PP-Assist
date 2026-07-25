"""Measuring how similar two versions of a query are, and being honest about what that means.

:mod:`eval.utility_eval` needs to compare a raw query with its sanitized form.
Two backends can do that, and they answer different questions, so the one that
ran is recorded on every number it produces.

``tfidf`` (always available)
    Cosine similarity between TF-IDF vectors, fitted on the corpus being
    evaluated. This is a **lexical** measure. ``[EMAIL_1]`` shares no token with
    ``ada@example.com``, so what it really reports is how much of the query's
    wording is untouched. Calling that "meaning survival" would be a claim the
    method cannot support, and this module deliberately names it *lexical
    retention* instead.
``embedding`` (only if ``sentence-transformers`` is installed)
    Cosine similarity between sentence embeddings, which does capture some
    semantic relatedness. It is **not** a pinned dependency of this project and
    is not installed in the verified environment, so any figure produced with it
    has to state the model and cannot be reproduced from ``requirements.txt``
    alone.

Neither is a utility measurement
---------------------------------
Utility is whether a sanitized query still gets a *useful answer*. Similarity
between two strings is a proxy chosen because it needs no model and no human,
and a high value is necessary for utility rather than sufficient for it: a query
can keep almost all of its wording and still have lost the one detail the answer
depended on. The only direct evidence available here is the optional
LLM-as-judge arm in :mod:`eval.utility_eval`, and that has its own limitations
recorded there.

A raw similarity number also means very little without a reference point, which
is why :mod:`eval.utility_eval` reports mismatched pairs beside matched ones: if
two unrelated queries already score 0.4 on this corpus, a matched score of 0.8 is
a much weaker result than it looks.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

__all__ = [
    "DEFAULT_EMBEDDING_MODEL",
    "EmbeddingSimilarity",
    "SimilarityBackend",
    "TfidfSimilarity",
    "get_backend",
]

DEFAULT_EMBEDDING_MODEL = "all-MiniLM-L6-v2"
"""Model used when the optional embedding backend is available.

A default for availability, not a validated choice: nothing here has compared it
against another model, and it must not be described as tuned.
"""


class SimilarityBackend(Protocol):
    """What :mod:`eval.utility_eval` requires of a similarity implementation.

    Structural rather than nominal, matching the approach in
    :mod:`ppassist.llm.base`, so a test double needs only these two members.
    """

    @property
    def name(self) -> str:
        """Short identifier recorded on every row this backend produces."""
        ...

    def describe(self) -> str:
        """Return a sentence naming the method precisely enough to reproduce it."""
        ...

    def similarities(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        """Return the cosine similarity of each pair, in order."""
        ...


class TfidfSimilarity:
    """Cosine similarity between TF-IDF vectors fitted on the texts being compared.

    Parameters
    ----------
    ngram_range
        Word n-gram range. Bigrams are included so that word order carries a
        little weight; a pure unigram model would score a shuffled sentence as
        identical.

    Notes
    -----
    The vectoriser is fitted on **every** text passed to
    :meth:`similarities`, both sides of every pair together. That makes the
    resulting numbers corpus-relative: a term's weight depends on how often it
    appears across this split, so a score computed on one corpus is not
    comparable with a score computed on another. This is a property of TF-IDF
    rather than a defect, but it means the figure belongs with its corpus
    fingerprint and cannot be quoted on its own.

    Fitting on the sanitized texts as well as the raw ones is deliberate: a
    vectoriser that had never seen a placeholder would drop every one of them as
    out-of-vocabulary, and the sanitized side would be scored as though those
    positions were empty rather than replaced.
    """

    def __init__(self, ngram_range: tuple[int, int] = (1, 2)) -> None:
        self._ngram_range = ngram_range

    @property
    def name(self) -> str:
        """Identifier recorded on every row."""
        return "tfidf"

    def describe(self) -> str:
        """Name the method precisely enough to reproduce it."""
        low, high = self._ngram_range
        return (
            f"TF-IDF cosine, word {low}-{high} grams, fitted on the evaluated corpus "
            "(lexical retention, not semantic similarity)"
        )

    def similarities(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        """Return the cosine similarity of each pair.

        Parameters
        ----------
        pairs
            ``(left, right)`` texts.

        Returns
        -------
        list[float]
            One similarity per pair, in ``[0, 1]``, in the order given.
        """
        if not pairs:
            return []

        from sklearn.feature_extraction.text import TfidfVectorizer

        left = [pair[0] for pair in pairs]
        right = [pair[1] for pair in pairs]
        vectoriser = TfidfVectorizer(ngram_range=self._ngram_range)
        matrix = vectoriser.fit_transform(left + right)

        # TfidfVectorizer L2-normalises its rows, so the cosine is the dot
        # product and no second normalisation step is needed.
        count = len(pairs)
        products = matrix[:count].multiply(matrix[count:]).sum(axis=1)
        return [float(value) for value in products.flat]


class EmbeddingSimilarity:
    """Cosine similarity between sentence-transformer embeddings.

    Parameters
    ----------
    model_name
        Model to load. Recorded in :meth:`describe`, because an embedding number
        without its model is not reproducible.

    Raises
    ------
    ImportError
        If ``sentence-transformers`` is not installed. Raised at construction
        rather than at first use, so a run that asked for this backend fails
        before it has produced a table of numbers from a different one.

    Notes
    -----
    ``sentence-transformers`` is **not** in ``requirements.txt``: it pulls in
    PyTorch, it is not installed in the environment this project's numbers were
    verified on, and adding an unpinned dependency to a reproducibility artifact
    would be worse than reporting the lexical measure honestly. Loading a model
    also downloads weights from the network on first use, which every other part
    of this repository is built to avoid.
    """

    def __init__(self, model_name: str = DEFAULT_EMBEDDING_MODEL) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - depends on the environment
            msg = (
                "sentence-transformers is not installed; it is an optional extra rather "
                "than a pinned dependency. Use --similarity tfidf, or install it and "
                "record the version alongside any number it produces."
            )
            raise ImportError(msg) from exc

        self._model_name = model_name
        self._model = SentenceTransformer(model_name)

    @property
    def name(self) -> str:
        """Identifier recorded on every row."""
        return "embedding"

    def describe(self) -> str:
        """Name the method precisely enough to reproduce it."""
        return (
            f"sentence-transformers cosine, model {self._model_name} "
            "(optional dependency, not pinned in requirements.txt)"
        )

    def similarities(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        """Return the cosine similarity of each pair.

        Parameters
        ----------
        pairs
            ``(left, right)`` texts.

        Returns
        -------
        list[float]
            One similarity per pair, in the order given.
        """
        if not pairs:
            return []

        import numpy as np

        left = self._model.encode([pair[0] for pair in pairs], normalize_embeddings=True)
        right = self._model.encode([pair[1] for pair in pairs], normalize_embeddings=True)
        return [float(value) for value in np.sum(np.asarray(left) * np.asarray(right), axis=1)]


def get_backend(choice: str = "auto") -> SimilarityBackend:
    """Return the similarity backend named by ``choice``.

    Parameters
    ----------
    choice
        ``tfidf``, ``embedding``, or ``auto`` to prefer embeddings and fall back
        to TF-IDF when they are unavailable.

    Returns
    -------
    SimilarityBackend
        The backend. Its :meth:`~SimilarityBackend.name` is recorded on every row
        it produces, so a results file always says which one ran -- the fallback
        must never be invisible in the output.

    Raises
    ------
    ValueError
        If ``choice`` is not one of the three.

    Examples
    --------
    >>> get_backend("tfidf").name
    'tfidf'
    """
    if choice == "tfidf":
        return TfidfSimilarity()
    if choice == "embedding":
        return EmbeddingSimilarity()
    if choice == "auto":
        try:
            return EmbeddingSimilarity()
        except ImportError:
            return TfidfSimilarity()
    msg = f"unknown similarity backend {choice!r}; expected tfidf, embedding or auto"
    raise ValueError(msg)
