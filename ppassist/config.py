"""Typed application settings, loaded from the environment or ``.env``.

Every module reads configuration through :func:`get_settings` rather than
touching ``os.environ`` directly, so that tests can override a single object
and the evaluation harness can record the exact configuration a run used.
"""

from __future__ import annotations

from enum import StrEnum
from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

__all__ = [
    "DetectorMode",
    "LLMProvider",
    "RawQueryMode",
    "Settings",
    "StudyRawQueryMode",
    "get_settings",
]

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
"""Repository root, used to anchor default data and log paths."""


class LLMProvider(StrEnum):
    """Supported downstream LLM backends.

    :attr:`MOCK` is a real selectable provider, not a test fixture. It makes the
    whole pipeline runnable with no API key and no local model, which the demo
    and the offline test suite both need. Everything it returns is canned and
    says so in its own text, and :attr:`ppassist.types.PipelineResult.provider`
    records it, so no run under it can be mistaken for evidence about a model.
    """

    OPENAI = "openai"
    OLLAMA = "ollama"
    MOCK = "mock"


class DetectorMode(StrEnum):
    """Which detection layers :func:`ppassist.detection.detect` assembles.

    The mode selects a *stack*, not a single layer. The deterministic
    ``pattern`` and ``address`` layers are present in every mode, because a
    checksum-validated card number or a postcode-anchored address is a fact the
    statistical layers should never be trusted to overrule -- what changes
    between modes is the *statistical* NER layer beside them.

    Attributes
    ----------
    REGEX
        ``pattern`` + ``address`` only. No machine-learning NER at all; the
        cheapest stack and the one that needs no model download.
    PRESIDIO
        ``pattern`` + ``address`` + the off-the-shelf Presidio/spaCy layer. This
        is the **default**, and it reproduces the engine every benchmark in
        ``CHANGELOG.md`` §8-§14 was measured against, so selecting it changes
        nothing.
    TRAINED
        ``pattern`` + ``address`` + the fine-tuned token classifier from
        :mod:`ppassist.model_training`. Substitutes the custom model for
        Presidio in the statistical-NER role.
    ENSEMBLE
        ``pattern`` + ``address`` + Presidio + the trained model, reconciled by
        the existing :func:`ppassist.detection.merge.merge_spans`. The trained
        and Presidio layers vote on the same text and merge arbitrates.

    ``TRAINED`` and ``ENSEMBLE`` require both the optional training extras
    (``requirements-train.txt``) and a model on disk at
    :attr:`Settings.trained_model_path`; the layer raises a clear configuration
    error rather than failing open if either is missing, because a privacy
    tool reporting a broken detector as a clean query is the worst failure mode
    there is (see :mod:`ppassist.detection.trained_ner`).
    """

    REGEX = "regex"
    PRESIDIO = "presidio"
    TRAINED = "trained"
    ENSEMBLE = "ensemble"


class RawQueryMode(StrEnum):
    """How much of a user's own text the logging store keeps.

    The trade-off is genuine in both directions: the raw query is the most
    useful thing to log and the most sensitive thing to hold.
    :mod:`ppassist.logging_store.store` documents exactly which columns each
    mode keeps, and records the mode on every row so no row can be read under
    the wrong assumption.

    :attr:`PLAIN` is the default because the evaluation this artifact exists to
    support needs the raw query -- it is what detection recall and baseline
    disclosure are measured against -- and because a default everybody
    immediately overrides protects nobody. Choosing it is a decision to be
    recorded in a study's paperwork, not a safe fallback.

    Note that none of the three makes a row anonymous: the sanitized query is
    kept under every mode and detection has known recall gaps.
    """

    PLAIN = "plain"
    HASH = "hash"
    OMIT = "omit"


class StudyRawQueryMode(StrEnum):
    """How much of a *study participant's* query text the study log keeps.

    Deliberately narrower than :class:`RawQueryMode`: there is **no** ``plain``
    member, and there never may be. Usability-study telemetry is collected from
    identifiable human participants under a consent agreement, so retaining
    their raw input in clear text is not offered as a choice -- the study
    logging path has no column that could hold it (see
    :mod:`ppassist.logging_store.study`). This is the structural counterpart to
    the mapping having no column in the interaction store.

    :attr:`HASH` keeps an unsalted SHA-256 of the query so that a participant's
    repeated queries can be matched across their tasks. It is **not**
    anonymisation -- an unsalted digest of a short query falls to a dictionary
    attack, exactly as :mod:`ppassist.logging_store.store` says of the same
    mechanism. :attr:`OMIT` keeps nothing at all and is the default, because
    data minimisation is the right default for human-subjects data and a study
    should have to opt *in* to keeping anything.
    """

    HASH = "hash"
    OMIT = "omit"


class Settings(BaseSettings):
    """Runtime configuration for PP-Assist.

    Values come from, in order of precedence: constructor arguments, process
    environment variables, then the ``.env`` file at the repository root.
    See ``.env.example`` for the variables a fresh checkout needs.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    openai_api_key: str | None = Field(
        default=None,
        description="API key for the OpenAI provider; unused when LLM_PROVIDER=ollama.",
    )
    llm_provider: LLMProvider = Field(
        default=LLMProvider.OPENAI,
        description="Which downstream LLM backend the pipeline calls.",
    )
    ollama_host: str = Field(
        default="http://127.0.0.1:11434",
        description=(
            "Base URL of the local Ollama server. The loopback IP, not 'localhost': "
            "on Windows 'localhost' resolves to IPv6 ::1 first, Ollama listens on "
            "IPv4 only, and the client then pays a ~2.4s failover on every request "
            "(measured 2632ms against 242ms) while short readiness probes time out "
            "and report a running server as down."
        ),
    )
    openai_model: str = Field(
        default="gpt-4o-mini",
        description="Model requested from the OpenAI provider.",
    )
    ollama_model: str = Field(
        default="llama3",
        description="Model requested from the Ollama provider; must be pulled locally first.",
    )
    llm_temperature: float = Field(
        default=0.0,
        ge=0.0,
        description=(
            "Sampling temperature. Zero by default because this is a research "
            "artifact, but note that it reduces rather than removes provider "
            "non-determinism; see ppassist.llm.base."
        ),
    )
    llm_timeout_seconds: float = Field(
        default=30.0,
        gt=0.0,
        description="Per-request timeout, in seconds, applied to every provider call.",
    )
    llm_max_retries: int = Field(
        default=2,
        ge=0,
        description=(
            "Retries after the first attempt, for transient failures only. "
            "Vendor SDK retries are disabled so this is the only retry policy "
            "in effect and measured latency stays attributable."
        ),
    )
    allow_raw_query_to_provider: bool = Field(
        default=False,
        description=(
            "Permit the two components that must read a query before it is "
            "sanitized -- semantic detection and LLM rewriting -- to obtain the "
            "configured provider. False, the default, disables both rather than "
            "relaxing the project's core invariant by accident. Ignored when "
            "LLM_PROVIDER=mock, which sends nothing anywhere. Record it "
            "alongside any result: it is what decides whether raw text left the "
            "machine. See ppassist.llm.get_raw_text_client."
        ),
    )
    seed: int = Field(
        default=42,
        description="Global random seed; every stochastic component derives from it.",
    )

    spacy_model: str = Field(
        default="en_core_web_lg",
        description="spaCy pipeline used by the NER-based detectors.",
    )
    detector_mode: DetectorMode = Field(
        default=DetectorMode.PRESIDIO,
        description=(
            "Which detection stack ppassist.detection.detect assembles: regex, "
            "presidio, trained or ensemble. Presidio is the default and "
            "reproduces the engine every committed benchmark was measured "
            "against; trained and ensemble additionally require the optional "
            "training extras and a model at TRAINED_MODEL_PATH. See "
            "ppassist.config.DetectorMode."
        ),
    )
    trained_model_path: Path = Field(
        default=PROJECT_ROOT / "models" / "ppassist-detector",
        description=(
            "Directory holding the fine-tuned token-classification model, its "
            "tokenizer and label map, as written by "
            "ppassist.model_training.train. Read only when detector_mode is "
            "trained or ensemble. Gitignored: a build product regenerable from "
            "the seeded training run, not source."
        ),
    )
    enron_corpus_path: Path | None = Field(
        default=None,
        description=(
            "Local copy of an extracted Enron maildir tree, read by "
            "scripts/build_enron_eval.py to build the real-text evaluation sets. "
            "Unset by design: the corpus is real personal correspondence, is "
            "never fetched implicitly, and is git-ignored. See "
            "ppassist.data_gen.enron_loader."
        ),
    )
    db_path: Path = Field(
        default=PROJECT_ROOT / "data" / "ppassist.db",
        description="SQLite database backing the logging store.",
    )
    log_raw_queries: RawQueryMode = Field(
        default=RawQueryMode.PLAIN,
        description=(
            "How much of the user's own text the logging store keeps: plain, "
            "hash or omit. Recorded on every row as well as here, because it "
            "may change between two rows of one file. See "
            "ppassist.logging_store.store for the column-by-column table and "
            "for why no setting here makes a row anonymous."
        ),
    )
    study_raw_queries: StudyRawQueryMode = Field(
        default=StudyRawQueryMode.OMIT,
        description=(
            "GDPR control for the usability-study log: whether a participant's "
            "own query text is kept as an unsalted SHA-256 (hash) or not at all "
            "(omit). There is deliberately no plain option -- study data comes "
            "from identifiable humans under consent. Recorded on every study "
            "row and in run_metadata(). See ppassist.logging_store.study."
        ),
    )
    scoring_config_path: Path | None = Field(
        default=None,
        description=(
            "JSON file overriding scoring weights, linkage rules and category "
            "thresholds. Unset uses the documented defaults in "
            "ppassist.scoring.weights."
        ),
    )

    dp_epsilon: float = Field(
        default=1.0,
        gt=0.0,
        description=(
            "Privacy parameter of the optional DP_NUMERIC reformulation "
            "strategy. Smaller means more noise. No formal differential-privacy "
            "guarantee follows from it on free text; see "
            "ppassist.reformulation.strategies.dp_numeric."
        ),
    )
    dp_sensitivity: float = Field(
        default=1.0,
        gt=0.0,
        description=(
            "Assumed sensitivity, in units of the field being perturbed, used "
            "as the Laplace scale numerator. There is no principled value for "
            "an arbitrary number found in free text, which is why the strategy "
            "is off by default and its parameters must be chosen per field."
        ),
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide settings singleton.

    Cached so that the ``.env`` file is parsed once per process. Call
    ``get_settings.cache_clear()`` in tests that need a fresh read.

    Returns
    -------
    Settings
        The validated settings object for this process.
    """
    return Settings()
