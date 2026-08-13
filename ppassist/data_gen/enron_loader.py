"""Real-email evaluation pipeline built on the public Enron corpus.

Why this module exists
----------------------
The synthetic corpus in :mod:`ppassist.data_gen.generator` is template-generated,
so any detector -- and especially the fine-tuned one in
:mod:`ppassist.model_training` -- can score well on it by learning the templates
rather than the entities. A second evaluation set drawn from genuine
human-written email is what turns "high on synthetic" into a defensible claim
about real text. The Enron corpus is the usual choice: it is public, large and
already widely used in PII research.

Two products, kept deliberately distinct
----------------------------------------
1. **Unlabelled realistic text** (:func:`sample_documents`) -- a seeded,
   deterministic sample of cleaned message bodies, for *qualitative* review and
   *robustness* checks (does the engine run on real text, how many spans per
   email, where does it visibly fail). It has **no ground-truth labels**, so it
   cannot produce a precision/recall number and must never be fed to the metric
   harness as though it could.
2. **A hand-annotatable subset** (:func:`build_annotation_template`) -- ~100-150
   emails exported to JSONL with two clearly separated span lists:

   * ``candidate_spans`` -- *machine suggestions* from the current detector,
     using the detector's open label vocabulary. They exist only to speed
     annotation. A human corrects them; they are **never** trusted as truth.
   * ``spans`` -- *human-confirmed* ground truth, using the closed
     :class:`~ppassist.data_gen.risk_rubric.EntityType` vocabulary. **Empty in a
     freshly built template**; the annotator fills it in.

   Once a human has annotated a file, :func:`load_annotated` reads the
   *confirmed* spans only, computes ``gold_risk`` from the rubric, and returns
   :class:`~ppassist.data_gen.generator.SyntheticExample` records -- the **same
   schema as the synthetic corpus**, so :func:`eval.corpus.load_split` reuses the
   file unchanged.

Where the detector lives (module-boundary note)
-----------------------------------------------
``ppassist.data_gen`` must not import ``ppassist.detection`` or
``ppassist.scoring`` -- ground truth derived from the detector under test would
be circular (see ``CHANGELOG.md`` §2). The candidate pre-fill therefore takes an
injected ``candidate_provider`` callable rather than importing a detector here;
:mod:`scripts.build_enron_eval` supplies one backed by :func:`ppassist.detection.detect`.
Candidates are not ground truth, but keeping the boundary clean keeps the whole
evaluation defensible, and the injection mirrors how detectors are injected
everywhere else in the project (coding rule 5).

Ethics
------
The Enron corpus is public -- released by FERC during the investigation and
hosted by CMU -- but it is real correspondence from people who never consented
to its release. This module treats it accordingly:

* The raw corpus and every derived file (unlabelled sample, annotation template,
  gold set) are **git-ignored** and never committed. :func:`download_enron` is
  the only function that touches the network and is **never called implicitly**.
* No automated de-identification is claimed. Machine "cleaning" here strips
  headers and quoted chains for readability; it does **not** remove PII, and the
  residual re-identification risk of any released derivative would have to be
  assessed separately, not assumed to be zero.
* The annotated subset is **for evaluation only** and stays on the machine that
  built it.

Honesty
-------
Building this pipeline does **not** by itself measure the synthetic-to-real gap.
That measurement needs a human to annotate the exported template; until then the
gap is reported as unmeasured (see :mod:`ppassist.model_training.evaluate_model`
and ``docs/limitations.md``). This module is the *instrument*, not a finding --
the same distinction as the usability-study instrumentation in phase 11.
"""

from __future__ import annotations

import json
import random
import re
import shutil
import tarfile
import urllib.request
from collections.abc import Callable, Iterator, Sequence
from email import message_from_bytes
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from ppassist.data_gen.generator import LabeledSpan, SyntheticExample
from ppassist.data_gen.risk_rubric import compute_gold_risk

__all__ = [
    "ENRON_ARCHIVE_NAME",
    "ENRON_DOWNLOAD_URL",
    "AnnotationItem",
    "CandidateProvider",
    "CandidateSpan",
    "EnronDocument",
    "build_annotation_template",
    "clean_body",
    "download_enron",
    "extract_corpus",
    "iter_message_files",
    "load_annotated",
    "load_documents",
    "message_body",
    "read_annotation_template",
    "sample_documents",
    "write_annotation_template",
    "write_documents",
]

ENRON_DOWNLOAD_URL = "https://www.cs.cmu.edu/~enron/enron_mail_20150507.tar.gz"
"""Canonical CMU mirror of the public Enron corpus. ~1.7 GB compressed."""

ENRON_ARCHIVE_NAME = "enron_mail_20150507.tar.gz"
"""Default filename :func:`download_enron` writes the archive to."""

DEFAULT_MIN_CHARS = 80
"""Shortest cleaned body accepted into a sample. Below this a message is usually
an empty forward or a one-line acknowledgement with nothing to detect."""

DEFAULT_MAX_CHARS = 4000
"""Longest cleaned body accepted. A cap keeps annotation tractable and stops a
single mailing-list digest dominating a sample."""

# Lines at or after any of these markers are a quoted reply, a forwarded
# message, or an embedded header block rather than the author's own prose. The
# clean pass truncates the body at the first one it sees.
_REPLY_MARKERS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^\s*-+\s*original message\s*-+", re.IGNORECASE),
    re.compile(r"^\s*-+\s*forwarded by", re.IGNORECASE),
    re.compile(r"^\s*on .+ wrote:\s*$", re.IGNORECASE),
    re.compile(r"^\s*from:\s.+", re.IGNORECASE),
    re.compile(r"^\s*_{5,}\s*$"),
)

_QUOTED_LINE = re.compile(r"^\s*>")
"""A line the author quoted from an earlier message."""

_MULTIPLE_BLANKS = re.compile(r"\n{3,}")
"""Three or more consecutive newlines, collapsed to a paragraph break."""


# --------------------------------------------------------------------------
# Data models
# --------------------------------------------------------------------------


class EnronDocument(BaseModel):
    """One cleaned, unlabelled real-email body.

    This is product (a): realistic text for qualitative and robustness
    evaluation. It carries **no spans and no gold risk** because none are known
    -- attaching an empty ``spans`` list and a zero ``gold_risk`` would let a
    metric harness silently treat real text as a clean synthetic example and
    count every true detection as a false positive.

    Attributes
    ----------
    id
        Stable identifier assigned in sample order, e.g. ``enron-00001``.
    text
        The cleaned message body.
    source
        Provenance tag, always ``"enron"`` here. Present so a mixed evaluation
        set can tell real text from synthetic.
    """

    model_config = ConfigDict(frozen=True)

    id: str
    text: str
    source: str = "enron"


class CandidateSpan(BaseModel):
    """A machine-suggested span, offered to the annotator and never trusted.

    Uses the detector's **open** label vocabulary (``entity_type`` is a free
    string, and may be a Presidio label with no gold counterpart), which is
    exactly why it is kept separate from the human-confirmed
    :class:`~ppassist.data_gen.generator.LabeledSpan` list: a suggestion the
    annotator has not accepted must not be able to masquerade as ground truth.

    Attributes
    ----------
    start, end
        Half-open character offsets into the annotation item's text.
    entity_type
        The detector's label. Open vocabulary -- not validated against
        :class:`~ppassist.data_gen.risk_rubric.EntityType`.
    value
        The flagged substring, equal to ``text[start:end]``.
    detector
        Which layer proposed it (``pattern``, ``presidio``, ...), carried
        through so the annotator can weigh a checksum-validated suggestion
        differently from a statistical one.
    confidence
        The proposing layer's confidence, in ``[0, 1]``.
    """

    model_config = ConfigDict(frozen=True)

    start: int = Field(ge=0)
    end: int = Field(ge=0)
    entity_type: str
    value: str
    detector: str
    confidence: float = Field(ge=0.0, le=1.0)


class AnnotationItem(BaseModel):
    """One email in a hand-annotatable subset (product b).

    Serialises to JSONL with the two span lists kept explicitly apart, so a
    reviewer of the file -- human or program -- can never confuse a machine
    suggestion for a confirmed label.

    Attributes
    ----------
    id
        Stable identifier, shared with the unlabelled document it came from.
    text
        The cleaned message body being annotated.
    source
        Provenance tag, ``"enron"``.
    annotated
        ``False`` in a freshly built template. The annotator sets it ``True``
        once they have reviewed the item; :func:`load_annotated` reads only
        items where it is ``True``, so an untouched item is never mistaken for a
        confirmed-clean one.
    spans
        **Human-confirmed** ground truth, using the closed
        :class:`~ppassist.data_gen.risk_rubric.EntityType` vocabulary. Empty
        until the annotator fills it in. This is the only field that becomes
        ground truth.
    candidate_spans
        **Machine suggestions** to speed annotation. The annotator accepts,
        edits or rejects them into ``spans``; they are otherwise ignored.
    """

    model_config = ConfigDict(frozen=True)

    id: str
    text: str
    source: str = "enron"
    annotated: bool = False
    spans: list[LabeledSpan] = Field(default_factory=list)
    candidate_spans: list[CandidateSpan] = Field(default_factory=list)


CandidateProvider = Callable[[str], Sequence[CandidateSpan]]
"""A function turning text into machine-suggested spans.

Injected into :func:`build_annotation_template` so this module never imports a
detector. :mod:`scripts.build_enron_eval` supplies one backed by
:func:`ppassist.detection.detect`.
"""


# --------------------------------------------------------------------------
# Acquiring the corpus (explicit, never implicit)
# --------------------------------------------------------------------------


def download_enron(
    dest_dir: Path,
    *,
    url: str = ENRON_DOWNLOAD_URL,
    overwrite: bool = False,
) -> Path:
    """Download the public Enron archive; this is never called implicitly.

    This is the only function in the project that fetches the corpus from the
    network, and it exists to be run by a human who has decided to. Nothing
    imports or calls it automatically. The archive is large (~1.7 GB
    compressed); expect the download to take a while.

    Parameters
    ----------
    dest_dir
        Directory to write the archive into; created if absent.
    url
        Source URL. Defaults to the CMU mirror.
    overwrite
        Re-download even if the archive already exists. Off by default so an
        interrupted run can be resumed without re-fetching gigabytes.

    Returns
    -------
    Path
        The path of the downloaded ``.tar.gz`` archive.
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    archive = dest_dir / ENRON_ARCHIVE_NAME
    if archive.exists() and not overwrite:
        return archive
    with urllib.request.urlopen(url) as response, archive.open("wb") as handle:  # noqa: S310
        shutil.copyfileobj(response, handle)
    return archive


def extract_corpus(archive: Path, dest_dir: Path) -> Path:
    """Extract a downloaded Enron archive into ``dest_dir``.

    Uses the ``"data"`` extraction filter (Python 3.12+) so a malformed archive
    cannot write outside the destination. Separated from :func:`download_enron`
    so extraction can be re-run without re-downloading.

    Parameters
    ----------
    archive
        The ``.tar.gz`` written by :func:`download_enron`.
    dest_dir
        Directory to extract into; created if absent.

    Returns
    -------
    Path
        ``dest_dir``, now containing the extracted ``maildir`` tree.
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:gz") as tar:
        tar.extractall(dest_dir, filter="data")
    return dest_dir


# --------------------------------------------------------------------------
# Parsing and cleaning message bodies
# --------------------------------------------------------------------------


def message_body(raw: bytes) -> str:
    """Return the plain-text body of one RFC 822 message.

    Headers are dropped; only the first ``text/plain`` payload is kept (Enron
    messages are plain text, so multipart handling is defensive rather than
    routine). Decoding is lenient because the corpus contains messages with
    declared-but-wrong charsets.

    Parameters
    ----------
    raw
        The raw bytes of one message file.

    Returns
    -------
    str
        The decoded body, before :func:`clean_body`.
    """
    message = message_from_bytes(raw)
    if message.is_multipart():
        for part in message.walk():
            if part.get_content_type() == "text/plain":
                payload = part.get_payload(decode=True)
                if isinstance(payload, bytes):
                    return payload.decode("utf-8", errors="replace")
        return ""
    payload = message.get_payload(decode=True)
    if isinstance(payload, bytes):
        return payload.decode("utf-8", errors="replace")
    body = message.get_payload()
    return body if isinstance(body, str) else ""


def clean_body(body: str) -> str:
    """Strip quoted chains and normalise whitespace in a message body.

    The pass is deliberately conservative and **readability-only**: it truncates
    at the first reply/forward marker, drops quoted (``>``) lines, and collapses
    runs of blank lines. It does **not** attempt to remove signatures with real
    contact details or any other PII -- that is the annotator's job, and claiming
    automated de-identification here would be dishonest (see the module
    docstring).

    Parameters
    ----------
    body
        A raw body from :func:`message_body`.

    Returns
    -------
    str
        The cleaned body, stripped of surrounding whitespace. May be empty if
        the message was entirely a quoted reply.
    """
    kept: list[str] = []
    for line in body.splitlines():
        if any(marker.match(line) for marker in _REPLY_MARKERS):
            break
        if _QUOTED_LINE.match(line):
            continue
        kept.append(line.rstrip())
    collapsed = _MULTIPLE_BLANKS.sub("\n\n", "\n".join(kept))
    return collapsed.strip()


def iter_message_files(corpus_dir: Path) -> Iterator[Path]:
    """Yield every message file under a corpus directory in a stable order.

    Paths are sorted by their string form so enumeration is independent of the
    order the filesystem happens to return -- the seeded sampling below depends
    on that stability to be reproducible across machines.

    Parameters
    ----------
    corpus_dir
        Root of an extracted Enron ``maildir`` tree (or any directory of message
        files).

    Yields
    ------
    Path
        Regular files, hidden files excluded, in sorted order.
    """
    files = [
        path
        for path in corpus_dir.rglob("*")
        if path.is_file() and not path.name.startswith(".")
    ]
    yield from sorted(files, key=lambda path: str(path))


# --------------------------------------------------------------------------
# Sampling -- seeded and deterministic
# --------------------------------------------------------------------------


def sample_documents(
    corpus_dir: Path,
    count: int,
    *,
    seed: int,
    min_chars: int = DEFAULT_MIN_CHARS,
    max_chars: int = DEFAULT_MAX_CHARS,
) -> list[EnronDocument]:
    """Draw a seeded, deterministic sample of cleaned message bodies.

    Determinism is a project invariant (coding rule 4): the same ``corpus_dir``
    and ``seed`` return the same documents with the same ids, on any machine.
    The file list is enumerated in a stable order (:func:`iter_message_files`),
    shuffled by ``random.Random(seed)``, then walked -- cleaning each candidate
    and keeping those whose cleaned length falls in ``[min_chars, max_chars]``
    -- until ``count`` are collected. Shuffling the *paths* rather than sampling
    after cleaning means the choice depends only on the path list and the seed,
    not on how many messages happened to be too short.

    Parameters
    ----------
    corpus_dir
        Root of an extracted Enron corpus.
    count
        How many documents to return. Fewer are returned only if the corpus does
        not contain enough messages in the length window.
    seed
        Sampling seed. Pass :func:`ppassist.config.get_settings().seed` for the
        project-wide value.
    min_chars, max_chars
        Inclusive bounds on the cleaned-body length.

    Returns
    -------
    list[EnronDocument]
        Up to ``count`` documents, ids assigned ``enron-00001`` upward in
        selection order.

    Raises
    ------
    FileNotFoundError
        If ``corpus_dir`` does not exist.
    """
    if not corpus_dir.exists():
        msg = (
            f"{corpus_dir} not found. Download the corpus with "
            "ppassist.data_gen.enron_loader.download_enron (an explicit, "
            "user-initiated step) or point --corpus-path at a local copy."
        )
        raise FileNotFoundError(msg)

    paths = list(iter_message_files(corpus_dir))
    random.Random(seed).shuffle(paths)

    documents: list[EnronDocument] = []
    for path in paths:
        if len(documents) >= count:
            break
        cleaned = clean_body(message_body(path.read_bytes()))
        if min_chars <= len(cleaned) <= max_chars:
            documents.append(
                EnronDocument(id=f"enron-{len(documents) + 1:05d}", text=cleaned)
            )
    return documents


# --------------------------------------------------------------------------
# Product (a): the unlabelled realistic-text set
# --------------------------------------------------------------------------


def write_documents(documents: Sequence[EnronDocument], path: Path) -> None:
    """Write unlabelled documents as newline-delimited JSON.

    Parameters
    ----------
    documents
        The sample to serialise.
    path
        Destination file; parent directories are created if needed. This file is
        real personal correspondence and is git-ignored -- it must not be
        committed.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for document in documents:
            handle.write(json.dumps(document.model_dump(mode="json"), ensure_ascii=False))
            handle.write("\n")


def load_documents(path: Path) -> list[EnronDocument]:
    """Read an unlabelled-document JSONL written by :func:`write_documents`.

    Parameters
    ----------
    path
        The file to read.

    Returns
    -------
    list[EnronDocument]
        Documents in file order.
    """
    documents: list[EnronDocument] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            documents.append(EnronDocument.model_validate_json(line))
    return documents


# --------------------------------------------------------------------------
# Product (b): the hand-annotatable subset
# --------------------------------------------------------------------------


def build_annotation_template(
    documents: Sequence[EnronDocument],
    candidate_provider: CandidateProvider | None = None,
) -> list[AnnotationItem]:
    """Build an annotation template from unlabelled documents.

    Each item carries the document text, an **empty** human-confirmed ``spans``
    list for the annotator to fill, and machine-suggested ``candidate_spans``
    from ``candidate_provider`` if one is given. No annotation is invented here:
    ``annotated`` is ``False`` and ``spans`` is empty on every item.

    Parameters
    ----------
    documents
        The subset to turn into annotation items.
    candidate_provider
        Optional callable returning machine-suggested spans for a piece of text.
        Injected rather than imported so this module keeps no dependency on
        :mod:`ppassist.detection`. When ``None``, items carry no candidates.

    Returns
    -------
    list[AnnotationItem]
        One item per document, ready to write with
        :func:`write_annotation_template`.
    """
    items: list[AnnotationItem] = []
    for document in documents:
        candidates = (
            list(candidate_provider(document.text)) if candidate_provider is not None else []
        )
        items.append(
            AnnotationItem(
                id=document.id,
                text=document.text,
                source=document.source,
                annotated=False,
                spans=[],
                candidate_spans=candidates,
            )
        )
    return items


def write_annotation_template(items: Sequence[AnnotationItem], path: Path) -> None:
    """Write annotation items as newline-delimited JSON.

    Parameters
    ----------
    items
        The template to serialise.
    path
        Destination file; parent directories are created if needed. Git-ignored:
        it contains real message bodies.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for item in items:
            handle.write(json.dumps(item.model_dump(mode="json"), ensure_ascii=False))
            handle.write("\n")


def read_annotation_template(path: Path) -> list[AnnotationItem]:
    """Read an annotation file, whether freshly built or human-completed.

    Parameters
    ----------
    path
        The template or completed-annotation JSONL.

    Returns
    -------
    list[AnnotationItem]
        Items in file order. Validation happens per item: a human-confirmed span
        with an entity type outside
        :class:`~ppassist.data_gen.risk_rubric.EntityType`, or with a length that
        disagrees with its offsets, raises here rather than passing silently into
        the gold set.
    """
    items: list[AnnotationItem] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            items.append(AnnotationItem.model_validate_json(line))
    return items


def load_annotated(path: Path) -> list[SyntheticExample]:
    """Load human-confirmed annotations as standard-schema examples.

    This is the function the evaluation harness reuses: it returns
    :class:`~ppassist.data_gen.generator.SyntheticExample` records, identical in
    shape to the synthetic corpus, so :func:`eval.corpus.load_split` reads a
    written gold file with no changes.

    Only items with ``annotated=True`` are returned, and only their
    **human-confirmed** ``spans`` are used -- ``candidate_spans`` are ignored
    entirely, because a machine suggestion is not ground truth. ``gold_risk`` is
    computed from the confirmed entity types via
    :func:`ppassist.data_gen.risk_rubric.compute_gold_risk`, exactly as the
    synthetic corpus computes it, so the risk evaluation treats both corpora the
    same way. Constructing each :class:`SyntheticExample` re-checks that every
    span indexes its own value in the text, so a mis-typed offset raises rather
    than corrupting the yardstick.

    Parameters
    ----------
    path
        A human-completed annotation file.

    Returns
    -------
    list[SyntheticExample]
        One example per annotated item, in file order. An annotated item with no
        confirmed spans is a valid clean example and is kept.
    """
    examples: list[SyntheticExample] = []
    for item in read_annotation_template(path):
        if not item.annotated:
            continue
        entity_types = [span.entity_type for span in item.spans]
        examples.append(
            SyntheticExample(
                id=item.id,
                text=item.text,
                spans=list(item.spans),
                gold_risk=compute_gold_risk(entity_types),
            )
        )
    return examples
