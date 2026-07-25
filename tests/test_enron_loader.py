"""Tests for the Enron real-text evaluation pipeline.

Two properties matter most and are what the task asks for: the loader returns
the **same schema** as the synthetic corpus (so the eval harness reuses it
unchanged), and sampling is **seeded and deterministic** (coding rule 4). The
rest guard the honesty invariants -- that no annotation is fabricated and that a
machine suggestion can never masquerade as a confirmed label.

Everything here runs on a tiny in-tmp fake maildir. Nothing downloads the real
corpus; :func:`download_enron` is never exercised because it touches the network.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from ppassist.data_gen.enron_loader import (
    AnnotationItem,
    CandidateSpan,
    EnronDocument,
    build_annotation_template,
    clean_body,
    iter_message_files,
    load_annotated,
    load_documents,
    message_body,
    read_annotation_template,
    sample_documents,
    write_annotation_template,
    write_documents,
)
from ppassist.data_gen.generator import LabeledSpan
from ppassist.data_gen.risk_rubric import EntityType

# ---------------------------------------------------------------------------
# Fixtures: a small fake maildir
# ---------------------------------------------------------------------------


def _write_message(path: Path, *, sender: str, subject: str, body: str) -> None:
    """Write one RFC 822 message file with a header block and a body."""
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (
        f"Message-ID: <{path.name}@enron>\n"
        "Date: Mon, 1 Jan 2001 00:00:00 -0800 (PST)\n"
        f"From: {sender}\n"
        "To: someone@enron.com\n"
        f"Subject: {subject}\n"
        "Mime-Version: 1.0\n"
        "Content-Type: text/plain; charset=us-ascii\n"
        "\n"
        f"{body}\n"
    )
    path.write_bytes(raw.encode("utf-8"))


@pytest.fixture
def maildir(tmp_path: Path) -> Path:
    """A fake maildir with twenty long bodies, plus short and quoted messages."""
    root = tmp_path / "maildir"
    # Twenty distinct, comfortably-long bodies across two users' folders.
    for index in range(20):
        user = "alice-e" if index % 2 == 0 else "bob-b"
        body = (
            f"Message number {index}. Please review the attached quarterly figures "
            f"and confirm the meeting on the {index + 1}th. Regards, the desk."
        )
        _write_message(
            root / user / "inbox" / f"{index}.",
            sender=f"user{index}@enron.com",
            subject=f"Item {index}",
            body=body,
        )
    # Two bodies too short to pass the length filter.
    for index in range(2):
        _write_message(
            root / "alice-e" / "sent" / f"short-{index}.",
            sender="alice@enron.com",
            subject="ok",
            body="Thanks.",
        )
    return root


# ---------------------------------------------------------------------------
# Parsing and cleaning
# ---------------------------------------------------------------------------


def test_message_body_drops_headers() -> None:
    raw = (
        b"From: a@enron.com\nTo: b@enron.com\nSubject: Hi\n\n"
        b"This is the body and the only thing that should survive."
    )
    body = message_body(raw)
    assert "Subject" not in body
    assert body.startswith("This is the body")


def test_clean_body_strips_quoted_reply_chain() -> None:
    body = (
        "Here is my actual reply.\n"
        "\n"
        "-----Original Message-----\n"
        "From: someone@enron.com\n"
        "> earlier quoted text\n"
        "> more quoted text\n"
    )
    cleaned = clean_body(body)
    assert cleaned == "Here is my actual reply."
    assert "Original Message" not in cleaned
    assert "quoted" not in cleaned


def test_clean_body_drops_quoted_lines_and_collapses_blanks() -> None:
    body = "Line one.\n> quoted\n\n\n\nLine two."
    cleaned = clean_body(body)
    assert cleaned == "Line one.\n\nLine two."


# ---------------------------------------------------------------------------
# Sampling: seeded and deterministic
# ---------------------------------------------------------------------------


def test_iter_message_files_is_sorted_and_stable(maildir: Path) -> None:
    first = list(iter_message_files(maildir))
    second = list(iter_message_files(maildir))
    assert first == second
    assert first == sorted(first, key=str)
    # Hidden files are excluded.
    (maildir / ".hidden").write_bytes(b"nope")
    assert all(path.name != ".hidden" for path in iter_message_files(maildir))


def test_sample_documents_is_deterministic(maildir: Path) -> None:
    first = sample_documents(maildir, 5, seed=42)
    second = sample_documents(maildir, 5, seed=42)
    assert [(d.id, d.text) for d in first] == [(d.id, d.text) for d in second]
    assert [d.id for d in first] == [f"enron-{i:05d}" for i in range(1, 6)]


def test_sample_documents_varies_with_seed(maildir: Path) -> None:
    a = sample_documents(maildir, 5, seed=42)
    b = sample_documents(maildir, 5, seed=7)
    # Same positional ids, but a different draw of bodies.
    assert [d.text for d in a] != [d.text for d in b]


def test_sample_documents_respects_length_filter(maildir: Path) -> None:
    docs = sample_documents(maildir, 50, seed=42, min_chars=80, max_chars=4000)
    # The twenty long bodies qualify; the two "Thanks." bodies are filtered out.
    assert len(docs) == 20
    assert all(80 <= len(d.text) <= 4000 for d in docs)


def test_sample_documents_missing_corpus_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="download_enron"):
        sample_documents(tmp_path / "nope", 5, seed=42)


def test_documents_round_trip(maildir: Path, tmp_path: Path) -> None:
    docs = sample_documents(maildir, 5, seed=42)
    path = tmp_path / "unlabelled.jsonl"
    write_documents(docs, path)
    assert load_documents(path) == docs


# ---------------------------------------------------------------------------
# Annotation template: no fabricated labels, candidates kept separate
# ---------------------------------------------------------------------------


def test_build_template_leaves_human_spans_empty(maildir: Path) -> None:
    docs = sample_documents(maildir, 3, seed=42)
    template = build_annotation_template(docs, candidate_provider=None)
    assert len(template) == 3
    for item in template:
        assert item.annotated is False
        assert item.spans == []
        assert item.candidate_spans == []


def test_build_template_includes_injected_candidates(maildir: Path) -> None:
    docs = sample_documents(maildir, 2, seed=42)

    def fake_provider(text: str) -> list[CandidateSpan]:
        return [
            CandidateSpan(
                start=0,
                end=7,
                entity_type="PERSON",
                value=text[0:7],
                detector="fake",
                confidence=0.9,
            )
        ]

    template = build_annotation_template(docs, candidate_provider=fake_provider)
    for item in template:
        # Machine suggestion present, but the human ground-truth list stays empty.
        assert len(item.candidate_spans) == 1
        assert item.candidate_spans[0].detector == "fake"
        assert item.spans == []
        assert item.annotated is False


def test_annotation_template_round_trips(maildir: Path, tmp_path: Path) -> None:
    docs = sample_documents(maildir, 3, seed=42)
    template = build_annotation_template(docs, candidate_provider=None)
    path = tmp_path / "template.jsonl"
    write_annotation_template(template, path)
    assert read_annotation_template(path) == template


# ---------------------------------------------------------------------------
# load_annotated: standard schema, confirmed-only, ignores candidates
# ---------------------------------------------------------------------------


def _annotated_item(text: str, spans: list[LabeledSpan]) -> AnnotationItem:
    """A confirmed annotation item (annotated=True) for load tests."""
    return AnnotationItem(id="enron-00001", text=text, annotated=True, spans=spans)


def test_load_annotated_returns_standard_schema(tmp_path: Path) -> None:
    text = "Please email Sarah Connor about the type 2 diabetes results."
    person = text.index("Sarah Connor")
    condition = text.index("type 2 diabetes")
    spans = [
        LabeledSpan(
            start=person,
            end=person + len("Sarah Connor"),
            entity_type=EntityType.PERSON,
            value="Sarah Connor",
        ),
        LabeledSpan(
            start=condition,
            end=condition + len("type 2 diabetes"),
            entity_type=EntityType.MEDICAL_CONDITION,
            value="type 2 diabetes",
        ),
    ]
    path = tmp_path / "done.jsonl"
    write_annotation_template([_annotated_item(text, spans)], path)

    examples = load_annotated(path)
    assert len(examples) == 1
    example = examples[0]
    # Same shape as a SyntheticExample: id/text/spans/gold_risk, offsets valid.
    assert example.id == "enron-00001"
    assert example.text == text
    assert {s.entity_type for s in example.spans} == {
        EntityType.PERSON,
        EntityType.MEDICAL_CONDITION,
    }
    assert example.gold_risk > 0.0
    for span in example.spans:
        assert example.text[span.start : span.end] == span.value


def test_load_annotated_skips_unannotated_and_keeps_clean(tmp_path: Path) -> None:
    unannotated = AnnotationItem(id="enron-00001", text="untouched item", annotated=False)
    clean_confirmed = AnnotationItem(
        id="enron-00002", text="No sensitive values here at all.", annotated=True
    )
    path = tmp_path / "mixed.jsonl"
    write_annotation_template([unannotated, clean_confirmed], path)

    examples = load_annotated(path)
    # The un-annotated item is skipped; the annotated-but-empty one is a valid
    # clean example and is kept.
    assert [e.id for e in examples] == ["enron-00002"]
    assert examples[0].spans == []
    assert examples[0].gold_risk == 0.0


def test_load_annotated_ignores_candidate_spans(tmp_path: Path) -> None:
    text = "Contact bob@enron.com for details."
    item = AnnotationItem(
        id="enron-00001",
        text=text,
        annotated=True,
        spans=[],  # human confirmed nothing
        candidate_spans=[
            CandidateSpan(
                start=text.index("bob@enron.com"),
                end=text.index("bob@enron.com") + len("bob@enron.com"),
                entity_type="EMAIL",
                value="bob@enron.com",
                detector="pattern",
                confidence=0.95,
            )
        ],
    )
    path = tmp_path / "candidates_only.jsonl"
    write_annotation_template([item], path)

    examples = load_annotated(path)
    # A machine suggestion the human did not confirm must not become ground truth.
    assert len(examples) == 1
    assert examples[0].spans == []
    assert examples[0].gold_risk == 0.0


def test_load_annotated_rejects_offset_mismatch(tmp_path: Path) -> None:
    # A confirmed span whose value does not match text[start:end] must raise,
    # not corrupt the yardstick. LabeledSpan's length check passes (both are 5
    # chars), so the failure surfaces in SyntheticExample's text check.
    item = AnnotationItem(
        id="enron-00001",
        text="alpha bravo",
        annotated=True,
        spans=[
            LabeledSpan(start=0, end=5, entity_type=EntityType.PERSON, value="wrong")
        ],
    )
    path = tmp_path / "bad.jsonl"
    write_annotation_template([item], path)
    with pytest.raises(ValidationError):
        load_annotated(path)


def test_gold_file_is_reused_by_eval_harness(tmp_path: Path) -> None:
    # The whole point of the standard schema: eval.corpus.load_split reads the
    # finalized gold file with no changes.
    from eval.corpus import load_split
    from ppassist.data_gen.build_dataset import write_jsonl

    text = "Ring Sarah Connor on 020 7946 0123 tomorrow."
    person = text.index("Sarah Connor")
    phone = text.index("020 7946 0123")
    spans = [
        LabeledSpan(
            start=person,
            end=person + len("Sarah Connor"),
            entity_type=EntityType.PERSON,
            value="Sarah Connor",
        ),
        LabeledSpan(
            start=phone,
            end=phone + len("020 7946 0123"),
            entity_type=EntityType.PHONE,
            value="020 7946 0123",
        ),
    ]
    annotated_path = tmp_path / "done.jsonl"
    write_annotation_template([_annotated_item(text, spans)], annotated_path)

    gold_path = tmp_path / "enron_gold.jsonl"
    write_jsonl(load_annotated(annotated_path), gold_path)

    rows = load_split(gold_path)
    assert len(rows) == 1
    assert rows[0].id == "enron-00001"
    assert rows[0].text == text
    assert {g.entity_type for g in rows[0].gold} == {"PERSON", "PHONE"}
    assert rows[0].gold_risk > 0.0


def test_enron_document_carries_no_gold_labels() -> None:
    # The unlabelled product deliberately has no spans/gold_risk fields, so it
    # cannot be mistaken for a clean synthetic example by a metric harness.
    doc = EnronDocument(id="enron-00001", text="hello")
    assert not hasattr(doc, "spans")
    assert not hasattr(doc, "gold_risk")
    assert doc.source == "enron"
