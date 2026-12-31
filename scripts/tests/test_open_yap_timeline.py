"""Offline checks for word alignment, interruptions and one-time frame assignment."""

import pytest

from scripts.codec import HOP, SAMPLE_RATE
from scripts.open_yap_timeline import align, alignment_stats, sentence_groups, timed_words


def _word(text: str, start: float, end: float, kind: str = "word") -> dict:
    """Create a delivery word on the speaker's local clock."""
    return dict(word=text, start=start, end=end, type=kind)


def _words(*items: dict) -> list[dict]:
    """Pass timed words through the delivery reader before splitting sentences."""
    text = " ".join(w["word"] for w in items)
    return timed_words(dict(text=text, words=list(items)), 615)


def _check_coverage(timeline: dict) -> None:
    """Include the unlabeled prefix and count every source frame exactly once."""
    indices = list(range(timeline["leading_frames"]))
    for start, stop, group in sentence_groups(timeline):
        assert all(s["start_frame"] == start for s in group)
        indices.extend(range(start, stop))
    assert indices == list(range(timeline["num_frames"]))


def test_interruption() -> None:
    """The interjection in §4 owns overlap, the end of A's speech and the ensuing silence."""
    text = "I didn't go because, you know, it isn't what it used to be."
    tokens = text.split()
    a = [_word(token, 600.033 + i * 0.44, 600.4 + i * 0.44) for i, token in enumerate(tokens)]
    a[-1]["end"] = 605.643
    words = {"A": _words(*a, _word("Next.", 608.043, 614.434)), "B": _words(_word("Yeah.", 603.335, 604.001))}
    timeline = align(words, 615 * SAMPLE_RATE)
    first, interruption, last = sentence_groups(timeline)
    assert first[2][0]["text"] == text
    assert timeline["leading_frames"] == first[0] == 4500
    start, stop, labels = interruption
    assert first[1] == start == 4525
    assert labels[0]["speaker"] == "B"
    assert stop == last[0] == 4560
    for second in (603.6, 605.1, 607.9):
        frame = int(second * SAMPLE_RATE / HOP)
        assert start <= frame < stop
    assert last[1] == 4613
    assert timeline["padding_samples"] == 1600
    _check_coverage(timeline)


def test_coincident_starts_share_one_interval() -> None:
    """Keep all labels ordered by exact time, speaker and input order. Snap half-frames forward."""
    words = {
        "B": _words(_word("Earlier.", 0.2, 0.21), _word("Same.", 0.22, 0.23)),
        "A": _words(_word("Last.", 0.6, 0.7), _word("One.", 0.22, 0.23), _word("Two.", 0.22, 0.25)),
    }
    timeline = align(words, 6 * HOP)
    stats = alignment_stats(words, timeline)
    assert stats["collisions"] == 3
    assert stats["starts_per_frame"] == {"4": 1, "1": 1}
    assert [w["index"] for w in words["A"]] == [1, 2, 0]
    groups = list(sentence_groups(timeline))
    assert [(start, stop) for start, stop, _ in groups] == [(2, 5), (5, 6)]
    assert [(s["speaker"], s["text"]) for s in groups[0][2]] == [
        ("B", "Earlier."),
        ("A", "One."),
        ("A", "Two."),
        ("B", "Same."),
    ]
    assert timeline["padding_samples"] == 0
    _check_coverage(timeline)


def test_sentence_offsets_and_fillers() -> None:
    """Map a split contraction, abbreviation and filler back to whole timed words."""
    words = _words(
        _word("Um,", 0.01, 0.2, "filler"),
        _word("Dr.", 0.3, 0.4),
        _word("Smith", 0.5, 0.6),
        _word("didn't.", 0.7, 0.8),
        _word("Really?", 0.9, 1),
    )
    timeline = align({"A": words, "B": []}, SAMPLE_RATE)
    stats = alignment_stats({"A": words, "B": []}, timeline)
    assert stats["punctuated_words"] == 3
    assert [(s["text"], s["start_word"], s["stop_word"]) for s in timeline["sentences"]] == [
        ("Um, Dr. Smith didn't.", 0, 4),
        ("Really?", 4, 5),
    ]


def test_inside_word_boundaries() -> None:
    """Keep placeholder punctuation intact and flag a split inside ordinary text."""
    words = _words(_word("[FIRST_NAME_1].", 0, 0.1), _word("Now?", 0.3, 0.5))
    timeline = align({"A": words, "B": []}, SAMPLE_RATE)
    stats = alignment_stats({"A": words, "B": []}, timeline)
    assert stats["placeholders"] == 1
    assert [s["text"] for s in timeline["sentences"]] == ["[FIRST_NAME_1].", "Now?"]
    ambiguous = _words(_word("Yes?No.", 0, 0.1), _word("Thanks.", 0.3, 0.5))
    with pytest.raises(ValueError, match="inside a word"):
        align({"A": ambiguous, "B": []}, SAMPLE_RATE)


@pytest.mark.parametrize("start,end", [(None, 0.1), (0, None), (-1, 0), (0.5, 0.1), (float("nan"), 0.1), (0, 616)])
def test_bad_timestamps(start: float | None, end: float | None) -> None:
    """Do not discard a word, infer its timing or shift the following sentence."""
    with pytest.raises(ValueError, match="word"):
        _words(dict(word="Bad.", type="word", start=start, end=end))
