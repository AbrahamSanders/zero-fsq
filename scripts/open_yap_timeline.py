"""Align Open Yap sentence starts to the recording's 7.5 Hz frames."""

import re
from collections import Counter
from collections.abc import Iterator
from decimal import Decimal
from itertools import groupby
from operator import itemgetter

from syntok import segmenter

from scripts.codec import HOP, SAMPLE_RATE

_TERMINAL = re.compile(r"""[.!?…]["'”’)\]]*$""")
_PLACEHOLDER = re.compile(r"\[[A-Z_]+_\d+\]")


def timed_words(transcript: dict, duration: float) -> list[dict]:
    """Validate recording-relative seconds and retain original indices in chronological order."""
    if not isinstance(transcript.get("text"), str) or not isinstance(transcript.get("words"), list):
        raise ValueError("missing transcript text or words")
    words = []
    for index, item in enumerate(transcript["words"]):
        text = item["word"]
        if not isinstance(text, str) or not text.strip() or item["type"] not in ("word", "filler"):
            raise ValueError("invalid word or filler")
        start, end = item.get("start"), item.get("end")
        if start is None:
            raise ValueError("missing word onset")
        if end is None:
            raise ValueError("missing word end")
        if not 0 <= start <= end <= duration:
            raise ValueError("invalid word timing")
        words.append(dict(word=text, type=item["type"], start=start, end=end, index=index))

    # The supplied text must agree with the timed tokens, allowing unordered input records.
    original = " ".join(w["word"] for w in words)
    words.sort(key=lambda w: w["start"])
    ordered = " ".join(w["word"] for w in words)
    if transcript["text"].strip() not in (original, ordered):
        raise ValueError("transcript and timed words disagree")
    return words


def _sentences(speaker: str, words: list[dict]) -> list[dict]:
    """Map splitter offsets to half-open indices in this speaker's sorted word list."""
    if not words:
        return []
    tokens = [w["word"] for w in words]
    text = " ".join(tokens)
    offsets = {}
    cursor = 0
    for i, token in enumerate(tokens):
        offsets[cursor] = i
        cursor += len(token) + 1

    # Syntok can split between a bracketed redaction and its punctuation.
    # Give it an equal-length ordinary word, retaining original offsets and text.
    splitter_text = _PLACEHOLDER.sub(lambda m: "X" + "x" * (len(m[0]) - 1), text)
    starts = []
    for paragraph in segmenter.analyze(splitter_text):
        for sentence in paragraph:
            index = offsets.get(sentence[0].offset)
            if index is None or (starts and index <= starts[-1]):
                raise ValueError("sentence boundary inside a word")
            starts.append(index)
    if not starts or starts[0] != 0:
        raise ValueError("unmapped initial word")

    sentences = []
    for start, stop in zip(starts, [*starts[1:], len(tokens)], strict=True):
        sentences.append(
            dict(
                speaker=speaker,
                start_word=start,
                stop_word=stop,
                text=" ".join(tokens[start:stop]),
                onset_seconds=words[start]["start"],
            )
        )
    return sentences


def align(words: dict[str, list[dict]], valid_samples: int) -> dict:
    """Record ordered sentence starts and the unpadded 24 kHz mixture length."""
    if valid_samples <= 0:
        raise ValueError("empty mixture")
    frames = (valid_samples + HOP - 1) // HOP
    sentences = []
    for speaker in ("A", "B"):
        turns = _sentences(speaker, words[speaker])
        sentences.extend(turns)
    if not sentences:
        raise ValueError("no sentence starts")
    sentences.sort(key=lambda s: (s["onset_seconds"], s["speaker"], s["start_word"]))

    # Preserve original order within a frame. Round half a frame forward.
    for sentence in sentences:
        seconds = Decimal(str(sentence["onset_seconds"]))
        frame = int(seconds * SAMPLE_RATE / HOP + Decimal("0.5"))
        if not 0 <= frame <= frames:
            raise ValueError("sentence outside source")
        sentence["start_frame"] = frame

    return dict(
        sample_rate=SAMPLE_RATE,
        hop=HOP,
        valid_samples=valid_samples,
        padding_samples=frames * HOP - valid_samples,
        num_frames=frames,
        leading_frames=sentences[0]["start_frame"],
        sentences=sentences,
    )


def sentence_groups(timeline: dict) -> Iterator[tuple[int, int, list[dict]]]:
    """Yield (start, stop, sentences) for each half-open audio interval in serialization order.

    S05 writes every label and text in the group before one shared audio segment.
    Frames before the first start remain unlabeled context.
    """
    sentences = timeline["sentences"]
    index = 0
    for start, items in groupby(sentences, key=itemgetter("start_frame")):
        group = list(items)
        index += len(group)
        stop = sentences[index]["start_frame"] if index < len(sentences) else timeline["num_frames"]
        yield start, stop, group


def alignment_stats(words: dict[str, list[dict]], timeline: dict) -> dict:
    """Count timed words and shared starts for the audit without storing the words in the timeline."""
    counts = Counter(len(group) for _, _, group in sentence_groups(timeline))
    tracks = words.values()
    return dict(
        words=sum(map(len, tracks)),
        fillers=sum(w["type"] == "filler" for track in tracks for w in track),
        punctuated_words=sum(bool(_TERMINAL.search(w["word"])) for track in tracks for w in track),
        placeholders=sum(len(_PLACEHOLDER.findall(w["word"])) for track in tracks for w in track),
        sentences=len(timeline["sentences"]),
        collisions=len(timeline["sentences"]) - counts.total(),
        starts_per_frame={str(size): count for size, count in counts.items()},
    )
