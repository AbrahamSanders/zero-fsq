"""Map Open Yap's timed words to sentence spans on one continuous codec clock."""

import re
from decimal import Decimal

from syntok import segmenter

from scripts.codec import HOP, SAMPLE_RATE

_TERMINAL = re.compile(r"""[.!?…]["'”’)\]]*$""")
_PLACEHOLDER = re.compile(r"\[[A-Z_]+_\d+\]")


def timed_words(transcript: dict, offset: float, duration: float) -> list[dict]:
    """Validate segment-local seconds and retain original indices in chronological order."""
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
        # Keep decimal ties intact when shifting a segment onto the source clock.
        words.append(
            dict(
                word=text, type=item["type"], start=round(offset + start, 12), end=round(offset + end, 12), index=index
            )
        )

    # The supplied text must agree with the timed tokens, allowing unordered input records.
    original = " ".join(w["word"] for w in words)
    words.sort(key=lambda w: w["start"])
    ordered = " ".join(w["word"] for w in words)
    if transcript["text"].strip() not in (original, ordered):
        raise ValueError("transcript and timed words disagree")
    return words


def _sentences(speaker: str, words: list[dict]) -> tuple[list[dict], int]:
    """Map splitter offsets to half-open indices in this speaker's sorted word list."""
    if not words:
        return [], 0
    tokens = [w["word"] for w in words]
    text = " ".join(tokens)
    offsets = {}
    cursor = 0
    for i, token in enumerate(tokens):
        offsets[cursor] = i
        cursor += len(token) + 1

    # Syntok can split between a bracketed redaction and its punctuation.
    # Give it an equal-length ordinary word, retaining original offsets and text.
    splitter_text, placeholders = _PLACEHOLDER.subn(lambda m: "X" + "x" * (len(m[0]) - 1), text)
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
    return sentences, placeholders


def align(words: dict[str, list[dict]], valid_samples: int) -> dict:
    """Partition the 24 kHz mixture into a leading prefix and half-open sentence intervals.

    The codec pads only the last hop. Each (source_id, frame index) occurs once,
    including frames before the first sentence. Empty spans still have a natural stop.
    """
    if valid_samples <= 0:
        raise ValueError("empty mixture")
    frames = (valid_samples + HOP - 1) // HOP
    sentences = []
    placeholders = 0
    for speaker in ("A", "B"):
        turns, count = _sentences(speaker, words[speaker])
        sentences.extend(turns)
        placeholders += count
    if not sentences:
        raise ValueError("no sentence starts")
    sentences.sort(key=lambda s: (s["onset_seconds"], s["speaker"], s["start_word"]))

    # Snap starts once, rounding half a frame forward. The next start supplies the shared end.
    boundaries = []
    for sentence in sentences:
        seconds = Decimal(str(sentence["onset_seconds"]))
        frame = int(seconds * SAMPLE_RATE / HOP + Decimal("0.5"))
        if not 0 <= frame <= frames:
            raise ValueError("sentence outside source")
        boundaries.append(frame)
    boundaries.append(frames)
    for i, sentence in enumerate(sentences):
        sentence.update(start_frame=boundaries[i], stop_frame=boundaries[i + 1])

    return dict(
        sample_rate=SAMPLE_RATE,
        hop=HOP,
        valid_samples=valid_samples,
        padding_samples=frames * HOP - valid_samples,
        num_frames=frames,
        leading_frames=boundaries[0],
        collisions=len(sentences) - len(set(boundaries[:-1])),
        placeholders=placeholders,
        punctuated_words=sum(bool(_TERMINAL.search(w["word"])) for track in words.values() for w in track),
        sentences=sentences,
    )
