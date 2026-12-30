"""Splitting inline reasoning tags out of a token stream.

Some models put their reasoning in a separate field on each chunk; others wrap it
in ``<think>`` tags inside the ordinary content stream. This handles the second
kind, and the whole difficulty is that a tag arrives in pieces: a chunk can end
mid-tag with ``"<thi"``, and the rest turns up in the next one.

So the parser never emits a trailing fragment that could still turn out to be the
start of a tag. It holds back at most ``len(tag)-1`` characters, which is why
reasoning still streams smoothly instead of arriving in one lump at the end.
"""

from __future__ import annotations

from dataclasses import dataclass, field

__all__ = ["Segment", "ThinkingTagParser", "strip_thinking"]


@dataclass(frozen=True)
class Segment:
    """A run of text that is definitively one kind or the other."""

    channel: str  # "thinking" | "content"
    text: str


def _holdback(buffer: str, tag: str) -> int:
    """How many trailing characters could still be the start of ``tag``.

    ``"...<thi"`` must hold 4; ``"...<think>"`` would have matched already; plain
    text holds nothing.
    """
    limit = min(len(buffer), len(tag) - 1)
    for size in range(limit, 0, -1):
        if tag.startswith(buffer[-size:]):
            return size
    return 0


@dataclass
class ThinkingTagParser:
    """Incremental splitter for ``<think>`` style reasoning.

    Feed it chunks as they arrive; it returns only the text it is certain about.
    Call :meth:`flush` at the end of the stream to release whatever was held back.
    """

    tag: str = "think"
    #: Some models emit reasoning immediately and only ever send a closing tag.
    #: Profiles set this so the leading text is not mistaken for the answer.
    starts_open: bool = False

    _buffer: str = field(default="", init=False)
    _in_thinking: bool = field(default=False, init=False)
    _saw_open: bool = field(default=False, init=False)

    def __post_init__(self) -> None:
        self._in_thinking = self.starts_open

    @property
    def open_tag(self) -> str:
        return f"<{self.tag}>"

    @property
    def close_tag(self) -> str:
        return f"</{self.tag}>"

    @property
    def in_thinking(self) -> bool:
        return self._in_thinking

    def feed(self, chunk: str) -> list[Segment]:
        if not chunk:
            return []
        self._buffer += chunk
        return self._drain(final=False)

    def flush(self) -> list[Segment]:
        """Release the held-back tail. Any partial tag is treated as literal text."""
        segments = self._drain(final=True)
        if self._buffer:
            segments.append(
                Segment("thinking" if self._in_thinking else "content", self._buffer)
            )
            self._buffer = ""
        return [s for s in segments if s.text]

    def _drain(self, *, final: bool) -> list[Segment]:
        segments: list[Segment] = []

        while True:
            if self._in_thinking:
                index = self._buffer.find(self.close_tag)
                if index != -1:
                    segments.append(Segment("thinking", self._buffer[:index]))
                    self._buffer = self._buffer[index + len(self.close_tag) :]
                    self._in_thinking = False
                    continue
                emit = self._emittable(self.close_tag, final)
                if emit:
                    segments.append(Segment("thinking", emit))
                break

            index = self._buffer.find(self.open_tag)
            if index != -1:
                segments.append(Segment("content", self._buffer[:index]))
                self._buffer = self._buffer[index + len(self.open_tag) :]
                self._in_thinking = True
                self._saw_open = True
                continue

            # A stray closing tag with no opener: drop it rather than letting
            # "</think>" show up as literal text in the answer.
            stray = self._buffer.find(self.close_tag)
            if stray != -1:
                segments.append(Segment("content", self._buffer[:stray]))
                self._buffer = self._buffer[stray + len(self.close_tag) :]
                continue

            emit = self._emittable(self.open_tag, final)
            if emit:
                segments.append(Segment("content", emit))
            break

        return [s for s in segments if s.text]

    def _emittable(self, tag: str, final: bool) -> str:
        """Everything safe to release, keeping any possible partial tag back."""
        if final:
            return ""
        hold = _holdback(self._buffer, tag)
        if hold == 0:
            emit, self._buffer = self._buffer, ""
            return emit
        emit = self._buffer[:-hold]
        self._buffer = self._buffer[-hold:]
        return emit


def strip_thinking(text: str, tag: str = "think") -> tuple[str, str]:
    """Split a complete (non-streamed) response into ``(thinking, content)``."""
    parser = ThinkingTagParser(tag=tag)
    segments = parser.feed(text) + parser.flush()
    thinking = "".join(s.text for s in segments if s.channel == "thinking")
    content = "".join(s.text for s in segments if s.channel == "content")
    return thinking, content
