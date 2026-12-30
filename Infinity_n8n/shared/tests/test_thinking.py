"""Tests for the reasoning-tag splitter.

The chunk-boundary cases are the reason this file exists. A parser that works on
whole strings and breaks on split tags looks fine in every manual test and then
leaks ``<think>`` into the user's answer the first time a real model streams.
"""

from __future__ import annotations

import pytest

from infinity_shared.llm.thinking import ThinkingTagParser, strip_thinking


def run(chunks, **kwargs):
    """Feed chunks through a parser and collapse the result per channel."""
    parser = ThinkingTagParser(**kwargs)
    segments = []
    for chunk in chunks:
        segments.extend(parser.feed(chunk))
    segments.extend(parser.flush())
    thinking = "".join(s.text for s in segments if s.channel == "thinking")
    content = "".join(s.text for s in segments if s.channel == "content")
    return thinking, content


# --------------------------------------------------------------------------- #
# The straightforward cases
# --------------------------------------------------------------------------- #


def test_plain_content_passes_through():
    assert run(["Hello ", "world"]) == ("", "Hello world")


def test_a_whole_tagged_response_splits_cleanly():
    assert run(["<think>weighing it up</think>The answer is 4."]) == (
        "weighing it up",
        "The answer is 4.",
    )


def test_content_before_the_tag_is_kept():
    thinking, content = run(["Sure. <think>hmm</think>Done."])
    assert thinking == "hmm"
    assert content == "Sure. Done."


def test_several_thinking_blocks_are_concatenated():
    thinking, content = run(["<think>a</think>one<think>b</think>two"])
    assert thinking == "ab"
    assert content == "onetwo"


# --------------------------------------------------------------------------- #
# Chunk boundaries -- the cases that actually break parsers
# --------------------------------------------------------------------------- #


def test_opening_tag_split_across_chunks():
    assert run(["<thi", "nk>reasoning</think>answer"]) == ("reasoning", "answer")


def test_closing_tag_split_across_chunks():
    assert run(["<think>reasoning</thi", "nk>answer"]) == ("reasoning", "answer")


def test_tag_split_one_character_at_a_time():
    # The worst case: every character its own chunk, which is what a fast local
    # model on a small quant actually looks like.
    stream = "before<think>deep thought</think>after"
    assert run(list(stream)) == ("deep thought", "beforeafter")


def test_angle_bracket_that_never_becomes_a_tag_is_released():
    assert run(["a < b", " and c"]) == ("", "a < b and c")


def test_partial_tag_at_end_of_stream_is_emitted_literally():
    # If the stream just stops mid-tag, the held-back text still has to come out
    # rather than vanishing.
    assert run(["answer<thi"]) == ("", "answer<thi")


def test_reasoning_streams_incrementally_rather_than_arriving_at_the_end():
    # Holding everything back until the closing tag would make the thinking panel
    # sit empty for the whole generation, which defeats the point.
    parser = ThinkingTagParser()
    parser.feed("<think>")
    first = parser.feed("step one, ")
    assert "".join(s.text for s in first if s.channel == "thinking") == "step one, "


# --------------------------------------------------------------------------- #
# Awkward model behaviour
# --------------------------------------------------------------------------- #


def test_a_model_that_only_ever_closes_the_tag():
    # Some servers strip the opening tag and emit reasoning immediately. The
    # profile flips this on so the reasoning is not mistaken for the answer.
    assert run(["reasoning here</think>the answer"], starts_open=True) == (
        "reasoning here",
        "the answer",
    )


def test_a_stray_closing_tag_is_dropped_not_shown():
    thinking, content = run(["all good</think> carry on"])
    assert "</think>" not in content
    assert content == "all good carry on"
    assert thinking == ""


def test_unclosed_thinking_stays_on_the_thinking_channel():
    # Generation cut short by a token limit: everything so far was reasoning, and
    # none of it should be presented as the answer.
    assert run(["<think>never finished"]) == ("never finished", "")


def test_a_custom_tag_name_is_honoured():
    assert run(["<reasoning>why</reasoning>what"], tag="reasoning") == ("why", "what")


def test_empty_chunks_are_harmless():
    assert run(["", "<think>", "", "x", "", "</think>", "", "y"]) == ("x", "y")


# --------------------------------------------------------------------------- #
# Non-streaming helper
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "text,expected",
    [
        ("<think>a</think>b", ("a", "b")),
        ("no tags at all", ("", "no tags at all")),
        ("<think>only thinking", ("only thinking", "")),
    ],
)
def test_strip_thinking_handles_whole_responses(text, expected):
    assert strip_thinking(text) == expected


def test_parser_reports_whether_it_is_mid_thought():
    parser = ThinkingTagParser()
    assert not parser.in_thinking
    parser.feed("<think>partial")
    assert parser.in_thinking
    parser.feed("</think>")
    assert not parser.in_thinking
