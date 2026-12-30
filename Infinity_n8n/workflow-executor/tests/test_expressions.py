"""Tests for the restricted condition evaluator.

Half of these are ordinary behaviour; the other half are attempts to break out.
That second half matters because a workflow graph is data from outside -- model
generated, pasted, downloaded -- and a branch condition is the one place in the
format where that data is code.
"""

from __future__ import annotations

import pytest

from executor.errors import ExpressionError
from executor.expressions import evaluate, is_true, names_used, parse

SCOPE = {
    "count": 3,
    "name": "alpha",
    "items": [1, 2, 3],
    "record": {"status": "ok", "score": 0.9},
    "flag": True,
    "nothing": None,
}


# --------------------------------------------------------------------------- #
# The ordinary cases
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "source,expected",
    [
        ("count > 2", True),
        ("count >= 3 and flag", True),
        ("count == 4 or name == 'alpha'", True),
        ("not flag", False),
        ("name in ['alpha', 'beta']", True),
        ("'status' in record", True),
        ("len(items) == 3", True),
        ("sum(items) > 5", True),
        ("record['status'] == 'ok'", True),
        ("items[0] + items[1] == 3", True),
        ("count * 2 - 1 == 5", True),
        ("nothing is None", True),
        ("1 < count < 10", True),
        ("max(items) if flag else 0", 3),
        ("[x for x in items]", None),  # rejected -- see the next test
    ][:-1],
)
def test_ordinary_conditions_evaluate(source, expected):
    assert evaluate(source, SCOPE) == expected


def test_is_true_coerces_to_a_decision():
    assert is_true("items", SCOPE) is True
    assert is_true("nothing", SCOPE) is False


def test_and_short_circuits():
    # `items and items[0]` must not index an empty list, which is exactly the
    # pattern a generated branch condition tends to use.
    assert evaluate("items and items[0] > 0", {"items": []}) == []


# --------------------------------------------------------------------------- #
# Escape attempts
# --------------------------------------------------------------------------- #


def test_attribute_access_is_refused():
    # `x.__class__.__bases__` is the first rung of every sandbox escape, so
    # attributes are excluded outright rather than filtered.
    with pytest.raises(ExpressionError, match="attribute access"):
        parse("record.__class__")


def test_dunder_traversal_is_refused_even_on_a_plain_value():
    with pytest.raises(ExpressionError, match="attribute access"):
        parse("name.__class__.__mro__")


def test_arbitrary_calls_are_refused():
    with pytest.raises(ExpressionError, match="not available"):
        parse("open('/etc/passwd')")


def test_import_is_refused():
    with pytest.raises(ExpressionError):
        parse("__import__('os')")


def test_lambdas_are_refused():
    with pytest.raises(ExpressionError):
        parse("(lambda: 1)()")


def test_comprehensions_are_refused():
    with pytest.raises(ExpressionError):
        parse("[x for x in items]")


def test_assignment_is_refused():
    with pytest.raises(ExpressionError):
        parse("count := 5")


def test_calling_something_that_is_not_a_plain_name_is_refused():
    with pytest.raises(ExpressionError):
        parse("record['f']()")


def test_keyword_arguments_are_refused():
    with pytest.raises(ExpressionError, match="keyword arguments"):
        parse("sorted(items, reverse=True)")


def test_statements_are_refused():
    with pytest.raises(ExpressionError, match="could not parse"):
        parse("import os")


def test_an_empty_condition_is_refused():
    with pytest.raises(ExpressionError, match="empty"):
        parse("   ")


# --------------------------------------------------------------------------- #
# Error quality
# --------------------------------------------------------------------------- #


def test_an_unknown_name_says_what_is_available():
    # This message is fed back to the planning model to self-correct, so it has
    # to name the alternatives rather than just complain.
    with pytest.raises(ExpressionError) as exc:
        evaluate("status == 'ok'", SCOPE)
    message = str(exc.value)
    assert "status" in message
    assert "count" in message and "record" in message


def test_a_syntax_error_quotes_the_condition():
    with pytest.raises(ExpressionError, match="could not parse"):
        parse("count >")


def test_indexing_something_missing_is_reported_not_raised_raw():
    with pytest.raises(ExpressionError, match="cannot index"):
        evaluate("record['absent']", SCOPE)


def test_a_disallowed_function_lists_the_allowed_ones():
    with pytest.raises(ExpressionError) as exc:
        parse("eval('1')")
    assert "len" in str(exc.value)


# --------------------------------------------------------------------------- #
# names_used -- what the validator checks against
# --------------------------------------------------------------------------- #


def test_names_used_reports_free_names_only():
    assert names_used("len(items) > count") == {"items", "count"}


def test_names_used_ignores_builtins_and_literals():
    assert names_used("len(['a', 'b']) > 1") == set()


def test_names_used_rejects_a_broken_condition():
    with pytest.raises(ExpressionError):
        names_used("count >")
