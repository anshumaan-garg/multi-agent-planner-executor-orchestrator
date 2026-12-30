"""Tests for the binding grammar.

These matter more than their size suggests: this module is the one place the
planner's "is this graph valid" answer and the executor's "what is this value"
answer have to agree. Every case here is a way they could quietly disagree.
"""

from __future__ import annotations

import pytest

from infinity_shared.graph.mapping import (
    PathError,
    UnknownNodeError,
    extract_refs,
    find_key,
    get_path,
    matching_name,
    render_template,
    resolve,
    resolve_inputs,
    template_syntax_errors,
)
from infinity_shared.graph.models import LiteralValue, Ref

SCOPE = {
    "n1": {
        "output": {
            "text": "Once upon a time",
            "count": 5,
            "ok": True,
            "results": [
                {"url": "https://a.example", "score": 0.9},
                {"url": "https://b.example", "score": 0.4},
            ],
            "nested": {"deep": {"leaf": "found me"}},
        }
    },
    "n2": {"item": {"url": "https://c.example"}, "index": 3},
}


# --------------------------------------------------------------------------- #
# Refs
# --------------------------------------------------------------------------- #


def test_ref_resolves_to_the_referenced_value():
    ref = Ref.model_validate({"from": "n1", "path": "output.text"})
    assert resolve(ref, SCOPE) == "Once upon a time"


def test_ref_walks_into_lists_by_numeric_segment():
    ref = Ref.model_validate({"from": "n1", "path": "output.results.1.url"})
    assert resolve(ref, SCOPE) == "https://b.example"


def test_ref_reaches_the_foreach_item_and_index_scopes():
    item = Ref.model_validate({"from": "n2", "path": "item.url"})
    index = Ref.model_validate({"from": "n2", "path": "index"})
    assert resolve(item, SCOPE) == "https://c.example"
    assert resolve(index, SCOPE) == 3


def test_ref_to_an_unknown_node_names_the_node():
    ref = Ref.model_validate({"from": "nope", "path": "output.text"})
    with pytest.raises(UnknownNodeError, match="nope"):
        resolve(ref, SCOPE)


def test_ref_to_a_missing_field_lists_what_was_available():
    ref = Ref.model_validate({"from": "n1", "path": "output.missing"})
    with pytest.raises(PathError) as exc:
        resolve(ref, SCOPE)
    assert "missing" in str(exc.value)
    assert "text" in str(exc.value)  # the error shows real keys, so it is fixable


# --------------------------------------------------------------------------- #
# Literals
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "value", ["plain", 42, 3.5, True, None, {"a": 1}, [1, 2, 3]]
)
def test_literal_passes_through_untouched(value):
    assert resolve(LiteralValue(value=value), SCOPE) == value


def test_literal_string_is_never_treated_as_a_template():
    literal = LiteralValue(value="keep {{ n1.output.text }} as-is")
    assert resolve(literal, SCOPE) == "keep {{ n1.output.text }} as-is"


def test_bare_scalars_are_literals():
    assert resolve(7, SCOPE) == 7
    assert resolve(False, SCOPE) is False
    assert resolve("no placeholders here", SCOPE) == "no placeholders here"


# --------------------------------------------------------------------------- #
# Templates
# --------------------------------------------------------------------------- #


def test_template_interpolates_into_surrounding_text():
    out = render_template("Summarize: {{ n1.output.text }} -- thanks", SCOPE)
    assert out == "Summarize: Once upon a time -- thanks"


def test_template_can_join_several_nodes():
    out = render_template("{{ n1.output.text }} / {{ n2.item.url }}", SCOPE)
    assert out == "Once upon a time / https://c.example"


def test_a_lone_placeholder_keeps_the_original_type():
    # "{{ n1.output.count }}" must give the integer 5, not the string "5", or every
    # numeric input silently becomes a string on its way through a template.
    assert render_template("{{ n1.output.count }}", SCOPE) == 5
    assert render_template("  {{ n1.output.ok }}  ", SCOPE) is True
    assert render_template("{{ n1.output.results }}", SCOPE) == SCOPE["n1"]["output"]["results"]


def test_interpolated_non_strings_are_rendered_readably():
    assert render_template("n={{ n1.output.count }}", SCOPE) == "n=5"
    assert render_template("ok={{ n1.output.ok }}", SCOPE) == "ok=true"
    assert "https://a.example" in render_template("{{ n1.output.results }}!", SCOPE)


def test_whitespace_inside_the_braces_is_tolerated():
    assert render_template("{{n1.output.text}}", SCOPE) == "Once upon a time"
    assert render_template("{{    n1.output.text    }}", SCOPE) == "Once upon a time"


def test_template_typo_in_the_node_id_raises_rather_than_rendering_blank():
    with pytest.raises(UnknownNodeError):
        render_template("Summarize: {{ nope.output.text }}", SCOPE)


def test_template_typo_in_the_field_raises():
    with pytest.raises(PathError):
        render_template("Summarize: {{ n1.output.txet }}", SCOPE)


# --------------------------------------------------------------------------- #
# extract_refs -- what the planner validates against
# --------------------------------------------------------------------------- #


def test_extract_refs_finds_a_plain_ref():
    ref = Ref.model_validate({"from": "n1", "path": "output.text"})
    (found,) = extract_refs(ref)
    assert (found.node_id, found.path, found.origin) == ("n1", "output.text", "ref")


def test_extract_refs_reaches_inside_templates():
    # The whole point of the "both" approach: a reference buried in prose is still
    # a dependency, and still gets type-checked before the graph is emitted.
    found = extract_refs("Summarize {{ n1.output.text }} for {{ n2.item.url }}")
    assert [(f.node_id, f.path) for f in found] == [
        ("n1", "output.text"),
        ("n2", "item.url"),
    ]
    assert all(f.origin == "template" for f in found)


def test_extract_refs_reports_the_root_scope():
    (found,) = extract_refs("{{ n2.index }}")
    assert found.root == "index"


def test_literals_and_scalars_declare_no_dependencies():
    assert extract_refs(LiteralValue(value="{{ n1.output.text }}")) == []
    assert extract_refs(42) == []
    assert extract_refs("no placeholders") == []


# --------------------------------------------------------------------------- #
# Malformed placeholders
# --------------------------------------------------------------------------- #


def test_wellformed_templates_report_no_syntax_errors():
    assert template_syntax_errors("a {{ n1.output.text }} b {{ n2.index }}") == []
    assert template_syntax_errors("no placeholders at all") == []


def test_unclosed_placeholder_is_reported():
    errors = template_syntax_errors("Summarize {{ n1.output.text")
    assert len(errors) == 1
    assert "unclosed" in errors[0]


def test_placeholder_with_a_bad_root_scope_is_reported():
    # `n1.result` -- "result" is not one of output/item/index, so this would have
    # rendered literally into the prompt instead of failing loudly.
    errors = template_syntax_errors("Summarize {{ n1.result }}")
    assert len(errors) == 1
    assert "not a valid reference" in errors[0]


def test_bare_word_placeholder_is_reported():
    errors = template_syntax_errors("Hello {{ name }}")
    assert len(errors) == 1


def test_mixed_valid_and_invalid_reports_only_the_invalid_one():
    errors = template_syntax_errors("{{ n1.output.text }} and {{ oops }}")
    assert len(errors) == 1
    assert "oops" in errors[0]


# --------------------------------------------------------------------------- #
# get_path
# --------------------------------------------------------------------------- #


def test_get_path_walks_dicts_and_lists():
    assert get_path(SCOPE["n1"], "output.nested.deep.leaf") == "found me"
    assert get_path(SCOPE["n1"], "output.results.0.score") == 0.9


def test_get_path_rejects_a_non_numeric_list_index():
    with pytest.raises(PathError, match="must be a number"):
        get_path(SCOPE["n1"], "output.results.url")


def test_get_path_reports_an_out_of_range_index():
    with pytest.raises(PathError, match="out of range"):
        get_path(SCOPE["n1"], "output.results.9.url")


def test_get_path_refuses_to_descend_into_a_scalar():
    with pytest.raises(PathError, match="type str"):
        get_path(SCOPE["n1"], "output.text.length")


def test_get_path_does_not_expose_python_attributes():
    # Bindings address data, never objects -- otherwise a graph could reach into
    # the runtime through a path like `output.__class__`.
    with pytest.raises(PathError):
        get_path(SCOPE["n1"], "output.text.upper")


# --------------------------------------------------------------------------- #
# resolve_inputs
# --------------------------------------------------------------------------- #


def test_resolve_inputs_resolves_a_whole_node():
    resolved = resolve_inputs(
        {
            "article": Ref.model_validate({"from": "n1", "path": "output.text"}),
            "prompt": "Summarize {{ n1.output.text }}",
            "limit": 200,
            "opts": LiteralValue(value={"deep": True}),
        },
        SCOPE,
    )
    assert resolved == {
        "article": "Once upon a time",
        "prompt": "Summarize Once upon a time",
        "limit": 200,
        "opts": {"deep": True},
    }


def test_resolve_inputs_names_the_field_that_failed():
    with pytest.raises(UnknownNodeError, match="'prompt'"):
        resolve_inputs({"prompt": "{{ ghost.output.text }}"}, SCOPE)


# --------------------------------------------------------------------------- #
# A value under another name
# --------------------------------------------------------------------------- #
# A plan names the value it expects -- "transaction_ref" -- before anyone has
# seen the real reply, which may say "transactionRef", put it one level in, or
# call it plain "id". This holds for any block in any domain, so the executor
# looks for the value, but only takes a pick it can be sure of, and says what
# it took.

REPLY = {
    "confirm_payment": {
        "output": {
            "data": {"id": "tx_9", "status": "captured", "amount": 40},
            "ok": True,
        }
    },
}


def _read(scope, node_id, path):
    notes: list[str] = []
    value = resolve(Ref.model_validate({"from": node_id, "path": path}), scope, notes)
    return value, notes


def test_a_name_written_differently_is_found():
    scope = {"pay": {"output": {"data": {"transactionRef": "tx_1"}}}}
    value, notes = _read(scope, "pay", "output.data.transaction_ref")
    assert value == "tx_1"
    assert notes == [
        "pay.output.data.transaction_ref is not there as written; read "
        "pay.output.data.transactionRef (the same name, written differently)"
    ]


def test_a_name_one_level_further_in_is_found():
    scope = {"pay": {"output": {"data": {"payment": {"transaction_ref": "tx_2"}}}}}
    value, notes = _read(scope, "pay", "output.data.transaction_ref")
    assert value == "tx_2"
    assert "read pay.output.data.payment.transaction_ref (found further inside)" in notes[0]


def test_an_id_under_another_id_word_is_found():
    scope = {"erp": {"output": {"data": {"orderNumber": "SO-7", "lines": []}}}}
    assert _read(scope, "erp", "output.data.order_ref")[0] == "SO-7"


def test_an_id_held_by_the_thing_it_names_is_found():
    flat = {"crm": {"output": {"data": {"customer": "cus_1"}}}}
    assert _read(flat, "crm", "output.data.customer_id")[0] == "cus_1"
    inside = {"crm": {"output": {"data": {"customer": {"id": "cus_2", "name": "Ana"}}}}}
    value, notes = _read(inside, "crm", "output.data.customer_id")
    assert value == "cus_2"
    assert "read crm.output.data.customer.id" in notes[0]


def test_an_id_the_reply_calls_plain_id_is_found():
    value, notes = _read(REPLY, "confirm_payment", "output.data.transaction_ref")
    assert value == "tx_9"
    assert "(the only identifier here)" in notes[0]


def test_a_value_found_as_written_leaves_no_note():
    value, notes = _read(REPLY, "confirm_payment", "output.data.status")
    assert value == "captured"
    assert notes == []


def test_two_possible_ids_are_not_guessed_between():
    scope = {"pay": {"output": {"data": {"id": "a", "order_id": "b"}}}}
    with pytest.raises(PathError, match="transaction_ref"):
        _read(scope, "pay", "output.data.transaction_ref")


def test_a_name_found_in_two_places_further_in_is_not_guessed_between():
    scope = {"pay": {"output": {"data": {"a": {"total": 1}, "b": {"total": 2}}}}}
    with pytest.raises(PathError, match="total"):
        _read(scope, "pay", "output.data.total")


def test_only_an_id_is_ever_read_as_the_replys_id():
    # "amount" is not an identifier, so the reply's one id is no answer for it.
    scope = {"pay": {"output": {"data": {"id": "tx_1"}}}}
    with pytest.raises(PathError, match="amount"):
        _read(scope, "pay", "output.data.amount")


def test_each_input_says_which_value_it_found_elsewhere():
    notes: list[str] = []
    inputs = {
        "ref": Ref.model_validate({"from": "confirm_payment", "path": "output.data.transaction_ref"}),
        "line": "Paid: {{ confirm_payment.output.data.transaction_ref }}",
    }
    out = resolve_inputs(inputs, REPLY, notes)
    assert out == {"ref": "tx_9", "line": "Paid: tx_9"}
    assert [note.split(":")[0] for note in notes] == ["input 'ref'", "input 'line'"]


def test_names_are_matched_the_same_way_on_both_sides():
    # The planner runs this on a block's listed outputs, the executor (inside
    # find_key) on a real reply.
    assert matching_name(["invoice_no", "total"], "invoice_id") == (
        "invoice_no", "the same thing under another id name"
    )
    assert matching_name(["patientId"], "patient_id")[0] == "patientId"
    assert matching_name(["order_id", "orderNo"], "order_ref") is None  # two: no pick
    assert matching_name(["total"], "amount") is None
    assert find_key({"total": 1}, "amount") is None
