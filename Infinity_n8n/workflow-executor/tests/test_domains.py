"""Tests for the business domains, the switches, and closest match.

Two things are being protected.

The switch has to be real on **both** sides. Turning a domain off must not merely
hide it from a list -- the executor has to refuse to run its agents, and the
planner has to never learn they exist. Since the planner only reads the generated
manifest, that reduces to: the manifest must not contain them.

And the closest-match machinery has to work, because the alternative is a planner
that meets "refund a PhonePe payment", finds no agent called `phonepe_refund`,
and invents one. There will never be a block per vendor, so the catalogue has to
be able to say what does cover a name.
"""

from __future__ import annotations

import pytest
from infinity_shared.graph.models import Workflow
from infinity_shared.graph.validator import validate

from executor import domains as domains_mod
from executor import manifest as manifest_mod
from executor.config import Settings
from executor.connectors import CONNECTORS, connectors_for, find_connector
from executor.registry import discover


@pytest.fixture(scope="module")
def registry():
    return discover()


def manifest_for(registry, settings: Settings):
    return manifest_mod.build(registry, settings)


# --------------------------------------------------------------------------- #
# Structure
# --------------------------------------------------------------------------- #


def test_every_domain_folder_declares_itself():
    found = domains_mod.load_domains()
    assert {"fintech", "healthcare", "ecommerce", "logistics", "edtech", "erp"} <= set(found)


def test_every_domain_has_subdomains_with_guidance():
    for name in domains_mod.load_domains():
        subs = domains_mod.load_subdomains(name)
        assert subs, f"{name} has no subdomains"
        for sub_name, sub in subs.items():
            # A subdomain exists to carry guidance a domain is too coarse to
            # give. One without a prompt is just a folder.
            assert sub.prompt.strip(), f"{name}/{sub_name} has no prompt"
            assert sub.covers, f"{name}/{sub_name} claims no vendors or terms"


def test_a_domains_folder_name_must_match_its_spec():
    # The folder name is what EXECUTOR_DOMAIN_X refers to, so a mismatch would
    # make a switch silently control nothing.
    for name, spec in domains_mod.load_domains().items():
        assert spec.name == name


def test_every_domain_agent_declares_where_it_lives(registry):
    for entry in registry.entries():
        if entry.domain is None:
            continue
        assert entry.subdomain, f"{entry.name} has a domain but no subdomain"
        assert entry.subdomain in domains_mod.load_subdomains(entry.domain)


# --------------------------------------------------------------------------- #
# The switches
# --------------------------------------------------------------------------- #


def test_all_domains_are_on_by_default(registry):
    manifest = manifest_for(registry, Settings())
    assert {d.name for d in manifest.domains} == set(domains_mod.load_domains())


def test_switching_a_domain_off_removes_its_agents_from_the_manifest(registry):
    on = manifest_for(registry, Settings())
    off = manifest_for(registry, Settings(domain_healthcare=False))

    assert len(off.agents) < len(on.agents)
    assert not [a for a in off.agents if a.domain == "healthcare"]
    assert "healthcare" not in {d.name for d in off.domains}


def test_switching_a_domain_off_removes_its_guidance(registry):
    # The planner is prompted from this. Telling a logistics-only planner how to
    # think about prior authorisations produces plans it cannot build.
    off = manifest_for(registry, Settings(domain_healthcare=False))
    assert "de-identify" not in off.domain_prompts().lower()

    on = manifest_for(registry, Settings())
    assert "de-identify" in on.domain_prompts().lower()


def test_switching_a_domain_off_removes_its_vocabulary(registry):
    off = manifest_for(registry, Settings(domain_healthcare=False))
    assert "epic" not in off.vocabulary()
    assert "phonepe" in off.vocabulary()  # fintech is still on


def test_general_purpose_agents_are_never_switched_off(registry):
    off = manifest_for(
        registry,
        Settings(
            domain_fintech=False,
            domain_healthcare=False,
            domain_ecommerce=False,
            domain_logistics=False,
            domain_edtech=False,
            domain_erp=False,
        ),
    )
    names = {a.name for a in off.agents}
    assert {"http_request", "llm_prompt", "set_value"} <= names
    assert off.domains == []


def test_a_domain_can_be_narrowed_to_some_subdomains(registry):
    narrowed = manifest_for(
        registry, Settings(subdomains_fintech="payments")
    )
    fintech = [a for a in narrowed.agents if a.domain == "fintech"]
    assert fintech
    assert {a.subdomain for a in fintech} == {"payments"}

    # And the guidance narrows with it.
    spec = next(d for d in narrowed.domains if d.name == "fintech")
    assert [s.name for s in spec.subdomains] == ["payments"]


def test_narrowing_does_not_affect_other_domains(registry):
    narrowed = manifest_for(registry, Settings(subdomains_fintech="payments"))
    healthcare = {a.subdomain for a in narrowed.agents if a.domain == "healthcare"}
    assert len(healthcare) > 1


def test_a_nonexistent_subdomain_is_ignored_rather_than_enabling_nothing(registry):
    narrowed = manifest_for(registry, Settings(subdomains_fintech="payments,typo"))
    fintech = {a.subdomain for a in narrowed.agents if a.domain == "fintech"}
    assert fintech == {"payments"}


# --------------------------------------------------------------------------- #
# What a switched-off agent looks like from outside
# --------------------------------------------------------------------------- #


def test_a_workflow_using_a_switched_off_agent_says_so(registry):
    # The failure mode this prevents: someone reads "no agent called
    # validate_iban", goes looking for a typo, and the name was right all along.
    settings = Settings(domain_fintech=False)
    selection = settings.enabled_areas()
    manifest = manifest_for(registry, settings)

    workflow = Workflow.model_validate(
        {
            "id": "wf",
            "name": "T",
            "nodes": [
                {"id": "n1", "agent": "validate_iban", "inputs": {"iban": "GB82 WEST"}}
            ],
        }
    )
    report = validate(
        workflow,
        manifest,
        switched_off=registry.switched_off(
            set(selection), domains_mod.areas_for(selection)
        ),
    )

    issue = next(i for i in report.errors if i.code == "domain_switched_off")
    assert "fintech/payments" in issue.message
    assert "switched off" in issue.message


def test_an_agent_that_really_does_not_exist_still_reads_as_missing(registry):
    settings = Settings()
    workflow = Workflow.model_validate(
        {"id": "wf", "name": "T", "nodes": [{"id": "n1", "agent": "teleport_parcel"}]}
    )
    report = validate(workflow, manifest_for(registry, settings), switched_off={})
    assert any(i.code == "unknown_agent" for i in report.errors)


# --------------------------------------------------------------------------- #
# Closest match -- the answer to "we cannot build a block for everything"
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "term,expected",
    [
        ("phonepe", "payment_gateway_request"),
        ("razorpay", "payment_gateway_request"),
        ("workday", "erp_query"),
        ("oracle", "erp_query"),
        ("sap", "erp_query"),
        ("delhivery", "carrier_tracking"),
        ("shopify", "storefront_request"),
        ("epic", "health_reference_lookup"),
        ("rxnorm", "health_reference_lookup"),
    ],
)
def test_a_vendor_name_resolves_to_the_agent_that_serves_it(registry, term, expected):
    manifest = manifest_for(registry, Settings())
    assert manifest.vocabulary().get(term) == expected


def test_an_industry_term_with_no_agent_still_resolves_to_an_area(registry):
    # No claims agent exists yet, but the subdomain claims the term -- so the
    # planner can be pointed at the right area instead of concluding nothing.
    manifest = manifest_for(registry, Settings())
    assert manifest.vocabulary().get("icd-10") == "healthcare/claims"


def test_closest_ranks_a_vendor_match_above_a_word_match(registry):
    manifest = manifest_for(registry, Settings())
    ranked = manifest.closest("phonepe refund")
    assert ranked
    assert ranked[0][1].name == "payment_gateway_request"


def test_closest_returns_something_for_a_vague_request(registry):
    manifest = manifest_for(registry, Settings())
    ranked = manifest.closest("send money to a supplier")
    assert ranked, "a vague request should still surface candidates"


def test_closest_returns_nothing_for_a_genuinely_unrelated_request(registry):
    # Important that this is empty rather than a bad guess: the catalogue saying
    # "nothing covers this" is what stops a block being invented.
    manifest = manifest_for(registry, Settings())
    assert manifest.closest("photosynthesis chlorophyll") == []


def test_generic_agents_claim_the_vendors_they_can_actually_serve(registry):
    manifest = manifest_for(registry, Settings())
    erp = manifest.get("erp_query")
    # One agent, many systems -- which is the only version of this that stays
    # current as vendors come and go.
    assert {"workday", "oracle", "netsuite"} <= set(erp.aliases)
    assert len(erp.aliases) > 20


# --------------------------------------------------------------------------- #
# Connector profiles
# --------------------------------------------------------------------------- #


def test_every_connector_declares_at_least_one_operation():
    for key, connector in CONNECTORS.items():
        assert connector.operations, f"{key} supports nothing"
        assert connector.base_url.startswith("http"), key


def test_connector_families_cover_the_agents_that_use_them():
    for family in ("payment", "erp", "carrier", "storefront", "health"):
        assert connectors_for(family), f"no providers for {family}"


def test_a_vendor_can_be_found_by_the_name_a_request_would_use():
    assert find_connector("phonepe").key == "phonepe"
    assert find_connector("phone pe").key == "phonepe"
    assert find_connector("Workday").key == "workday"
    assert find_connector("nonesuch") is None


def test_adding_a_vendor_needs_no_new_agent(registry):
    # The load-bearing property: providers are data. If this ever requires a new
    # agent class, the design has drifted.
    payment_agents = [
        e for e in registry.entries() if e.name == "payment_gateway_request"
    ]
    assert len(payment_agents) == 1
    assert len(connectors_for("payment")) >= 5


def test_a_connector_states_what_it_does_not_do():
    # PhonePe and Paytm sign requests with a checksum this profile cannot
    # compute. Saying so is better than failing opaquely at run time.
    assert "checksum" in CONNECTORS["phonepe"].notes.lower()
    assert CONNECTORS["rxnorm"].auth_style == "none"


# --------------------------------------------------------------------------- #
# The catalogue as the planner sees it
# --------------------------------------------------------------------------- #


def test_agents_are_grouped_by_area(registry):
    grouped = manifest_for(registry, Settings()).by_area()
    assert "fintech/payments" in grouped
    assert "general" in grouped
    assert all(grouped.values())


def test_the_domain_prompts_carry_the_obligations_not_just_descriptions(registry):
    prompts = manifest_for(registry, Settings()).domain_prompts()
    # Spot-check that the guidance says the things that actually matter.
    assert "idempotency" in prompts.lower()
    assert "never infer" in prompts.lower() or "do not infer" in prompts.lower()
    assert "rubric" in prompts.lower()


def test_the_manifest_stays_byte_stable_across_regeneration(registry):
    settings = Settings()
    first = manifest_mod.render(manifest_mod.build(registry, settings))
    second = manifest_mod.render(manifest_mod.build(registry, settings))
    assert first == second
