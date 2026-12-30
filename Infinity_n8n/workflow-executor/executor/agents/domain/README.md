# Business domains

The 31 business agents, grouped by industry, plus the written guidance each
industry gives the planner's AI.

**In one sentence:**

> Each industry folder holds agents and a short "how to think about work here"
> note; switching a folder off removes both from the executor and from the
> planner at once.

---

## How the folders are laid out

```
domain/
  fintech/
    __init__.py              DOMAIN    = DomainSpec(...)    guidance for the whole area
    payments/
      __init__.py            SUBDOMAIN = SubdomainSpec(...) guidance for this slice
      agents.py              @agent(domain=..., subdomain=..., aliases=[...])
      connector.py           vendor-calling agent, where there is one
    accounting/  lending/  risk/
  healthcare/   clinical/  pharmacy/  claims/
  ecommerce/    catalog/   orders/
  logistics/    routing/   shipping/  inventory/
  edtech/       assessment/ content/
  erp/          core/      hr/
```

There is no list to register in. A folder whose `__init__.py` defines `DOMAIN`
or `SUBDOMAIN` **is** a domain or sub-domain. `python -m executor domains` shows
what exists and what is switched on.

**Why two levels?** "Fintech" is too broad to give useful advice. What matters
for taking a card payment and for month-end bookkeeping barely overlaps. So the
specific advice sits on the sub-domain, and the domain keeps only what applies
to all of it. Example, from `fintech/payments/__init__.py`: "Give every
capture, refund or payout an idempotency key built from something stable in the
source data."

## The 31 agents

Kind: **Computes** = plain code, no AI and no internet. **AI** = calls the
local model. **Vendor** = a web call to an outside service; needs an account
and a secret.

| Area | Agent | What it does | Kind |
|---|---|---|---|
| fintech/payments | `validate_iban` | Checks an IBAN's country, length and checksum | Computes |
| fintech/payments | `validate_card` | Checks a card number's checksum and network; returns it masked | Computes |
| fintech/payments | `fx_convert` | Converts money with a rate you supply; never looks one up | Computes |
| fintech/payments | `payment_gateway_request` | Create, check, capture or refund a payment | Vendor |
| fintech/accounting | `reconcile_transactions` | Matches a ledger against a bank feed | Computes |
| fintech/accounting | `categorize_transaction` | Puts a transaction in an accounting category | AI |
| fintech/lending | `amortization_schedule` | A loan's full repayment table | Computes |
| fintech/risk | `detect_transaction_anomalies` | Flags unusual amounts, bursts, odd hours, new payees | Computes |
| healthcare/clinical | `validate_npi` | Checks a US provider number | Computes |
| healthcare/clinical | `deidentify_phi` | Removes names, dates, record numbers from clinical text | Computes |
| healthcare/clinical | `parse_hl7_v2` | Splits an HL7 v2 hospital message into fields | Computes |
| healthcare/clinical | `extract_clinical_fields` | Pulls named fields out of a clinical note | AI |
| healthcare/clinical | `summarize_clinical_note` | Short handover summary, only what the note says | AI |
| healthcare/pharmacy | `health_reference_lookup` | Looks up FHIR R4, RxNorm or openFDA | Vendor |
| healthcare/claims | (none yet) | Guidance only | - |
| logistics/routing | `route_distance` | Straight-line distances between stops | Computes |
| logistics/routing | `optimize_stop_order` | A short driving order for a list of stops | Computes |
| logistics/routing | `estimate_eta` | Arrival time at each stop | Computes |
| logistics/inventory | `calculate_reorder_point` | Reorder point and safety stock | Computes |
| logistics/inventory | `detect_stock_issues` | Flags stock about to run out or not moving | Computes |
| logistics/shipping | `carrier_tracking` | Track a parcel or get a rate | Vendor |
| ecommerce/catalog | `normalize_product` | Cleans a messy supplier product record | AI |
| ecommerce/catalog | `generate_product_copy` | Writes a product description | AI |
| ecommerce/catalog | `storefront_request` | Read or write products, orders, customers on a shop | Vendor |
| ecommerce/orders | `calculate_cart` | Cart totals, discounts, tax and shipping, every step shown | Computes |
| ecommerce/orders | `check_inventory` | What part of an order can be fulfilled from stock | Computes |
| edtech/assessment | `grade_objective_quiz` | Marks answers against an answer key | Computes |
| edtech/assessment | `grade_against_rubric` | Scores a written answer against a rubric, with reasons | AI |
| edtech/assessment | `flag_students_for_review` | Which students a teacher should look at, and why | Computes |
| edtech/content | `readability_score` | Reading grade level and reading ease | Computes |
| edtech/content | `generate_quiz_questions` | Writes quiz questions from given material | AI |
| erp/core | `erp_query` | Read or write a record in an ERP or HR system | Vendor |
| erp/hr | (none yet) | Guidance only | - |

Totals: 19 Computes, 7 AI, 5 Vendor. All are tested with fakes
(`tests/test_domains.py`, 36 tests). The 5 Vendor agents have **never been
called against a real vendor**.

## The switches

```bash
EXECUTOR_DOMAIN_FINTECH=false                      # a whole area off
EXECUTOR_SUBDOMAINS_FINTECH=payments,accounting    # or keep only some of it
python -m executor export-manifest                 # always needed after a change
```

One setting, two effects: this executor refuses to run the area's agents, and
the planner never learns they exist, because the catalogue is written from
whatever is on.

Switched-off agents are still loaded, which gives a better error. A workflow
using `validate_iban` with fintech off gets this, not "no such agent":

```
[domain_switched_off] at node n1: 'validate_iban' exists, but the fintech/payments
area is switched off in this executor. Enable it and regenerate the manifest, or
use a different agent.
```

## Vendors are data, not new agents

There will never be an agent for every product someone might name. So an agent
is built around the **action** (take a payment, read a worker record, track a
parcel), and each vendor is a **profile**: a base address, a login style, and a
path per action. Profiles live in `executor/connectors.py`.

| Agent | Vendor profiles |
|---|---|
| `payment_gateway_request` | Stripe, Razorpay, PhonePe, Paytm, Cashfree, Adyen |
| `erp_query` | Oracle Fusion, Oracle EBS, Workday, SAP S/4HANA, SuccessFactors, NetSuite, Dynamics 365, BambooHR |
| `carrier_tracking` | FedEx, UPS, DHL, Delhivery, Blue Dart, Shiprocket, AfterShip |
| `storefront_request` | Shopify, WooCommerce, BigCommerce |
| `health_reference_lookup` | FHIR R4 server, RxNorm, openFDA |

27 profiles in all. Adding a vendor is one dictionary entry. Adding an action to
a vendor is one line in that entry.

A profile is a **shaped web call**, not a full vendor integration. Where that is
not enough, it says so: PhonePe and Paytm need a signature (checksum) on each
request, and the agent tells you to compute it in an earlier step.

## Closest match

Agents list `aliases` (vendor names and industry words they can serve), and
sub-domains list `covers` (words their area handles). Together that is 320
terms in the current catalogue. Real lookups from it:

```
phonepe   -> payment_gateway_request
workday   -> erp_query
epic      -> health_reference_lookup
icd-10    -> healthcare/claims        (no agent yet; the area claims the word)
```

The planner's first prompt lists the first 90 of these terms (alphabetically);
the model finds the rest with the `search_agents` tool. When a search matches
weakly, the tool tells the model: pick the closest agent that can do the work
and record the assumption in `meta.assumptions`. When nothing matches, it says
so, and suggests `http_request` or saying plainly that it cannot be built,
rather than inventing a block.

## Adding an agent

One file, then rewrite the catalogue:

```python
@agent(
    name="settle_upi_batch",
    domain="fintech",
    subdomain="payments",
    aliases=["upi", "npci", "settlement file", "batch settlement"],
    description=(
        "Reconcile a UPI settlement file against captured payments. Use it at "
        "end of day, when the gateway's settlement report needs matching to "
        "what the ledger thinks was taken."
    ),
    tags=["fintech", "payments"],
)
class SettleUpiBatch(Agent):
    class Config(BaseModel): ...
    class Input(BaseModel): ...
    class Output(BaseModel): ...
    async def run(self, i, cfg, ctx): ...
```

```bash
python -m executor export-manifest
```

- **`description` is read by the AI.** It must say *when to use the agent*.
  Under 30 characters is rejected, because a vague description means the
  planner quietly never picks it.
- **`aliases` is how a request finds you.** List the vendors, file formats and
  industry words people actually type.
- **Prefer a vendor profile to a new agent.** If it is "the same call to a
  different vendor", add a `Connector` in `executor/connectors.py` instead.

## Left out on purpose

- **No medical decisions.** Healthcare agents parse, extract, de-identify and
  summarise. None diagnose, triage or score risk. An extraction can be checked
  against the source; a diagnosis cannot. The healthcare guidance tells the
  planner not to build one from general AI blocks either.
- **No decisions about people or money.** Loan eligibility, hiring, pay, final
  grades, freezing an account: the agents produce the data and a proposed
  change, and a person decides. ERP guidance says "submit for approval; never
  approve".
- **No made-up numbers.** Money uses exact decimals, distances use the
  haversine formula, reorder points use the standard formulas, readability uses
  Flesch-Kincaid. Where a number matters, code computes it; an AI asked for a
  total can give a confident wrong one.
