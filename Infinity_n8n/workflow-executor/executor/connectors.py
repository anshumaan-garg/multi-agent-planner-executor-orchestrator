"""Provider profiles: how one agent serves many vendors.

The constraint this exists for is simple and permanent. There will never be an
agent for every product a request might name -- not for PhonePe *and* Razorpay
*and* Paytm *and* Cashfree, not for Oracle *and* Workday *and* SAP, and not for
whatever launches next quarter. Writing one block per vendor produces a catalogue
that is enormous, mostly stale, and still missing the one you need.

So vendors are **data, not code**. An agent is shaped by the *operation* -- create
a payment, read a worker, track a parcel -- and a profile supplies the base URL,
the authentication style, and the path for each operation it supports.

Adding PhonePe is a dict entry. Adding an operation to PhonePe is a line in that
entry. Neither is a new agent, a manifest change, or anything the planner has to
learn separately.

What this deliberately does *not* do is pretend to implement a vendor's API. A
profile is a shaped HTTP call: it knows where to send a request and how to
authenticate it, not what every field means. Anything a profile does not cover is
still reachable with `http_request`, and the agents say so rather than failing as
if the capability did not exist.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

__all__ = [
    "CONNECTORS",
    "Connector",
    "connectors_for",
    "describe_connectors",
    "find_connector",
    "operations_for",
]

AuthStyle = Literal["bearer", "header", "basic", "query", "none"]


@dataclass(frozen=True)
class Connector:
    """One vendor, and the operations this codebase knows how to shape."""

    key: str
    label: str
    #: Which agent family this belongs to, e.g. "payment", "erp", "carrier".
    family: str
    base_url: str
    auth_style: AuthStyle = "bearer"
    auth_header: str = "Authorization"
    #: Operation name to a path template. ``{id}`` and friends are filled from
    #: the agent's input.
    operations: dict[str, str] = field(default_factory=dict)
    #: Terms a request might use for this vendor.
    aliases: tuple[str, ...] = ()
    #: What this profile does not cover, stated plainly rather than discovered.
    notes: str = ""

    def path_for(self, operation: str) -> str | None:
        return self.operations.get(operation)


def _c(**kwargs) -> Connector:
    return Connector(**kwargs)


#: Base URLs point at sandbox or documented public hosts where one exists. They
#: are configurable per node, because every one of these has regional and
#: environment-specific variants that a table cannot usefully enumerate.
CONNECTORS: dict[str, Connector] = {
    # ---------------------------------------------------------- payments --
    "stripe": _c(
        key="stripe", label="Stripe", family="payment",
        base_url="https://api.stripe.com/v1",
        auth_style="bearer",
        operations={
            "create_payment": "/payment_intents",
            "get_payment": "/payment_intents/{id}",
            "capture_payment": "/payment_intents/{id}/capture",
            "refund": "/refunds",
            "list_payments": "/payment_intents",
        },
        aliases=("stripe", "payment intent"),
    ),
    "razorpay": _c(
        key="razorpay", label="Razorpay", family="payment",
        base_url="https://api.razorpay.com/v1",
        auth_style="basic",
        operations={
            "create_payment": "/orders",
            "get_payment": "/payments/{id}",
            "capture_payment": "/payments/{id}/capture",
            "refund": "/payments/{id}/refund",
            "list_payments": "/payments",
        },
        aliases=("razorpay", "upi", "india payments"),
    ),
    "phonepe": _c(
        key="phonepe", label="PhonePe", family="payment",
        base_url="https://api.phonepe.com/apis/hermes",
        auth_style="header", auth_header="X-VERIFY",
        operations={
            "create_payment": "/pg/v1/pay",
            "get_payment": "/pg/v1/status/{merchant_id}/{id}",
            "refund": "/pg/v1/refund",
        },
        aliases=("phonepe", "phone pe", "upi"),
        notes=(
            "PhonePe signs each request with a SHA-256 checksum over the payload, "
            "path and salt. Compute it in a preceding step and pass it as the "
            "credential; this profile will not compute it for you."
        ),
    ),
    "paytm": _c(
        key="paytm", label="Paytm", family="payment",
        base_url="https://securegw.paytm.in",
        auth_style="header", auth_header="X-CHECKSUMHASH",
        operations={
            "create_payment": "/theia/api/v1/initiateTransaction",
            "get_payment": "/v3/order/status",
            "refund": "/refund/apply",
        },
        aliases=("paytm", "upi"),
        notes="Also checksum-signed; the signature is computed by a preceding step.",
    ),
    "cashfree": _c(
        key="cashfree", label="Cashfree", family="payment",
        base_url="https://api.cashfree.com/pg",
        auth_style="header", auth_header="x-client-secret",
        operations={
            "create_payment": "/orders",
            "get_payment": "/orders/{id}",
            "refund": "/orders/{id}/refunds",
        },
        aliases=("cashfree", "upi"),
    ),
    "adyen": _c(
        key="adyen", label="Adyen", family="payment",
        base_url="https://checkout-test.adyen.com/v71",
        auth_style="header", auth_header="X-API-Key",
        operations={
            "create_payment": "/payments",
            "get_payment": "/payments/details",
            "refund": "/payments/{id}/refunds",
        },
        aliases=("adyen",),
    ),
    # --------------------------------------------------------------- erp --
    "oracle_fusion": _c(
        key="oracle_fusion", label="Oracle Fusion Cloud", family="erp",
        base_url="https://{host}/fscmRestApi/resources/11.13.18.05",
        auth_style="basic",
        operations={
            "query": "/{object}",
            "get": "/{object}/{id}",
            "create": "/{object}",
            "update": "/{object}/{id}",
        },
        aliases=("oracle", "oracle fusion", "fusion cloud", "oracle erp"),
        notes="Set host per environment. Objects are REST resource names, e.g. purchaseOrders.",
    ),
    "oracle_ebs": _c(
        key="oracle_ebs", label="Oracle E-Business Suite", family="erp",
        base_url="https://{host}/webservices/rest",
        auth_style="basic",
        operations={"query": "/{object}", "get": "/{object}/{id}", "create": "/{object}"},
        aliases=("oracle ebs", "e-business suite", "ebs"),
    ),
    "workday": _c(
        key="workday", label="Workday", family="erp",
        base_url="https://{host}/api/v1/{tenant}",
        auth_style="bearer",
        operations={
            "query": "/{object}",
            "get": "/{object}/{id}",
            "create": "/{object}",
            "update": "/{object}/{id}",
        },
        aliases=("workday", "hcm", "worker", "workday hr"),
        notes=(
            "Workday's REST API covers a subset of what its SOAP and RaaS "
            "interfaces do. For a report, point a http_request at the RaaS URL."
        ),
    ),
    "sap_s4": _c(
        key="sap_s4", label="SAP S/4HANA", family="erp",
        base_url="https://{host}/sap/opu/odata/sap",
        auth_style="basic",
        operations={
            "query": "/{object}",
            "get": "/{object}({id})",
            "create": "/{object}",
            "update": "/{object}({id})",
        },
        aliases=("sap", "s/4hana", "s4hana", "odata"),
        notes="OData: a write needs a CSRF token fetched first with a HEAD request.",
    ),
    "netsuite": _c(
        key="netsuite", label="NetSuite", family="erp",
        base_url="https://{host}.suitetalk.api.netsuite.com/services/rest/record/v1",
        auth_style="bearer",
        operations={
            "query": "/{object}",
            "get": "/{object}/{id}",
            "create": "/{object}",
            "update": "/{object}/{id}",
        },
        aliases=("netsuite", "suitetalk", "oracle netsuite"),
    ),
    "dynamics365": _c(
        key="dynamics365", label="Microsoft Dynamics 365", family="erp",
        base_url="https://{host}/api/data/v9.2",
        auth_style="bearer",
        operations={
            "query": "/{object}",
            "get": "/{object}({id})",
            "create": "/{object}",
            "update": "/{object}({id})",
        },
        aliases=("dynamics", "dynamics 365", "d365", "microsoft erp"),
    ),
    "successfactors": _c(
        key="successfactors", label="SAP SuccessFactors", family="erp",
        base_url="https://{host}/odata/v2",
        auth_style="basic",
        operations={"query": "/{object}", "get": "/{object}('{id}')", "update": "/{object}('{id}')"},
        aliases=("successfactors", "sap hr", "employee central"),
    ),
    "bamboohr": _c(
        key="bamboohr", label="BambooHR", family="erp",
        base_url="https://api.bamboohr.com/api/gateway.php/{tenant}/v1",
        auth_style="basic",
        operations={"query": "/{object}", "get": "/{object}/{id}", "update": "/{object}/{id}"},
        aliases=("bamboohr", "bamboo"),
    ),
    # ----------------------------------------------------------- carriers --
    "fedex": _c(
        key="fedex", label="FedEx", family="carrier",
        base_url="https://apis.fedex.com",
        auth_style="bearer",
        operations={"track": "/track/v1/trackingnumbers", "rate": "/rate/v1/rates/quotes"},
        aliases=("fedex",),
    ),
    "ups": _c(
        key="ups", label="UPS", family="carrier",
        base_url="https://onlinetools.ups.com/api",
        auth_style="bearer",
        operations={"track": "/track/v1/details/{id}", "rate": "/rating/v1/Rate"},
        aliases=("ups",),
    ),
    "dhl": _c(
        key="dhl", label="DHL", family="carrier",
        base_url="https://api-eu.dhl.com",
        auth_style="header", auth_header="DHL-API-Key",
        operations={"track": "/track/shipments"},
        aliases=("dhl",),
    ),
    "delhivery": _c(
        key="delhivery", label="Delhivery", family="carrier",
        base_url="https://track.delhivery.com/api",
        auth_style="bearer",
        operations={"track": "/v1/packages/json"},
        aliases=("delhivery",),
    ),
    "bluedart": _c(
        key="bluedart", label="Blue Dart", family="carrier",
        base_url="https://apigateway.bluedart.com",
        auth_style="header", auth_header="JWTToken",
        operations={"track": "/in/transportation/tracking/v1/shipment"},
        aliases=("bluedart", "blue dart"),
    ),
    "shiprocket": _c(
        key="shiprocket", label="Shiprocket", family="carrier",
        base_url="https://apiv2.shiprocket.in/v1/external",
        auth_style="bearer",
        operations={"track": "/courier/track/awb/{id}", "rate": "/courier/serviceability"},
        aliases=("shiprocket",),
    ),
    "aftership": _c(
        key="aftership", label="AfterShip", family="carrier",
        base_url="https://api.aftership.com/v4",
        auth_style="header", auth_header="aftership-api-key",
        operations={"track": "/trackings/{id}"},
        aliases=("aftership", "multi-carrier"),
        notes="Aggregates many carriers, which is often simpler than one profile each.",
    ),
    # -------------------------------------------------------- storefronts --
    "shopify": _c(
        key="shopify", label="Shopify", family="storefront",
        base_url="https://{host}/admin/api/2024-10",
        auth_style="header", auth_header="X-Shopify-Access-Token",
        operations={
            "query": "/{object}.json",
            "get": "/{object}/{id}.json",
            "create": "/{object}.json",
            "update": "/{object}/{id}.json",
        },
        aliases=("shopify",),
    ),
    "woocommerce": _c(
        key="woocommerce", label="WooCommerce", family="storefront",
        base_url="https://{host}/wp-json/wc/v3",
        auth_style="basic",
        operations={
            "query": "/{object}",
            "get": "/{object}/{id}",
            "create": "/{object}",
            "update": "/{object}/{id}",
        },
        aliases=("woocommerce", "woo", "wordpress shop"),
    ),
    "bigcommerce": _c(
        key="bigcommerce", label="BigCommerce", family="storefront",
        base_url="https://api.bigcommerce.com/stores/{tenant}/v3",
        auth_style="header", auth_header="X-Auth-Token",
        operations={"query": "/{object}", "get": "/{object}/{id}", "update": "/{object}/{id}"},
        aliases=("bigcommerce",),
    ),
    # ------------------------------------------------------------ health --
    "fhir": _c(
        key="fhir", label="FHIR R4 server", family="health",
        base_url="https://{host}/fhir",
        auth_style="bearer",
        operations={"query": "/{object}", "get": "/{object}/{id}", "create": "/{object}"},
        aliases=("fhir", "smart on fhir", "epic", "cerner", "r4"),
        notes=(
            "Most EHR vendors expose FHIR R4, so one profile usually covers Epic, "
            "Cerner and the rest -- point host at the vendor's endpoint."
        ),
    ),
    "openfda": _c(
        key="openfda", label="openFDA", family="health",
        base_url="https://api.fda.gov",
        auth_style="query", auth_header="api_key",
        operations={"query": "/drug/{object}.json"},
        aliases=("openfda", "fda", "drug label", "adverse event"),
    ),
    "rxnorm": _c(
        key="rxnorm", label="RxNorm", family="health",
        base_url="https://rxnav.nlm.nih.gov/REST",
        auth_style="none",
        operations={"query": "/{object}.json", "get": "/rxcui/{id}/{object}.json"},
        aliases=("rxnorm", "rxnav", "rxcui", "drug code"),
        notes="Public, no key needed.",
    ),
}


def connectors_for(family: str) -> dict[str, Connector]:
    return {key: c for key, c in CONNECTORS.items() if c.family == family}


def operations_for(family: str) -> list[str]:
    """Every operation any provider in a family supports."""
    found: set[str] = set()
    for connector in connectors_for(family).values():
        found.update(connector.operations)
    return sorted(found)


def find_connector(term: str) -> Connector | None:
    """Match a vendor name a request might use to a profile."""
    needle = term.strip().lower()
    if needle in CONNECTORS:
        return CONNECTORS[needle]
    for connector in CONNECTORS.values():
        if needle == connector.label.lower() or needle in connector.aliases:
            return connector
    return None


def describe_connectors(family: str) -> str:
    """Prompt text listing what a family covers, for an agent's description."""
    return ", ".join(sorted(c.label for c in connectors_for(family).values()))


def family_aliases(family: str) -> list[str]:
    """Every term a family's providers answer to, for the agent's aliases."""
    found: set[str] = set()
    for connector in connectors_for(family).values():
        found.add(connector.key)
        found.update(connector.aliases)
    return sorted(found)
