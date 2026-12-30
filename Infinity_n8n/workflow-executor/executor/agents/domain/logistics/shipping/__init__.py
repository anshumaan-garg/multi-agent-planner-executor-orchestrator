"""Shipping & Tracking."""

from infinity_shared.manifest import SubdomainSpec

SUBDOMAIN = SubdomainSpec(
    name="shipping",
    label="Shipping & Tracking",
    description="Carrier integration, tracking and exception handling.",
    covers=['fedex', 'ups', 'dhl', 'usps', 'royal mail', 'delhivery', 'bluedart', 'dtdc', 'ekart', 'shiprocket', 'aftership', 'tracking', 'awb', 'waybill', 'manifest', 'carrier', 'parcel'],
    prompt="""\
Poll carriers in one batched pass on a schedule, not once per shipment. Carrier
APIs rate-limit hard, and a throttled workflow looks broken when it is not.

Carriers disagree about status vocabulary. Normalise to your own set of states
early, and keep the carrier's raw status alongside it.

Exceptions are the output worth acting on. Surface what deviated from
expectation, rather than reporting everything that is fine.
""",
)
