"""Risk & Monitoring."""

from infinity_shared.manifest import SubdomainSpec

SUBDOMAIN = SubdomainSpec(
    name="risk",
    label="Risk & Monitoring",
    description="Transaction monitoring, anomaly detection and review queues.",
    covers=['fraud', 'aml', 'kyc', 'sanctions', 'anomaly', 'velocity', 'monitoring', 'suspicious', 'alert', 'risk score'],
    prompt="""\
Detection produces a review queue, never a block. Plan flows that flag and
explain; leave the decision to freeze or reject with a person.

Every flag needs its reason attached. A score alone cannot be reviewed, appealed
or tuned.

Thresholds need a baseline. Without enough history, say which rules were skipped
rather than reporting a clean result that only means "not enough data".
""",
)
