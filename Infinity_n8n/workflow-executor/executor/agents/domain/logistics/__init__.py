"""Logistics and supply chain: fleet, warehouse, shipping.

The routing and inventory agents here are real algorithms -- haversine distance,
a nearest-neighbour tour with 2-opt improvement, standard safety-stock formulas.
They are approximations with known behaviour rather than a model guessing at
distances, which it cannot do.
"""

from infinity_shared.manifest import DomainSpec

DOMAIN = DomainSpec(
    name="logistics",
    label="Logistics & Supply Chain",
    description="Fleet tracking, warehouse management and shipping optimisation.",
    prompt="""Logistics workflows are mostly geography, timing and thresholds.

**Never ask a model for a distance, a duration or a coordinate.** It will produce
a confident number that is wrong. Geocode addresses with a geocoder and compute
distances with a distance agent.

**Straight-line distance is not travel distance.** Haversine is a fast lower
bound, fine for clustering stops or sanity-checking. Anything that becomes a
customer promise needs real routing.

**Route optimisation is approximate, and should say so.** The tour these agents
produce is good, not optimal, and the plan should present it as a proposal a
dispatcher can adjust rather than as an answer.

**An ETA without a confidence is a promise you did not mean to make.** Prefer
carrying the assumptions -- average speed, service time per stop, whether traffic
was considered -- alongside the number.

**Reorder decisions depend on lead time variance, not just the average.** A
supplier averaging seven days but occasionally taking twenty needs safety stock
sized for the twenty. Workflows that only look at averages will stock out.

**Poll carrier APIs on a schedule, not per item.** Tracking a hundred shipments
means one batched pass, not a hundred parallel calls -- carrier APIs rate-limit
hard and the workflow will look broken when it is just throttled.

Common shapes: plan a route (fetch stops, geocode, order them, estimate),
monitor shipments (poll, compare to expectation, flag exceptions), and manage
inventory (read levels, compute reorder points, propose orders).
""",
)
