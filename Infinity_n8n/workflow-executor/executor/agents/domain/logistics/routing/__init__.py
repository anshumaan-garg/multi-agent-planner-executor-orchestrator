"""Routing & Fleet."""

from infinity_shared.manifest import SubdomainSpec

SUBDOMAIN = SubdomainSpec(
    name="routing",
    label="Routing & Fleet",
    description="Geocoding, distance, stop sequencing and ETAs.",
    covers=['route', 'fleet', 'dispatch', 'geocode', 'waypoint', 'last mile', 'tsp', 'eta', 'driver', 'vehicle', 'delivery route'],
    prompt="""\
Never ask a model for a distance, a duration or a coordinate. Geocode with a
geocoder; compute with a distance agent.

Straight-line distance is a lower bound, fine for sequencing and sanity checks.
Anything that becomes a customer promise needs real routing.

The tour produced here is good, not optimal. Present it as a proposal a
dispatcher can adjust.
""",
)
