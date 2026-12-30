"""Routing: distance, stop sequencing and ETAs.

Real algorithms, and honest about what they approximate. Haversine is exact
great-circle distance and a lower bound on travel distance. The tour is
nearest-neighbour improved by 2-opt, which lands within a few percent of optimal
on the sizes a delivery round actually has -- and says so, rather than presenting
itself as the answer.

Nothing here asks a model for a distance or a coordinate. A model will produce a
confident number, and it will be wrong.
"""

from __future__ import annotations

import math
from typing import Any

from pydantic import BaseModel, Field

from executor.context import RunContext
from executor.errors import AgentFailed
from executor.registry import Agent, agent

DOMAIN = "logistics"
SUBDOMAIN = "routing"

EARTH_RADIUS_KM = 6371.0088


class Stop(BaseModel):
    id: str = ""
    label: str = ""
    lat: float = Field(ge=-90, le=90)
    lon: float = Field(ge=-180, le=180)


def haversine(a: Stop, b: Stop) -> float:
    """Great-circle distance in kilometres."""
    lat1, lon1, lat2, lon2 = map(math.radians, (a.lat, a.lon, b.lat, b.lon))
    dlat, dlon = lat2 - lat1, lon2 - lon1
    h = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    return 2 * EARTH_RADIUS_KM * math.asin(math.sqrt(h))


@agent(
    name="route_distance",
    domain=DOMAIN,
    subdomain=SUBDOMAIN,
    aliases=["distance", "haversine", "mileage", "km", "geodesic", "great circle"],
    description=(
        "Measure the straight-line distance along a sequence of stops, and between "
        "every pair. Use it to size a round, compare options, or sanity-check a "
        "route. It is a lower bound on real driving distance, not a substitute for "
        "a routing service."
    ),
    tags=["logistics", "routing", "calculation"],
)
class RouteDistance(Agent):
    class Config(BaseModel):
        unit: str = Field("km", pattern="^(km|mi)$")
        include_matrix: bool = Field(
            False, description="Every pairwise distance, not just leg by leg"
        )

    class Input(BaseModel):
        stops: list[Stop] = Field(min_length=2)

    class Output(BaseModel):
        total: float
        unit: str
        legs: list[dict[str, Any]]
        matrix: list[list[float]] = Field(default_factory=list)
        note: str = Field(
            "Straight-line distance. Real driving distance is typically 20-40% higher.",
        )

    async def run(self, i: Input, cfg: Config, ctx: RunContext) -> Output:
        factor = 1.0 if cfg.unit == "km" else 0.621371
        legs: list[dict[str, Any]] = []
        total = 0.0

        for first, second in zip(i.stops, i.stops[1:]):
            distance = haversine(first, second) * factor
            total += distance
            legs.append(
                {
                    "from": first.id or first.label,
                    "to": second.id or second.label,
                    "distance": round(distance, 3),
                }
            )

        matrix: list[list[float]] = []
        if cfg.include_matrix:
            matrix = [
                [round(haversine(a, b) * factor, 3) for b in i.stops] for a in i.stops
            ]

        ctx.log(f"{len(legs)} legs, {total:.1f}{cfg.unit}")
        return self.Output(
            total=round(total, 3), unit=cfg.unit, legs=legs, matrix=matrix
        )


@agent(
    name="optimize_stop_order",
    domain=DOMAIN,
    subdomain=SUBDOMAIN,
    aliases=["route optimisation", "route optimization", "tsp", "stop sequence", "last mile"],
    description=(
        "Put a list of stops into a short driving order, starting and optionally "
        "ending where you say. Use it to sequence a delivery round. The result is a "
        "good order, not a provably optimal one -- present it to a dispatcher as a "
        "proposal."
    ),
    tags=["logistics", "routing", "optimisation"],
)
class OptimizeStopOrder(Agent):
    """Nearest neighbour, then 2-opt.

    2-opt repeatedly reverses a segment when doing so shortens the tour. It is
    the classic improvement pass, converges quickly at these sizes, and typically
    lands within a few percent of optimal -- which is well inside the error that
    real traffic introduces anyway.
    """

    class Config(BaseModel):
        round_trip: bool = Field(True, description="Return to the first stop at the end")
        max_stops: int = Field(
            60, ge=2, le=200, description="Guards against a quadratic blow-up on a laptop"
        )
        improve: bool = Field(True, description="Run the 2-opt improvement pass")

    class Input(BaseModel):
        stops: list[Stop] = Field(min_length=2, description="The first is the start")

    class Output(BaseModel):
        order: list[str] = Field(description="Stop ids or labels, in visiting order")
        stops: list[dict[str, Any]]
        distance_km: float
        naive_distance_km: float = Field(description="Distance in the order given")
        improvement_percent: float
        note: str = Field(
            "A good order, not a proven optimum, and based on straight-line "
            "distance. Treat it as a proposal a dispatcher can adjust.",
        )

    async def run(self, i: Input, cfg: Config, ctx: RunContext) -> Output:
        if len(i.stops) > cfg.max_stops:
            raise AgentFailed(
                f"{len(i.stops)} stops exceeds max_stops={cfg.max_stops}; split the "
                f"round into territories first"
            )

        stops = list(i.stops)
        n = len(stops)
        distances = [[haversine(a, b) for b in stops] for a in stops]

        def length(order: list[int]) -> float:
            total = sum(distances[order[k]][order[k + 1]] for k in range(len(order) - 1))
            return total + (distances[order[-1]][order[0]] if cfg.round_trip else 0.0)

        naive = length(list(range(n)))

        # Nearest neighbour from the first stop, which is the depot.
        unvisited = set(range(1, n))
        order = [0]
        while unvisited:
            current = order[-1]
            nearest = min(unvisited, key=lambda k: distances[current][k])
            order.append(nearest)
            unvisited.remove(nearest)

        if cfg.improve and n > 3:
            improved = True
            passes = 0
            while improved and passes < 40:
                improved = False
                passes += 1
                for a in range(1, n - 1):
                    for b in range(a + 1, n):
                        candidate = order[:a] + order[a : b + 1][::-1] + order[b + 1 :]
                        if length(candidate) + 1e-9 < length(order):
                            order = candidate
                            improved = True
            ctx.log(f"2-opt converged after {passes} passes")

        best = length(order)
        gain = ((naive - best) / naive * 100) if naive else 0.0

        ctx.log(f"{best:.1f}km, {gain:.0f}% shorter than the order given")
        return self.Output(
            order=[stops[k].id or stops[k].label or str(k) for k in order],
            stops=[stops[k].model_dump() for k in order],
            distance_km=round(best, 3),
            naive_distance_km=round(naive, 3),
            improvement_percent=round(gain, 1),
        )


@agent(
    name="estimate_eta",
    domain=DOMAIN,
    subdomain=SUBDOMAIN,
    aliases=["eta", "arrival time", "delivery window", "drive time"],
    description=(
        "Work out arrival times along a route from distance, average speed and "
        "service time per stop. Use it to produce a delivery schedule. It reports "
        "the assumptions it used, because an ETA without them is a promise nobody "
        "checked."
    ),
    tags=["logistics", "routing", "calculation"],
)
class EstimateEta(Agent):
    class Config(BaseModel):
        average_speed_kph: float = Field(35.0, gt=0, le=200)
        service_minutes_per_stop: float = Field(5.0, ge=0, le=240)
        detour_factor: float = Field(
            1.3,
            ge=1.0,
            le=3.0,
            description=(
                "Multiplies straight-line distance to approximate road distance. "
                "1.3 is a common urban figure."
            ),
        )

    class Input(BaseModel):
        stops: list[Stop] = Field(min_length=2, description="In visiting order")
        start_time: str = Field("", description="ISO timestamp; relative minutes if omitted")

    class Output(BaseModel):
        arrivals: list[dict[str, Any]]
        total_minutes: float
        assumptions: dict[str, Any] = Field(
            description="What produced these numbers, so they can be challenged"
        )

    async def run(self, i: Input, cfg: Config, ctx: RunContext) -> Output:
        from datetime import datetime, timedelta

        start: datetime | None = None
        if i.start_time:
            try:
                start = datetime.fromisoformat(i.start_time.replace("Z", "+00:00"))
            except ValueError:
                ctx.log(
                    f"{i.start_time!r} is not an ISO timestamp; reporting relative "
                    f"minutes instead",
                    level="warning",
                )

        arrivals: list[dict[str, Any]] = []
        elapsed = 0.0

        for index, stop in enumerate(i.stops):
            if index:
                road_km = haversine(i.stops[index - 1], stop) * cfg.detour_factor
                elapsed += road_km / cfg.average_speed_kph * 60
            entry: dict[str, Any] = {
                "stop": stop.id or stop.label or str(index),
                "minutes_from_start": round(elapsed, 1),
            }
            if start:
                entry["arrival"] = (start + timedelta(minutes=elapsed)).isoformat()
            arrivals.append(entry)
            elapsed += cfg.service_minutes_per_stop

        ctx.log(f"{len(arrivals)} stops over {elapsed:.0f} minutes")
        return self.Output(
            arrivals=arrivals,
            total_minutes=round(elapsed, 1),
            assumptions={
                "average_speed_kph": cfg.average_speed_kph,
                "service_minutes_per_stop": cfg.service_minutes_per_stop,
                "detour_factor": cfg.detour_factor,
                "basis": "straight-line distance scaled by the detour factor",
                "traffic_considered": False,
            },
        )
