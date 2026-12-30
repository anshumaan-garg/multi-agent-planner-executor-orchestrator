"""The smallest useful plumbing: seeding a value and waiting.

``set_value`` looks trivial but earns its place. Every graph needs somewhere for
its starting parameters to live, and without it the planner has to hang literals
off whichever agent happens to run first, which reads badly on the canvas and
makes the parameters hard to find and edit.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any

from infinity_shared.manifest import bundle_from
from pydantic import BaseModel, Field

from executor.context import RunContext
from executor.registry import Agent, agent


@agent(
    name="set_value",
    description=(
        "Pass a constant or an incoming value straight through, unchanged. Use it "
        "at the start of a workflow to hold the run's input parameters in one "
        "named place, or in the middle to give an intermediate result a clearer "
        "label on the canvas."
    ),
    tags=["core"],
)
class SetValue(Agent):
    class Input(BaseModel):
        value: Any = Field(None, description="Anything at all; returned untouched")

    class Output(BaseModel):
        value: Any = Field(None, description="Exactly what was passed in", json_schema_extra=bundle_from("value"))

    async def run(self, i: Input, cfg: Any, ctx: RunContext) -> Output:
        return self.Output(value=i.value)


@agent(
    name="delay",
    description=(
        "Wait for a fixed number of seconds before continuing. Use it to space out "
        "calls to a rate-limited service, or to give an external system time to "
        "finish something the next block depends on."
    ),
    tags=["core"],
)
class Delay(Agent):
    class Config(BaseModel):
        seconds: float = Field(1.0, ge=0, le=300)

    class Input(BaseModel):
        passthrough: Any = Field(None, description="Returned unchanged after the wait")

    class Output(BaseModel):
        passthrough: Any = Field(None, json_schema_extra=bundle_from("passthrough"))
        waited_s: float

    async def run(self, i: Input, cfg: Config, ctx: RunContext) -> Output:
        started = time.monotonic()
        remaining = cfg.seconds

        # Sleep in slices so a cancelled run stops promptly instead of sitting
        # out the full delay, and so the UI sees a counter rather than a
        # motionless node.
        step = 0.5
        elapsed = 0.0
        while elapsed < remaining:
            ctx.raise_if_cancelled()
            await asyncio.sleep(min(step, remaining - elapsed))
            elapsed = time.monotonic() - started
            if remaining >= 2:
                ctx.progress(done=int(elapsed), total=int(remaining))

        return self.Output(passthrough=i.passthrough, waited_s=time.monotonic() - started)
