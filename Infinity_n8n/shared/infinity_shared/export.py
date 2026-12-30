"""Write the JSON Schemas both frontends generate their TypeScript from.

    python -m infinity_shared.export

The pydantic models are the source of truth; these files are build output that
happens to be committed, so a frontend can be typed without running Python and a
diff shows when the contract moved.

Output is sorted and stably formatted for the same reason the agent manifest
carries no timestamp: these files are compared, not just read, and noise that
changes on every run makes that worthless.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from pydantic import TypeAdapter

from infinity_shared.events.models import CLIENT_EVENTS, SERVER_EVENTS
from infinity_shared.graph.models import Workflow
from infinity_shared.run.models import RunState, WebhookPayload

CONTRACTS_DIR = Path(__file__).resolve().parent.parent / "contracts"


def workflow_schema() -> dict[str, Any]:
    return Workflow.model_json_schema()


def run_schema() -> dict[str, Any]:
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "RunContracts",
        "$defs": {
            "RunState": RunState.model_json_schema(),
            "WebhookPayload": WebhookPayload.model_json_schema(),
        },
    }


def events_schema() -> dict[str, Any]:
    """One document describing every planner socket event, keyed by event name."""
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "PlannerEvents",
        "description": "Socket events on the /planner namespace.",
        "clientToServer": {
            name: model.model_json_schema() for name, model in sorted(CLIENT_EVENTS.items())
        },
        "serverToClient": {
            name: model.model_json_schema() for name, model in sorted(SERVER_EVENTS.items())
        },
    }


TARGETS = {
    "workflow.schema.json": workflow_schema,
    "events.schema.json": events_schema,
    "run.schema.json": run_schema,
}


def render(schema: dict[str, Any]) -> str:
    return json.dumps(schema, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, default=CONTRACTS_DIR, help="Directory to write into"
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Do not write; exit non-zero if the committed files are stale",
    )
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    stale: list[str] = []

    for filename, build in TARGETS.items():
        path = args.out / filename
        content = render(build())

        if args.check:
            current = path.read_text(encoding="utf-8") if path.exists() else ""
            if current != content:
                stale.append(filename)
            continue

        path.write_text(content, encoding="utf-8")
        print(f"wrote {path}")

    if args.check:
        if stale:
            print("stale contract files: " + ", ".join(stale))
            print("run: python -m infinity_shared.export")
            return 1
        print("contracts are up to date")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
