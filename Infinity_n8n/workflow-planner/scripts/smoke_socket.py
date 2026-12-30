"""Drive a real planning session from the command line.

    python scripts/smoke_socket.py "Research the top 3 competitors for X and write a brief"

This is the only test that talks to an actual model, which is the point: the unit
suite proves the machinery is right, and this proves the machinery is right
*about the model you have loaded*. Run it against each model you have pulled --
that is what verifies the profile layer really adapts rather than happening to
work on one family.

It answers clarification questions from the terminal, so the round trip through
the socket is exercised end to end, and it validates the emitted graph against
the manifest before declaring success.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

import socketio
from infinity_shared.events.models import NAMESPACE
from infinity_shared.graph.models import Workflow
from infinity_shared.graph.validator import validate
from infinity_shared.manifest import AgentManifest

GREEN, RED, YELLOW, DIM, BLUE, RESET = (
    "\033[32m",
    "\033[31m",
    "\033[33m",
    "\033[2m",
    "\033[34m",
    "\033[0m",
)


class Smoke:
    def __init__(self, url: str, manifest_path: Path, quiet: bool) -> None:
        self.url = url
        self.manifest_path = manifest_path
        self.quiet = quiet
        self.sio = socketio.AsyncClient()
        self.done = asyncio.Event()

        self.seen: set[str] = set()
        self.workflow: Workflow | None = None
        self.reason: str | None = None
        self.errors: list[str] = []
        self.thinking_chars = 0
        self.searches = 0
        self.frames = 0
        self._register()

    def _register(self) -> None:
        on = lambda name, fn: self.sio.on(name, fn, namespace=NAMESPACE)  # noqa: E731

        async def ready(data):
            self.seen.add("session.ready")
            print(
                f"{BLUE}model{RESET} {data['model']}   "
                f"{BLUE}agents{RESET} {data['agent_count']}   "
                f"{BLUE}thinking{RESET} {data['thinking_supported']}   "
                f"{BLUE}search{RESET} {data.get('search_provider') or 'off'}"
            )

        async def phase(data):
            self.seen.add("phase")
            print(f"\n{YELLOW}[{data['phase']}]{RESET}")

        async def thinking(data):
            self.seen.add("thinking.delta")
            self.frames += 1
            self.thinking_chars += len(data["text"])
            if not self.quiet:
                sys.stdout.write(f"{DIM}{data['text']}{RESET}")
                sys.stdout.flush()

        async def narration(data):
            self.seen.add("assistant.delta")
            sys.stdout.write(data["text"])
            sys.stdout.flush()

        async def search_started(data):
            self.seen.add("search.started")
            self.searches += 1
            print(f"\n{BLUE}searching{RESET} {data['provider']}: {data['query']}")

        async def search_results(data):
            self.seen.add("search.results")
            for item in data["results"][:5]:
                has = "text" if item.get("content") else "snippet"
                print(f"  {DIM}[{has}]{RESET} {item['title'][:70]}")

        async def clarification(data):
            self.seen.add("clarification.request")
            print(f"\n{YELLOW}The planner is asking:{RESET}")
            answers = {}
            for question in data["questions"]:
                print(f"\n  {question['text']}")
                for index, option in enumerate(question.get("options") or [], start=1):
                    print(f"    {index}) {option['label']}")
                raw = input("  > ").strip()
                options = question.get("options") or []
                if options and raw.isdigit() and 1 <= int(raw) <= len(options):
                    raw = options[int(raw) - 1]["value"]
                answers[question["id"]] = raw
            await self.sio.emit(
                "session.answer",
                {
                    "session_id": data["session_id"],
                    "question_id": data["question_id"],
                    "answers": answers,
                },
                namespace=NAMESPACE,
            )

        async def graph_final(data):
            self.seen.add("graph.final")
            try:
                self.workflow = Workflow.model_validate(data["workflow"])
            except Exception as exc:
                self.errors.append(f"the emitted graph does not parse: {exc}")
            for warning in data.get("warnings") or []:
                print(f"{YELLOW}warning{RESET} {warning['message']}")

        async def validation_failed(data):
            self.seen.add("validation.failed")
            self.errors.append(
                f"the planner could not produce a valid graph in "
                f"{data['max_attempts']} attempts"
            )
            for issue in data["errors"]:
                print(f"{RED}  {issue['code']}: {issue['message']}{RESET}")

        async def error(data):
            self.errors.append(f"{data['code']}: {data['message']}")
            print(f"\n{RED}error{RESET} {data['code']}: {data['message']}")

        async def session_done(data):
            self.reason = data["reason"]
            self.done.set()

        on("session.ready", ready)
        on("phase", phase)
        on("thinking.delta", thinking)
        on("assistant.delta", narration)
        on("search.started", search_started)
        on("search.results", search_results)
        on("clarification.request", clarification)
        on("graph.final", graph_final)
        on("validation.failed", validation_failed)
        on("error", error)
        on("session.done", session_done)

    async def run(self, goal: str, timeout: float) -> int:
        try:
            await self.sio.connect(
                self.url, namespaces=[NAMESPACE], socketio_path="socket.io"
            )
        except Exception as exc:
            print(f"{RED}cannot reach the planner at {self.url}: {exc}{RESET}")
            print("start it with: uvicorn planner.main:app --port 8001")
            return 2

        await self.sio.emit("session.start", {"goal": goal}, namespace=NAMESPACE)

        try:
            await asyncio.wait_for(self.done.wait(), timeout=timeout)
        except asyncio.TimeoutError:
            print(f"\n{RED}the session did not finish within {timeout}s{RESET}")
            await self.sio.emit("session.cancel", {}, namespace=NAMESPACE)
            return 1
        finally:
            await self.sio.disconnect()

        return self.report()

    def report(self) -> int:
        print(f"\n{'=' * 70}")
        checks: list[tuple[bool, str]] = [
            ("session.ready" in self.seen, "the session announced itself"),
            (
                "thinking.delta" in self.seen,
                f"reasoning streamed ({self.thinking_chars} chars in {self.frames} frames)",
            ),
            ("graph.final" in self.seen, "a graph was emitted"),
            (self.workflow is not None, "the graph parses as a Workflow"),
        ]

        if self.workflow is not None and self.manifest_path.exists():
            manifest = AgentManifest.model_validate_json(
                self.manifest_path.read_text(encoding="utf-8")
            )
            report = validate(self.workflow, manifest)
            checks.append((report.ok, "the graph validates against the manifest"))

            known = set(manifest.names())
            used = {n.agent for n in self.workflow.agent_nodes()}
            checks.append(
                (used <= known, f"every agent used exists ({', '.join(sorted(used))})")
            )
            if not report.ok:
                for issue in report.errors:
                    print(f"{RED}  {issue.render()}{RESET}")

        # Reported rather than asserted: whether the model chose to research is
        # its call, and a goal that needs no facts should not fail the check.
        print(f"{DIM}searches run: {self.searches}{RESET}")
        if "thinking.delta" in self.seen and self.frames:
            per_frame = self.thinking_chars / self.frames
            print(f"{DIM}average frame: {per_frame:.0f} chars{RESET}")
            if per_frame < 2:
                print(
                    f"{YELLOW}frames look very small -- check thinking_frame_ms; "
                    f"per-token emits will struggle in a browser{RESET}"
                )

        for ok, label in checks:
            mark = f"{GREEN}pass{RESET}" if ok else f"{RED}FAIL{RESET}"
            print(f"  {mark}  {label}")

        for problem in self.errors:
            print(f"{RED}  {problem}{RESET}")

        failed = [label for ok, label in checks if not ok]
        print(f"\nfinished as: {self.reason}")

        if self.workflow is not None:
            print(f"\n{json.dumps(self.workflow.model_dump(mode='json', by_alias=True), indent=2)}")

        return 1 if failed else 0


def main() -> int:
    root = Path(__file__).resolve().parent.parent.parent

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("goal", nargs="?", default="Fetch a web page and summarise it")
    parser.add_argument("--url", default="http://127.0.0.1:8001")
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument(
        "--quiet", action="store_true", help="Do not print the reasoning stream"
    )
    parser.add_argument(
        "--manifest", type=Path, default=root / "shared" / "contracts" / "agents.manifest.json"
    )
    args = parser.parse_args()

    smoke = Smoke(args.url, args.manifest, args.quiet)
    return asyncio.run(smoke.run(args.goal, args.timeout))


if __name__ == "__main__":
    raise SystemExit(main())
