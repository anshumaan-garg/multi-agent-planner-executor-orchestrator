"""Command line for the executor.

Everything here works with no UI, no planner and no model server, which is
deliberate: the planner cannot be built until the manifest exists, so the
executor has to be fully exercisable on its own first.

    python -m executor agents
    python -m executor describe http_request
    python -m executor export-manifest
    python -m executor validate examples/linear.json
    python -m executor invoke json_transform --config '{"expression": "a"}' \\
                                             --input '{"data": {"a": 1}}'

    python -m executor run examples/parallel.json --pretty
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any

from infinity_shared.graph.models import Workflow
from pydantic import ValidationError

from executor import domains as domains_mod
from executor import manifest as manifest_mod
from executor.config import get_settings
from executor.context import Credentials, LLMGate, NodeEvent, RunContext
from executor.engine import Scheduler
from executor.errors import ExecutorError, GraphInvalid
from executor.registry import discover
from executor.store import InMemoryRunStore
from executor.validator import validate

GREEN, RED, YELLOW, DIM, RESET = "\033[32m", "\033[31m", "\033[33m", "\033[2m", "\033[0m"


def _colour(text: str, code: str) -> str:
    return text if not sys.stdout.isatty() else f"{code}{text}{RESET}"


def _load_json_arg(raw: str | None, label: str) -> dict[str, Any]:
    if not raw:
        return {}
    candidate = Path(raw)
    if candidate.exists():
        raw = candidate.read_text(encoding="utf-8")
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise SystemExit(f"--{label} is not valid JSON: {exc}")
    if not isinstance(parsed, dict):
        raise SystemExit(f"--{label} must be a JSON object")
    return parsed


# --------------------------------------------------------------------------- #
# Commands
# --------------------------------------------------------------------------- #


def _selection() -> tuple[dict[str, set[str] | None], set[str]]:
    settings = get_settings()
    selection = settings.enabled_areas()
    return selection, domains_mod.areas_for(selection)


def cmd_agents(args: argparse.Namespace) -> int:
    registry = discover()
    selection, areas = _selection()

    entries = registry.entries() if args.all else registry.enabled(set(selection), areas)
    if args.tag:
        entries = [e for e in entries if args.tag in e.tags]
    if args.domain:
        entries = [e for e in entries if e.domain == args.domain]

    if not entries:
        print("no agents match")
        return 0

    hidden = registry.switched_off(set(selection), areas)
    width = max(len(e.name) for e in entries)
    current: str | None = None

    # Grouped by area rather than listed flat: the grouping is most of what tells
    # you which agent you want.
    for entry in sorted(entries, key=lambda e: (e.domain or "", e.subdomain or "", e.name)):
        area = (
            f"{entry.domain}/{entry.subdomain}"
            if entry.domain and entry.subdomain
            else entry.domain or "general purpose"
        )
        if area != current:
            print(f"\n{_colour(area, YELLOW)}")
            current = area

        summary = entry.description.split(". ")[0]
        off = _colour("  (switched off)", DIM) if entry.name in hidden else ""
        flag = _colour(" (deprecated)", YELLOW) if entry.deprecated else ""
        print(f"  {entry.name:<{width}}  {summary}{off}{flag}")

    print(f"\n{len(entries)} agents")
    if hidden and not args.all:
        print(_colour(f"{len(hidden)} more are switched off. Use --all to see them.", DIM))
    return 0


def cmd_domains(args: argparse.Namespace) -> int:
    """What business areas this executor covers, and which are on."""
    registry = discover()
    selection, _ = _selection()
    all_domains = domains_mod.load_domains()

    for name in sorted(all_domains):
        spec = all_domains[name]
        on = name in selection
        state = _colour("on ", GREEN) if on else _colour("off", DIM)
        switch = _colour(f"EXECUTOR_DOMAIN_{name.upper()}", DIM)
        print(f"\n{state}  {spec.label}   {switch}")
        print(f"     {spec.description}")

        wanted = selection.get(name)
        for sub_name, sub in sorted(domains_mod.load_subdomains(name).items()):
            included = on and (wanted is None or sub_name in wanted)
            mark = _colour("*", GREEN) if included else _colour("-", DIM)
            count = sum(
                1
                for e in registry.entries()
                if e.domain == name and e.subdomain == sub_name
            )
            print(f"     {mark} {sub_name:<12} {count:>2} agents   {sub.label}")

    print(
        _colour(
            "\nNarrow a domain with e.g. EXECUTOR_SUBDOMAINS_FINTECH=payments,accounting",
            DIM,
        )
    )
    print(_colour("Re-run export-manifest after any change.", DIM))
    return 0


def cmd_describe(args: argparse.Namespace) -> int:
    registry = discover()
    entry = registry.find(args.name)
    if entry is None:
        print(_colour(f"no agent called {args.name!r}", RED), file=sys.stderr)
        print(f"known: {', '.join(registry.names())}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(entry.spec().model_dump(mode="json"), indent=2, sort_keys=True))
        return 0

    print(f"{entry.name}  v{entry.version}")
    print(f"\n{entry.description}\n")
    if entry.tags:
        print(f"tags: {', '.join(entry.tags)}")
    if entry.credential_types:
        print(f"credentials: {', '.join(entry.credential_types)}")

    for label, schema in (
        ("config", entry.config_schema()),
        ("input", entry.input_schema()),
        ("output", entry.output_schema()),
    ):
        props = schema.get("properties") or {}
        if not props:
            continue
        required = set(schema.get("required", []))
        print(f"\n{label}:")
        for name, prop in sorted(props.items()):
            kind = prop.get("type") or ("any" if "anyOf" in prop else "any")
            mark = "*" if name in required else " "
            note = prop.get("description", "")
            print(f"  {mark} {name}: {kind}{'  -- ' + note if note else ''}")

    return 0


def cmd_export_manifest(args: argparse.Namespace) -> int:
    path = args.out or get_settings().manifest_path
    registry = discover()

    if args.check:
        if manifest_mod.is_stale(path, registry):
            print(_colour(f"{path} is out of date", RED), file=sys.stderr)
            print("run: python -m executor export-manifest", file=sys.stderr)
            return 1
        print(_colour("manifest is up to date", GREEN))
        return 0

    written = manifest_mod.write(path, registry)
    print(f"wrote {written} ({len(registry)} agents)")
    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    try:
        raw = args.file.read_text(encoding="utf-8")
    except OSError as exc:
        print(_colour(f"cannot read {args.file}: {exc}", RED), file=sys.stderr)
        return 2

    try:
        workflow = Workflow.model_validate_json(raw)
    except ValidationError as exc:
        # Structural problems are caught by the model itself, before any agent
        # lookup happens, so report them in the same shape.
        print(_colour(f"{args.file} is not a valid workflow:", RED), file=sys.stderr)
        for error in exc.errors():
            where = ".".join(str(p) for p in error["loc"])
            print(f"  [schema] {where}: {error['msg']}", file=sys.stderr)
        return 1

    registry = discover()
    selection, areas = _selection()
    report = validate(
        workflow,
        registry.manifest(
            domains=set(selection),
            domain_specs=domains_mod.enabled_specs(selection),
            areas=areas,
        ),
        switched_off=registry.switched_off(set(selection), areas),
    )

    for issue in report.issues:
        colour = RED if issue.severity == "error" else YELLOW
        print(_colour(issue.render(), colour), file=sys.stderr if issue.severity == "error" else sys.stdout)

    if report.ok:
        counts = f"{len(workflow.nodes)} nodes"
        warned = f", {len(report.warnings)} warning(s)" if report.warnings else ""
        print(_colour(f"valid: {workflow.name} ({counts}){warned}", GREEN))
        return 0

    print(_colour(f"\n{len(report.errors)} error(s)", RED), file=sys.stderr)
    return 1


def cmd_run(args: argparse.Namespace) -> int:
    try:
        workflow = Workflow.model_validate_json(args.file.read_text(encoding="utf-8"))
    except (OSError, ValidationError) as exc:
        print(_colour(f"cannot load {args.file}: {exc}", RED), file=sys.stderr)
        return 2

    settings = get_settings()
    store = InMemoryRunStore()

    async def go():
        scheduler = Scheduler(
            workflow,
            store=store,
            settings=settings,
            credentials=Credentials.from_env(),
        )
        try:
            return await scheduler.run()
        finally:
            await scheduler.llm_gate.aclose()
            await scheduler.webhook.aclose()

    try:
        state = asyncio.run(go())
    except GraphInvalid as exc:
        print(_colour(f"{args.file} did not validate:", RED), file=sys.stderr)
        for issue in exc.issues:
            if issue.severity == "error":
                print(f"  {issue.render()}", file=sys.stderr)
        return 1

    symbols = {
        "succeeded": (GREEN, "ok"),
        "failed": (RED, "failed"),
        "skipped": (DIM, "skipped"),
        "cancelled": (YELLOW, "cancelled"),
        "pending": (DIM, "pending"),
        "running": (YELLOW, "running"),
    }
    width = max(len(n) for n in state.nodes) if state.nodes else 1

    for node_id, node in state.nodes.items():
        colour, label = symbols.get(node.status.value, (DIM, node.status.value))
        took = f"{node.duration_ms:.0f}ms" if node.duration_ms else ""
        line = f"  {node_id:<{width}}  {label:<9} {took:>8}"
        print(_colour(line, colour), file=sys.stderr)
        if node.error:
            print(_colour(f"  {'':<{width}}  {node.error}", RED), file=sys.stderr)

    took = f" in {state.duration_ms / 1000:.1f}s" if state.duration_ms else ""
    colour = GREEN if state.status.value == "succeeded" else RED
    print("", file=sys.stderr)
    print(_colour(f"{state.status.value}{took}", colour), file=sys.stderr)

    if args.pretty:
        print(json.dumps(state.outputs(), indent=2, ensure_ascii=False, default=str))
    else:
        print(json.dumps(state.model_dump(mode="json"), default=str))

    return 0 if state.status.value == "succeeded" else 1


def cmd_invoke(args: argparse.Namespace) -> int:
    registry = discover()
    entry = registry.find(args.name)
    if entry is None:
        print(_colour(f"no agent called {args.name!r}", RED), file=sys.stderr)
        return 1

    settings = get_settings()
    config_raw = _load_json_arg(args.config, "config")
    input_raw = _load_json_arg(args.input, "input")

    try:
        cfg = entry.cls.Config.model_validate(config_raw)
        payload = entry.cls.Input.model_validate(input_raw)
    except ValidationError as exc:
        print(_colour(f"{args.name} rejected its arguments:", RED), file=sys.stderr)
        for error in exc.errors():
            where = ".".join(str(p) for p in error["loc"])
            print(f"  {where}: {error['msg']}", file=sys.stderr)
        return 1

    def show(event: NodeEvent) -> None:
        if event.kind == "log":
            print(_colour(f"  {event.payload['message']}", DIM), file=sys.stderr)
        else:
            done, total = event.payload["done"], event.payload["total"]
            print(_colour(f"  {done}/{total or '?'}", DIM), file=sys.stderr)

    ctx = RunContext(
        run_id="cli",
        node_id=args.name,
        agent=args.name,
        credentials=Credentials.from_env(),
        llm_gate=LLMGate(settings),
        settings=settings,
        on_event=show,
    )

    async def go() -> Any:
        try:
            return await entry.instantiate().run(payload, cfg, ctx)
        finally:
            if ctx.llm_gate is not None:
                await ctx.llm_gate.aclose()

    try:
        result = asyncio.run(go())
    except ExecutorError as exc:
        print(_colour(f"{args.name} failed: {exc}", RED), file=sys.stderr)
        return 1

    output = result.model_dump(mode="json") if hasattr(result, "model_dump") else result
    print(json.dumps(output, indent=2, ensure_ascii=False, default=str))
    return 0


# --------------------------------------------------------------------------- #
# Wiring
# --------------------------------------------------------------------------- #


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="executor", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("agents", help="List the agents this executor can run")
    p.add_argument("--tag", help="Only show agents carrying this tag")
    p.add_argument("--domain", help="Only show one business domain")
    p.add_argument(
        "--all", action="store_true", help="Include agents in switched-off domains"
    )
    p.set_defaults(func=cmd_agents)

    p = sub.add_parser("domains", help="Show the business domains and their switches")
    p.set_defaults(func=cmd_domains)

    p = sub.add_parser("describe", help="Show one agent's config, input and output")
    p.add_argument("name")
    p.add_argument("--json", action="store_true", help="Print the raw manifest entry")
    p.set_defaults(func=cmd_describe)

    p = sub.add_parser("export-manifest", help="Write the manifest the planner reads")
    p.add_argument("--out", type=Path, help="Override the output path")
    p.add_argument("--check", action="store_true", help="Fail if the committed file is stale")
    p.set_defaults(func=cmd_export_manifest)

    p = sub.add_parser("validate", help="Check a workflow against the live registry")
    p.add_argument("file", type=Path)
    p.set_defaults(func=cmd_validate)

    p = sub.add_parser("run", help="Execute a whole workflow")
    p.add_argument("file", type=Path)
    p.add_argument("--pretty", action="store_true", help="Print just the node outputs")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("invoke", help="Run a single agent, for testing")
    p.add_argument("name")
    p.add_argument("--input", help="JSON object, or a path to one")
    p.add_argument("--config", help="JSON object, or a path to one")
    p.set_defaults(func=cmd_invoke)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except ExecutorError as exc:
        print(_colour(str(exc), RED), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
