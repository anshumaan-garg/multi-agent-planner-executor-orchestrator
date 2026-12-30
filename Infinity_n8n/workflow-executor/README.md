# workflow-executor

The engine that checks and runs workflow files. Every step in a workflow is an
**agent** (a building block) written in this folder.

**In one sentence:**

> Give it a workflow file; it checks every step against the 42 agents it really
> has, then runs the steps in the right order, side by side where it can.

This folder is the only source of truth for which agents exist. The planner
never calls it. The planner only reads the catalogue file this folder writes
(`../shared/contracts/agents.manifest.json`, "the manifest").

---

## Try it with nothing else running

No planner, no web page, no AI model, no internet. From this folder, with the
packages installed or `PYTHONPATH` set (see the top-level README). Every command
below was run for this README.

```bash
python -m executor domains                    # business areas, and which are on
python -m executor agents                     # the 42 agents, grouped by area
python -m executor describe json_transform    # one agent's settings, input and output
python -m executor export-manifest --check    # is the catalogue up to date? (yes)
python -m executor validate examples/linear.json

python -m executor invoke json_transform \
  --config '{"expression": "results[?score > `0.5`].url"}' \
  --input  '{"data": {"results": [{"url": "https://a.example", "score": 0.9}]}}'

python -m executor run examples/foreach.json --pretty

python -m pytest -q                           # 224 passed, offline
```

The `invoke` line runs one agent by itself. It printed
`{"result": ["https://a.example"], "matched": true}`. (The quoting above is
for bash. PowerShell treats the backtick differently.)

`python -m executor export-manifest` (without `--check`) rewrites the catalogue
file. Run it after adding, changing or switching off agents.

### The example workflows

| File | Shows | Result |
|---|---|---|
| `linear.json` | Two steps in a row | runs |
| `parallel.json` | Two 1-second steps at the same time | runs, 1.0s total |
| `branch.json` | Take one path, skip the other | runs, `nothing` is skipped |
| `foreach.json` | Repeat a step for each item in a list | runs, gives ALPHA, BETA, GAMMA |
| `while.json` | Repeat until a limit | runs, stops at 3 iterations |
| `invalid_*.json` (5 files) | Typo in an agent name, a misspelt output field, a loop of dependencies, reading a loop's inner step from outside, a bad `{{ }}` | each rejected by `validate` |

---

## Business areas ("domains")

The 42 agents are **11 general-purpose** ones plus **31 business** ones, spread
over 6 areas and 16 sub-areas:

| Area | Sub-areas (agents in each) | Switch |
|---|---|---|
| Fintech | payments 4, accounting 2, lending 1, risk 1 | `EXECUTOR_DOMAIN_FINTECH` |
| Healthcare | clinical 5, pharmacy 1, claims 0 | `EXECUTOR_DOMAIN_HEALTHCARE` |
| Logistics | routing 3, inventory 2, shipping 1 | `EXECUTOR_DOMAIN_LOGISTICS` |
| E-commerce | catalog 3, orders 2 | `EXECUTOR_DOMAIN_ECOMMERCE` |
| EdTech | assessment 3, content 2 | `EXECUTOR_DOMAIN_EDTECH` |
| ERP | core 1, hr 0 | `EXECUTOR_DOMAIN_ERP` |

Each area and sub-area also carries **written guidance for the planner's AI**,
such as "payments need an idempotency key". The full picture is in
[executor/agents/domain/README.md](executor/agents/domain/README.md).

All areas are on by default. To turn some off:

```bash
EXECUTOR_DOMAIN_HEALTHCARE=false                   # a whole area off
EXECUTOR_SUBDOMAINS_FINTECH=payments,accounting    # or keep only some sub-areas
python -m executor export-manifest                 # always needed after a change
```

Turning an area off does two things at once: this executor refuses to run its
agents, and the planner never learns they exist, because the catalogue is
written from whatever is switched on. Fewer agents means a shorter prompt for
the planner's AI, which helps small models.

**Vendors are data, not new agents.** One `erp_query` serves Oracle, Workday,
SAP, NetSuite, Dynamics and more. One `payment_gateway_request` serves Stripe,
Razorpay, PhonePe, Paytm, Cashfree and Adyen. Adding a vendor is one entry in
`executor/connectors.py`.

**Closest match.** Agents list the vendor names and industry words they can
serve. Together with the sub-areas' own word lists, the catalogue knows 320
terms, so a request that says "PhonePe" finds `payment_gateway_request`.

---

## Adding an agent

Add one file in the right `executor/agents/domain/<area>/<sub-area>/` folder,
then rewrite the catalogue. No list to edit anywhere else; the folder is
scanned automatically.

```python
@agent(
    name="score_lead",
    domain="fintech",
    subdomain="risk",
    aliases=["lead scoring", "salesforce", "hubspot"],
    description=(
        "Score an inbound lead from 0-100 on how likely it is to convert. Use it "
        "before routing a lead, when the next block needs to decide between a "
        "sales handoff and a nurture sequence."
    ),
    tags=["crm"],
)
class ScoreLead(Agent):
    class Config(BaseModel):
        model: str = "qwen3:8b"
    class Input(BaseModel):
        company: str
        headcount: int = Field(description="Employees, if known")
    class Output(BaseModel):
        score: int
        reasoning: str
    async def run(self, i: Input, cfg: Config, ctx: RunContext) -> Output: ...
```

```bash
python -m executor export-manifest
```

What matters in that declaration:

- **The three inner classes (`Config`, `Input`, `Output`) are the only
  definition of the agent's shape.** They produce the catalogue entry, the
  run-time input check, and the form on the executor's web page. Nobody writes
  a separate schema by hand.
- **`description` is read by the AI, not by people.** It is the only thing the
  planner learns about the agent, so it must say *when to use it*. Descriptions
  under 30 characters are rejected.
- **`Field(description=...)` also reaches the AI.** It is how the AI learns that
  `headcount` means number of employees.
- **Mark an output that holds a whole reply as a bundle.** If the agent gives
  back a reply or record whose fields it does not list (a gateway's answer, an
  ERP record, fields an AI pulled out), write that output as
  `data: Any = Field(None, json_schema_extra=BUNDLE)`, with
  `from infinity_shared.manifest import BUNDLE`. The planner then reads an id or
  reference the agent does not list from inside it, and the run looks for it
  there if the name differs. Side details that can hold anything (headers, a
  count of what was removed) are not bundles: list them in `NOT_BUNDLES` in
  `tests/test_manifest_fresh.py`, which fails until every such output is one
  or the other.
- **Long-running agents should call `ctx.log()` and `ctx.progress()`.** The web
  page asks for updates every so often (polling). A step that reports nothing
  for 90 seconds looks frozen; one that says "fetched 12/50" looks alive.

---

## Checking a workflow

`python -m executor validate` checks a workflow against the agents that really
exist: every setting, every input, every reference, including the ones inside
`{{ }}` templates. Real messages from the broken examples:

```
[unknown_agent] at node n1: there is no agent called 'http_reqest'; did you mean 'http_request'?
[unknown_output_field] at node use (field data): 'seed' (set_value) does not produce 'output.valeu'; it has: value
[cycle]: these nodes depend on each other in a loop, so none of them can start: a -> b -> a
[output_escapes_loop] at node outside (field value): reads the output of 'inner', which runs inside the loop 'loop' -- use the loop's collected output instead
```

The messages name the fix because the planner feeds them back to its AI word
for word.

A workflow from the planner can hold **imagined blocks**: steps no real agent
does yet, listed under `meta.imagined` with what each should do. They are drawn
on the planner page so the gap is visible, and the checker refuses to run them:

```
[imagined_block] at node alert: 'alert' is an imagined block: no real agent does this yet (it should: Send an alert to the finance team). Build the agent, or replace this step, before running.
```

The checker only reports what it can **prove**. If an agent's output is a
free-form dictionary, it stays quiet rather than guess.

The planner runs this same check before it shows a workflow. The executor runs
it again on everything it is given, because a workflow can also arrive from a
file, a paste, or an older planner.

---

## The catalogue is the whole interface

The planner reads `../shared/contracts/agents.manifest.json`, which this folder
writes. If someone changes an agent and forgets to rewrite the file, the planner
would plan against old agents. So `tests/test_manifest_fresh.py` rebuilds the
file in memory and compares it byte for byte with the saved one. The file has
no timestamp, and its keys are sorted, so the comparison is stable.

```bash
python -m executor export-manifest --check    # "manifest is up to date" right now
```

There is no CI set up in this folder, so this check only runs when someone runs
the tests or this command.

---

## The HTTP API

`uvicorn executor.api:app --port 8002` (not started for this README). If
`frontend/dist/` exists, which it does, the same server also serves the web
page at `http://127.0.0.1:8002`.

| Call | What it does |
|---|---|
| `GET /health` | Version and settings summary |
| `GET /agents`, `GET /agents/{name}`, `GET /agents/manifest` | The agents and the catalogue |
| `GET /domains` | Business areas and which are on |
| `POST /workflows/validate` | Check a workflow |
| `POST /runs` | Start a run; returns a `run_id` |
| `GET /runs`, `GET /runs/{id}` | List runs, or get one run's full state |
| `GET /runs/{id}/workflow` | The graph a run was started with (for the run report; kept in memory like the runs) |
| `POST /runs/{id}/cancel` | Stop a run |
| `POST /agents/{name}/invoke` | Run one agent by itself |

There is no socket here. The page asks `GET /runs/{id}` again and again. Each
run carries a `revision` number that only changes when something changed, so
most of those requests need no redraw. Runs are kept in memory only and are
lost on restart.

---

## Run report

On the page's **Runs** tab, a run gets a **Report** view next to the graph
(the **Graph | Report** switch above the canvas). A run started from the page
opens it by itself when it finishes; picking an earlier run opens it too. While
a run is going, the report updates as steps finish.

What it shows:

- **Summary**: workflow name and id, run id, status, start and finish time,
  total time, how many steps succeeded, failed, were skipped or cancelled,
  retries, and any error.
- **Timeline**: one row per step, steps inside a loop indented under it, each a
  bar from its start to its finish on one time axis. Steps that ran at the same
  time sit side by side. Each row says its status in words with an icon (colour
  is never the only sign), and its time. Hover a row for the step id, block,
  status, start and time. **table** shows the same numbers as a table.
- **Final outputs**: the outputs of the steps nothing else in the workflow
  reads (worked out from `{"from": ...}` refs, `{{ id.output.x }}` placeholders
  and a loop's `over`), each with a **copy** button.

**download report** saves `report-<workflow-id>-<run-id>` as **JSON** (summary,
timeline numbers, the full run state and the graph), **HTML** (one file with no
outside links: summary, timeline drawn as SVG, final outputs, and every step's
inputs, output and log in closed sections that open when printed) or
**Markdown** (the same, as text and tables). Everything is built in the browser
by `frontend/src/report.ts`; every value written into the HTML is escaped.

Two limits, both from what the run state records:

- A step inside a loop has one record, not one per item, so the timeline shows
  only the last pass recorded for it.
- After a step fails, the engine can leave a step that was still going recorded
  as `running` with no end time. The report stops that bar at the run's end and
  says so.

Checked on 29 Dec 2026 on this machine: `linear`, `parallel`, `branch` and
`foreach` from `examples/`, plus a workflow with a failing step, run through the
page in headless Edge. In `parallel.json` the two 1-second steps start
under 1 ms apart and show side by side; in `branch.json` the path not taken shows as
skipped. Screenshots: `docs/preview/report-*.png`. The report logic has its own
tests: `cd frontend; npm test` (11 passed; Node 22.6 or newer, no extra
packages).

## Safety

- **`python_code` runs any Python inside this server.** A workflow file comes
  from outside, and this agent lets it do anything this process can. That is
  acceptable for one person on their own laptop. Set
  `EXECUTOR_ALLOW_PYTHON_CODE=false` the moment workflows come from anyone
  else. From reading the code, an endless loop in it would freeze the server;
  the step timeout cannot interrupt it.
- **Branch conditions are not `eval`.** They are parsed and checked against an
  allow-list: comparisons, and/or/not, arithmetic, indexing, and 13 safe
  functions such as `len` and `sum`. Attribute access (`x.__class__`) is
  blocked completely.

---

## Settings

Copy `.env.example` to `.env` (in this folder) to change them. Defaults suit a
16GB Apple Silicon laptop; nothing needs a Mac.

| Setting | Default | Meaning |
|---|---|---|
| `EXECUTOR_LLM_PROVIDER` / `EXECUTOR_LLM_MODEL` | `ollama` / `qwen3:8b` | Which model server and model the AI agents use |
| `EXECUTOR_MAX_CONCURRENCY` | 8 | Steps running at once in a run |
| `EXECUTOR_LLM_CONCURRENCY` | 1 | AI calls at once. Kept separate so a loop of AI steps cannot overload the laptop while web steps still run in parallel. |
| `EXECUTOR_DEFAULT_NODE_TIMEOUT_S` | 300 | Time limit per step |
| `EXECUTOR_ALLOW_PYTHON_CODE` | true | See Safety |
| `EXECUTOR_RUN_WEBHOOK_URL` | (none) | Optional address told about every finished step |
| `EXECUTOR_LLM_CONTEXT_WINDOW` | 32768 | Context window for the AI agents. Sent to Ollama with every request (fixed 26 Oct). LM Studio cannot take it per request: set the context length when you load the model. |

Secrets for vendor agents go in `EXECUTOR_CRED_<ID>` (for example a workflow
credential `stripe` reads `EXECUTOR_CRED_STRIPE`). These must be **real
environment variables**; the code does not read them from `.env` (checked).
Workflow files only ever hold the id, never the secret.

## Tests

`python -m pytest -q` gives `224 passed, 1 warning` (a library deprecation
notice; last run 29 Dec). By file: checker 52, business agents 36,
branch-condition safety 34, engine 31, core agents with fake HTTP 24, HTTP API
21, registry 17, catalogue freshness 7, and the AI gate 2. No test calls a real
model, a real vendor, or the internet. The web page's run report has separate
tests: `cd frontend; npm test` (11 passed).
