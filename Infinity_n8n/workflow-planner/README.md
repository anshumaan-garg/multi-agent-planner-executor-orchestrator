# workflow-planner

Turns a goal typed in plain English into a workflow file, using a local AI
model that "thinks out loud" while you watch.

**In one sentence:**

> The planner lets a local AI think about your goal, then makes it write the
> workflow as JSON, then checks that JSON with the executor's own checker and
> sends any mistakes back to the AI to fix.

It never calls the executor. It reads the agent catalogue the executor writes
(`../shared/contracts/agents.manifest.json`) and plans only with what is listed
there.

---

## Status first

| Part | State |
|---|---|
| Planning session (think, write JSON, check, retry, questions, search, cancel, revise) | **Works with a fake, scripted model.** All 156 tests pass (29 Dec). |
| Editing a workflow by hand on the page | **Built 29 Dec, tested** (20 tests in `tests/test_editing.py`; `npm run build` and the type-check pass) **and checked in headless Edge** against a planner on port 8011 whose model was scripted (no model server). Edit a block's inputs, label and config; add a real or an imagined block; delete or move one; undo; discard; JSON, copy and download follow the edits; a revise starts from the edited workflow. See [Editing by hand](#editing-by-hand). Not yet tried with a real model. |
| Plain-language goals on a small model (guided design) | **Built 13 Dec, tested with a fake model, checked in a browser with a stand-in model. Not yet run with LM Studio.** The real runs showed Qwen3-8B cannot write a whole workflow from a plain goal in one go: when the goal names fewer than 3 blocks, the JSON step is given all 42 blocks' details (about 9,000 tokens) and has to recall exact names and inputs. Now (`PLANNER_DESIGN_MODE=guided`, the default) it answers three small questions instead: list the steps in plain words; pick a block for each step from the 5 closest real ones, or "none" (`planner/matching.py` finds them, and knows everyday words such as "pay" for payment and "alert" for a web request); then connect the steps, where the template allows only real input names and real outputs. The code puts the workflow together (`planner/guided.py`). A step with no real block becomes an **imagined block**: grey, hatched and dashed, labelled "✦ Imagined · not built yet", counted in the legend, explained when clicked, and listed in the workflow's `meta.imagined`. The checker will not run it (`imagined_block`) until the agent is built or the step replaced. If every try still fails, the last try is drawn as a **draft** with its problems marked (new `graph.draft` message) instead of an empty canvas, and "change something" works on it. `PLANNER_DESIGN_MODE=single` goes back to writing the whole file in one go. |
| Run against a real model | **Six times, by hand, 13 Dec**, on a Mac with LM Studio and Qwen3-8B. Thinking and the written plan worked every time. The first run hit LM Studio's `oneOf` limit, the second the unlabelled branch node, the third a JSON step that kept thinking, the fourth made-up agent and input names, the fifth lines to a block that does not exist, the sixth a branch testing a value it never declared (all in rows below). From the fourth run on, each try wrote well-formed JSON in under a minute. A seventh run, with a prompt that named the blocks to use, gave a valid workflow. From a plain-language goal: **no valid workflow yet**; the guided design (row above) is the answer to that, and has not been run on the Mac yet. |
| Colourful canvas on the planner page | **Done 13 Dec, checked in a browser** (headless Edge, with a stand-in model returning two sample workflows). Each block is coloured by its business area (General, ERP, Finance, E-commerce, Healthcare, Logistics, Education) with the area written on it, numbered in run order, and listed in a one-line legend. The flow reads left to right and opens at a readable size from step 1; scroll to move, pinch or Ctrl+scroll to zoom, and the coloured mini-map shows the rest. Decisions list their conditions and their lines are labelled (yes/no, or 1, 2, else). A data line that only repeats a path already drawn is hidden. Clicking a block lights up its lines. Dark mode has its own colours. Fixed on the way: the page's `left`/`right` column styles also hit React Flow's corner panels and squashed the mini-map, and block sizes were not kept, so the mini-map stayed empty. Files: `frontend/src/areas.ts` (new), `layout.ts`, `components/GraphCanvas.tsx`, `types.ts`, `App.tsx`, `styles.css`; `/agents` now also returns each agent's `domain` and `subdomain` (`planner/server.py`). |
| Socket (browser to planner) | **Fixed 26 Oct, tested.** The page and `scripts/smoke_socket.py` send `session.start`, `session.answer`, `session.revise`, `session.cancel`. The server now passes these names to its handlers (`on_session_start` and so on), so a session starts. Before the fix it ignored them. |
| Thinking limit | **Fixed 26 Oct, tested.** Going over `PLANNER_MAX_THINKING_TOKENS` (20,000) now moves on to writing the graph, instead of cancelling the session. |
| `PLANNER_CONTEXT_WINDOW` | **Fixed 26 Oct for Ollama, tested.** Sent with every request. LM Studio cannot take it per request: set the context length when you load the model (in the app, or `lms load --context-length`). |
| Built page served on port 8001 | **Fixed 26 Oct, tested.** Its socket is allowed by default: `PLANNER_CORS_ORIGINS` now also lists `http://localhost:8001` and `http://127.0.0.1:8001`. |
| `planner` command in `pyproject.toml` | **Fixed 12 Dec, tested.** `planner/cli.py` now exists, and `python -m planner` does the same. Started once on 12 Dec: it answered `GET /health`. |
| LM Studio and the JSON template | **Fixed 13 Dec, tested with a fake server.** LM Studio refused the workflow template with `oneOf constraints are not supported`. Templates now go to LM Studio with `anyOf` instead, which means the same here (each node kind needs a field the others forbid). The fix is in `../shared/infinity_shared/llm/lmstudio.py`. On the second run LM Studio took the template (no fallback message). |
| Nodes that leave out `kind` and `control` | **Fixed 13 Dec, tested in `../shared`.** On the second run the AI wrote a branch as just `id`, `cases` and `default`, which the template allows. It was read as an agent node, so the session ended with "The planner could not produce a valid graph" (`agent: Field required`, `cases: Extra inputs are not permitted`). Now a node is told by the field only its type has. The fix is in `../shared/infinity_shared/graph/models.py`. **Not yet re-run with LM Studio.** |
| JSON step that keeps thinking | **Fixed 13 Dec, tested with a fake model and server.** On the third run the JSON step thought for 8,000+ tokens and wrote no JSON. The planner asks for no thinking there, but LM Studio has no setting for that, so the request only hid the thinking; nothing capped the step either, and at temperature 0.1 Qwen3 tends to loop. Now, for Qwen3, LM Studio gets Qwen3's own `/no_think` switch on the last user message (`../shared/infinity_shared/llm/lmstudio.py`), and each JSON attempt stops at `PLANNER_EMIT_MAX_TOKENS` (8,000). On the fourth run each JSON attempt took under a minute, so this works. |
| Made-up agent and input names | **Hints improved 13 Dec, tested in `../workflow-executor`.** On the fourth run the AI used an agent that does not exist (`get_payable_record`) and gave `payment_gateway_request` inputs it does not have (`amount`, `currency` and others; the real ones are `body`, `headers`, `id`, `object`, `path_values`, `query`). The retry was told only "has no input called 'amount'". Now the message lists the real inputs when no close name exists (`../shared/infinity_shared/graph/validator.py`). A small model can still get names wrong; `PLANNER_MAX_EMIT_ATTEMPTS` (3, at most 6) sets how many tries it gets. **Not yet re-run with LM Studio.** |
| Lines to blocks that do not exist; loose blocks; silent retries | **Fixed 13 Dec, tested.** On the fifth run every try failed on `edge 'n1' has source 'n1', which is not a node in this graph`. Lines only matter for the drawing (the run order comes from the data), so such a line is now removed with an `edge_dropped` warning. A line is also drawn wherever one block reads another's output and none is drawn, between blocks in the same container. Each retry is now announced on the page ("try 1 of 5: ..."), because LM Studio's counter restarting at zero looked like endless thinking. In `planner/session.py`. On the sixth run the tries showed on the page, and no line error came back. |
| A branch testing a value it never declared | **Improved 13 Dec, tested.** On the sixth run block `n1`, a branch, tested `http_...` with no `inputs` at all, and three tries told only "does not declare as an input" changed nothing. Now the message gives the exact entry to add, such as `"http_status": {"from": "n4", "path": "output.status"}`, using a real block and output field when one has a similar name (`../shared/infinity_shared/graph/validator.py`), and the JSON instructions include a worked branch example (`planner/prompts.py`). **Not yet re-run with LM Studio.** |

---

## How a plan gets made

Think of a careful writer: first a rough draft in their head, then a clean
copy on a form, then a proof-reader.

1. **Think (phase A).** The model reasons out loud. The reasoning streams to the
   page as it arrives. It can use three tools:

   | Tool | What it is for |
   |---|---|
   | `web_search` | Facts the model does not have (an API's shape, a competitor list) |
   | `search_agents` | Looking up agents in the catalogue, including by vendor name. Always offered. |
   | `ask_user` | Questions whose answers change the shape of the workflow |

   It ends with a numbered plan in plain words.

2. **Write the workflow (phase B).** Every call here runs under a **grammar
   constraint**: the model server is given the exact JSON shape, and can only
   produce text that fits it (LM Studio's `response_format: json_schema`,
   Ollama's `format`). If the result still is not JSON, the planner tries once
   more without the constraint. By default (`PLANNER_DESIGN_MODE=guided`) this
   is three small questions rather than one big one:

   1. **List the steps** in plain words: an id, a short title, what it does,
      and whether it is an action, a decision or a repeat-for-each.
   2. **Pick a block for each step.** The code finds the 5 real blocks closest
      to the step's words (`planner/matching.py`). The model may answer only
      with one of those names, or "none". "none", or no close block at all,
      makes the step an **imagined block**.
   3. **Connect them.** The template lists each block's real input names, and
      only the real outputs of other steps can be read.

   The code then builds the workflow file from the answers (`planner/guided.py`).
   With `PLANNER_DESIGN_MODE=single`, one call writes the whole file instead.

3. **Check and correct.** The file goes through the same checker the executor
   uses. If it is wrong, the error messages go back to the model and it tries
   again, up to 3 times. If all fail, you get a `validation.failed` message with
   the real errors, never a broken graph presented as finished. Just before it,
   a `graph.draft` message carries the last try, which the page draws as a
   draft with the problems marked; "change something" works on it.

Splitting thinking from writing is what gives an 8B model a chance. Asked to
think at length *and* write perfect JSON in one go, a small model does both
badly.

**What it will not do:** pass off a made-up agent as real. In the guided design
a step no real block fits is kept as an imagined block: listed in the
workflow's `meta.imagined` with what it should do, drawn grey and hatched with
"✦ Imagined" written on it, and refused by the checker (`imagined_block`) until
the agent is built or the step replaced. Any other agent that is not in the
catalogue fails the check before you see it.

**Data from outside the workflow.** A workflow has no place for data that
comes in from outside (what a person types, a bank feed): every value is fixed
or another step's output. So a model reads it from a step that does not exist,
such as `user_input` or `payment_details`; on 13 Dec a real run failed all three
tries on exactly that. Now, in every mode, the planner settles such a name
itself (`guided.supply_missing_sources`, `settle_missing_targets`): the block
name of one step, or a near-miss of a step id, is read from that step (with a
warning); anything else becomes an imagined block that supplies the fields read
from it. A decision path to a step that was never written also becomes an
imagined block; a path to "none" or "end" is dropped, a block inside a missing
loop moves out of it, and an error route to a missing step goes back to
stopping the run.

**Outputs a block does not list.** A model names the value it expects, such as
`confirm_payment.output.transaction_ref`, but `payment_gateway_request` gives the
gateway's whole reply as `output.data`; on 14 Dec a real run failed on that. Now
(`guided.fix_output_paths`), in this order:

1. the same output written differently, or the same thing under another id
   word ("control_number" when the block gives `control_id`), is read as that
   output, by the same name rules the executor uses on a real reply;
2. a near-miss of a real output ("stauts") is read as that output;
3. a value the block does not list is read from inside the block's **bundle**,
   the output that holds its whole reply or record: `output.data.transaction_ref`.
   Each block marks its own bundle where it is written (`BUNDLE`), so this works
   for any block in any domain (a patient record from `parse_hl7_v2`, a cleaned
   product from `normalize_product`) and for any name. When the bundle passes on
   a value the plan wrote out in full (a `set_value`), the planner looks it up in
   what was written instead of guessing. A block list from before the marks falls
   back to the names `data`, `json_body`, `body` and `result`.

Each change is a warning on the block that reads the value, because the name
inside a reply is a guess. At run time, if the name is not there as written, the
executor looks for it (another spelling, another id word, further inside, or the
reply's only id) and logs what it picked; if two things could be it, the run
stops at that block and lists what was there. Anything else still goes back to
the model.

**Prompt size.** With all 42 agents switched on, the catalogue is too big to
paste in full (the limit is `PLANNER_CATALOG_INLINE_THRESHOLD`, 40), so the
model gets one-line summaries plus `search_agents`. The first prompt is then
about 8,800 tokens (rough count, characters divided by 4). Switching off unused
business areas in the executor shrinks it; fintech alone gives about 5,300. In
the guided design the writing step never sees the whole catalogue: each step is
shown at most 5 blocks.

---

## The socket

A socket is a connection that stays open, so the server can push text to the
page while the model is still writing. The planner needs one for two things
polling cannot do: a continuous stream of thinking, and your answers to its
questions travelling back while the model waits. Namespace: `/planner`.

**The page sends:** `session.start`, `session.answer`, `session.revise`,
`session.cancel`. The server receives all four (fixed 26 Oct; before that it
ignored these names). Since 29 Dec, `session.revise` may also carry `workflow`
(the workflow as edited by hand) and `edits` (a few words on each edit); see
[Editing by hand](#editing-by-hand). The shared contract
(`shared/infinity_shared/events/models.py`, `SessionRevise`) does not list these
two fields yet, and forbids extra fields, so it needs them added. A revise now
also ends with `session.done`, as a plan does: before, the page kept showing a
finished revise as running.

**The page receives:** `session.ready`, `phase`, `thinking.delta`,
`assistant.delta`, `search.started`, `search.results`, `clarification.request`,
`graph.final`, `validation.failed`, `error`, `session.done`. The shared contract
also lists `thinking.end`, but nothing sends it.

Two details:

- **Thinking is sent in batches of about 50 ms** (`PLANNER_THINKING_FRAME_MS`).
  Sending every single token would freeze a browser tab on a long trace.
- **Stop really stops.** `session.cancel`, or closing the tab, closes the
  connection to the model server, so the laptop stops generating.

## Questions to you

Questions come **in one batch per round**, at most
`PLANNER_MAX_CLARIFICATION_ROUNDS` rounds (default 2). If nobody answers within
`PLANNER_CLARIFICATION_TIMEOUT_S` (default 900 seconds), the model is told to
assume something and say so in the plan.

## Web search

`SEARCH_PROVIDER` picks Tavily, Brave, Serper, Google CSE, SearXNG or
DuckDuckGo. DuckDuckGo is the default because it needs no key. It does need the
`ddgs` Python package, which is in [../requirements.txt](../requirements.txt)
but not in the current `.venv` (checked 13 Dec 2026). Most providers
return only titles and short snippets; Tavily returns real page text. The page
labels each result as **read** or **snippet**, so you can tell when the model
only saw headlines.

The search settings and keys must be **real environment variables**. The planner
does not read them from `.env` (checked). The same settings serve the
executor's `web_search` agent.

---

## Running it

You need Ollama (`ollama serve`) or LM Studio with its server on, and a model
(default `qwen3:8b`). Not run with a real model for this README.

```bash
pip install -e ../shared -e .     # or set PYTHONPATH, see the top-level README
cp .env.example .env              # optional

planner --reload                  # or: python -m planner --reload
cd frontend && npm run dev        # http://localhost:5173 (node_modules already present)
```

`planner` starts the socket server on `PLANNER_HOST` and `PLANNER_PORT`
(127.0.0.1 and 8001). `--host` and `--port` change them, and `--reload`
restarts the server when the code changes. It serves the same app as
`uvicorn planner.main:app`. On 12 Dec, `python -m planner --port 8011` started
it (no model is needed for that) and it answered `GET /health`. In the
top-level `.venv`, use `python -m planner`: that `.venv`'s `planner` command
was installed in the project's old folder and does not start.

`GET /health` shows which model and provider the planner thinks it is using,
how many agents it loaded, and which search providers have keys.
`GET /agents` lists the agents it believes exist, each with its `inputs`,
`outputs` and `config` as plain lists (name, type, required, description,
default, choices) for the page's editor. `POST /workflows/check` checks a
workflow edited by hand (see below).

Headless check against a real model (not run for this README):

```bash
python scripts/smoke_socket.py "Research the top 3 competitors for X and write a brief"
```

This is the only script that talks to a real model. The tests prove the
machinery works; this would prove it works with the model you have loaded.

## Tests

```bash
python -m pytest -q               # 156 passed, no model server (29 Dec)
```

`tests/test_editing.py` (20) covers editing by hand: `/agents` gives each
agent's inputs, outputs and config (a `$ref` in a schema is followed);
`POST /workflows/check` passes a good workflow, puts a wrong output field or a
missing required input on the block, keeps a hand-added imagined block a
warning (and lets real blocks read anything from it), calls an unknown agent
not marked imagined an error, says when an imagined block's name cannot be a
block name, and returns the reasons (on the right block) when the workflow does
not parse; a revise adopts the edited workflow, keeps a hand-added imagined
block through a guided revise, drops the step words of a block whose agent was
replaced, refuses an edited workflow that does not parse (and asks the model
nothing), works over the socket (ending with `session.done`), and works when
the session was lost. One more test is for a fix on the way: the revise goal
said "Changed since, in order:", and "order" made every revise's ordering step
use the rules of e-commerce orders; it now says "oldest first".

`tests/test_guided.py` (31) covers the guided design: each of ten plain-language
steps finds the right real block first, a step does not pull its own business
area in, a step nothing matches gets no list, the model's answers are cleaned up
(odd ids, unknown types, loops inside themselves), the templates allow only each
step's own blocks and real input and output names, a whole session makes an
imagined block and says so, a failed session sends its draft, a failed step list
falls back to writing the file in one go, a revise keeps the imagined blocks,
data read from steps that do not exist (like the 13 Dec run's `user_input`)
becomes imagined blocks or is read from the step meant, and a decision path to
a step never written becomes an imagined block, and an output a block does not
list is read from the block's own bundle in any domain, from what the plan wrote
for a `set_value`, or under another id word.
The other session tests use `single` mode (the `settings` fixture in
`tests/conftest.py`), so they keep testing the one-go path.

**Revise (changed 29 Dec 2026).** A revise used to ask for the whole graph in
one answer, with no template and no ordering, so it failed often. In `guided`
mode it now takes the same four short answers as a new design: (1) the step
list with the change made, (2) a block picked only for new or changed steps
(steps left as they were keep theirs), (3) the wiring, shown what each kept
step is given now, under the template that allows only real outputs, and (4)
the ordering step, so the changed workflow comes back sorted. If the steps
cannot be listed, it falls back to the one-go answer, which is now put in
order too. A failed revise leaves the last good workflow on the page.

**A field of each item of a list** (`guided.loop_over_lists`). A block that
reads `reconcile.output.matched.amount`, where `matched` is a list of rows, is
put inside a new for_each over `matched` and reads `item.amount`; blocks after
it move into the loop when they use one item's value, or read the loop's
`output.results` when they take a list. This was the error a revise showed on
29 Dec ("does not produce 'output.matched.amount'"), which no retry could fix,
because only a loop can say "each". The step-list prompts also now ask for a
for_each when a step works on each item of a list. 8 tests (136 in all).

**An input given the wrong type of value** (29 Dec). A design failed all three
tries on "update_payables: 'headers' wants object but
convert_currency.output.original_currency is string (interpolating into a
string produces a string)", and the same for `path_values`: Qwen3-8B wrote text
with a value in it into two object inputs of `erp_query`. Two changes:
the wiring template now offers bare text only to inputs that take text (numbers
only to number inputs, and so on; `{"value": ...}` stays open to all), and
`guided.drop_mistyped_inputs` takes out an **optional** input whose value is
still of the wrong type, with an `input_dropped` warning, since the block runs
without it. A required input of the wrong type is left, so the model is asked
again. 4 tests.

`tests/test_session.py` (35) drives whole sessions with a scripted fake model,
checks that the workflow template reaches LM Studio without `oneOf`, that each
JSON attempt is capped at `PLANNER_EMIT_MAX_TOKENS`, that lines to missing blocks
are removed, that blocks are joined by their data, and that retries are announced.
`tests/test_small_model.py` (14) checks prompt sizes and odd model-server
behaviour. `tests/test_server.py` (12) checks the socket server: every event
name the page sends reaches its handler, a whole session runs over the socket,
the built page's address is allowed, and the agent list names each agent's
business area. `tests/test_cli.py` (4) checks the
`planner` command: it points at real code, serves the app on the configured
address, takes `--host`, `--port` and `--reload`, and `--help` starts nothing.
The run prints 14 warnings, all one notice: `planner/server.py` uses FastAPI's
`on_event("shutdown")`, which FastAPI now marks as deprecated. It still works.

Note: `test_small_model.py` imports the executor package, so the executor must
be installed (or on `PYTHONPATH`) even though this project does not list it as
a dependency.

## Settings

Copy `.env.example` to `.env` in this folder. Defaults suit a 16GB Apple
Silicon laptop; nothing needs a Mac.

| Setting | Default in code | Meaning |
|---|---|---|
| `PLANNER_LLM_PROVIDER` / `PLANNER_MODEL` | `ollama` / `qwen3:8b` | Which server and model plan |
| `PLANNER_EMIT_MODEL` | same as `PLANNER_MODEL` | Model for the JSON-writing step |
| `PLANNER_MAX_ROUNDS` | 8 | Tool-using turns before the thinking phase stops |
| `PLANNER_MAX_EMIT_ATTEMPTS` | 3 | Tries at writing valid JSON |
| `PLANNER_MAX_THINKING_TOKENS` | 20000 | Thinking budget. Going over it moves on to writing the graph |
| `PLANNER_EMIT_MAX_TOKENS` | 8000 | Cap on one JSON attempt, thinking included |
| `PLANNER_DESIGN_MODE` | `guided` | `guided`: list the steps, pick a block for each from a short list, then connect them; a step with no real block becomes an imagined block. `single`: write the whole file in one go |
| `PLANNER_MAX_SEARCHES_PER_SESSION` | 6 | Search budget |
| `PLANNER_SESSION_TIMEOUT_S` | 1800 | Whole-session time limit |
| `PLANNER_CONTEXT_WINDOW` | 32768 | Context window, sent to Ollama with every request. LM Studio ignores it: set the context length when you load the model |
| `PLANNER_HOST` / `PLANNER_PORT` | `127.0.0.1` / 8001 | Where `planner` listens. `--host` and `--port` override them |

## Editing by hand

Once a workflow is on the canvas you can change it yourself, then copy or
download it, or ask the planner for more changes on top.

| What | How |
|---|---|
| Change a block's inputs | Click the block, then **✎ edit**. Each input of a real block is listed from its agent's input schema, required ones marked `*`. An input can be **not set**, a **fixed value** (text, a number, true/false, a choice, or JSON for lists and objects, checked as you type), **from a block** (pick an earlier block, then one of its real outputs; for an imagined block or a loop, type the path), or **text with values** (`{{ block.output.field }}`, with an "insert a value" picker). Nothing changes until **save**. |
| Label, config, what an imagined block should do | In the same form. Config options can be set or left to their default (shown). An imagined block's inputs are free name/value pairs ("+ add input"); a value is read as JSON when it parses, else as text. |
| Add a block | **+ add block**. **Real block**: search the catalogue, grouped and coloured by business area. **✦ Imagined block**: a name (made safe: "Request approval" becomes `request_approval`, used as both block id and agent name, as the planner does) and one sentence of what it should do, stored in `meta.imagined`. Choose **where**: after any block, at the start, or first inside a loop. The new block opens in the edit form so you can fill its inputs. A block put after another takes over that block's outgoing lines, so it runs between the two. |
| Delete a block | **delete** in the inspector. First a warning lists every input that loses its value, every decision path that goes, and blocks moved out of a deleted loop; the lines around it are joined up. |
| Move a block | **↑ earlier** / **↓ later**, among the blocks at its level. Refused, with the reason, when it would jump a block it reads from (or one that reads it). |
| Undo, discard | **↶ undo** walks back up to 30 edits; **discard my edits** goes back to the planner's workflow. |
| JSON, copy, download | Show and save the edited workflow (the file name ends in `-edited`). The bar says **✎ edited by hand · N edits**. |
| Ask for a change | "change something" sends the edited workflow with the request; the planner checks it and starts from it. If it cannot be read, the request is refused with `edited_workflow_invalid` and nothing changes. Hand-added imagined blocks stay imagined through a revise (tested with the guided design). |

**Checked after every edit.** The page sends the workflow to
`POST /workflows/check` (`planner/editing.py`), which parses it and runs the
same checker the planner uses, with stand-ins for imagined blocks. Problems are
drawn on the blocks and listed above the canvas; a chip says "✓ checks out",
"✕ N problems" or "✕ cannot be read". It repairs nothing: the planner's own
automatic repairs are for a model's mistakes, and a person is shown what is
wrong instead. Imagined blocks are warnings here, as on the planner's own
designs; **the executor refuses to run a workflow with an imagined block** until
it is built or replaced, and the page says so.

Not editable by hand yet: a decision's conditions and paths, what a loop
repeats over, credentials, retries and time limits (ask with "change
something", or edit the JSON elsewhere).

**How it was checked (29 Dec).** Python: 20 tests (above). Page: `npm run
build` and `npm run typecheck` pass. In headless Edge with a fresh profile, a
planner on port 8011 with a scripted model (a small script, not part of the
project) produced a 4-block workflow; then, on the page: a config option was
changed, a real block added and saved without its required input (the check
marked it), fixed, an imagined block added and wired, the JSON shown, a delete
warning shown, an edit undone, a revise sent (the server revised the edited
workflow; the imagined block survived; the page stopped showing it as running),
then an edit discarded. Screenshots: `docs/preview/edit-inspector.png`,
`edit-add-real-block.png`, `edit-add-imagined-block.png`,
`edit-check-error.png`, `edit-json.png`, `edit-delete-warning.png`.

Files: `planner/editing.py` (new), `planner/server.py`, `planner/session.py`
(`PlanSession.adopt`), `frontend/src/editing.ts`, `useEditor.ts`, `agents.ts`
(new), `components/NodeEditor.tsx`, `components/AddBlockDialog.tsx` (new),
`components/NodeInspector.tsx`, `App.tsx`, `usePlanner.ts`, `types.ts`,
`styles.css`, `vite.config.ts` (proxies `/workflows` in development).

## Handing a graph to the executor

There is no Run button, on purpose. Download the JSON here, then paste or drop
it into the executor page's **Runs** tab. That is the same path a workflow takes
from anywhere else, which is why the executor checks everything again.
