# Infinity_n8n

A home-made version of a workflow tool like n8n that runs on your own laptop.
You type what you want done, a local AI model draws it as a chart of steps, and
a separate engine checks that chart and runs it.

**In one sentence:**

> A **planner** turns a plain-English goal into a workflow file using a local AI
> model, and an **executor** checks that file and runs it step by step, using
> only building blocks it really has.

---

## What it is

### Words used in this README

| Word | Plain meaning |
|---|---|
| **Workflow** | A list of steps that pass data to each other. Example: "fetch a web page, then summarise it". |
| **Graph** | The workflow drawn as boxes and arrows. Each box is a **node** (one step). Each arrow is an **edge** (data going from one step to the next). |
| **Agent** (also called a **block**) | One kind of step the executor knows how to do, such as `fetch_page` or `llm_summarize`. There are 42. |
| **Manifest** | One file that lists every agent: its settings, what it needs in, and what it gives back. It lives at `shared/contracts/agents.manifest.json`. |
| **Local model** | An AI language model running on your own machine, not in the cloud. |
| **Model server** | The program that runs the local model and answers requests: **Ollama** or **LM Studio**. |
| **Validation** | Checking a workflow for mistakes before running it. |
| **Socket** | A connection that stays open, so a server can push text to the browser while it is being written. |
| **Polling** | The browser asking the server "anything new?" every so often. |

### The idea, using LEGO

- The **executor** owns a box of LEGO bricks. The bricks are the 42 agents.
- It prints a **catalogue** of its bricks. That is the manifest.
- The **planner** is an AI that reads only that catalogue and draws **building
  instructions**. That is the workflow graph.
- You carry the instructions to the executor. It **checks them again**, then
  builds.

The planner and the executor never talk to each other. They share only two
things: the catalogue file, and a small code library in `shared/` that defines
the rules (what a workflow file looks like, and the checker). So the planner
cannot use a brick that does not exist: the checker rejects it and tells the AI
exactly what it got wrong.

---

## One request, step by step

### Part 1: running a workflow (real, run on this machine)

`workflow-executor/examples/linear.json` is the smallest real workflow. It has
two steps:

| Step | Node id | Agent | What it does here |
|---|---|---|---|
| 1 | `seed` | `set_value` | Holds the starting data: two web links, scored 0.9 and 0.2. |
| 2 | `pick` | `json_transform` | Keeps only the links scoring above 0.5. |

Step 2 gets its input from step 1 with this line:

```json
"data": {"from": "seed", "path": "output.value"}
```

Read it as: "take the `value` that node `seed` gave back".

Run it from `workflow-executor/`:

```bash
python -m executor run examples/linear.json --pretty
```

What it printed (shortened):

```
  seed  ok             0ms
  pick  ok             1ms

succeeded in 0.0s
  "pick": { "result": ["https://a.example"], "matched": true }
```

Only the 0.9 link is left.

Before it runs anything, the executor checks the file. Here is the check on
`examples/invalid_unknown_agent.json`, which misspells an agent name:

```
[unknown_agent] at node n1: there is no agent called 'http_reqest'; did you mean 'http_request'?
```

The message names the fix on purpose. In the planner, these messages go back to
the AI, and an AI told "did you mean ..." usually fixes it on the next try.

### Part 2: planning a workflow (how it is meant to work)

Five runs with a real AI model are recorded, all on a Mac on 13 Dec 2026, with
LM Studio and Qwen3-8B. In each, thinking and the written plan worked; step 4,
writing the workflow, failed each time for a different reason:

1. LM Studio refused the JSON template's `oneOf`.
2. The AI wrote a branch node without saying it was one.
3. The AI kept thinking (8,000+ tokens) and wrote no JSON.
4. The AI made up an agent and input names.
5. The AI drew a line from a block that does not exist.
6. A decision (branch) block tested a value it never declared as an input.
7. (Reported 16 Dec, guided design.) A step read its input from the step after
   it, so the two waited for each other, and `llm_extract` was given no `fields`.
8. (Reported 16 Dec, guided design, a claims goal.) A step's input wanted a
   list, and the AI gave it a number from another step (`elapsed_ms`) on every
   try.

Each is fixed or improved; see Status. From run 4 on, each try wrote
well-formed JSON in under a minute. Run 6 showed the run-5 change working on the
page ("try 1 of 3 ..."). No valid workflow has come out yet, and the fix for run
6 has not been tried with the real model. Apart from those runs, the
steps below are what the code does, checked with a fake, scripted model in the
tests. (Step 1 used to fail in the browser because of a naming bug.
That was fixed on 26 Oct and is now tested; see Status.)

Goal typed into the planner page: *"Fetch a web page and summarise it in three
bullet points"* (one of the example goals built into the page).

1. **You type the goal.** The page sends it to the planner over the socket.
2. **Think.** The AI reasons out loud. Its thinking streams to the page in
   batches of about 50 milliseconds. It may use three tools:
   - `web_search` to look up facts it does not know,
   - `search_agents` to look up agents in the catalogue,
   - `ask_user` to ask you questions. All questions come in one batch, and at
     most 2 rounds of questions are allowed. Here it might ask "Which page?".
3. **Write a plan in words.** For example: "1. `set_value` holds the link.
   2. `fetch_page` reads the page. 3. `llm_summarize` shortens it."
4. **Turn the plan into a workflow file.** A second, separate AI call writes the
   JSON. The model server is told the exact shape allowed (a "grammar
   constraint"), so the AI can hardly produce broken JSON.
5. **Check.** The file goes through the same checker the executor uses. If it
   has mistakes, the error messages go back to the AI. It gets 3 tries in total.
   If all 3 fail, you see the real errors, never a broken graph.
6. **Hand over.** The graph appears on the page. You click **download**.
7. **Run.** You open the executor page, go to the **Runs** tab, paste or drop
   the file in, click validate, then run. Each box changes colour as its step
   finishes. When the run ends the tab switches to its **Report**: a summary,
   every step on one timeline, and the final outputs, with **download report**
   as JSON, HTML or Markdown (see `workflow-executor/README.md`, "Run report").

### The flow as a picture

```
 you --goal--> PLANNER (port 8001) <--talks to--> local model (Ollama or LM Studio)
                  |
                  | reads
                  v
   shared/contracts/agents.manifest.json  <--writes--  EXECUTOR (python -m executor export-manifest)
                  |
                  v
          workflow .json file --you download, then paste--> EXECUTOR (port 8002) --runs--> agents
```

---

## The parts

| Part | What it does | Where it lives |
|---|---|---|
| Shared contract | The workflow file format, the checker, the manifest format, the code that talks to Ollama and LM Studio, and web search. Both sides import it. | `shared/infinity_shared/` |
| Generated contract files | The manifest, plus JSON Schemas for workflows, runs and socket messages. | `shared/contracts/` |
| Executor engine | Runs a workflow. Each step waits only for its own inputs, so steps that do not depend on each other run at the same time. Handles branches and loops. | `workflow-executor/executor/engine/scheduler.py` |
| Agents | The 42 building blocks. | `workflow-executor/executor/agents/` |
| Executor command line | List, describe, check and run agents or workflows, with no UI and no model. | `workflow-executor/executor/cli.py` |
| Executor web API and page | HTTP API on port 8002. The page has two tabs: **Agents** (try one agent with a generated form) and **Runs** (paste a workflow, run it, watch it, then read and download its run report). | `workflow-executor/executor/api.py`, `workflow-executor/frontend/` |
| Planner session | One planning session: think, write JSON, check, retry. | `workflow-planner/planner/session.py` |
| Planner server and page | Socket server on port 8001, started with `python -m planner`. The page shows the AI's thinking, its searches, its questions, and the graph. Once a graph is on the page you can edit it by hand: change a block's inputs, add a real block from the catalogue or an imagined one, delete or move a block, undo; the planner checks every edit, the JSON/copy/download follow the edits, and "change something" starts from the edited workflow (see `workflow-planner/README.md`, "Editing by hand"). | `workflow-planner/planner/server.py`, `workflow-planner/planner/cli.py` (the command), `workflow-planner/frontend/` |
| Example workflows | 5 that work and 5 that are broken on purpose, to show the checker. | `workflow-executor/examples/` |

### The 42 agents

| Group | Count | Agents |
|---|---|---|
| General purpose | 11 | `set_value`, `delay`, `http_request`, `json_transform`, `python_code`, `llm_prompt`, `llm_summarize`, `llm_classify`, `llm_extract`, `web_search`, `fetch_page` |
| Fintech | 8 | payments 4, accounting 2, lending 1, risk 1 |
| Healthcare | 6 | clinical 5, pharmacy 1, claims 0 |
| Logistics | 6 | routing 3, inventory 2, shipping 1 |
| E-commerce | 5 | catalog 3, orders 2 |
| EdTech | 5 | assessment 3, content 2 |
| ERP | 1 | core 1, hr 0 |

11 of the 42 call the local model: the four `llm_*` agents, plus
`normalize_product`, `generate_product_copy`, `grade_against_rubric`,
`generate_quiz_questions`, `categorize_transaction`, `extract_clinical_fields`
and `summarize_clinical_note`. The business areas are explained in
[workflow-executor/executor/agents/domain/README.md](workflow-executor/executor/agents/domain/README.md).

---

## Ideas worth knowing

**1. A step's input can be filled in three ways.**

| Shape | Example | Meaning |
|---|---|---|
| Reference | `{"from": "n1", "path": "output.text"}` | "Use what step `n1` gave back." |
| Fixed value | `{"value": {"any": "constant"}}` | "Use exactly this." |
| Template | `"Summarize this: {{ n1.output.text }}"` | "Build a sentence with step `n1`'s output inside it." |

The checker also looks **inside** templates. So a typo like
`{{ n1.ouput.text }}` is caught before the run, not an hour into it as a blank
prompt.

**2. The checker only complains when it is sure.** If an agent does not say
what shape its output has, the checker stays quiet instead of guessing. A
checker that wrongly rejects good workflows gets switched off.

**3. Thinking and writing JSON are two separate calls.** A small local model
asked to think at length *and* write perfect JSON in one go does both badly.

**4. Loops cannot run forever.** A `while` loop must say its
`max_iterations` (1 to 1000). A `foreach` loop handles at most `max_items`
(default 100), `max_concurrency` at a time (default 4). The whole run allows 8
steps at once (`EXECUTOR_MAX_CONCURRENCY`).

**5. AI calls are rationed separately.** `EXECUTOR_LLM_CONCURRENCY` (default 1)
limits calls to the model server. So four AI steps in a loop do not overload
one laptop, while web and file steps still run side by side.

**6. Business areas can be switched off.** For example
`EXECUTOR_DOMAIN_HEALTHCARE=false`, then `python -m executor export-manifest`.
The executor then refuses those agents, and the planner never hears of them.
This matters for small models: with all areas on, the planner's first prompt is
about 8,800 tokens (rough count: characters divided by 4). With only fintech on,
it is about 5,300.

**7. Vendors are data, not new agents.** One `payment_gateway_request` agent
serves Stripe, Razorpay, PhonePe, Paytm, Cashfree and Adyen. Adding a vendor is
one entry in `workflow-executor/executor/connectors.py`.

**8. Two safety points.**
- `python_code` runs any Python inside the executor. That is fine for one person
  on their own laptop. Turn it off with `EXECUTOR_ALLOW_PYTHON_CODE=false` if
  workflows ever come from anyone else.
- Branch conditions such as `len(items) > 0` are **not** run with Python's
  `eval`. They are parsed, and only a short allow-list is permitted. Reading
  attributes (`x.something`) is blocked completely.

---

## What you need to run it

| Thing | Needed for | Notes |
|---|---|---|
| Python 3.11 or newer | Everything | The `.venv` in this folder was made with Python 3.14.7. It now runs 3.14.10, because the main Python was updated under it. All 545 tests pass on 3.14.10 (22 Dec 2026). |
| Python packages | Everything | Listed with exact, tested versions for Python 3.14.10 in [requirements.txt](requirements.txt). pydantic, pydantic-settings, httpx, jmespath, fastapi, uvicorn, python-socketio, pytest and pytest-asyncio are already in `.venv`. **`ddgs` is not.** DuckDuckGo, the default web search, needs it, so the default web search doesn't work in this `.venv` until `ddgs` is installed. `trafilatura` (optional, also not installed) reads web pages more cleanly. |
| Node.js | Only to rebuild the web pages or run them in dev mode | Built pages are already in each `frontend/dist/`. `node_modules/` is already there too. |
| Ollama or LM Studio, plus a model, or an Ollama cloud API key | The planner, and the 11 agents that call a model | Default model `qwen3:8b`. Not needed for the tests or for the other 31 agents. `LLM_BACKEND` chooses the server (see [Choosing the model server](#choosing-the-model-server-local-ollama-ollama-cloud-or-lm-studio)). |
| A search API key (optional) | Better web search | DuckDuckGo is the default and needs no key, but returns short snippets only. Tavily, Brave and Serper need `SEARCH_<NAME>_API_KEY`. Google needs `SEARCH_GOOGLE_API_KEY` and `SEARCH_GOOGLE_CX`. SearXNG needs `SEARCH_SEARXNG_URL`. |
| Vendor accounts (optional) | The 5 vendor-connector agents | Each secret goes in an environment variable named `EXECUTOR_CRED_<ID>`. |
| A Mac? | No | Default settings are tuned for a 16GB Apple Silicon laptop, but nothing needs a Mac. All tests pass on Windows. |

**Important:** search keys and `EXECUTOR_CRED_*` values must be real
environment variables. Writing them only in a `.env` file does **not** work;
the code never reads them from there (checked). The other `EXECUTOR_*` and
`PLANNER_*` settings in a `.env` file do work, as long as you start the program
from the folder that holds that `.env`. So do `LLM_BACKEND`, `OLLAMA_API_KEY`
and `OLLAMA_CLOUD_MODEL` (tested), but each service reads only its own `.env`,
so put them in both, or set them once as real environment variables.

---

## Running it

`python` below means the `.venv` Python. In PowerShell, run
`.\.venv\Scripts\Activate.ps1` first, or type `.\.venv\Scripts\python.exe`.

### Tests (no model, no internet)

The `.venv` was installed when this folder lived somewhere else, so it cannot
find the three packages by itself. Tell Python where they are first. In
PowerShell, from this folder:

```powershell
$env:PYTHONPATH = "$PWD\shared;$PWD\workflow-executor;$PWD\workflow-planner"
.\.venv\Scripts\python.exe -m pytest -q
```

Result on this machine (22 Dec 2026): `545 passed, 17 warnings`. On 29 Dec the
revise fix added 8 planner tests, the run report 1 executor test and hand editing
20 planner tests, and the wrong-type fix 4 more: all three together give `578 passed`. To test one
part only, run `..\.venv\Scripts\python.exe -m pytest -q` inside `shared`,
`workflow-executor` or `workflow-planner` (194, 224 and 160 tests). 14 of the
warnings are one notice, repeated: `planner/server.py` uses FastAPI's
`on_event("shutdown")`, which FastAPI now marks as deprecated. It still works.
The other warning was there before.

To make a fresh environment instead (needs internet once; not run for this
README). This also fixes the old-folder problem, so the `planner`, `executor`
and `uvicorn` commands work again. Rename the old `.venv` first (for example
to `.venv-old`), then, from this folder, in PowerShell:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

[requirements.txt](requirements.txt) pins the exact versions that pass all 477
tests on Python 3.14.10, plus `ddgs` and `trafilatura` for web search. It was
checked against PyPI on 13 Dec 2026: every version exists, fits the others, and
has a ready-made Windows file for Python 3.14. On a Mac (Apple Silicon), use
`python3 -m venv .venv` and `.venv/bin/python -m pip install -r requirements.txt`.
Every pin also has a ready-made Mac file for Python 3.12, 3.13 and 3.14
(checked against PyPI, not run on a Mac). Don't copy the Windows `.venv` or the
frontends' `node_modules` to a Mac: both hold Windows-only files. To take the newest versions
instead of the pinned ones:
`pip install -e "shared[dev]" -e "workflow-executor[dev]" -e "workflow-planner[dev]" ddgs trafilatura`.

### The executor on its own (no model, no internet)

From `workflow-executor/`. All of these were run for this README:

```bash
python -m executor domains                       # business areas and which are on
python -m executor agents                        # all 42 agents
python -m executor describe json_transform       # one agent's settings, input, output
python -m executor validate examples/linear.json # check a workflow
python -m executor run examples/parallel.json --pretty   # two 1-second steps finish in 1.0s total
python -m executor export-manifest --check       # is the manifest up to date? (it is)
```

### The servers and pages

Start a model server first: `ollama serve`, or LM Studio with its server on.
In this folder's `.venv`, set `PYTHONPATH` first, as for the tests above.

```bash
# executor: API, plus the built page at http://127.0.0.1:8002
cd workflow-executor
python -m uvicorn executor.api:app --port 8002

# planner: socket server on port 8001
cd workflow-planner
python -m planner          # the same as: python -m uvicorn planner.main:app --port 8001
```

`python -m planner --help` lists the options: `--host`, `--port` and
`--reload`. Without them it uses `PLANNER_HOST` and `PLANNER_PORT`
(127.0.0.1 and 8001). On 12 Dec the planner was started this way on port 8011
and answered `GET /health` with all 42 agents loaded. The executor server was
not started for this README.

Why `python -m`: this `.venv`'s ready-made commands (`planner`, `executor`,
`uvicorn`) still point at the folder the `.venv` was made in, so here they
fail silently. After a fresh install (above) they work, and `planner` is the
same as `python -m planner`.

### Choosing the model server: local Ollama, Ollama cloud or LM Studio

One setting, `LLM_BACKEND`, switches both services. It has no `PLANNER_` or
`EXECUTOR_` prefix, so one environment variable covers both. It also works in
each `.env` file. When it is set, it wins over `PLANNER_LLM_PROVIDER` and
`EXECUTOR_LLM_PROVIDER`.

| `LLM_BACKEND` | Server | Model used |
|---|---|---|
| `ollama` | Ollama on this machine | `PLANNER_MODEL`, `EXECUTOR_LLM_MODEL` |
| `ollama-cloud` | Ollama's hosted models at `https://ollama.com` | `OLLAMA_CLOUD_MODEL` (default `gpt-oss:120b`), for both services |
| `lmstudio` | LM Studio on this machine | `PLANNER_MODEL`, `EXECUTOR_LLM_MODEL` |

For the cloud, make an API key at <https://ollama.com/settings/keys>, then
(on a Mac or Linux):

```bash
export LLM_BACKEND=ollama-cloud
export OLLAMA_API_KEY=...          # your key; keep it out of files you commit
export OLLAMA_CLOUD_MODEL=gpt-oss:120b   # optional; see https://ollama.com/api/tags for names
```

In PowerShell, use `$env:LLM_BACKEND = "ollama-cloud"` and the same for the
others. Unset `LLM_BACKEND` (or set it to `ollama`) to go back to the local
model. The local model settings are left as they were.

What is different on the cloud:

- No `num_ctx`: the cloud sizes each model's context itself, so
  `PLANNER_CONTEXT_WINDOW` and `EXECUTOR_LLM_CONTEXT_WINDOW` are not sent.
- No JSON template. Ollama's docs say cloud models do not support structured
  outputs, so the JSON schema is written into the prompt instead. The answer is
  then read even if it comes in a code fence or after a sentence. This is less
  strict than the template a local model gets.
- `PLANNER_EMIT_MODEL` is not used. The JSON steps use the cloud model too.
- Errors say what to change: a missing or refused key points to
  `OLLAMA_API_KEY`, an unknown model to `OLLAMA_CLOUD_MODEL`, and a 429 to the
  plan's usage limits (<https://ollama.com/pricing>).

There is a second way to the same models: sign your local Ollama in with
`ollama signin`, keep `LLM_BACKEND=ollama`, and set `PLANNER_MODEL` and
`EXECUTOR_LLM_MODEL` to the model's cloud name, which ends in `cloud` (for
example `gemma4:cloud`). No API key is needed then. Those models get the same
schema-in-the-prompt handling.

The cloud path is tested with a fake server only. It has not been run against
ollama.com.

### How often the planner thinks out loud

The planner thinks out loud on its first turn and on the turn after you answer
its questions. On the turns in between, after a web search or a catalogue
lookup, it answers without thinking. Before 22 Dec it thought on every turn,
so Qwen3 argued the same plan out again after each search, two or three times
before its first question. `PLANNER_THINK_EVERY_ROUND=true` brings that back.

For the pages, use dev mode:

```bash
cd workflow-planner/frontend && npm run dev      # http://localhost:5173
cd workflow-executor/frontend && npm run dev     # http://localhost:5174
```

The built planner page that port 8001 serves can open its socket by default:
the planner accepts the dev server (`http://localhost:5173`) and its own
address (`http://localhost:8001` and `http://127.0.0.1:8001`). This was fixed
on 26 Oct and is tested. `PLANNER_CORS_ORIGINS` changes the list.

---

## What's tested

545 tests, all offline. The AI model and the network are replaced with fakes.
Last run 22 Dec 2026: all passed.

Added on 22 Dec (38 tests): `LLM_BACKEND` and Ollama cloud in `shared/tests/test_backend.py`
(29: which server and model each setting gives, the cloud key and address,
the schema going into the prompt instead of `format`, no `num_ctx` on the
cloud, error messages for a missing or refused key, an unknown model and a
429, a cloud model through a local Ollama, asking again without `think` when a
model cannot think, and reading JSON out of a code fence);
`workflow-planner/tests/test_backend_and_thinking.py` (8: thinking only on the
first turn and after an answer, `PLANNER_THINK_EVERY_ROUND`, a refused question
not turning thinking back on, `LLM_BACKEND` read from the environment and from
`.env`, and a whole session on the cloud); and the executor's model gate on the
cloud (1).

| Suite | Tests | What it checks |
|---|---|---|
| `shared/tests` | 194 | `LLM_BACKEND` and Ollama cloud (29, listed above). The workflow file format and its rules, including telling node types apart when `kind` and `control` are left out (31), reading references and templates, including finding a value the reply holds under another name, further inside, or as its own `id`, and refusing to pick between two (48), the manifest and agent search, including the bundle mark (25), the Ollama and LM Studio adapters with fake HTTP, including the context window Ollama is sent and LM Studio getting `anyOf` instead of `oneOf` and Qwen3 its `/no_think` switch (42), and pulling `<think>` text out of a stream even when the tags arrive split in pieces (19). |
| `workflow-executor/tests` | 224 | The AI gate moving to Ollama cloud with `LLM_BACKEND` (1). The checker, including refusing to run an imagined block, a missing config option saying what to write, one shorter than its stated least, and a wrong-type value naming the outputs that would fit (52), branch-condition safety (34), the business agents (36), the engine: order, parallel, branches, loops, retries, failures, and a value found under another name being used and logged (31), core agents with fake HTTP (24), the HTTP API (20), the agent registry (17), that the committed manifest matches the code and every output that holds a whole reply is marked as a bundle (7), and that the AI gate sends the configured context window (1). |
| `workflow-planner/tests` | 160 | When the model thinks out loud, `LLM_BACKEND` in the settings, and a session on Ollama cloud (8, listed above). The guided design: ten plain-language steps each finding the right real block first, a step not pulling its own business area in, the model's answers cleaned up, templates allowing only each step's own blocks and real input and output names, a whole session making an imagined block, a failed session sending its draft, falling back to the one-go path, a revise keeping imagined blocks, and data from outside the workflow or a decision path to a step never written becoming imagined blocks, and an output a block does not list being read from the block's own bundle in any domain, from what the plan wrote, or under another id word, and values running only down the list, a block being made to take the config it needs, the template refusing exactly the two mistakes of the first 16 Dec run, a loop that still gets through being cut where it goes against the plan, each input being offered only outputs of a type that fits, with a loop going only over lists, and the order step: blocks with nothing between them running in the order given, a block given a place before what it reads going just after it, blocks sharing a number running side by side, no line added where the data already gives the order, none that would skip a block on the other path of a decision and none starting at a decision, blocks in a loop ordered among themselves, the answer read with a missing block keeping its place, the order step given only the rules of the workflow's own areas (a step title's "scan order" bringing in no retail rules), and an unusable answer keeping the plan's order (55); a planning session with a scripted fake model: thinking, running out of thinking budget, searching, questions, retries after bad JSON, cancelling, revising, and the workflow template reaching LM Studio without `oneOf`, the JSON step being capped, lines to missing blocks removed, blocks joined by their data, retries announced, and the worked branch example in the JSON instructions being correct (35); prompt size and odd model-server behaviour (14); the socket server: every event name the page sends reaches its handler, a whole session over the socket, the built page's address being allowed, and the agent list naming each agent's business area (12); the `planner` command: it points at real code, serves the app on the configured address, takes `--host`, `--port` and `--reload`, and `--help` starts nothing (4). |

Also checked on 24 Oct: both web pages pass a TypeScript type check
(`tsc --noEmit`), and all 5 good example workflows run.

**Not tested automatically:** any real AI model, any real vendor API, and the
pages in a browser. One planner run with a real model was done by hand, on a
Mac on 13 Dec 2026 (see Status).

---

## Status

| Part | State |
|---|---|
| Shared contract and checker | **Working, tested** (194 tests) |
| Thinking shown again after every search | **Fixed 22 Dec, tested with a fake model. Not yet run with a real model.** Each turn of the planning loop is a new request to the model, and every one had thinking on. So after each web search or catalogue lookup, Qwen3 thought the plan through again: the user read the same reasoning two or three times before the first question, and again after answering. Now thinking is on only for the first turn and for the turn after the user answers; the turns in between get `think: false` (Ollama) or Qwen3's `/no_think` (LM Studio). `PLANNER_THINK_EVERY_ROUND=true` brings back the old way. Files: `workflow-planner/planner/session.py`, `config.py`. |
| One switch for local Ollama, Ollama cloud and LM Studio | **Built 22 Dec, tested with a fake server. Not yet run against ollama.com.** `LLM_BACKEND=ollama`, `ollama-cloud` or `lmstudio`, read by both services. The cloud needs `OLLAMA_API_KEY` and uses `OLLAMA_CLOUD_MODEL` (default `gpt-oss:120b`). See [Choosing the model server](#choosing-the-model-server-local-ollama-ollama-cloud-or-lm-studio). Files: `shared/infinity_shared/llm/backend.py` (new), `ollama.py`, `base.py`, `__init__.py`; both `config.py` files; `workflow-planner/planner/session.py`, `server.py`; `workflow-executor/executor/context.py`, `api.py`. |
| Executor engine, command line, HTTP API | **Working, tested** (216 tests). All 5 good examples ran on 24 Oct. |
| 31 business agents | Built and tested (the AI and vendor ones with fakes). The 5 vendor connectors were **never tried against real vendors**. |
| Planner session (think, write, check, retry) | **Working with a fake model** (96 tests, including the socket server and the `planner` command). First run with a real model on 13 Dec, by hand on a Mac (LM Studio, Qwen3-8B): thinking and the written plan worked; writing the JSON hit the LM Studio limit in the row below. |
| Planner socket (browser to planner) | **Fixed 26 Oct, tested.** The page's event names (`session.start` and the rest) now reach the server's handlers, so a session starts. The built page on port 8001 is allowed to connect by default. |
| Planner thinking limit | **Fixed 26 Oct, tested.** Going over the thinking budget (`PLANNER_MAX_THINKING_TOKENS`, 20,000 by default) now moves on to writing the graph, instead of cancelling the session. |
| Context-window settings | **Fixed 26 Oct for Ollama, tested.** `PLANNER_CONTEXT_WINDOW` and `EXECUTOR_LLM_CONTEXT_WINDOW` are sent with every request. **LM Studio cannot take it per request**: set the context length when you load the model (in the app, or `lms load --context-length`). |
| `planner` command | **Fixed 12 Dec, tested.** `planner/cli.py`, which `pyproject.toml` points to, now exists, and `python -m planner` does the same. Started once on 12 Dec: it answered `GET /health`. In this folder's `.venv`, use `python -m planner` (see The servers and pages). |
| LM Studio and the JSON template | **Fixed 13 Dec, tested with a fake server.** On the first real run, LM Studio refused the template that keeps the AI's JSON valid: `oneOf constraints are not supported`. The planner fell back to asking for plain JSON, which is less reliable. Templates now go to LM Studio with `anyOf`, which means the same here, because each of the four node kinds requires a field the others forbid (`shared/infinity_shared/llm/lmstudio.py`). Ollama is unchanged. Second run on the Mac, 13 Dec: no fallback message, so LM Studio took the template. |
| Nodes that leave out `kind` and `control` | **Fixed 13 Dec, tested.** In the second real run the AI wrote a branch as just `id`, `cases` and `default`. The template allows that, because `kind` and `control` have defaults, but the reader then took it for an agent node and the planner gave up with `nodes.0.agent.agent: Field required` and `cases: Extra inputs are not permitted`. Now a node that names no type is told by the field only its type has: `agent`, `cases`, `over`, or `cond` and `max_iterations` (`shared/infinity_shared/graph/models.py`). The finished workflow still has `kind` and `control` written out. **Not yet re-run with LM Studio.** |
| Writing the JSON when the AI keeps thinking | **Fixed 13 Dec, tested with a fake model and server.** In the third real run, step 4 thought for 8,000+ tokens and wrote no JSON. The planner asks for no thinking there, but LM Studio has no setting for that, so the request only hid the thinking. Nothing capped the step either, and at temperature 0.1 Qwen3 tends to loop. Now, for Qwen3, LM Studio gets Qwen3's own `/no_think` switch on the last user message (`shared/infinity_shared/llm/lmstudio.py`, `profiles.py`), and each JSON attempt stops at `PLANNER_EMIT_MAX_TOKENS` (8,000 by default). Ollama already turned thinking off properly. Fourth run on the Mac, 13 Dec: each JSON attempt took under a minute and parsed, so this works. |
| Hints when the AI uses a wrong input name | **Improved 13 Dec, tested.** In the fourth real run the JSON was well-formed, but the AI made up an agent (`get_payable_record`) and gave `payment_gateway_request` inputs it doesn't have (`amount`, `currency`, `payment_method_id`, `description`; its real inputs are `body`, `headers`, `id`, `object`, `path_values` and `query`). The retries were told only "has no input called 'amount'", and failed the same way. Now, when no real name is close, the message lists every real input (or config option), so the AI can correct itself (`shared/infinity_shared/graph/validator.py`). **Not yet re-run with LM Studio.** |
| Lines between blocks, and retries on the page | **Fixed 13 Dec, tested with a fake model.** In the fifth real run every try failed on a line (edge) from a block that does not exist: `edge 'n1' has source 'n1', which is not a node in this graph`. The run order comes from which block reads which block's output, so lines only matter for the drawing. Now the planner removes such a line and shows a warning, instead of failing the workflow; and it draws a line wherever one block reads another's output and no line is drawn, so the blocks show joined up. The retries also looked like endless thinking: each try is a new request, so LM Studio's counter restarts from zero. The page now says "try 1 of 5: the workflow had N problem(s)". All in `workflow-planner/planner/session.py`. Sixth run on the Mac: the tries showed on the page as designed, and no line error came back. |
| Decision blocks testing values they never declared | **Improved 13 Dec, tested.** In the sixth real run, block `n1`, a branch, tested a value named `http_...` but had no `inputs` at all. A branch can only test its own inputs. The retries were told "the condition uses ..., which this node does not declare as an input; this node declares no inputs at all", changed nothing, and the run failed after 3 tries. Now the message says exactly what to add, for example `Add "http_status": {"from": "n4", "path": "output.status"} to this node's "inputs"`, using a real block and output field when one has a similar name (`shared/infinity_shared/graph/validator.py`). The instructions for writing the JSON also gained a worked example of a branch with its inputs (`workflow-planner/planner/prompts.py`). **Not yet re-run with LM Studio.** |
| Web pages | Type-check clean and built. The planner page's canvas was opened in a browser on 13 Dec (row below); the executor page was not. |
| Editing a workflow by hand on the planner page | **Built 29 Dec, tested, checked in headless Edge** with a scripted stand-in model on port 8011 (no model server). Edit a block's inputs (fixed value, from an earlier block's real output, or text with `{{ block.output.field }}`), label and config; add a real block (searchable, grouped by area) or an imagined one (stored in `meta.imagined`); delete (with a warning listing what loses an input) or move a block; undo and discard. Each edit is checked by the new `POST /workflows/check`, with the planner's own checker; imagined blocks stay warnings there, and the page says the executor will refuse them until built or replaced. `session.revise` can now carry the edited `workflow`, so a revise starts from it. 156 planner tests pass. Screenshots in `workflow-planner/docs/preview/edit-*.png`. The shared contract's `SessionRevise` does not yet list the new `workflow` and `edits` fields. |
| Colourful canvas on the planner page | **Done 13 Dec, checked in a browser** (headless Edge, with a stand-in model returning two sample workflows). Each block is coloured by its business area (General, ERP, Finance, E-commerce, Healthcare, Logistics, Education) with the area written on it, numbered in run order, and listed in a one-line legend. The flow reads left to right and opens at a readable size from step 1; scroll to move, pinch or Ctrl+scroll to zoom, and the coloured mini-map shows the rest. Decisions list their conditions and their lines are labelled (yes/no, or 1, 2, else). A data line that only repeats a path already drawn is hidden. Clicking a block lights up its lines. Dark mode has its own colours. Fixed on the way: the page's `left`/`right` column styles also hit React Flow's corner panels and squashed the mini-map, and block sizes were not kept, so the mini-map stayed empty. Files in `workflow-planner/`: `frontend/src/areas.ts` (new), `layout.ts`, `components/GraphCanvas.tsx`, `types.ts`, `App.tsx`, `styles.css`; `/agents` now also returns each agent's `domain` and `subdomain` (`planner/server.py`). |
| Plain-language goals on a small model (guided design) | **Built 13 Dec, tested with a fake model, checked in a browser with a stand-in model. Not yet run with LM Studio.** On the Mac, Qwen3-8B could not turn a plain goal into a valid workflow in one go: when the goal names fewer than 3 blocks, the JSON step is given all 42 blocks' details (about 9,000 tokens) and has to recall exact names and inputs. Now (`PLANNER_DESIGN_MODE=guided`, the default) the planner asks three small questions (a fourth, the order, was added on 17 Dec; see "Blocks drawn out of order" below): list the steps in plain words; pick a block for each step from the 5 closest real ones, or "none" (the code finds them, and knows everyday words such as "pay" for payment); then connect the steps, where only real input names and real outputs are allowed. The code assembles the file. A step with no real block becomes an **imagined block**: grey, hatched and dashed, labelled "✦ Imagined · not built yet", with its own legend entry, listed in the workflow's `meta.imagined`, and refused by the checker (`imagined_block`) until the agent is built or the step replaced. If every try fails, the last try is drawn as a draft with its problems marked (new `graph.draft` message) instead of an empty canvas. `PLANNER_DESIGN_MODE=single` goes back to the old way. Also fixed the same day, after a real run failed three tries on `refers to node 'user_input', which is not in this workflow`: a value read from a step that does not exist (data from outside the workflow, such as `user_input` or `bank_feed`) now becomes an imagined block that supplies it, or is read from the step meant when the name is a block name or a near-miss; a decision path to a step never written also becomes an imagined block. On 14 Dec a run failed on `'confirm_payment' (payment_gateway_request) does not produce 'output.transaction_ref'`: the gateway's whole reply is `output.data`. Now a near-miss of a real output is read as that output, and a missing one is read from inside the block's reply (`output.data.transaction_ref`), with a warning on the block to check that name before running. Later on 14 Dec this was made general, for any block in any domain and any name (ids, references, totals): each block now marks which output holds its whole reply (`BUNDLE` in `infinity_shared.manifest`; 14 outputs across 14 blocks), instead of the planner keeping a list of names, and a test fails if a new block leaves such an output unmarked. When the run gets the real reply and the name is not there as written, the executor looks for it: the same name written differently (`transactionRef`), the same thing under another id word (`order_id` for `order_ref`), one or more levels further in, or the reply's only id. Each pick is written to that block's log as a warning; when two things could be it, the block stops and lists what was there. This works in both modes. Files: `workflow-planner/planner/matching.py` and `guided.py` (new), `session.py`, `prompts.py`, `config.py`; `shared/infinity_shared/graph/models.py`, `mapping.py` and `validator.py`, `manifest/models.py`, `events/models.py`; `workflow-executor/executor/engine/scheduler.py` and the 7 agent files with bundle outputs; the planner page (`GraphCanvas.tsx`, `App.tsx`, `NodeInspector.tsx`, `usePlanner.ts`, `types.ts`, `styles.css`). |
| Steps waiting for each other, and missing config, in the guided design | **Fixed 16 Dec, tested with a fake model. Not yet re-run with LM Studio.** A run on the goal "End to end financial workflow without fraud detection" failed every try on `process_invoices: 'llm_extract' requires the config option 'fields'` and `these nodes depend on each other in a loop ... fetch_invoices -> process_invoices -> fetch_invoices`. Two holes in the wiring template let the model write both: any step could read any other step, including a later one, and `config` was offered but never required. The retries named the problems and the model repeated them. Now the template lets values run only down the list: a step reads only steps listed before it, and a decision leads only to steps after it (the steps are listed in the plan's order). A block that needs a config option must be given it, in the shape it reads (`fields` as names with descriptions, `labels` as a list of at least 2). Six blocks need one: `llm_extract`, `llm_classify`, `json_transform`, `python_code`, `extract_clinical_fields`, `grade_against_rubric`. A loop that still gets through, by naming a later step inside text or from a server that ignores the template, is cut where it points back up the list, with a `loop_cut` warning, instead of failing the graph. This also applies to the one-go mode. The checker now says what a missing config option is for, and refuses an option shorter than its own stated least (an empty `fields`), which used to pass the check and fail only when the block ran. Files: `workflow-planner/planner/guided.py`, `session.py`, `prompts.py`; `shared/infinity_shared/graph/validator.py`. |
| Values of the wrong type in the guided design | **Fixed 16 Dec, tested with a fake model. Not yet re-run with LM Studio.** A run on a claims goal ("...workflow for xray scanning") failed every try on `process_denials: 'left' wants array but submit_claim.output.elapsed_ms is number`. The wiring template offered every output of an earlier step to every input, whatever its type, and the retry message said only what was wrong, not what would fit. Now each input is offered only the outputs whose type fits it, by the same rule the checker uses (`left` wanting a list is offered `json_body`, which can hold anything, but not `elapsed_ms` or `status`), and a for-each loop is offered only outputs that can hold a list. Outputs of unknown type are still offered. If a wrong type still gets through (for example from a server that ignores the template), the checker's message now ends with up to 5 outputs that would fit, leaving out steps that wait for this one. Files: `workflow-planner/planner/guided.py`; `shared/infinity_shared/graph/validator.py`. Not fixed: the same run picked weak blocks (`detect_transaction_anomalies` for an eligibility check, `reconcile_transactions` for denials), because the healthcare "Claims & Billing" area has no blocks yet. |
| Blocks drawn out of order in the guided design | **Built 17 Dec, tested with a fake model, checked in a browser with a stand-in model. Not yet run with LM Studio.** A flow could look scrambled even when the plan's order was right. A block runs as soon as the values it reads are ready, and the canvas lays blocks out by the same lines, so blocks with no value passing between them (a check given fixed values, for example) ran at once and were drawn in one column. In a claims flow, the provider check and the amount check hung off the first block as dead ends, and the claim was sent without waiting for them. The guided design now has a fourth step, after the steps are connected and checked: the model numbers the blocks in the order they should run (a shared number means side by side). It is given only the rules of the business areas the workflow works in: the areas of its blocks, and any area the goal names ("claims" brings in healthcare claims, even when no claims block exists). It also gets general rules: fetch before working on data, check a value before the block that sends or pays it, approval before what it allows, a summary last. The code then makes the run and the drawing follow that order. A block that reads another stays after it, whatever number it was given. Every other block waits for the blocks numbered before it, by a line named `<a>_then_<b>`. No line is added that would skip a block when a decision takes the other path (the executor skips a block whose upstream was skipped), and none starts at a decision, where it would read as a third path. The blocks are listed in the new order, which the canvas lays out left to right. An answer with no usable numbers keeps the plan's order, and a design that checked out is never lost to ordering. The order lines use the existing `data` line kind, which already makes a block wait, so the workflow format, the executor and the page are unchanged. Removed elsewhere: the planning prompt no longer tells the model to run blocks in parallel whenever they do not need each other's output; the fourth step decides that. Kept: step 1 still lists the steps in the plan's order, and connecting still lets a step read only steps listed before it. That rule stops two steps waiting for each other (the 16 Dec loop); it does not decide the order that runs or is drawn. Not done: the one-go mode (`single`) and "change something" do not run the fourth step. Files: `workflow-planner/planner/guided.py`, `session.py`, `prompts.py`, `catalog.py`. |
| Run history | Kept in memory only. Lost when the executor restarts. |
| Triggers (timers, webhooks), sub-workflows, human approval steps | Not built, on purpose. |

## Honest limits

- **No real-model run is recorded.** Whether an 8B local model can plan good
  workflows here is still unproven.
- **Vendor connectors are shaped web calls**, not full vendor integrations.
  PhonePe and Paytm need a signature computed in an earlier step.
- **Two business areas have guidance but no agents**: `erp/hr` and
  `healthcare/claims`.
- **The prompt lists 90 of the 320 vendor and industry terms.** The model has
  to search for the rest.
- **`python_code` runs inside the server.** From reading the code, an endless
  loop in it would freeze the executor, and the step timeout cannot stop it.
- **The model list promises more than the code does.** In
  `shared/infinity_shared/llm/profiles.py`, `supports_tools` is never read, and
  the `deepseek-r1` note mentions a "next-action fallback" that does not exist.
- **There is no CI and no git in this folder**, so the "manifest is out of
  date" test only helps if someone runs it.
