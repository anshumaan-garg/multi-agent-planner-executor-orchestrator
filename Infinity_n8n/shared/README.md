# infinity-shared

The agreement between the planner and the executor: the workflow file format,
the checker, the agent catalogue format, and the code that talks to local AI
models and web search.

**In one sentence:**

> Both services import this one Python package, so they can never disagree
> about what a workflow file looks like or what a reference inside it means.

---

## Why it exists

Think of it as the **rulebook** two teams play by. The planner writes workflow
files and the executor runs them. They never call each other. They only share
this rulebook, as a code library you install (`pip install -e ../shared`), not
as a web service.

It is kept as one package for two reasons:

1. **The workflow format is new and still changing.** One definition is easier
   to keep right while it moves.
2. **The reference reader must be identical on both sides.** The planner
   decides whether `{{ n1.output.text }}` is valid. The executor decides what it
   evaluates to. If those two copies drifted apart, the planner would approve
   workflows that crash halfway through a run.

## What is inside

| Module | What it is | Planner uses it to | Executor uses it to |
|---|---|---|---|
| `graph.models` | The workflow file format: nodes, edges, loops, branches | build and send a workflow | read and run one |
| `graph.mapping` | Reads references and `{{ }}` templates | find what a step depends on, to check it | work out the actual value |
| `graph.validator` | The checker | check its own output before showing it | check every workflow it is given |
| `graph.expressions` | Safe reader for branch and loop conditions (no `eval`) | check conditions | evaluate conditions |
| `manifest` | The agent catalogue format, plus search over it | know which agents exist | write the catalogue from its own code |
| `run.models` | The state of a run: each step's status, output, logs, timings | (not used) | report progress to its page |
| `events.models` | The socket messages | its socket protocol | (not used) |
| `llm` | Adapters for Ollama and LM Studio | stream thinking, call tools, cancel mid-answer | plain answers for the AI agents |
| `search` | Web search: Tavily, Brave, Serper, Google, SearXNG, DuckDuckGo | its `web_search` tool | its `web_search` agent |

## Bindings: how a step gets its input

| Shape | Example | Meaning |
|---|---|---|
| Reference | `{"from": "n1", "path": "output.text"}` | Use what step `n1` gave back. |
| Fixed value | `{"value": {"any": "constant"}}` | Use exactly this. Needed for lists and objects. |
| Template | `"Summarize this: {{ n1.output.text }}"` | A string with values filled in. A string with no `{{ }}` is just a fixed string. |

A bare number or true/false is a fixed value too.

The checker reads **inside** templates as well. So a typo in
`{{ n1.ouput.text }}` is an error when the workflow is checked, not a blank
prompt discovered an hour into a run.

A path starts with one of three words: `output` (what a step gave back), or,
inside a `foreach` loop, `item` (the current item) and `index` (its position).
Step ids may not contain a dot, so `{{ n1.output.text }}` can only be read one
way.

**A value under another name.** Inside a reply nobody saw before the run (a
payment gateway's answer, an ERP record), the plan's name is a guess. When the
real reply does not have it as written, `get_path` looks for it with
`find_key`, and only takes a pick it can be sure of, in this order:

1. the same name written differently: `transactionRef` for `transaction_ref`;
2. for an id (a name ending in id, ref, reference, number, no, num,
   identifier or uuid): the same thing under another id word (`order_id` for
   `order_ref`), or a key named after the thing (`"customer": "cus_1"`, or
   `"customer": {"id": "cus_1"}` for `customer_id`);
3. the name further inside, up to 3 levels;
4. for an id: the reply's only id.

If two things could be it, nothing is picked and the step stops, listing what
was there. Each pick is described in `notes`, which the executor writes to the
step's log as a warning. The planner uses the same name rules
(`matching_name`) on a block's listed outputs, so both sides agree.

**Bundle outputs.** An output that holds a whole reply or record whose fields
the block does not list is marked where the block is written:
`Field(None, json_schema_extra=BUNDLE)`, or `bundle_from("value")` for one that
passes on an input unchanged (`set_value`). The mark reaches the manifest as
`"x-bundle": true`; `AgentSpec.bundles()` lists them. The planner reads a value
a block does not list from inside its bundle.

## Coping with different local models

Models show their "thinking" in different ways. Some send it in a separate
`reasoning_content` field. Some wrap it in `<think>` tags inside the normal
text. Some do not think at all.

`llm/profiles.py` maps a **model name** to how it behaves. Names are cleaned up
first, so `qwen3:8b`, `Qwen/Qwen3-14B` and `lmstudio-community/Qwen3-8B-GGUF`
all land on the same `qwen3` profile (checked). Adding a model is one line in
`PROFILES`. An unknown model falls back to `auto`, which watches for both styles.

Two details that matter:

- **The tag reader always runs for tag-style models**, even when thinking was
  not asked for. Those models send `<think>` anyway, and without the reader the
  tags would end up in the answer.
- **Tags can arrive split in pieces** (`"<thi"` then `"nk>"`). The reader holds
  back at most one tag-length minus one character, so no thinking leaks into
  the answer and the thinking panel keeps streaming.

Known gap: each profile has a `supports_tools` flag, but nothing reads it. The
`deepseek-r1` note mentions a "next-action fallback" that does not exist in the
code.

## Search settings

Search reads its settings from **real environment variables only**:
`SEARCH_PROVIDER` (default `duckduckgo`, no key needed),
`SEARCH_TAVILY_API_KEY`, `SEARCH_BRAVE_API_KEY`, `SEARCH_SERPER_API_KEY`,
`SEARCH_GOOGLE_API_KEY` with `SEARCH_GOOGLE_CX`, and `SEARCH_SEARXNG_URL`.
Putting them only in a `.env` file does not work (checked).

DuckDuckGo needs no key, but it does need the `ddgs` Python package. That is
listed in [../requirements.txt](../requirements.txt), but it is **not** in the
current `.venv` (checked 13 Dec 2026), so the default search doesn't work there
until `ddgs` is installed.

## Commands

Run from this folder. If the package is not installed, first set
`PYTHONPATH` to this folder (see the top-level README).

```bash
pip install -e ".[dev]"                     # needs internet once

python -m pytest -q                         # 165 passed, no model server needed
python -m infinity_shared.export            # rewrite contracts/*.schema.json
python -m infinity_shared.export --check    # fail if they are out of date (they are up to date)
```

`contracts/workflow.schema.json`, `run.schema.json` and `events.schema.json`
are generated from the Python models and kept in the folder, so anyone can read
the format without running Python. Rewrite them whenever a model here changes.
The two web pages do **not** generate their types from these files; their
`src/types.ts` files are hand-written copies, and nothing checks that they
still match.

## Memory presets

`llm/profiles.RAM_PRESETS` holds suggested settings for 16GB, 24GB and 32GB
Apple Silicon laptops (model names, context size, how many AI calls at once).
On those machines the model shares one pool of memory with everything else, and
a longer context uses more memory. These presets are reference values only: no
code reads them.
