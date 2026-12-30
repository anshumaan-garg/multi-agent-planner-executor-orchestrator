# Screenshots

Taken in headless Edge (1440 x 900) on Windows. The project has two web pages, and they were run differently:

## Executor page (`executor-*.png`): real, no model needed

Started with `python -m uvicorn executor.api:app --port <port>` and its built page. Everything shown ran for
real on this computer: the blocks used (`fx_convert`, `set_value`, `delay`, a decision block) do not call any
model or the internet. The "qwen3:8b" in the top-right corner is only the executor's configured default model
name; no model server was running and none was contacted. The workflows are the project's own
`workflow-executor/examples/` files.

| File | What it shows |
|---|---|
| `executor-1-agents.png` | The Agents tab: the 42 blocks, with a filter |
| `executor-2-agent-run.png` | One block tried on its own: `fx_convert` with 100 EUR, rate 1.08 gave "108.00 USD", with what it reported and the output it declares |
| `executor-3-runs-empty.png` | The Runs tab before anything is pasted |
| `executor-4-run-parallel-running.png` | `examples/parallel.json` pasted and run, while it runs |
| `executor-5-run-parallel-done.png` | The same run done: both 1-second branches ran side by side (the run took 1.0 s in total) |
| `executor-6-run-node-inspected.png` | A block clicked: what its inputs evaluated to, its output and how long it took |
| `executor-7-run-branch-done.png` | `examples/branch.json`: a decision block took one path and skipped the other ("Was empty", greyed) |
| `executor-8-validate-refused.png` | `examples/invalid_unknown_agent.json` checked with "validate": refused, with a hint ("did you mean 'http_request'?") |

## Planner page (`planner-*.png`): stand-in model, canned answers

The planner needs a model server (Ollama or LM Studio). None was used. The planner server was started from a
small launcher script (outside the project; project code unchanged) that gives the project's own planning code
the same scripted model its tests use. **Everything the "model" said is canned**: the plan text, the list of
steps, the block choices, the wiring and the run order are fixed answers taken from the project's tests
(`workflow-planner/tests/test_guided.py`), and the "thinking" text was written for this preview. The page,
the shortlist of real blocks, the checker, the layout, the colours and the "imagined block" handling are the
project's real code, but the screens say nothing about how a real model plans. Web search was turned off.
(The launcher also had to allow this page's address in the socket's origin list, because it ran on another port
than the default 8001.)

| File | What it shows |
|---|---|
| `planner-1-start.png` | The start screen: goal box, "let it search the web" switch, three example goals |
| `planner-2-goal-typed.png` | A goal typed in ("Convert an invoice to dollars, categorise it, and tell finance") |
| `planner-3-workflow.png` | The finished plan: the thinking and the four design steps on the left; on the canvas 3 numbered blocks coloured by area, and the third one drawn hatched and dashed as an "imagined block" (no real block exists for "tell finance"), with the warning that the workflow cannot run until it is built or replaced |
| `planner-4-imagined-block-inspected.png` | The imagined block clicked: its explanation, its id and where its input comes from |
| `planner-5-json.png` | The "json" view of the same workflow, the file that is downloaded and pasted into the executor |

Not shown: a plan from a real model, the clarifying-questions dialog, the web-search feed, "change something"
(revise), and a planner workflow opened in the executor (the two pages do not talk to each other).
