# Infinity_n8n · study guide

## What the project does (5 sentences)

1. Infinity_n8n is a home-made version of a workflow tool like n8n that runs on one laptop.
2. You type a goal in plain English ("fetch a web page and summarise it in three bullets"); a **planner** service asks a local language model (Qwen3-8B by default, through Ollama or LM Studio) to design a workflow, which is a graph of steps.
3. The planner never trusts the model: it forces the model's answers into JSON shapes that only allow real names, and it runs a **validator** that sends precise error messages back to the model for up to 3 tries.
4. A separate **executor** service re-checks the workflow file and runs it, scheduling each step as soon as its inputs exist, so independent steps run side by side.
5. The planner and executor never talk to each other: they share one generated catalogue file (the **manifest**, 42 agents) and one code library (`shared/`).

## Who this guide is for

You are learning transformers from the basics and will be interviewed on this project. This project is mostly about **using** a language model safely inside ordinary software (structured output, validation, retries, tool calls, streaming). It trains no model. So the guide explains the software ideas from first principles and links to the shared transformer notes for the model side.

## Reading order

| # | File | One line |
|---|---|---|
| 1 | [01-big-picture.md](01-big-picture.md) | The problem, the system, two flowcharts. |
| 2 | [02-prerequisites.md](02-prerequisites.md) | What to know first, in order. |
| 3 | [03-concepts/01-workflow-graph-and-bindings.md](03-concepts/01-workflow-graph-and-bindings.md) | The workflow file format: nodes, three ways to fill an input. |
| 4 | [03-concepts/02-manifest-and-agent-registry.md](03-concepts/02-manifest-and-agent-registry.md) | One class declaration produces schema, catalogue and form. |
| 5 | [03-concepts/03-validation-as-feedback.md](03-concepts/03-validation-as-feedback.md) | A checker whose messages are written for a model to read. |
| 6 | [03-concepts/04-dependency-scheduling.md](03-concepts/04-dependency-scheduling.md) | Run each step when its inputs are ready; branches and loops. |
| 7 | [03-concepts/05-safe-expression-evaluator.md](03-concepts/05-safe-expression-evaluator.md) | Branch conditions without `eval`. |
| 8 | [03-concepts/06-structured-output-and-model-servers.md](03-concepts/06-structured-output-and-model-servers.md) | Grammar-constrained JSON, Ollama vs LM Studio, thinking models. |
| 9 | [03-concepts/07-guided-design-pipeline.md](03-concepts/07-guided-design-pipeline.md) | Four small model questions instead of one huge one, plus the repair rules. |
| 10 | [03-concepts/08-reasoning-loop-and-streaming.md](03-concepts/08-reasoning-loop-and-streaming.md) | Tools, asking the user, think budgets, sockets. |
| 11 | [03-concepts/09-catalogue-search-and-tool-selection.md](03-concepts/09-catalogue-search-and-tool-selection.md) | How the planner finds the right block among 42 without showing all of them. |
| 12 | [03-concepts/10-connectors-and-vendor-profiles.md](03-concepts/10-connectors-and-vendor-profiles.md) | 27 vendors as table rows, not classes; credentials kept out of the file. |
| 13 | [03-concepts/11-llm-backend-switch-and-thinking-rule.md](03-concepts/11-llm-backend-switch-and-thinking-rule.md) | One variable moves both services between laptop and cloud; when the model thinks. |
| 14 | [04-tech-stack.md](04-tech-stack.md) | Every library, model and service. |
| 15 | [05-code-walkthrough.md](05-code-walkthrough.md) | Reading order, one run followed through the code, failure traces, sequence diagram. |
| 16 | [06-challenges-and-decisions.md](06-challenges-and-decisions.md) | What broke on the real model, and what was decided. |
| 17 | [07-interview-questions.md](07-interview-questions.md) | 50 questions with 3-5 sentence answers and follow-ups. |
| 18 | [08-resources.md](08-resources.md) | 51 checked links, beginner to advanced. |
| 19 | [glossary.md](glossary.md) | Every term, alphabetical. |
| 20 | [skills.md](skills.md) | Résumé bullets, pitches, rebuild checklist. |

## How to use this guide

- **Two evenings:** read 01, 02, then concepts 1-4 (the file format, the catalogue, the checker, the scheduler). Those four are the executor and the shared core; they are what you can explain with the most certainty.
- **Four evenings:** add concepts 5-8 and 11 (the model side: safe conditions, structured output, guided design, the reasoning loop, the backend switch). Run the warm-up in [02 section 11](02-prerequisites.md) first.
- **Before the interview:** read [07](07-interview-questions.md) aloud, then [06](06-challenges-and-decisions.md), which is where the project's real story is. Practise the honest-status answer (Q50) until it comes out without hedging.

## Honest status to remember

- All 545 offline tests pass (I re-ran them on this machine; see [06](06-challenges-and-decisions.md)).
- **No successful end-to-end plan from a real model is recorded.** The README lists five-plus real runs with Qwen3-8B on a Mac; each failed at the JSON step for a different reason, each was fixed, and none of the later fixes were re-run on the real model. Never claim otherwise in an interview.
- The 5 vendor connectors were never called against real vendors.

Shared transformer notes live in [../../learn-foundations/README.md](../../learn-foundations/README.md).
