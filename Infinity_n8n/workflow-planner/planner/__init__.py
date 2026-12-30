"""The workflow planner.

A reasoning backend. Someone states a goal; a local model thinks out loud over a
socket, researches, asks clarifying questions when it needs to, and finally emits
a workflow graph the executor can run.

It never calls the executor. It reads the manifest the executor generates, plans
against it, and validates its own output before letting anyone see it.
"""

__version__ = "0.1.0"
