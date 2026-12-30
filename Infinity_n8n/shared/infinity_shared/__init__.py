"""Shared contracts for the Infinity_n8n planner and executor.

This package is the single source of truth for anything both services must agree
on: the workflow graph model, the ref/template binding grammar, the agent
manifest, run state, and the local-LLM provider adapter.

Nothing here talks to the other service. It is a code dependency, not a network
one -- the planner and executor never call each other at runtime.
"""

__version__ = "0.1.0"
