"""The workflow executor.

Every block a workflow can contain is an agent implemented in ``executor.agents``.
The registry turns those declarations into the manifest the planner reads, and
into the runtime validation applied to any graph submitted here.

The two services never call each other. This one is the source of truth for what
agents exist; the planner reads the generated manifest file.
"""

__version__ = "0.1.0"
