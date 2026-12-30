"""Business-domain agents.

Deliberately empty. Core plumbing, LLM and web agents make the machine work;
these are what make it useful for a particular business. Adding one is a single
file with an ``@agent`` decorator, followed by ``python -m executor
export-manifest`` so the planner learns it exists.
"""
