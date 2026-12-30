"""ASGI entry point.

    uvicorn planner.main:app --reload --port 8001
"""

from planner.server import create_app

app = create_app()
