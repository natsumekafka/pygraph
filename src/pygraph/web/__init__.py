"""PyGraph interactive web demo server (FastAPI + Cytoscape.js)."""

from __future__ import annotations

from pygraph.web.server import create_app

__all__ = ["create_app"]
