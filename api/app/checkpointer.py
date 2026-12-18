"""LangGraph Postgres checkpointer helper for durable runs."""

from __future__ import annotations

import os
from contextlib import contextmanager


@contextmanager
def postgres_checkpointer():
    """Yield a PostgresSaver when DATABASE_URL is postgres, else None."""
    url = os.getenv("DATABASE_URL", "")
    if not url.startswith("postgres"):
        yield None
        return
    from langgraph.checkpoint.postgres import PostgresSaver

    # langgraph expects a psycopg-style conn string
    with PostgresSaver.from_conn_string(url) as saver:
        saver.setup()
        yield saver
