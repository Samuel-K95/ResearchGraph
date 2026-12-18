"""Health endpoint."""

from __future__ import annotations

from fastapi import APIRouter

from api.app.db import check_database
from api.app.ollama_client import probe_ollama
from api.app.schemas import HealthOut

router = APIRouter(tags=["health"])


@router.get("/api/health", response_model=HealthOut)
def health() -> HealthOut:
    db_ok = check_database()
    ollama = probe_ollama()
    return HealthOut(
        api="ok",
        database="ok" if db_ok else "error",
        postgres="ok" if db_ok else "error",
        ollama=ollama,
    )
