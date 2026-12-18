"""Research run endpoints."""

from __future__ import annotations

import asyncio
import json

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from sqlalchemy import select
from sqlalchemy.orm import Session

from api.app.db import get_db
from api.app.models import ResearchRun, RunEvent
from api.app.schemas import RunCreate, RunOut
from api.app.services.runner import execute_run

router = APIRouter(tags=["runs"])


@router.post("/api/runs", response_model=RunOut, status_code=201)
def create_run(body: RunCreate, db: Session = Depends(get_db)) -> ResearchRun:
    run = ResearchRun(question=body.question, planner=body.planner, status="running")
    db.add(run)
    db.commit()
    db.refresh(run)
    return execute_run(db, run)


@router.get("/api/runs", response_model=list[RunOut])
def list_runs(db: Session = Depends(get_db)) -> list[ResearchRun]:
    rows = db.scalars(select(ResearchRun).order_by(ResearchRun.created_at.desc()).limit(50)).all()
    return list(rows)


@router.get("/api/runs/{run_id}", response_model=RunOut)
def get_run(run_id: str, db: Session = Depends(get_db)) -> ResearchRun:
    run = db.get(ResearchRun, run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="run not found")
    return run


@router.get("/api/runs/{run_id}/events")
async def stream_events(run_id: str, db: Session = Depends(get_db)):
    run = db.get(ResearchRun, run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="run not found")

    events = db.scalars(
        select(RunEvent).where(RunEvent.run_id == run_id).order_by(RunEvent.seq.asc())
    ).all()

    async def gen():
        for ev in events:
            payload = {"node": ev.node, "seq": ev.seq, "payload": ev.payload}
            yield f"data: {json.dumps(payload)}\n\n"
            await asyncio.sleep(0)
        yield f"data: {json.dumps({'node': 'done', 'seq': -1})}\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream")
