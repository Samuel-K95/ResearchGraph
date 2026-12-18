# ResearchGraph architecture (agentic design)

This document is the interview-facing map of how the agent system is designed: **roles**, **shared state**, **stopping conditions**, and **failure policy**.

## When multi-agent adds value

Not every question needs agents. **Triage** answers greetings and definitions directly (`mode=simple`).

Research questions use specialized roles that share one state object:

| Role | Owns | Tools / actions |
|------|------|-----------------|
| **Orchestrator** | Routing, budgets, handoffs | triage, planner, decide, retry, replan, unresolved, synthesize |
| **Researcher** | Gathering evidence | `search`, `web_search`, `fetch_page` |
| **Critic** | Quality flags on retrieval | `critic` |
| **Verifier** | Consistency / corroboration | `verify`, `corroborate` |

Multiple agents are used when gathering, critique, and verification are **different jobs** on the same evidence. A single free-form LLM essay would hide failures; typed tools + roles make failures inspectable.

## Control flow

```mermaid
flowchart TD
  START --> triage
  triage -->|simple_or_clarify| synthesize
  triage -->|research| planner
  planner -->|tasks| executor
  planner -->|no_tasks| synthesize
  executor --> decide
  decide -->|advance| advance
  decide -->|retry| retry
  decide -->|replan| replan
  decide -->|unresolved| unresolved
  decide -->|synthesize| synthesize
  retry --> executor
  replan --> executor
  advance -->|more| executor
  advance -->|done| synthesize
  unresolved -->|more| executor
  unresolved -->|done| synthesize
  synthesize --> END
```

## Shared state

All roles read/write a single LangGraph state (key fields):

- `question` — user ask
- `tasks` / `current` — planned work queue and pointer
- `evidence` — append-only findings (corpus / web / page) with `corroborated`
- `unresolved` — conflicts or hard failures left open
- `results` — raw tool outputs by task id
- `retries` / `steps` — budgets in use
- `last_status` / `next` — handoff signals for the orchestrator
- `mode` / `intent` — simple vs research

Reports also expose `agents`, `policies`, and `shared_state` snapshots for the UI and demos.

## Hard policies (stopping & safety)

| Policy | Value / behavior |
|--------|------------------|
| Step budget | `MAX_STEPS = 28` → force synthesize |
| Retry budget | `MAX_RETRIES = 2` per task on `error` |
| Fetch cap | `MAX_FETCH_PER_TOPIC = 2` pages queued after web hits |
| `ok` results | **Always advance** (LLM decide cannot discard them) |
| Empty optional tools | `web_search` / `fetch_page` / `critic` / `corroborate` / `verify` **advance** |
| Empty open-domain search | Advance (no corpus) instead of fake unresolved |
| LLM decide sanitize | No retry unless `error`; no replan except corpus `search`; never unresolved on `ok` |

These policies prevent loops, duplicate wasted retries, and timeout-style blowups.

## Failure demo

Scripted path: inject a transient tool error → orchestrator **retry** → tool succeeds → evidence recovered.

```bash
python demos/failure_recover.py
```

Or via pytest: `tests/test_failure_recover_demo.py`.

## Product surface

- FastAPI persists runs + SSE node events (payload includes `role`)
- Next.js timeline labels Orchestrator / Researcher / Critic / Verifier
- Markdown research answers with established vs unconfirmed claims
