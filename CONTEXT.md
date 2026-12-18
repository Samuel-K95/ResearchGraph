# CONTEXT: langgraph-research-agent (ResearchGraph)

Read this file fully before writing any code. It is the source of truth for architecture and design decisions. `PLAN.md` says what to do and in what order; this file says what to build and why.

## 1. Purpose
An autonomous research agent built with Python and LangGraph. It receives a research question, decomposes it into tasks, runs deterministic tools, tracks state, handles failures, and returns a structured report with findings, evidence and unresolved questions.

It is a portfolio project for an AI/ML Engineer application. It must show, with working code and measured results:
- stateful graph design (nodes, edges, conditional edges, shared state)
- typed tool interfaces with explicit status results
- retries, replanning and guaranteed termination
- checkpoint-based recovery
- an honest comparison between the agent and a simpler fixed workflow

Constraints: Python 3.11+, LangGraph, no paid APIs, no GPU, deterministic by default.

## 2. Core principles (apply to every decision)
1. Use the simplest design that solves the problem. Start with one agent. Only split into multiple agents if a measured benefit justifies it, and document the result either way.
2. Control flow is chosen at runtime from state and tool results, not hard-coded sequences.
3. Tools are deterministic plain Python functions. Every tool returns a structured result with `status` in `ok | empty | error`. Validate outputs, not just exceptions.
4. A crashing tool is a failed step, not a crashed run. Catch exceptions in the executor and convert them to `status: error`.
5. Every loop has a bound: max retries per task, max alias attempts, max total steps. The run must always end.
6. Failures are never hidden. Anything that failed or conflicted goes into `unresolved` in the final report.
7. No invented numbers. README and resume claims must come from measured runs or from the code.

## 3. Repository layout
```
langgraph-research-agent/
  research_agent/
    __init__.py
    corpus.py          # small fixed document corpus + alias map
    tools.py           # search_docs, retrieve_doc, verify_claims, default_tools()
    graph.py           # AgentState, nodes, routers, build_graph()
    fixed_workflow.py  # baseline pipeline with no retries or replanning
  tests/
    test_agent.py
  eval/
    run_eval.py        # fault-injection comparison, writes results.json
  main.py              # CLI
  run_demo.py          # prints streamed node path and final report
  README.md
  requirements.txt
  LICENSE
  .github/workflows/ci.yml
```

## 4. Corpus design (`corpus.py`)
A fixed list of 6 documents so every run is reproducible. Each `Doc` is a `TypedDict` with: `id`, `topic`, `title`, `text`, `metric`, `value` (float), `source`.

Topics: `solar` and `wind`, three documents each.
- solar: `d1` capacity_factor 20.0, `d2` cost_usd_per_watt 1.1, `d3` capacity_factor 21.0 (different source). These agree (4.8% spread).
- wind: `d4` capacity_factor 35.0, `d5` cost_usd_per_watt 1.5, `d6` capacity_factor 24.0 (different source). These conflict (31% spread). This contradiction is deliberate and must be surfaced by the agent.

Document text for solar should contain the word "photovoltaic" and wind text the word "turbine", so the alias fallback works.

`ALIASES: dict[str, list[str]]` maps a topic to alternative search queries: `solar -> ["photovoltaic"]`, `wind -> ["turbine"]`, `geothermal -> ["ground heat"]`. Geothermal and "ground heat" match nothing, which gives a deliberate unknown-topic test case.

## 5. Tools (`tools.py`)
Result types are `TypedDict`s with `status: Literal["ok","empty","error"]`.

- `search_docs(query: str) -> {"status", "results": list[Doc]}`: case-insensitive substring match on document text or topic. `empty` if no hits.
- `retrieve_doc(doc_id: str) -> {"status", "doc": Doc | None}`: lookup by id. `empty` if not found.
- `verify_claims(topic: str, tolerance_pct: float = 20.0) -> {"status", "verdict", "details"}`: group docs of the topic by metric; for metrics with 2+ documents, compute spread as `(max - min) / max * 100`. If spread exceeds the tolerance, add a detail string like `wind capacity_factor: [24.0, 35.0] from ['d4','d6']`. Verdict is `contradiction` if any details, else `consistent`. If no metric has 2+ documents, return `status: empty, verdict: insufficient`.
- `default_tools()` returns the registry `{"search": search_docs, "retrieve": retrieve_doc, "verify": verify_claims}`.

The graph receives the registry as a parameter, so tests can inject failing or flaky tools without monkeypatching.

## 6. State (`graph.py`)
```python
class Task(TypedDict):
    id: int
    type: str          # "search" | "verify"
    topic: str
    query: str         # current query, may be replaced by replan
    tried: list[str]   # queries already attempted for this task

class AgentState(TypedDict):
    question: str
    tasks: list[Task]
    current: int                              # index of the active task
    results: dict                             # task id -> raw tool result
    evidence: Annotated[list, operator.add]   # appended, never replaced
    history: Annotated[list, operator.add]    # execution trace
    unresolved: Annotated[list, operator.add]
    retries: int                              # retries for the current task
    steps: int                                # total tool calls
    last_status: str                          # status of last tool call
    status: str                               # running | complete | partial | step_limit
    report: dict
```
Design the state first; it is the contract between all nodes. Nodes return only the keys that changed. Fields with `operator.add` reducers append. `results` has no reducer, so nodes must return a merged copy (`{**state["results"], id: res}`).

Constants: `MAX_RETRIES = 2`, `MAX_STEPS = 20`, `KNOWN_TOPICS = ["solar", "wind", "hydro", "geothermal"]`. Routers read `MAX_STEPS` from the module global at call time so tests can monkeypatch it.

## 7. Graph (`graph.py`)
```
START -> planner -> [route_after_plan] -> executor | synthesize
executor -> [route_after_exec] -> advance | retry | replan | unresolved | synthesize
retry -> executor
replan -> executor
advance -> [route_after_advance] -> executor | synthesize
unresolved -> [route_after_advance] -> executor | synthesize
synthesize -> END
```

### Nodes
- planner: rule-based decomposition. Find known topics in the lowercased question. For each topic create a `search` task, then for each topic a `verify` task. Initialise `current=0, retries=0, steps=0, results={}, status="running"`. If no topics are found, add an unresolved note "No recognisable research topic in the question" and create no tasks.
- executor: take `tasks[current]`, call `tools[task.type](task.query)` inside try/except, store the result, set `last_status`, increment `steps`, append a history line.
- advance: for a search task, append evidence entries (`doc, topic, metric, value, source`) from the results. For a verify task with verdict `contradiction`, add `Conflicting evidence: ...` to `unresolved`. Then `current += 1`, `retries = 0`.
- retry: `retries += 1`.
- replan: replace the current task's query with the first alias not yet in `tried`, append it to `tried`, reset `retries`. Return a new `tasks` list (do not mutate in place).
- unresolved (node name `unresolved`, function `mark_unresolved`): add `Task N (type topic) failed: <status>` to `unresolved`, `current += 1`, `retries = 0`.
- synthesize: build the report. Status is `step_limit` if steps reached the limit with tasks remaining, `partial` if `unresolved` is non-empty, else `complete`. Report keys: `question, findings, evidence, unresolved, status`. Findings are a sorted, de-duplicated list of strings like `wind capacity_factor = 24.0 (Town Survey 2021, d6)`.

### Routers
`route_after_exec`:
1. if `steps >= MAX_STEPS` -> `synthesize`
2. if status `ok` -> `advance`
3. if status `error` -> `retry` while `retries < MAX_RETRIES`, else `unresolved`
4. if status `empty` -> `replan` if the task is a search task with an untried alias, else `unresolved`

`route_after_advance`: `synthesize` if `current >= len(tasks)` or `steps >= MAX_STEPS`, else `executor`.

`route_after_plan`: `executor` if there are tasks, else `synthesize`.

`build_graph(tools=None, checkpointer=None, interrupt_after=None)` wires and compiles the graph. Also keep the LangGraph recursion limit as a backstop.

## 8. Fixed workflow baseline (`fixed_workflow.py`)
`run_fixed(question, tools=None)` does the same job with no routing: find topics, call `search` once per topic, collect findings. On an exception or non-ok status, record the topic in `failed_topics` and move on. No retries, no replanning, no verification step. Returns `{"findings", "failed_topics"}`. This is the comparison baseline for the evaluation.

## 9. Tests (`tests/test_agent.py`)
Use pytest with a `flaky(fail_first, error=True)` helper that wraps the real `search_docs` and fails (raises or returns `empty`) for its first N calls.

Required cases:
1. success path collects all evidence `d1..d6` and uses exactly 4 steps
2. wind contradiction is reported in `unresolved`; solar (20 vs 21) is not
3. transient error is retried and no evidence is lost
4. persistent error gives up, continues, ends `partial`, and stays within `MAX_STEPS`
5. empty first result triggers a replan using an alias and still finds evidence
6. unknown topic (`geothermal`) ends `partial` after aliases are exhausted
7. unclear input ("hello there") terminates with zero steps and an unresolved note
8. step limit (monkeypatch `MAX_STEPS = 2`) ends with status `step_limit`
9. checkpoint test: compile with `MemorySaver` and `interrupt_after=["advance"]`, resume with `invoke(None, config)` until no `next`, and assert the report equals an uninterrupted run
10. agent vs fixed workflow with a one-time search failure: the fixed workflow loses `solar`, the agent recovers it

## 10. Evaluation (`eval/run_eval.py`)
Run both the agent and the fixed workflow across a fault grid: no fault, one transient error, persistent error, empty first result, contradictory evidence, unknown topic. Per scenario record: topics recovered, whether the contradiction was flagged, steps used, and whether the run terminated. Print a markdown table and write `eval/results.json`. Use only measured numbers.

## 11. Design decisions to document in the README
- Why a state machine instead of a free-running LLM loop: reproducibility, testability, bounded cost.
- Why one agent: roles are not yet divergent. The supervisor experiment, if run, must be justified by the evaluation.
- Why tools return a status instead of only raising: lets the router tell failure from "nothing found" and choose retry vs replan.
- Why bounded retries and a step cap: guarantees termination.
- Why contradictions are reported, not resolved: the agent should expose uncertainty, not pick a winner.
- Rule-based planner is a known limitation (brittle with unseen phrasing). An optional local-LLM planner may be added behind a flag with schema validation and the rule-based planner as fallback.

## 12. Do not
- Do not use paid APIs or require a GPU.
- Do not backdate commits or fabricate history. Commit as you build with the real date.
- Do not claim multi-agent, LLM planning or any feature the repo does not implement.
- Do not add features without a test.
