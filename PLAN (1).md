# Plan: langgraph-research-agent (ResearchGraph)

## How to use these files
1. Read `CONTEXT.md` fully first. It defines the architecture, state, tools, graph, tests and design decisions.
2. Follow the steps below in order. This is a from-scratch build.
3. After every step: run `pytest`, then commit with an honest message and the real date. Never backdate commits.

## Goal
A reliable autonomous research agent in Python and LangGraph that demonstrates agentic design: planning, typed tools, shared state, retries, replanning, bounded termination, checkpoint recovery, and a measured comparison against a fixed workflow. No paid APIs, no GPU.

## Steps

### 1. Project setup
- Create the repo layout from `CONTEXT.md` section 3, a virtual environment, `requirements.txt` (langgraph, pytest), `.gitignore`, and an MIT `LICENSE`.
- Commit.

### 2. Corpus and tools
- Implement `corpus.py` and `tools.py` exactly as specified in `CONTEXT.md` sections 4 and 5.
- Add unit tests for each tool: ok, empty, and the wind contradiction vs solar consistency.
- Commit.

### 3. State and graph
- Implement `AgentState`, the nodes, the routers and `build_graph()` as specified in `CONTEXT.md` sections 6 and 7.
- Add `run_demo.py` that prints the streamed node path and the final report.
- Run it on "Compare solar and wind power for a small town" and check the report flags the wind contradiction.
- Commit.

### 4. Tests
- Implement the 10 test cases in `CONTEXT.md` section 9, including the flaky-tool helper.
- Commit.

### 5. Fixed workflow baseline
- Implement `fixed_workflow.py` (section 8). The agent-vs-baseline test from step 4 depends on it.
- Commit.

### 6. CI and CLI
- Add a GitHub Actions workflow that runs pytest on push.
- Add `main.py` with argparse: a question argument, `--trace` to print the node path from `app.stream()`, and `--json` to print the final report.
- Commit.

### 7. Persistent checkpoints
- Add an option to use `SqliteSaver` (`langgraph-checkpoint-sqlite`) so a run can resume after a process restart.
- Add a test that interrupts a run, rebuilds the app from the same sqlite file, and resumes to the same report.
- Commit.

### 8. Evaluation harness
- Implement `eval/run_eval.py` as specified in `CONTEXT.md` section 10.
- Commit the script and `eval/results.json`.

### 9. Replanning extension
- When a search task stays empty after aliases, fall back to `retrieve_doc` on candidate IDs, then record the task as unresolved.
- Add tests for the new path and re-run the evaluation.
- Commit.

### 10. Supervisor experiment (optional, only if justified)
- Try planner, researcher and verifier agents with a supervisor router.
- Evaluate it against the single-agent graph with the same harness.
- If it adds no measurable benefit, keep the single agent and document that in the README. Commit either result.

### 11. Optional local LLM planner
- Add a flag that swaps the rule-based planner for a local model (Ollama). The rule-based planner stays the default and the fallback when the model output fails schema validation.
- Do not break determinism of the default tests.

### 12. README
- What it is, a mermaid architecture diagram of nodes and conditional edges, the state schema, how to run, how to test, the evaluation results table from step 8, the agent vs fixed workflow comparison, known limitations, and the design decisions from `CONTEXT.md` section 11.

### 13. Final check
- Run pytest and the evaluation harness fresh.
- Make sure every README claim matches the repo.
- Tag `v0.1.0`.

## Today's target
Steps 1–8 and 12–13. That is enough to apply with. Steps 9–11 are optional.

## After it is built
1. Push to GitHub, make it public, and pin it (profile, "Customize your pins").
2. Resume, Projects section, dated 12/2026:
   "Research Agent (LangGraph): planner, executor and verifier graph with 2+ typed tools, bounded retries, replanning, checkpoint recovery, and a fault-injection eval. [fill in the measured result vs a fixed workflow]"
   Add "LangGraph, agentic workflows" to the AI & LLM skills line.
3. VentureScope bullet: "LLM tool-calling workflow for learning-path generation (LangGraph)".
4. Cover letter: send Claude the finished repo link and the eval numbers to rewrite the agent paragraph around them.
