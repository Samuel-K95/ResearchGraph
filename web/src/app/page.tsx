"use client";

import { FormEvent, useCallback, useEffect, useState } from "react";
import {
  Run,
  Health,
  createRun,
  eventsUrl,
  fetchHealth,
  getRun,
  listRuns,
} from "@/lib/api";

type TraceEvent = { node: string; seq: number };

export default function HomePage() {
  const [question, setQuestion] = useState("Compare solar and wind power for a small town");
  const [planner, setPlanner] = useState<"rule" | "ollama">("rule");
  const [health, setHealth] = useState<Health | null>(null);
  const [busy, setBusy] = useState(false);
  const [run, setRun] = useState<Run | null>(null);
  const [trace, setTrace] = useState<TraceEvent[]>([]);
  const [history, setHistory] = useState<Run[]>([]);
  const [error, setError] = useState<string | null>(null);

  const refreshHealth = useCallback(async () => {
    try {
      setHealth(await fetchHealth());
    } catch {
      setHealth(null);
    }
  }, []);

  const refreshHistory = useCallback(async () => {
    try {
      setHistory(await listRuns());
    } catch {
      setHistory([]);
    }
  }, []);

  useEffect(() => {
    refreshHealth();
    refreshHistory();
    const id = setInterval(refreshHealth, 8000);
    return () => clearInterval(id);
  }, [refreshHealth, refreshHistory]);

  async function loadEvents(id: string) {
    setTrace([]);
    const res = await fetch(eventsUrl(id));
    const text = await res.text();
    const events: TraceEvent[] = [];
    for (const line of text.split("\n")) {
      if (!line.startsWith("data:")) continue;
      const payload = JSON.parse(line.slice(5).trim());
      if (payload.node && payload.node !== "done") {
        events.push({ node: payload.node, seq: payload.seq });
      }
    }
    setTrace(events);
  }

  async function onSubmit(e: FormEvent) {
    e.preventDefault();
    setBusy(true);
    setError(null);
    try {
      const created = await createRun(question.trim(), planner);
      setRun(created);
      await loadEvents(created.id);
      await refreshHistory();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Run failed");
    } finally {
      setBusy(false);
    }
  }

  async function openRun(id: string) {
    setBusy(true);
    setError(null);
    try {
      const got = await getRun(id);
      setRun(got);
      setQuestion(got.question);
      await loadEvents(id);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not open run");
    } finally {
      setBusy(false);
    }
  }

  const ollamaStatus = health?.ollama?.status || "unavailable";

  return (
    <main>
      <p className="badge" style={{ marginBottom: "1rem" }}>
        <span className={`dot ${ollamaStatus}`} />
        Ollama: {ollamaStatus}
        {health?.ollama?.model ? ` · ${health.ollama.model}` : ""}
        {" · "}
        DB: {health?.database || "offline"}
      </p>

      <h1 className="brand">ResearchGraph</h1>
      <p className="lede">
        Ask a research question. The agent plans, searches a fixed corpus, verifies claims, and
        surfaces contradictions instead of inventing answers.
      </p>

      <form className="ask shell" onSubmit={onSubmit}>
        <label htmlFor="question">Research question</label>
        <textarea
          id="question"
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          placeholder="Compare solar and wind power for a small town"
        />
        <div className="controls">
          <div className="planner" role="group" aria-label="Planner">
            <button
              type="button"
              className={planner === "rule" ? "active" : ""}
              onClick={() => setPlanner("rule")}
            >
              Rule-based
            </button>
            <button
              type="button"
              className={planner === "ollama" ? "active" : ""}
              onClick={() => setPlanner("ollama")}
            >
              Local LLM
            </button>
          </div>
          <button className="primary" type="submit" disabled={busy || !question.trim()}>
            {busy ? "Running…" : "Run research"}
          </button>
        </div>
        {error ? <p className="muted">{error}</p> : null}
      </form>

      <div className="grid shell">
        <section className="trace">
          <h2 className="panel-title">Live path</h2>
          {trace.length === 0 ? (
            <p className="muted">Node trace appears here after a run.</p>
          ) : (
            <ol>
              {trace.map((ev) => (
                <li key={`${ev.seq}-${ev.node}`}>
                  <span className="seq">{ev.seq}</span>
                  <strong>{ev.node}</strong>
                </li>
              ))}
            </ol>
          )}
        </section>

        <section className="report">
          <h2 className="panel-title">
            Report
            {run?.status ? <span className="status-pill">{run.status}</span> : null}
          </h2>
          {!run?.report ? (
            <p className="muted">Findings, evidence, and unresolved questions land here.</p>
          ) : (
            <>
              <h3 className="muted">Findings</h3>
              <ul>
                {(run.report.findings || []).map((f) => (
                  <li key={f}>{f}</li>
                ))}
              </ul>
              <h3 className="muted">Unresolved</h3>
              <ul>
                {(run.report.unresolved || []).length === 0 ? (
                  <li className="muted">None</li>
                ) : (
                  (run.report.unresolved || []).map((u) => <li key={u}>{u}</li>)
                )}
              </ul>
            </>
          )}
        </section>
      </div>

      <section className="history shell">
        <h2 className="panel-title">History</h2>
        {history.length === 0 ? (
          <p className="muted">Past runs are stored in Postgres and listed here.</p>
        ) : (
          <ul>
            {history.map((h) => (
              <li key={h.id}>
                <button type="button" onClick={() => openRun(h.id)}>
                  {h.question}
                </button>
                <span className="status-pill">{h.status}</span>
              </li>
            ))}
          </ul>
        )}
      </section>
    </main>
  );
}
