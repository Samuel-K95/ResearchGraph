"use client";

import { FormEvent, useCallback, useEffect, useMemo, useState } from "react";
import ReactMarkdown from "react-markdown";
import {
  Run,
  Health,
  createRun,
  eventsUrl,
  fetchHealth,
  getRun,
  listRuns,
} from "@/lib/api";
import {
  DEMO_QUESTIONS,
  comparisonRows,
  groupEvidence,
  metricLabel,
  nodeLabel,
  roleFromEvent,
  roleLabel,
  statusPlain,
} from "@/lib/report";

type TraceEvent = { node: string; seq: number; role?: string };

export default function HomePage() {
  const [question, setQuestion] = useState<string>(DEMO_QUESTIONS[0].q);
  const [planner, setPlanner] = useState<"rule" | "ollama">("rule");
  const [health, setHealth] = useState<Health | null>(null);
  const [busy, setBusy] = useState(false);
  const [busyHint, setBusyHint] = useState("");
  const [run, setRun] = useState<Run | null>(null);
  const [trace, setTrace] = useState<TraceEvent[]>([]);
  const [history, setHistory] = useState<Run[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [showPath, setShowPath] = useState(false);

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
        events.push({
          node: payload.node,
          seq: payload.seq,
          role: roleFromEvent(payload.node, payload.payload || payload),
        });
      }
    }
    setTrace(events);
  }

  async function onSubmit(e: FormEvent) {
    e.preventDefault();
    setBusy(true);
    setError(null);
    setRun(null);
    setTrace([]);
    setShowPath(false);
    setBusyHint(
      planner === "ollama"
        ? "Local LLM may take 30–90s on first load (CPU). Hang tight…"
        : "Searching corpus, verifying claims…"
    );
    try {
      const created = await createRun(question.trim(), planner);
      setRun(created);
      await loadEvents(created.id);
      await refreshHistory();
      setShowPath(true);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Run failed");
    } finally {
      setBusy(false);
      setBusyHint("");
    }
  }

  async function openRun(id: string) {
    setBusy(true);
    setError(null);
    setBusyHint("Loading saved run…");
    try {
      const got = await getRun(id);
      setRun(got);
      setQuestion(got.question);
      setPlanner(got.planner === "ollama" ? "ollama" : "rule");
      await loadEvents(id);
      setShowPath(true);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not open run");
    } finally {
      setBusy(false);
      setBusyHint("");
    }
  }

  const ollamaStatus = health?.ollama?.status || "unavailable";
  const report = run?.report;
  const verdict = statusPlain(report?.status || run?.status);
  const evidenceGroups = useMemo(() => groupEvidence(report?.evidence || []), [report]);
  const rows = useMemo(() => comparisonRows(report?.evidence || []), [report]);
  const unresolved = report?.unresolved || run?.unresolved || [];

  return (
    <main>
      <header className="topbar">
        <p className="badge">
          <span className={`dot ${ollamaStatus}`} />
          Local LLM: {ollamaStatus}
          {health?.ollama?.model ? ` (${health.ollama.model})` : ""}
          <span className="sep">·</span>
          Database: {health?.database === "ok" ? "connected" : "offline"}
        </p>
        {health?.database !== "ok" ? (
          <p className="error stack-hint">
            API/database look offline. From the project folder run: docker compose up --build
          </p>
        ) : null}
      </header>

      <h1 className="brand">ResearchGraph</h1>
      <p className="lede">
        Simple questions are answered directly. Research questions use corpus grounding when relevant,
        web enrichment, and critic/verifier checks — conflicts stay visible instead of invented answers.
      </p>

      <form className="ask shell" onSubmit={onSubmit}>
        <label htmlFor="question">Your research question</label>
        <textarea
          id="question"
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          placeholder="Compare solar and wind power for a small town"
          disabled={busy}
        />

        <div className="examples">
          <span className="examples-label">Try one</span>
          <div className="example-row">
            {DEMO_QUESTIONS.map((item) => (
              <button
                key={item.q}
                type="button"
                className={`example ${question === item.q ? "selected" : ""}`}
                disabled={busy}
                title={item.blurb}
                onClick={() => setQuestion(item.q)}
              >
                {item.q}
              </button>
            ))}
          </div>
        </div>

        <div className="controls">
          <div>
            <div className="planner" role="group" aria-label="How to plan tasks">
              <button
                type="button"
                className={planner === "rule" ? "active" : ""}
                disabled={busy}
                onClick={() => setPlanner("rule")}
              >
                Fast (rules)
              </button>
              <button
                type="button"
                className={planner === "ollama" ? "active" : ""}
                disabled={busy || ollamaStatus !== "ready"}
                onClick={() => setPlanner("ollama")}
              >
                Local LLM
              </button>
            </div>
            <p className="hint">
              {planner === "rule"
                ? "Deterministic planner — best for demos and tests."
                : ollamaStatus !== "ready"
                  ? "Local LLM is not ready yet."
                  : "Uses Ollama to draft tasks; falls back to rules if needed. First call can be slow."}
            </p>
          </div>
          <button className="primary" type="submit" disabled={busy || !question.trim()}>
            {busy ? "Researching…" : "Run research"}
          </button>
        </div>
        {busyHint ? <p className="busy-hint">{busyHint}</p> : null}
        {error ? <p className="error">{error}</p> : null}
      </form>

      <section className="report-panel shell">
        <div className="report-head">
          <h2 className="panel-title">Answer</h2>
          <div className="report-badges">
            {run?.report?.mode ? (
              <span className={`mode-badge ${run.report.mode}`}>
                {run.report.mode === "simple" ? "Answered directly" : "Researched with agents"}
              </span>
            ) : null}
            {run ? <span className={`verdict ${verdict.tone}`}>{verdict.label}</span> : null}
          </div>
        </div>

        {!run?.report && !busy ? (
          <p className="muted empty">
            Run a question above. Results appear here as a plain-language verdict, a metric comparison,
            and any unresolved conflicts.
          </p>
        ) : null}

        {busy && !run ? <p className="muted empty">{busyHint || "Working…"}</p> : null}

        {run?.report ? (
          <div className="answer-body">
            <p className="verdict-detail">{verdict.detail}</p>

            <p className="asked">
              <span className="kicker">Question</span>
              {run.question}
            </p>

            {run.report.answer ? (
              <div className="block narrative">
                <h3>Research answer</h3>
                <div className="markdown-body">
                  <ReactMarkdown
                    components={{
                      a: ({ href, children }) => (
                        <a href={href} target="_blank" rel="noreferrer">
                          {children}
                        </a>
                      ),
                    }}
                  >
                    {run.report.answer}
                  </ReactMarkdown>
                </div>
              </div>
            ) : null}

            {rows.length > 0 ? (
              <div className="block">
                <h3>Source comparison</h3>
                <div className="table-wrap">
                  <table>
                    <thead>
                      <tr>
                        <th>Topic</th>
                        <th>Metric</th>
                        <th>Values found</th>
                      </tr>
                    </thead>
                    <tbody>
                      {rows.map((row) => {
                        const vals = row.values.map((v) => v.value);
                        const spread =
                          vals.length >= 2 ? ((Math.max(...vals) - Math.min(...vals)) / Math.max(...vals)) * 100 : 0;
                        const conflict = spread > 20;
                        return (
                          <tr key={`${row.topic}-${row.metric}`} className={conflict ? "conflict-row" : ""}>
                            <td className="topic">{row.topic}</td>
                            <td>{metricLabel(row.metric)}</td>
                            <td>
                              <ul className="value-list">
                                {row.values.map((v) => (
                                  <li key={`${v.doc}-${v.value}`}>
                                    <strong>{v.value}</strong>
                                    <span className="muted">
                                      {" "}
                                      — {v.source} ({v.doc})
                                    </span>
                                  </li>
                                ))}
                              </ul>
                              {conflict ? (
                                <p className="conflict-note">Conflict: ~{spread.toFixed(0)}% spread (tolerance 20%)</p>
                              ) : vals.length >= 2 ? (
                                <p className="ok-note">Sources agree within 20% tolerance</p>
                              ) : null}
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              </div>
            ) : (
              <div className="block">
                <h3>What the sources say</h3>
                <p className="muted">No evidence collected for this run.</p>
              </div>
            )}

            {unresolved.length > 0 ? (
              <div className="block alert">
                <h3>Needs attention</h3>
                <ul>
                  {unresolved.map((u) => (
                    <li key={u}>{u}</li>
                  ))}
                </ul>
              </div>
            ) : (
              <div className="block">
                <h3>Needs attention</h3>
                <p className="ok-note">Nothing left unresolved.</p>
              </div>
            )}

            {(report?.evidence || []).some((e) => e.kind === "web") ? (
              <div className="block">
                <h3>Web retrieval</h3>
                <p className="muted" style={{ marginTop: 0 }}>
                  Supporting background from the web — not used as numeric evidence.
                </p>
                <ul>
                  {(report?.evidence || [])
                    .filter((e) => e.kind === "web")
                    .map((e) => (
                      <li key={`${e.doc ?? ""}-${e.url ?? ""}`}>
                        <div>
                          <strong>{e.title ?? "Web result"}</strong>
                          {e.topic ? <span className="status-pill">{e.topic}</span> : null}
                        </div>
                        {e.snippet ? <p className="muted" style={{ margin: "0.25rem 0" }}>{e.snippet}</p> : null}
                        {e.url ? (
                          <a href={e.url} target="_blank" rel="noreferrer">
                            {e.url}
                          </a>
                        ) : null}
                      </li>
                    ))}
                </ul>
              </div>
            ) : null}

            {evidenceGroups.length > 0 ? (
              <details className="block">
                <summary>Corpus evidence ({report?.evidence?.filter((e) => e.kind !== "web").length || 0} docs)</summary>
                {evidenceGroups
                  .map((g) => ({
                    ...g,
                    items: g.items.filter((e) => e.kind !== "web"),
                  }))
                  .filter((g) => g.items.length > 0)
                  .map((g) => (
                  <div key={g.topic} className="evidence-group">
                    <h4>{g.topic}</h4>
                    <ul>
                      {g.items.map((e) => (
                        <li key={`${e.doc}-${e.metric}`}>
                          <strong>
                            {metricLabel(String(e.metric))} = {e.value}
                          </strong>
                          <span className="muted">
                            {" "}
                            — {e.source} ({e.doc})
                          </span>
                        </li>
                      ))}
                    </ul>
                  </div>
                ))}
              </details>
            ) : null}

            {report?.agents || report?.shared_state || report?.policies ? (
              <div className="block agent-panel">
                <h3>Agent roles &amp; budgets</h3>
                {report.agents ? (
                  <ul className="role-list">
                    {Object.entries(report.agents).map(([key, info]) => (
                      <li key={key}>
                        <span className={`role-pill ${key}`}>{info.label || key}</span>
                        <span className="muted">{info.job}</span>
                      </li>
                    ))}
                  </ul>
                ) : null}
                {report.shared_state ? (
                  <p className="budget-line">
                    Shared state:{" "}
                    <strong>{Number(report.shared_state.evidence_count || 0)}</strong> evidence ·{" "}
                    <strong>{Number(report.shared_state.unresolved_count || 0)}</strong> unresolved · steps{" "}
                    <strong>
                      {Number(report.shared_state.steps_used || 0)}/
                      {Number(report.shared_state.steps_budget || 0)}
                    </strong>
                    {report.policies?.max_retries != null ? (
                      <>
                        {" "}
                        · retry budget <strong>{Number(report.policies.max_retries)}</strong>
                      </>
                    ) : null}
                  </p>
                ) : null}
                {typeof report.policies?.description === "string" ? (
                  <p className="muted policy-note">{report.policies.description}</p>
                ) : null}
              </div>
            ) : null}

            <details className="block" open={showPath && trace.length > 0}>
              <summary>How the agent worked ({trace.length} steps · {run.steps} tool calls · planner: {run.planner})</summary>
              {trace.length === 0 ? (
                <p className="muted">No step trace stored for this run.</p>
              ) : (
                <ol className="path">
                  {trace.map((ev) => (
                    <li key={`${ev.seq}-${ev.node}`}>
                      <span className="seq">{ev.seq}</span>
                      {ev.role ? <span className={`role-pill ${ev.role}`}>{roleLabel(ev.role)}</span> : null}
                      <span>{nodeLabel(ev.node)}</span>
                      <code>{ev.node}</code>
                    </li>
                  ))}
                </ol>
              )}
            </details>
          </div>
        ) : null}
      </section>

      <section className="history shell">
        <h2 className="panel-title">Recent runs</h2>
        {history.length === 0 ? (
          <p className="muted">No saved runs yet.</p>
        ) : (
          <ul className="history-list">
            {history.map((h) => {
              const s = statusPlain(h.status);
              return (
                <li key={h.id}>
                  <button type="button" onClick={() => openRun(h.id)} disabled={busy}>
                    <span className="hist-q">{h.question}</span>
                    <span className={`verdict tiny ${s.tone}`}>{s.label}</span>
                  </button>
                </li>
              );
            })}
          </ul>
        )}
      </section>
    </main>
  );
}
