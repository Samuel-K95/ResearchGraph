export type Health = {
  api: string;
  database: string;
  postgres: string;
  ollama: {
    status: string;
    model?: string;
    error?: string;
  };
};

export type EvidenceRow = {
  kind?: string;
  doc?: string;
  topic?: string;
  metric?: string;
  value?: number;
  source?: string;
  title?: string;
  url?: string;
  snippet?: string;
};

export type Run = {
  id: string;
  question: string;
  planner: string;
  status: string;
  report: {
    answer?: string;
    findings?: string[];
    evidence?: EvidenceRow[];
    unresolved?: string[];
    status?: string;
    mode?: string;
    agents?: Record<string, { label?: string; job?: string }>;
    policies?: Record<string, unknown>;
    shared_state?: Record<string, unknown>;
  } | null;
  unresolved?: string[] | null;
  steps: number;
  created_at?: string;
  finished_at?: string | null;
};

export function apiBase(): string {
  return (process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000").replace(/\/$/, "");
}

export async function fetchHealth(): Promise<Health> {
  const res = await fetch(`${apiBase()}/api/health`, { cache: "no-store" });
  if (!res.ok) throw new Error("health failed");
  return res.json();
}

export async function createRun(question: string, planner: "rule" | "ollama"): Promise<Run> {
  const res = await fetch(`${apiBase()}/api/runs`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question, planner }),
  });
  if (!res.ok) throw new Error("create run failed");
  return res.json();
}

export async function listRuns(): Promise<Run[]> {
  const res = await fetch(`${apiBase()}/api/runs`, { cache: "no-store" });
  if (!res.ok) throw new Error("list runs failed");
  return res.json();
}

export async function getRun(id: string): Promise<Run> {
  const res = await fetch(`${apiBase()}/api/runs/${id}`, { cache: "no-store" });
  if (!res.ok) throw new Error("get run failed");
  return res.json();
}

export function eventsUrl(id: string): string {
  return `${apiBase()}/api/runs/${id}/events`;
}
