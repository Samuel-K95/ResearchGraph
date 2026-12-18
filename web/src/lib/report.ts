/** Helpers to present ResearchGraph reports in plain language. */

export type EvidenceItem = {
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

export type AgentRoleInfo = { label?: string; job?: string };

export type ReportLike = {
  findings?: string[];
  evidence?: EvidenceItem[];
  unresolved?: string[];
  status?: string;
  mode?: string;
  answer?: string;
  agents?: Record<string, AgentRoleInfo>;
  policies?: {
    max_steps?: number;
    max_retries?: number;
    description?: string;
    ok_always_advances?: boolean;
  };
  shared_state?: {
    evidence_count?: number;
    unresolved_count?: number;
    steps_used?: number;
    steps_budget?: number;
    retries_budget?: number;
    tasks_total?: number;
    tasks_index?: number;
  };
} | null;

const METRIC_LABELS: Record<string, string> = {
  capacity_factor: "Capacity factor (%)",
  cost_usd_per_watt: "Installed cost (USD/W)",
};

const NODE_LABELS: Record<string, string> = {
  triage: "Decide simple vs research",
  planner: "Plan research tasks",
  executor: "Run a tool",
  decide: "Choose next action",
  advance: "Save evidence / move on",
  retry: "Retry after an error",
  replan: "Try an alternate search term",
  unresolved: "Mark task unresolved",
  synthesize: "Build the final report",
};

const ROLE_LABELS: Record<string, string> = {
  orchestrator: "Orchestrator",
  researcher: "Researcher",
  critic: "Critic",
  verifier: "Verifier",
};

export const DEMO_QUESTIONS = [
  {
    q: "Compare solar and wind power for a small town",
    blurb: "Energy pack — corpus conflict on wind",
  },
  {
    q: "Research solar power",
    blurb: "Energy pack — solar sources agree",
  },
  {
    q: "What are the latest battery storage costs?",
    blurb: "Open-domain — web research + verify",
  },
  {
    q: "What is a capacity factor?",
    blurb: "Simple definition — no agent loop",
  },
  {
    q: "Hello!",
    blurb: "Greeting — answered directly",
  },
] as const;

export function statusPlain(status?: string | null): { label: string; detail: string; tone: string } {
  switch (status) {
    case "complete":
      return {
        label: "Complete",
        detail: "All planned tasks finished. No open conflicts were left unresolved.",
        tone: "ok",
      };
    case "partial":
      return {
        label: "Partial — open issues remain",
        detail:
          "The run finished, but something needs attention: conflicting sources, failed searches, or an unrecognized topic. That is intentional, not a crash.",
        tone: "warn",
      };
    case "step_limit":
      return {
        label: "Stopped at step limit",
        detail: "The agent hit its safety cap on tool calls before finishing every task.",
        tone: "warn",
      };
    case "running":
      return { label: "Running", detail: "Still working…", tone: "muted" };
    default:
      return { label: status || "Unknown", detail: "", tone: "muted" };
  }
}

export function nodeLabel(node: string): string {
  return NODE_LABELS[node] || node;
}

export function roleLabel(role?: string | null): string {
  if (!role) return "";
  return ROLE_LABELS[role] || role;
}

/** Infer sub-agent from SSE payload when role is present. */
export function roleFromEvent(node: string, payload?: Record<string, unknown> | null): string {
  const direct = typeof payload?.role === "string" ? payload.role : "";
  if (direct) return direct;
  if (node === "executor") return "researcher";
  if (["triage", "planner", "decide", "advance", "retry", "replan", "unresolved", "synthesize"].includes(node)) {
    return "orchestrator";
  }
  return "";
}

export function metricLabel(metric: string): string {
  return METRIC_LABELS[metric] || metric.replaceAll("_", " ");
}

export function groupEvidence(evidence: EvidenceItem[] = []) {
  const byTopic: Record<string, EvidenceItem[]> = {};
  for (const e of evidence) {
    const topic = (e.topic || "unknown").toLowerCase();
    byTopic[topic] = byTopic[topic] || [];
    byTopic[topic].push(e);
  }
  return Object.keys(byTopic)
    .sort()
    .map((topic) => ({ topic, items: byTopic[topic] }));
}

export function comparisonRows(evidence: EvidenceItem[] = []) {
  const map = new Map<string, { topic: string; metric: string; values: { value: number; source: string; doc: string }[] }>();
  for (const e of evidence) {
    if (e.kind === "web") continue;
    if (e.topic == null || e.metric == null || e.value == null) continue;
    const key = `${e.topic}::${e.metric}`;
    const row = map.get(key) || { topic: e.topic, metric: e.metric, values: [] };
    row.values.push({
      value: Number(e.value),
      source: String(e.source || "unknown"),
      doc: String(e.doc || "?"),
    });
    map.set(key, row);
  }
  return [...map.values()].sort((a, b) => a.topic.localeCompare(b.topic) || a.metric.localeCompare(b.metric));
}
