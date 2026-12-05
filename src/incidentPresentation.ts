import type {
  IncidentIntelligence,
  IncidentTemporalIntelligence,
} from "./incidentHistory";
import type { IntelligenceMetrics, TemporalObservations, VisualObservations } from "./localIntelligence";

export function renderIncidentIntelligence(intelligence: IncidentIntelligence | undefined): string {
  const state = safeState(intelligence?.state);
  if (state !== "completed" || !isVisualObservations(intelligence?.observations) || !isMetrics(intelligence?.metrics)) {
    const message = safeError(intelligence?.error) ?? (
      state === "pending" ? "Queued for local analysis." :
      state === "analyzing" ? "Analyzing one confirmation frame locally…" :
      state === "unavailable" ? "Local vision information is unavailable for this incident." :
      "Local analysis did not complete."
    );
    return unavailableBlock("Local AI observations", state, message, true);
  }

  const observations = intelligence.observations;
  const metrics = intelligence.metrics;
  const actions = observations.visibleActions.length > 0
    ? `<ul>${observations.visibleActions.map((item) => `<li>${escapeHtml(item)}</li>`).join("")}</ul>`
    : "<p>No distinct action was reliably observed.</p>";
  const limitations = observations.limitations.length > 0
    ? `<p class="intelligence-limit">Limitations: ${escapeHtml(observations.limitations.join(" · "))}</p>`
    : "";
  const tokenText = metrics.promptTokens === null || metrics.outputTokens === null
    ? "tokens unavailable"
    : `${metrics.promptTokens} in · ${metrics.outputTokens} out`;
  return `
    <section class="intelligence-block completed">
      <div class="intelligence-heading"><strong>Local AI observations</strong><span>Completed</span></div>
      <p>${escapeHtml(observations.summary)}</p>
      ${actions}
      ${limitations}
      <small>${escapeHtml(safeString(intelligence.model, "local model"))} · ${(metrics.wallTimeMs / 1_000).toFixed(1)} s · ${escapeHtml(tokenText)} · 1 frame</small>
      <small>Supplementary context only · never used to trigger or suppress dispatch</small>
    </section>`;
}

export function renderTemporalIntelligence(
  intelligence: IncidentTemporalIntelligence | undefined,
): string {
  if (!intelligence) return "";
  const state = safeState(intelligence.state);
  if (state !== "completed" || !isTemporalObservations(intelligence.observations) || !isMetrics(intelligence.metrics)) {
    const message = safeError(intelligence.error) ?? (
      state === "pending"
        ? "Waiting for post-event timestamped frames."
        : state === "analyzing"
          ? "Comparing selected chronological frames locally…"
          : "Temporal information is unavailable for this incident."
    );
    return unavailableBlock("Temporal local AI observations", state, message, false);
  }

  const observations = intelligence.observations;
  const metrics = intelligence.metrics;
  return `
    <section class="intelligence-block completed">
      <div class="intelligence-heading"><strong>Temporal local AI observations</strong><span>Completed</span></div>
      <p>${escapeHtml(observations.summary)}</p>
      <ul>
        <li><strong>Before:</strong> ${escapeHtml(observations.before)}</li>
        <li><strong>During:</strong> ${escapeHtml(observations.during)}</li>
        <li><strong>After:</strong> ${escapeHtml(observations.after)}</li>
      </ul>
      <p><strong>Observations:</strong> ${escapeHtml(listOrUnavailable(observations.observations))}</p>
      <p><strong>Potential concerns:</strong> ${escapeHtml(listOrUnavailable(observations.potential_concerns))}</p>
      <p><strong>Alternative explanations:</strong> ${escapeHtml(listOrUnavailable(observations.alternative_explanations))}</p>
      <p><strong>Suggested check-in:</strong> ${escapeHtml(observations.suggested_operator_action)}</p>
      <p><strong>Uncertainty:</strong> ${escapeHtml(observations.uncertainty)}</p>
      <p class="intelligence-limit">Evidence limitations: ${escapeHtml(listOrUnavailable(observations.evidence_limitations))}</p>
      <small>${escapeHtml(safeString(intelligence.model, "local model"))} · ${(metrics.wallTimeMs / 1_000).toFixed(1)} s · ${metrics.promptTokens ?? "?"} in · ${metrics.outputTokens ?? "?"} out · ${metrics.analyzedFrames} sampled frames</small>
      <small>Sparse sampled frames only; unseen intervals were not analyzed.</small>
    </section>`;
}

function unavailableBlock(title: string, state: string, message: string, disclaimer: boolean): string {
  const label = state[0]?.toUpperCase() + state.slice(1);
  return `
    <section class="intelligence-block ${escapeHtml(state)}">
      <div class="intelligence-heading"><strong>${escapeHtml(title)}</strong><span>${escapeHtml(label)}</span></div>
      <p>${escapeHtml(message)}</p>
      ${disclaimer ? "<small>Supplementary context only · never used to trigger or suppress dispatch</small>" : ""}
    </section>`;
}

function safeState(value: unknown): "pending" | "analyzing" | "completed" | "failed" | "unavailable" {
  return value === "pending" || value === "analyzing" || value === "completed" || value === "failed"
    ? value
    : "unavailable";
}

function safeError(value: unknown): string | undefined {
  return typeof value === "string" && value.trim() ? value : undefined;
}

function safeString(value: unknown, fallback: string): string {
  return typeof value === "string" ? value : fallback;
}

function listOrUnavailable(value: string[]): string {
  return value.length > 0 ? value.join(" · ") : "Unavailable in this report";
}

function isVisualObservations(value: unknown): value is VisualObservations {
  if (!isRecord(value)) return false;
  return typeof value.summary === "string" &&
    isStringArray(value.visibleActions) &&
    isStringArray(value.limitations);
}

function isTemporalObservations(value: unknown): value is TemporalObservations {
  if (!isRecord(value)) return false;
  return typeof value.summary === "string" &&
    typeof value.before === "string" &&
    typeof value.during === "string" &&
    typeof value.after === "string" &&
    isStringArray(value.observations) &&
    isStringArray(value.potential_concerns) &&
    isStringArray(value.alternative_explanations) &&
    typeof value.suggested_operator_action === "string" &&
    typeof value.uncertainty === "string" &&
    isStringArray(value.evidence_limitations);
}

function isMetrics(value: unknown): value is IntelligenceMetrics {
  if (!isRecord(value)) return false;
  return isFiniteNumber(value.wallTimeMs) &&
    (value.promptTokens === null || isFiniteNumber(value.promptTokens)) &&
    (value.outputTokens === null || isFiniteNumber(value.outputTokens)) &&
    isFiniteNumber(value.analyzedFrames);
}

function isStringArray(value: unknown): value is string[] {
  return Array.isArray(value) && value.every((item) => typeof item === "string");
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}

function isFiniteNumber(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value);
}

function escapeHtml(value: string): string {
  return value
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}
