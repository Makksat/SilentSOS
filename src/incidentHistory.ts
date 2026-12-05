import type {
  IntelligenceMetrics,
  IntelligenceState,
  TemporalObservations,
  VisualObservations,
} from "./localIntelligence";
import type { EvidenceMetadata } from "./frameEvidence";

export const INCIDENT_STORAGE_KEY = "silentsos.incidents.v1";

export type IncidentStatus = "new" | "acknowledged" | "resolved";
export type AssistanceLevel = "standard" | "critical";

export interface IncidentIntelligence {
  state: IntelligenceState;
  model?: string;
  observations?: VisualObservations;
  metrics?: IntelligenceMetrics;
  error?: string;
  legacy?: unknown;
}

export interface IncidentTemporalIntelligence {
  state: IntelligenceState;
  model?: string;
  observations?: TemporalObservations;
  metrics?: IntelligenceMetrics;
  error?: string;
  legacy?: unknown;
}

export interface Incident {
  id: string;
  timestamp: string;
  gesture: "Open Palm" | "Manual operator trigger";
  trigger?: "gesture" | "manual";
  location: string;
  status: IncidentStatus;
  dispatch: "simulated";
  level?: AssistanceLevel;
  criticalConfirmedAt?: string;
  intelligence?: IncidentIntelligence;
  evidence?: EvidenceMetadata & { legacy?: unknown };
  temporalIntelligence?: IncidentTemporalIntelligence;
}

export interface IncidentHistoryLoadResult {
  incidents: Incident[];
  canPersist: boolean;
  requiresMigration: boolean;
  warning?: string;
}

type StorageReader = Pick<Storage, "getItem">;
type UnknownRecord = Record<string, unknown>;

const INTELLIGENCE_STATES: readonly IntelligenceState[] = [
  "pending",
  "analyzing",
  "completed",
  "failed",
  "unavailable",
];

export function loadIncidentHistory(storage: StorageReader): IncidentHistoryLoadResult {
  let raw: string | null;
  try {
    raw = storage.getItem(INCIDENT_STORAGE_KEY);
  } catch {
    return {
      incidents: [],
      canPersist: false,
      requiresMigration: false,
      warning: "Incident history could not be read. Existing browser data was left unchanged.",
    };
  }

  if (!raw) return { incidents: [], canPersist: true, requiresMigration: false };

  let parsed: unknown;
  try {
    parsed = JSON.parse(raw);
  } catch {
    return {
      incidents: [],
      canPersist: false,
      requiresMigration: false,
      warning: "Incident history contains corrupted JSON. The original browser data was preserved and will not be overwritten.",
    };
  }

  if (!Array.isArray(parsed)) {
    return {
      incidents: [],
      canPersist: false,
      requiresMigration: false,
      warning: "Incident history has an unsupported format. The original browser data was preserved and will not be overwritten.",
    };
  }

  const incidents: Incident[] = [];
  let requiresMigration = false;
  let rejectedRecords = 0;
  for (const value of parsed) {
    const normalized = normalizeIncident(value);
    if (!normalized) {
      rejectedRecords += 1;
      continue;
    }
    incidents.push(normalized.incident);
    requiresMigration ||= normalized.changed;
  }

  if (rejectedRecords > 0) {
    return {
      incidents,
      canPersist: false,
      requiresMigration,
      warning: `${rejectedRecords} malformed historical incident record${rejectedRecords === 1 ? " was" : "s were"} hidden. Original browser data was preserved and will not be overwritten.`,
    };
  }

  return { incidents, canPersist: true, requiresMigration };
}

function normalizeIncident(value: unknown): { incident: Incident; changed: boolean } | null {
  if (!isRecord(value)) return null;
  if (
    typeof value.id !== "string" ||
    typeof value.timestamp !== "string" ||
    (value.gesture !== "Open Palm" && value.gesture !== "Manual operator trigger") ||
    typeof value.location !== "string" ||
    !isIncidentStatus(value.status) ||
    value.dispatch !== "simulated"
  ) {
    return null;
  }

  const intelligence = normalizeIncidentIntelligence(value.intelligence);
  const temporal = normalizeTemporalIntelligence(value.temporalIntelligence);
  const evidence = normalizeEvidence(value.evidence);
  const level = value.level === "critical" || value.level === "standard"
    ? value.level
    : "standard";
  const levelChanged = value.level !== level;
  const trigger = value.trigger === "manual" || value.gesture === "Manual operator trigger"
    ? "manual"
    : "gesture";
  const triggerChanged = value.trigger !== trigger;

  return {
    incident: {
      ...value,
      id: value.id,
      timestamp: value.timestamp,
      gesture: value.gesture,
      trigger,
      location: value.location,
      status: value.status,
      dispatch: "simulated",
      level,
      criticalConfirmedAt: typeof value.criticalConfirmedAt === "string"
        ? value.criticalConfirmedAt
        : undefined,
      intelligence: intelligence.value,
      temporalIntelligence: temporal.value,
      evidence: evidence.value,
    },
    changed: levelChanged || triggerChanged || intelligence.changed || temporal.changed || evidence.changed,
  };
}

function normalizeIncidentIntelligence(value: unknown): {
  value: IncidentIntelligence;
  changed: boolean;
} {
  if (value === undefined || value === null) {
    return {
      value: historicalUnavailable("No historical local AI report was stored for this incident."),
      changed: true,
    };
  }
  if (!isRecord(value) || !isIntelligenceState(value.state)) {
    return {
      value: historicalUnavailable("Historical local AI information has an incompatible format.", value),
      changed: true,
    };
  }
  if (value.state === "completed") {
    if (!isVisualObservations(value.observations) || !isMetrics(value.metrics)) {
      return {
        value: historicalUnavailable("Historical local AI information is incomplete or uses an older schema.", value),
        changed: true,
      };
    }
    return {
      value: {
        ...value,
        state: "completed",
        model: typeof value.model === "string" ? value.model : undefined,
        observations: value.observations,
        metrics: value.metrics,
        error: typeof value.error === "string" ? value.error : undefined,
      },
      changed: false,
    };
  }
  return {
    value: {
      ...value,
      state: value.state,
      model: typeof value.model === "string" ? value.model : undefined,
      error: typeof value.error === "string" ? value.error : undefined,
    },
    changed: false,
  };
}

function normalizeTemporalIntelligence(value: unknown): {
  value: IncidentTemporalIntelligence;
  changed: boolean;
} {
  if (value === undefined || value === null) {
    return {
      value: historicalUnavailable("No historical temporal report was stored for this incident."),
      changed: true,
    };
  }
  if (!isRecord(value) || !isIntelligenceState(value.state)) {
    return {
      value: historicalUnavailable("Historical temporal information has an incompatible format.", value),
      changed: true,
    };
  }
  if (value.state === "completed") {
    if (!isTemporalObservations(value.observations) || !isMetrics(value.metrics)) {
      return {
        value: historicalUnavailable("Historical temporal information is incomplete or uses an older schema.", value),
        changed: true,
      };
    }
    return {
      value: {
        ...value,
        state: "completed",
        model: typeof value.model === "string" ? value.model : undefined,
        observations: value.observations,
        metrics: value.metrics,
        error: typeof value.error === "string" ? value.error : undefined,
      },
      changed: false,
    };
  }
  return {
    value: {
      ...value,
      state: value.state,
      model: typeof value.model === "string" ? value.model : undefined,
      error: typeof value.error === "string" ? value.error : undefined,
    },
    changed: false,
  };
}

function normalizeEvidence(value: unknown): {
  value?: EvidenceMetadata & { legacy?: unknown };
  changed: boolean;
} {
  if (value === undefined || value === null) return { value: undefined, changed: value === null };
  if (!isRecord(value) || !isEvidenceMetadata(value)) {
    return {
      value: {
        state: "deleted",
        frameCount: 0,
        durationMs: 0,
        byteSize: 0,
        complete: false,
        note: "Historical evidence metadata is unavailable or malformed.",
        legacy: value,
      },
      changed: true,
    };
  }
  if (value.state === "deleted") return { value, changed: false };
  return {
    value: {
      state: "deleted",
      frameCount: 0,
      durationMs: 0,
      byteSize: 0,
      complete: false,
      note: "Temporary frames were cleared when the page reloaded.",
      legacy: value,
    },
    changed: true,
  };
}

function historicalUnavailable(
  error: string,
  legacy?: unknown,
): IncidentIntelligence & IncidentTemporalIntelligence {
  return { state: "unavailable", error, ...(legacy === undefined ? {} : { legacy }) };
}

function isIncidentStatus(value: unknown): value is IncidentStatus {
  return value === "new" || value === "acknowledged" || value === "resolved";
}

function isIntelligenceState(value: unknown): value is IntelligenceState {
  return INTELLIGENCE_STATES.includes(value as IntelligenceState);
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
    (value.ollamaTotalMs === null || isFiniteNumber(value.ollamaTotalMs)) &&
    (value.promptTokens === null || isFiniteNumber(value.promptTokens)) &&
    (value.outputTokens === null || isFiniteNumber(value.outputTokens)) &&
    Number.isInteger(value.analyzedFrames) &&
    isFiniteNumber(value.analyzedFrames);
}

function isEvidenceMetadata(value: UnknownRecord): value is UnknownRecord & EvidenceMetadata {
  return (value.state === "collecting" || value.state === "ready" || value.state === "deleted" || value.state === "failed") &&
    isFiniteNumber(value.frameCount) &&
    isFiniteNumber(value.durationMs) &&
    isFiniteNumber(value.byteSize) &&
    typeof value.complete === "boolean" &&
    (value.note === undefined || typeof value.note === "string");
}

function isStringArray(value: unknown): value is string[] {
  return Array.isArray(value) && value.every((item) => typeof item === "string");
}

function isFiniteNumber(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value);
}

function isRecord(value: unknown): value is UnknownRecord {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}
