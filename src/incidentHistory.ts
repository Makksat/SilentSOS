import type { EvidenceMetadata } from "./frameEvidence";

export const INCIDENT_STORAGE_KEY = "silentsos.incidents.v1";

export type IncidentStatus = "new" | "acknowledged" | "resolved";
export type AssistanceLevel = "standard" | "critical";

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
  evidence?: EvidenceMetadata & { legacy?: unknown };
}

export interface IncidentHistoryLoadResult {
  incidents: Incident[];
  canPersist: boolean;
  requiresMigration: boolean;
  warning?: string;
}

type StorageReader = Pick<Storage, "getItem">;
type UnknownRecord = Record<string, unknown>;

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

  // Reports from the removed local VLM (`intelligence`, `temporalIntelligence`)
  // are kept as stored, unvalidated and unrendered, so no history is lost.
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
      evidence: evidence.value,
    },
    changed: levelChanged || triggerChanged || evidence.changed,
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

function isIncidentStatus(value: unknown): value is IncidentStatus {
  return value === "new" || value === "acknowledged" || value === "resolved";
}

function isEvidenceMetadata(value: UnknownRecord): value is UnknownRecord & EvidenceMetadata {
  return (value.state === "collecting" || value.state === "ready" || value.state === "deleted" || value.state === "failed") &&
    isFiniteNumber(value.frameCount) &&
    isFiniteNumber(value.durationMs) &&
    isFiniteNumber(value.byteSize) &&
    typeof value.complete === "boolean" &&
    (value.note === undefined || typeof value.note === "string");
}

function isFiniteNumber(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value);
}

function isRecord(value: unknown): value is UnknownRecord {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}
