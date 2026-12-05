export interface IncidentPriorityCandidate {
  id: string;
  timestamp: string;
  status: "new" | "acknowledged" | "resolved";
  level?: "standard" | "critical";
}

export function findUpgradeableStandardIncident(
  incidents: readonly IncidentPriorityCandidate[],
  nowMs: number,
  upgradeWindowMs = 15_000,
): string | null {
  const candidate = incidents.find((incident) => {
    const timestampMs = new Date(incident.timestamp).getTime();
    return (incident.level ?? "standard") === "standard" &&
      incident.status !== "resolved" &&
      Number.isFinite(timestampMs) &&
      nowMs - timestampMs >= 0 &&
      nowMs - timestampMs <= upgradeWindowMs;
  });
  return candidate?.id ?? null;
}
