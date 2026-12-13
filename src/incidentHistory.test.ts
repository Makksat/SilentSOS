import { describe, expect, it } from "vitest";
import {
  INCIDENT_STORAGE_KEY,
  loadIncidentHistory,
  type Incident,
} from "./incidentHistory";

const legacyReport = {
  state: "completed",
  observations: {
    observations: [{ frame: 1, text: "An open hand is held toward the camera." }],
    visibility: "adequate",
    uncertainty: "One static frame cannot establish why the hand is raised.",
  },
  metrics: { wallTimeMs: 8_000, ollamaTotalMs: 7_900, promptTokens: 200, outputTokens: 80, analyzedFrames: 1 },
};

function baseIncident(id: string): Record<string, unknown> {
  return {
    id,
    timestamp: "2026-12-05T12:00:00.000Z",
    gesture: "Open Palm",
    location: "Demo Zone · Station 01",
    status: "new",
    dispatch: "simulated",
  };
}

function storageWith(value: string | null): Pick<Storage, "getItem"> {
  return {
    getItem: (key: string) => key === INCIDENT_STORAGE_KEY ? value : null,
  };
}

describe("legacy incident history migration", () => {
  it("normalizes a Mission 01 metadata-only incident without losing it", () => {
    const result = loadIncidentHistory(storageWith(JSON.stringify([baseIncident("m01")])));

    expect(result.incidents).toHaveLength(1);
    expect(result.incidents[0]).toMatchObject({ id: "m01", level: "standard", trigger: "gesture" });
    expect(result.canPersist).toBe(true);
    expect(result.requiresMigration).toBe(true);
  });

  it("accepts a current record without migration", () => {
    const current = {
      ...baseIncident("current"),
      level: "critical",
      trigger: "gesture",
      criticalConfirmedAt: "2026-12-05T12:00:03.000Z",
    };
    const result = loadIncidentHistory(storageWith(JSON.stringify([current])));

    expect(result.incidents[0]).toMatchObject({ level: "critical", criticalConfirmedAt: "2026-12-05T12:00:03.000Z" });
    expect(result.requiresMigration).toBe(false);
  });

  it("keeps stored reports from the removed local VLM untouched without migrating them", () => {
    const record = {
      ...baseIncident("vlm-era"),
      level: "standard",
      trigger: "gesture",
      intelligence: legacyReport,
      temporalIntelligence: { state: "completed", observations: { summary: "old" }, metrics: null },
    };
    const result = loadIncidentHistory(storageWith(JSON.stringify([record])));

    expect(result.requiresMigration).toBe(false);
    expect((result.incidents[0] as unknown as Record<string, unknown>).intelligence).toEqual(legacyReport);
  });

  it("initializes safely with the reported 15 active legacy incidents", () => {
    const records = Array.from({ length: 15 }, (_, index) => ({
      ...baseIncident(`legacy-${index}`),
      temporalIntelligence: { state: "completed", observations: { summary: "Legacy" }, metrics: "bad" },
    }));

    const result = loadIncidentHistory(storageWith(JSON.stringify(records)));
    expect(result.incidents).toHaveLength(15);
    expect(result.canPersist).toBe(true);
  });

  it("clears live evidence state that cannot survive a reload", () => {
    const record = {
      ...baseIncident("evidence"),
      evidence: { state: "ready", frameCount: 20, durationMs: 19_000, byteSize: 170_000, complete: true },
    };
    const result = loadIncidentHistory(storageWith(JSON.stringify([record])));
    expect(result.incidents[0]?.evidence?.state).toBe("deleted");
    expect(result.requiresMigration).toBe(true);
  });

  it("preserves corrupted JSON by disabling persistence and reporting it", () => {
    const corrupted = '[{"id":"preserve-me"';
    const storage = storageWith(corrupted);
    const result = loadIncidentHistory(storage);

    expect(result.incidents).toEqual([]);
    expect(result.canPersist).toBe(false);
    expect(result.warning).toContain("original browser data was preserved");
    expect(storage.getItem(INCIDENT_STORAGE_KEY)).toBe(corrupted);
  });

  it("does not allow a malformed top-level record to overwrite stored history", () => {
    const result = loadIncidentHistory(storageWith(JSON.stringify([
      baseIncident("valid"),
      { id: 42, observations: "invalid" },
    ])));

    expect(result.incidents.map((incident: Incident) => incident.id)).toEqual(["valid"]);
    expect(result.canPersist).toBe(false);
    expect(result.warning).toContain("malformed historical incident record");
  });
});
