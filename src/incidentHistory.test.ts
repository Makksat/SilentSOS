import { describe, expect, it } from "vitest";
import {
  INCIDENT_STORAGE_KEY,
  loadIncidentHistory,
  type Incident,
  type IncidentTemporalIntelligence,
} from "./incidentHistory";
import {
  renderIncidentIntelligence,
  renderTemporalIntelligence,
} from "./incidentPresentation";

const metrics = {
  wallTimeMs: 8_000,
  ollamaTotalMs: 7_900,
  promptTokens: 200,
  outputTokens: 80,
  analyzedFrames: 3,
};

const visualObservations = {
  summary: "An open hand is visible.",
  visibleActions: ["An open hand is held toward the camera."],
  limitations: ["One frame was analyzed."],
};

const temporalObservations = {
  summary: "An open hand remains visible in sampled frames.",
  before: "A hand is visible before confirmation.",
  during: "An open palm is visible near confirmation.",
  after: "The hand remains visible afterward.",
  observations: ["The open palm appears in the sampled frames."],
  potential_concerns: ["The assistance gesture warrants a human check-in."],
  alternative_explanations: ["This may be an ordinary static hand pose."],
  suggested_operator_action: "Discreetly verify whether assistance is requested.",
  uncertainty: "The reason for the gesture cannot be established visually.",
  evidence_limitations: ["Only three sparse frames were analyzed."],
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
    expect(result.incidents[0]).toMatchObject({
      id: "m01",
      level: "standard",
      intelligence: { state: "unavailable" },
      temporalIntelligence: { state: "unavailable" },
    });
    expect(result.canPersist).toBe(true);
    expect(result.requiresMigration).toBe(true);
  });

  it("preserves a Mission 02 single-frame report and marks missing temporal history unavailable", () => {
    const legacy = {
      ...baseIncident("m02"),
      intelligence: {
        state: "completed",
        model: "qwen3.5:0.8b",
        observations: visualObservations,
        metrics: { ...metrics, analyzedFrames: 1 },
      },
    };
    const result = loadIncidentHistory(storageWith(JSON.stringify([legacy])));

    expect(result.incidents[0]?.intelligence?.state).toBe("completed");
    expect(result.incidents[0]?.temporalIntelligence).toMatchObject({
      state: "unavailable",
      error: expect.stringContaining("No historical temporal report"),
    });
  });

  it("retains an incompatible Mission 03 temporal payload as legacy metadata", () => {
    const oldTemporal = {
      state: "completed",
      model: "qwen3.5:0.8b",
      observations: {
        summary: "Older report",
        before: "Before frame",
        during: "During frame",
        after: "After frame",
      },
      metrics,
    };
    const result = loadIncidentHistory(storageWith(JSON.stringify([{
      ...baseIncident("m03"),
      level: "critical",
      intelligence: { state: "unavailable", error: "Not requested" },
      temporalIntelligence: oldTemporal,
    }])));

    expect(result.incidents[0]?.temporalIntelligence).toMatchObject({
      state: "unavailable",
      error: expect.stringContaining("older schema"),
      legacy: oldTemporal,
    });
  });

  it("accepts the current complete schema without migration", () => {
    const current = {
      ...baseIncident("current"),
      level: "standard",
      trigger: "gesture",
      intelligence: {
        state: "completed",
        model: "qwen3.5:0.8b",
        observations: visualObservations,
        metrics: { ...metrics, analyzedFrames: 1 },
      },
      temporalIntelligence: {
        state: "completed",
        model: "qwen3.5:0.8b",
        observations: temporalObservations,
        metrics,
      },
    };
    const result = loadIncidentHistory(storageWith(JSON.stringify([current])));

    expect(result.incidents).toHaveLength(1);
    expect(result.incidents[0]?.temporalIntelligence?.state).toBe("completed");
    expect(result.requiresMigration).toBe(false);
  });

  it("handles missing arrays, missing temporal fields, and malformed contextual objects", () => {
    const variants = [
      { ...temporalObservations, observations: undefined },
      { ...temporalObservations, observations: "not-an-array" },
      { summary: "Partial temporal report" },
      null,
    ];
    const records = variants.map((observations, index) => ({
      ...baseIncident(`broken-${index}`),
      level: "standard",
      intelligence: { state: "completed", observations: null, metrics: "invalid" },
      temporalIntelligence: { state: "completed", observations, metrics },
    }));
    const result = loadIncidentHistory(storageWith(JSON.stringify(records)));

    expect(result.incidents).toHaveLength(4);
    for (const incident of result.incidents) {
      expect(incident.intelligence?.state).toBe("unavailable");
      expect(incident.temporalIntelligence?.state).toBe("unavailable");
      expect(incident.temporalIntelligence?.legacy).toBeDefined();
    }
  });

  it("loads mixed Mission 01, 02, 03, and current records together", () => {
    const current = {
      ...baseIncident("current"),
      level: "standard",
      intelligence: { state: "completed", observations: visualObservations, metrics: { ...metrics, analyzedFrames: 1 } },
      temporalIntelligence: { state: "completed", observations: temporalObservations, metrics },
    };
    const records = [
      baseIncident("m01"),
      { ...baseIncident("m02"), intelligence: current.intelligence },
      { ...baseIncident("m03"), temporalIntelligence: { state: "completed", observations: { summary: "old" }, metrics } },
      current,
    ];
    const result = loadIncidentHistory(storageWith(JSON.stringify(records)));

    expect(result.incidents.map((incident) => incident.id)).toEqual(["m01", "m02", "m03", "current"]);
    expect(result.canPersist).toBe(true);
  });

  it("initializes safely with the reported 15 active legacy incidents", () => {
    const records = Array.from({ length: 15 }, (_, index) => ({
      ...baseIncident(`legacy-${index}`),
      temporalIntelligence: {
        state: "completed",
        observations: { summary: "Legacy report without contextual arrays" },
        metrics,
      },
    }));

    const result = loadIncidentHistory(storageWith(JSON.stringify(records)));
    expect(result.incidents).toHaveLength(15);
    expect(() => result.incidents.map((incident) =>
      renderTemporalIntelligence(incident.temporalIntelligence))).not.toThrow();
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

  it("keeps application initialization and rendering safe for migrated and malformed reports", () => {
    const records = [
      baseIncident("m01"),
      {
        ...baseIncident("broken-temporal"),
        level: "standard",
        intelligence: { state: "completed", observations: { visibleActions: null }, metrics: null },
        temporalIntelligence: {
          state: "completed",
          observations: { ...temporalObservations, observations: undefined },
          metrics,
        },
      },
    ];

    expect(() => {
      const loaded = loadIncidentHistory(storageWith(JSON.stringify(records)));
      loaded.incidents.forEach((incident) => {
        renderIncidentIntelligence(incident.intelligence);
        renderTemporalIntelligence(incident.temporalIntelligence);
      });
    }).not.toThrow();

    const malformed = {
      state: "completed",
      observations: { summary: "Legacy", observations: undefined },
      metrics: { wallTimeMs: "slow" },
    } as unknown as IncidentTemporalIntelligence;
    expect(() => renderTemporalIntelligence(malformed)).not.toThrow();
    expect(renderTemporalIntelligence(malformed)).toContain("unavailable");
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
