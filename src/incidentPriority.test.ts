import { describe, expect, it } from "vitest";
import { findUpgradeableStandardIncident } from "./incidentPriority";

describe("findUpgradeableStandardIncident", () => {
  it("selects a recent active standard incident for critical upgrade", () => {
    const now = Date.parse("2026-12-05T12:00:10.000Z");
    expect(findUpgradeableStandardIncident([{
      id: "standard-1",
      timestamp: "2026-12-05T12:00:02.000Z",
      status: "acknowledged",
      level: "standard",
    }], now)).toBe("standard-1");
  });

  it("rejects resolved, old, future, and already-critical incidents", () => {
    const now = Date.parse("2026-12-05T12:00:20.000Z");
    expect(findUpgradeableStandardIncident([
      { id: "resolved", timestamp: "2026-12-05T12:00:19.000Z", status: "resolved" },
      { id: "old", timestamp: "2026-12-05T11:59:00.000Z", status: "new" },
      { id: "future", timestamp: "2026-12-05T12:00:21.000Z", status: "new" },
      { id: "critical", timestamp: "2026-12-05T12:00:19.000Z", status: "new", level: "critical" },
    ], now)).toBeNull();
  });
});
