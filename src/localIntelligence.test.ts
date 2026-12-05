import { afterEach, describe, expect, it, vi } from "vitest";
import {
  LocalIntelligenceError,
  analyzeLocalFrame,
  validateTemporalIntelligenceResult,
  validateIntelligenceResult,
} from "./localIntelligence";

afterEach(() => vi.unstubAllGlobals());

describe("local intelligence response validation", () => {
  it("accepts a complete structured Ollama response", () => {
    const result = validateIntelligenceResult({
      model: "qwen3.5:0.8b",
      observations: {
        summary: "One person is visible with an open hand.",
        visibleActions: ["An open hand is held toward the camera."],
        limitations: ["Only one frame was analyzed."],
      },
      metrics: {
        wallTimeMs: 5_200,
        ollamaTotalMs: 5_100,
        promptTokens: 140,
        outputTokens: 48,
        analyzedFrames: 1,
      },
    });
    expect(result.model).toBe("qwen3.5:0.8b");
    expect(result.metrics.analyzedFrames).toBe(1);
  });

  it("rejects malformed or incomplete responses", () => {
    expect(() => validateIntelligenceResult({ model: "qwen3.5:0.8b" })).toThrow();
    expect(() => validateIntelligenceResult({
      model: "qwen3.5:0.8b",
      observations: { summary: "visible", visibleActions: "none", limitations: [] },
      metrics: {},
    })).toThrow();
    expect(() => validateIntelligenceResult({
      model: "qwen3.5:0.8b",
      observations: {
        summary: "A person is waving.",
        visibleActions: ["The person is adjusting clothing."],
        limitations: ["One frame."],
      },
      metrics: {
        wallTimeMs: 1,
        ollamaTotalMs: 1,
        promptTokens: 1,
        outputTokens: 1,
        analyzedFrames: 1,
      },
    })).toThrow();
  });

  it("reports an unavailable local model without retrying or blocking", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response(
      JSON.stringify({ error: "No supported local vision model is available" }),
      { status: 503, headers: { "content-type": "application/json" } },
    )));

    await expect(analyzeLocalFrame("aW1hZ2U=")).rejects.toMatchObject<Partial<LocalIntelligenceError>>({
      unavailable: true,
    });
    expect(fetch).toHaveBeenCalledTimes(1);
  });

  it("validates bounded multi-frame temporal output", () => {
    const result = validateTemporalIntelligenceResult({
      model: "qwen3.5:0.8b",
      observations: {
        summary: "A raised hand is visible across selected frames.",
        before: "The hand is lower in the first sampled frame.",
        during: "An open palm is visible near confirmation.",
        after: "The hand remains visible in the final sampled frame.",
        observations: ["An open palm is visible near confirmation."],
        potential_concerns: ["The assistance gesture may warrant an operator check-in."],
        alternative_explanations: ["The raised hand may also be an ordinary static pose."],
        suggested_operator_action: "Discreetly verify whether assistance is requested.",
        uncertainty: "The reason for the gesture cannot be established visually.",
        evidence_limitations: ["Only five sparse frames were analyzed."],
      },
      metrics: {
        wallTimeMs: 9_000,
        ollamaTotalMs: 8_900,
        promptTokens: 300,
        outputTokens: 90,
        analyzedFrames: 5,
      },
    });
    expect(result.metrics.analyzedFrames).toBe(5);
    expect(() => validateTemporalIntelligenceResult({
      ...result,
      metrics: { ...result.metrics, analyzedFrames: 6 },
    })).toThrow();
    expect(() => validateTemporalIntelligenceResult({
      ...result,
      observations: { ...result.observations, before: "" },
    })).toThrow();
  });
});
