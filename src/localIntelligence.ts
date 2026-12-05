export type IntelligenceState = "pending" | "analyzing" | "completed" | "failed" | "unavailable";

export interface VisualObservations {
  summary: string;
  visibleActions: string[];
  limitations: string[];
}

export interface IntelligenceMetrics {
  wallTimeMs: number;
  ollamaTotalMs: number | null;
  promptTokens: number | null;
  outputTokens: number | null;
  analyzedFrames: number;
}

export interface IntelligenceResult {
  model: string;
  observations: VisualObservations;
  metrics: IntelligenceMetrics;
}

export interface IntelligenceStatus {
  available: boolean;
  model: string | null;
}

export interface TemporalObservations {
  summary: string;
  before: string;
  during: string;
  after: string;
  observations: string[];
  potential_concerns: string[];
  alternative_explanations: string[];
  suggested_operator_action: string;
  uncertainty: string;
  evidence_limitations: string[];
}

export interface TemporalIntelligenceResult {
  model: string;
  observations: TemporalObservations;
  metrics: IntelligenceMetrics;
}

export interface TemporalFrameInput {
  timestamp: string;
  imageBase64: string;
}

export async function fetchIntelligenceStatus(): Promise<IntelligenceStatus> {
  const response = await fetch("/api/vlm/status", {
    signal: AbortSignal.timeout(4_000),
    cache: "no-store",
  });
  if (!response.ok) return { available: false, model: null };
  const value: unknown = await response.json();
  if (!value || typeof value !== "object") return { available: false, model: null };
  const status = value as Partial<IntelligenceStatus>;
  return {
    available: status.available === true && typeof status.model === "string",
    model: typeof status.model === "string" ? status.model : null,
  };
}

export async function analyzeLocalFrame(imageBase64: string): Promise<IntelligenceResult> {
  const response = await fetch("/api/vlm/analyze", {
    method: "POST",
    headers: { "content-type": "application/json" },
    signal: AbortSignal.timeout(125_000),
    body: JSON.stringify({ imageBase64 }),
  });

  if (!response.ok) {
    let message = `Local analysis failed with HTTP ${response.status}`;
    try {
      const payload = await response.json() as { error?: unknown };
      if (typeof payload.error === "string") message = payload.error;
    } catch {
      // Retain the bounded fallback message.
    }
    throw new LocalIntelligenceError(message, response.status === 503);
  }

  return validateIntelligenceResult(await response.json());
}

export async function analyzeLocalFrames(
  frames: readonly TemporalFrameInput[],
): Promise<TemporalIntelligenceResult> {
  const response = await fetch("/api/vlm/analyze-temporal", {
    method: "POST",
    headers: { "content-type": "application/json" },
    signal: AbortSignal.timeout(125_000),
    body: JSON.stringify({ frames }),
  });
  if (!response.ok) {
    let message = `Local temporal analysis failed with HTTP ${response.status}`;
    try {
      const payload = await response.json() as { error?: unknown };
      if (typeof payload.error === "string") message = payload.error;
    } catch {
      // Retain the bounded fallback message.
    }
    throw new LocalIntelligenceError(message, response.status === 503);
  }
  return validateTemporalIntelligenceResult(await response.json());
}

export function captureAnalysisFrame(video: HTMLVideoElement): string {
  if (video.videoWidth === 0 || video.videoHeight === 0) {
    throw new Error("Camera frame is not ready");
  }
  const width = Math.min(384, video.videoWidth);
  const height = Math.round(width * video.videoHeight / video.videoWidth);
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const context = canvas.getContext("2d", { alpha: false });
  if (!context) throw new Error("Frame capture is unavailable");
  context.drawImage(video, 0, 0, width, height);
  const encoded = canvas.toDataURL("image/jpeg", 0.72);
  const commaIndex = encoded.indexOf(",");
  if (commaIndex < 0) throw new Error("Frame encoding failed");
  return encoded.slice(commaIndex + 1);
}

export function validateIntelligenceResult(value: unknown): IntelligenceResult {
  if (!value || typeof value !== "object") throw new Error("Malformed local analysis response");
  const candidate = value as Partial<IntelligenceResult>;
  if (
    typeof candidate.model !== "string" ||
    !isObservations(candidate.observations) ||
    !isMetrics(candidate.metrics) ||
    candidate.metrics.analyzedFrames !== 1
  ) {
    throw new Error("Local analysis response failed runtime validation");
  }
  return {
    model: candidate.model,
    observations: candidate.observations,
    metrics: candidate.metrics,
  };
}

export function validateTemporalIntelligenceResult(value: unknown): TemporalIntelligenceResult {
  if (!value || typeof value !== "object") throw new Error("Malformed temporal analysis response");
  const candidate = value as Partial<TemporalIntelligenceResult>;
  if (
    typeof candidate.model !== "string" ||
    !isTemporalObservations(candidate.observations) ||
    !isMetrics(candidate.metrics) ||
    candidate.metrics.analyzedFrames < 3 ||
    candidate.metrics.analyzedFrames > 5
  ) {
    throw new Error("Temporal analysis response failed runtime validation");
  }
  return {
    model: candidate.model,
    observations: candidate.observations,
    metrics: candidate.metrics,
  };
}

export class LocalIntelligenceError extends Error {
  constructor(message: string, readonly unavailable = false) {
    super(message);
    this.name = "LocalIntelligenceError";
  }
}

function isObservations(value: unknown): value is VisualObservations {
  if (!value || typeof value !== "object") return false;
  const candidate = value as Partial<VisualObservations>;
  return isMeaningfulString(candidate.summary) &&
    isStringArray(candidate.visibleActions) &&
    isStringArray(candidate.limitations) &&
    !/\b(waving|adjusting|walking|running|race|ethnicity|caucasian|hispanic)\b/i.test(JSON.stringify(candidate));
}

function isTemporalObservations(value: unknown): value is TemporalObservations {
  if (!value || typeof value !== "object") return false;
  const candidate = value as Partial<TemporalObservations>;
  return isMeaningfulString(candidate.summary) &&
    isMeaningfulString(candidate.before) &&
    isMeaningfulString(candidate.during) &&
    isMeaningfulString(candidate.after) &&
    isNonEmptyStringArray(candidate.observations) &&
    isNonEmptyStringArray(candidate.potential_concerns) &&
    isNonEmptyStringArray(candidate.alternative_explanations) &&
    isMeaningfulString(candidate.suggested_operator_action) &&
    isMeaningfulString(candidate.uncertainty) &&
    isNonEmptyStringArray(candidate.evidence_limitations);
}

function isStringArray(value: unknown): value is string[] {
  return Array.isArray(value) && value.every((item) => typeof item === "string");
}

function isNonEmptyStringArray(value: unknown): value is string[] {
  return isStringArray(value) && value.length > 0 && value.every(isMeaningfulString);
}

function isMeaningfulString(value: unknown): value is string {
  return typeof value === "string" && value.trim().length >= 3;
}

function isMetrics(value: unknown): value is IntelligenceMetrics {
  if (!value || typeof value !== "object") return false;
  const candidate = value as Partial<IntelligenceMetrics>;
  return typeof candidate.wallTimeMs === "number" &&
    (candidate.ollamaTotalMs === null || typeof candidate.ollamaTotalMs === "number") &&
    (candidate.promptTokens === null || typeof candidate.promptTokens === "number") &&
    (candidate.outputTokens === null || typeof candidate.outputTokens === "number") &&
    typeof candidate.analyzedFrames === "number" &&
    Number.isInteger(candidate.analyzedFrames) &&
    candidate.analyzedFrames >= 1 &&
    candidate.analyzedFrames <= 5;
}
