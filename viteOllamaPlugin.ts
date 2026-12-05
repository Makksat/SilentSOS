import type { Plugin } from "vite";

const OLLAMA_BASE_URL = "http://127.0.0.1:11434";
const MODEL_CANDIDATES = ["qwen3.5:0.8b", "qwen3-vl:2b-instruct"] as const;
const MAX_REQUEST_BYTES = 3_000_000;
const MAX_IMAGE_BASE64_LENGTH = 800_000;
const OLLAMA_TIMEOUT_MS = 120_000;

const observationSchema = {
  type: "object",
  properties: {
    summary: { type: "string", maxLength: 300 },
    visibleActions: { type: "array", items: { type: "string", maxLength: 180 }, maxItems: 3 },
    limitations: { type: "array", items: { type: "string", maxLength: 180 }, maxItems: 3 },
  },
  required: ["summary", "visibleActions", "limitations"],
  additionalProperties: false,
};

const temporalObservationSchema = {
  type: "object",
  properties: {
    summary: { type: "string", maxLength: 300 },
    before: { type: "string", maxLength: 240 },
    during: { type: "string", maxLength: 240 },
    after: { type: "string", maxLength: 240 },
    observations: { type: "array", items: { type: "string", maxLength: 180 }, minItems: 1, maxItems: 5 },
    potential_concerns: { type: "array", items: { type: "string", maxLength: 180 }, minItems: 1, maxItems: 3 },
    alternative_explanations: { type: "array", items: { type: "string", maxLength: 180 }, minItems: 1, maxItems: 3 },
    suggested_operator_action: { type: "string", maxLength: 240 },
    uncertainty: { type: "string", maxLength: 240 },
    evidence_limitations: { type: "array", items: { type: "string", maxLength: 180 }, minItems: 1, maxItems: 4 },
  },
  required: ["summary", "before", "during", "after", "observations", "potential_concerns", "alternative_explanations", "suggested_operator_action", "uncertainty", "evidence_limitations"],
  additionalProperties: false,
};

interface Observations {
  summary: string;
  visibleActions: string[];
  limitations: string[];
}

interface TemporalObservations {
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

interface LocalRequest {
  method?: string;
  url?: string;
  headers: Record<string, string | string[] | undefined>;
  setEncoding(encoding: string): void;
  on(event: "data", listener: (chunk: string) => void): void;
  on(event: "end", listener: () => void): void;
  on(event: "error", listener: (error: Error) => void): void;
  destroy(): void;
}

interface LocalResponse {
  statusCode: number;
  setHeader(name: string, value: string): void;
  end(body: string): void;
}

let cachedModel: { name: string; checkedAt: number } | null = null;

export function localOllamaPlugin(): Plugin {
  return {
    name: "silentsos-local-ollama",
    apply: "serve",
    configureServer(server) {
      server.middlewares.use("/api/vlm", async (request, response) => {
        const localRequest = request as unknown as LocalRequest;
        const localResponse = response as unknown as LocalResponse;
        localResponse.setHeader("content-type", "application/json; charset=utf-8");
        localResponse.setHeader("cache-control", "no-store");

        try {
          if (localRequest.method === "GET" && localRequest.url === "/status") {
            const model = await selectVisionModel();
            sendJson(localResponse, 200, model
              ? { available: true, model }
              : { available: false, model: null });
            return;
          }

          if (localRequest.method === "POST" && localRequest.url === "/analyze") {
            const contentType = localRequest.headers["content-type"];
            if (typeof contentType !== "string" || !contentType.startsWith("application/json")) {
              sendJson(localResponse, 415, { error: "Expected application/json" });
              return;
            }

            const body = await readJsonBody(localRequest);
            const imageBase64 = validateImageBody(body);
            const model = await selectVisionModel();
            if (!model) {
              sendJson(localResponse, 503, { error: "No supported local vision model is available" });
              return;
            }

            const result = await analyzeImage(model, imageBase64);
            sendJson(localResponse, 200, result);
            return;
          }

          if (localRequest.method === "POST" && localRequest.url === "/analyze-temporal") {
            const contentType = localRequest.headers["content-type"];
            if (typeof contentType !== "string" || !contentType.startsWith("application/json")) {
              sendJson(localResponse, 415, { error: "Expected application/json" });
              return;
            }
            const frames = validateTemporalBody(await readJsonBody(localRequest));
            const model = await selectVisionModel();
            if (!model) {
              sendJson(localResponse, 503, { error: "No supported local vision model is available" });
              return;
            }
            sendJson(localResponse, 200, await analyzeTemporalImages(model, frames));
            return;
          }

          sendJson(localResponse, 404, { error: "Not found" });
        } catch (error) {
          const isTimeout = error instanceof Error && error.name === "TimeoutError";
          const status = isTimeout ? 504 : error instanceof SyntaxError ? 400 : 502;
          sendJson(localResponse, status, {
            error: isTimeout
              ? "Local vision analysis timed out"
              : error instanceof Error ? error.message : "Local vision analysis failed",
          });
        }
      });
    },
  };
}

async function selectVisionModel(): Promise<string | null> {
  if (cachedModel && Date.now() - cachedModel.checkedAt < 30_000) return cachedModel.name;

  for (const name of MODEL_CANDIDATES) {
    try {
      const response = await fetch(`${OLLAMA_BASE_URL}/api/show`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ model: name }),
        signal: AbortSignal.timeout(3_000),
      });
      if (!response.ok) continue;
      const metadata = await response.json() as { capabilities?: unknown };
      if (Array.isArray(metadata.capabilities) && metadata.capabilities.includes("vision")) {
        cachedModel = { name, checkedAt: Date.now() };
        return name;
      }
    } catch {
      return null;
    }
  }
  return null;
}

async function analyzeImage(model: string, imageBase64: string) {
  const startedAt = performance.now();
  const response = await fetch(`${OLLAMA_BASE_URL}/api/chat`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    signal: AbortSignal.timeout(OLLAMA_TIMEOUT_MS),
    body: JSON.stringify({
      model,
      stream: false,
      think: false,
      format: observationSchema,
      keep_alive: "5m",
      options: { temperature: 0, num_predict: 160 },
      messages: [{
        role: "user",
        content: "This is one static image. Report only directly visible poses, objects, and spatial contact. Do not claim motion such as waving or adjusting. If a hand contacts clothing, say it appears to contact or hold clothing. Do not state race, ethnicity, age, gender, identity, emotion, intent, medical condition, danger, assault, crime, or urgency. Return a short summary, static visible relationships, and uncertainty.",
        images: [imageBase64],
      }],
    }),
  });

  if (!response.ok) throw new Error(`Ollama returned HTTP ${response.status}`);
  const payload = await response.json() as {
    model?: string;
    message?: { content?: string };
    total_duration?: number;
    prompt_eval_count?: number;
    eval_count?: number;
  };

  const observations = validateObservations(JSON.parse(payload.message?.content ?? ""));
  return {
    model: payload.model ?? model,
    observations,
    metrics: {
      wallTimeMs: Math.round(performance.now() - startedAt),
      ollamaTotalMs: nanosecondsToMilliseconds(payload.total_duration),
      promptTokens: finiteNumberOrNull(payload.prompt_eval_count),
      outputTokens: finiteNumberOrNull(payload.eval_count),
      analyzedFrames: 1,
    },
  };
}

async function analyzeTemporalImages(
  model: string,
  frames: Array<{ timestamp: string; imageBase64: string }>,
) {
  const startedAt = performance.now();
  const timestampGuide = frames.map((frame, index) =>
    `Frame ${index + 1}: ${frame.timestamp}`).join("\n");
  const response = await fetch(`${OLLAMA_BASE_URL}/api/chat`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    signal: AbortSignal.timeout(OLLAMA_TIMEOUT_MS),
    body: JSON.stringify({
      model,
      stream: false,
      think: false,
      format: temporalObservationSchema,
      keep_alive: "5m",
      options: { temperature: 0, num_predict: 420 },
      messages: [{
        role: "user",
        content: `These ${frames.length} images are sparse chronological samples, not continuous video.\n${timestampGuide}\nReport confirmed visible evidence separately from cautious advisory context. Compare only visible changes between sampled frames. Do not call a raised hand waving unless its position visibly changes across samples. Describe contact as appearing to contact or hold; never invent its purpose. Do not state demographics, identity, emotion, intent, medical condition, danger, assault, crime, or urgency. Every field must be meaningful: use explicit text such as "Not visible in the sampled frames" instead of empty values. Potential concerns must be grounded in observations, alternative explanations must remain plausible, and suggested_operator_action must request discreet human verification rather than dispatch. Explicitly acknowledge uncertainty and unseen intervals.`,
        images: frames.map((frame) => frame.imageBase64),
      }],
    }),
  });
  if (!response.ok) throw new Error(`Ollama returned HTTP ${response.status}`);
  const payload = await response.json() as {
    model?: string;
    message?: { content?: string };
    total_duration?: number;
    prompt_eval_count?: number;
    eval_count?: number;
  };
  const observations = validateTemporalObservations(parseModelJson(payload.message?.content));
  return {
    model: payload.model ?? model,
    observations,
    metrics: {
      wallTimeMs: Math.round(performance.now() - startedAt),
      ollamaTotalMs: nanosecondsToMilliseconds(payload.total_duration),
      promptTokens: finiteNumberOrNull(payload.prompt_eval_count),
      outputTokens: finiteNumberOrNull(payload.eval_count),
      analyzedFrames: frames.length,
    },
  };
}

function validateObservations(value: unknown): Observations {
  if (!value || typeof value !== "object") throw new Error("Malformed Ollama JSON response");
  const candidate = value as Partial<Observations>;
  if (
    typeof candidate.summary !== "string" ||
    candidate.summary.length > 300 ||
    !isShortStringArray(candidate.visibleActions) ||
    !isShortStringArray(candidate.limitations) ||
    /\b(waving|adjusting|walking|running|race|ethnicity|caucasian|hispanic)\b/i.test(JSON.stringify(candidate))
  ) {
    throw new Error("Ollama response failed runtime validation");
  }
  return {
    summary: candidate.summary,
    visibleActions: candidate.visibleActions,
    limitations: candidate.limitations,
  };
}

function validateTemporalObservations(value: unknown): TemporalObservations {
  if (!value || typeof value !== "object") throw new Error("Malformed temporal Ollama JSON response");
  const candidate = value as Partial<TemporalObservations>;
  if (
    !isMeaningfulString(candidate.summary, 300) ||
    !isMeaningfulString(candidate.before, 240) ||
    !isMeaningfulString(candidate.during, 240) ||
    !isMeaningfulString(candidate.after, 240) ||
    !isNonEmptyShortStringArray(candidate.observations, 5) ||
    !isNonEmptyShortStringArray(candidate.potential_concerns, 3) ||
    !isNonEmptyShortStringArray(candidate.alternative_explanations, 3) ||
    !isMeaningfulString(candidate.suggested_operator_action, 240) ||
    !isMeaningfulString(candidate.uncertainty, 240) ||
    !isNonEmptyShortStringArray(candidate.evidence_limitations, 4) ||
    containsProhibitedDemographic(JSON.stringify(candidate))
  ) {
    throw new Error("Temporal Ollama response failed runtime validation");
  }
  return {
    summary: candidate.summary,
    before: candidate.before,
    during: candidate.during,
    after: candidate.after,
    observations: candidate.observations,
    potential_concerns: candidate.potential_concerns,
    alternative_explanations: candidate.alternative_explanations,
    suggested_operator_action: candidate.suggested_operator_action,
    uncertainty: candidate.uncertainty,
    evidence_limitations: candidate.evidence_limitations,
  };
}

function parseModelJson(content: string | undefined): unknown {
  try {
    return JSON.parse(content ?? "");
  } catch {
    throw new Error("Local model returned malformed JSON");
  }
}

function isShortStringArray(value: unknown): value is string[] {
  return Array.isArray(value) &&
    value.length <= 3 &&
    value.every((item) => typeof item === "string" && item.length <= 180);
}

function isNonEmptyShortStringArray(value: unknown, maximumItems: number): value is string[] {
  return Array.isArray(value) && value.length >= 1 && value.length <= maximumItems &&
    value.every((item) => isMeaningfulString(item, 180));
}

function isMeaningfulString(value: unknown, maximumLength: number): value is string {
  return typeof value === "string" && value.trim().length >= 3 && value.length <= maximumLength;
}

function containsProhibitedDemographic(value: string): boolean {
  return /\b(?:person|individual|subject|they|he|she)\s+(?:is|appears|looks)\s+(?:to be\s+)?(?:a\s+)?(?:caucasian|hispanic|male|female|boy|girl)\b/i.test(value);
}

function validateImageBody(value: unknown): string {
  if (!value || typeof value !== "object") throw new SyntaxError("Invalid request body");
  const imageBase64 = (value as { imageBase64?: unknown }).imageBase64;
  if (
    typeof imageBase64 !== "string" ||
    imageBase64.length === 0 ||
    imageBase64.length > MAX_IMAGE_BASE64_LENGTH ||
    !/^[A-Za-z0-9+/]+={0,2}$/.test(imageBase64)
  ) {
    throw new SyntaxError("Invalid image payload");
  }
  return imageBase64;
}

function validateTemporalBody(value: unknown): Array<{ timestamp: string; imageBase64: string }> {
  if (!value || typeof value !== "object") throw new SyntaxError("Invalid temporal request body");
  const frames = (value as { frames?: unknown }).frames;
  if (!Array.isArray(frames) || frames.length < 3 || frames.length > 5) {
    throw new SyntaxError("Temporal analysis requires three to five frames");
  }
  let totalImageLength = 0;
  return frames.map((frame) => {
    if (!frame || typeof frame !== "object") throw new SyntaxError("Invalid temporal frame");
    const candidate = frame as { timestamp?: unknown; imageBase64?: unknown };
    if (typeof candidate.timestamp !== "string" || candidate.timestamp.length > 64) {
      throw new SyntaxError("Invalid temporal timestamp");
    }
    const imageBase64 = validateImageBody({ imageBase64: candidate.imageBase64 });
    totalImageLength += imageBase64.length;
    if (totalImageLength > 2_500_000) throw new SyntaxError("Temporal image payload too large");
    return { timestamp: candidate.timestamp, imageBase64 };
  });
}

function readJsonBody(request: LocalRequest): Promise<unknown> {
  return new Promise((resolve, reject) => {
    let body = "";
    request.setEncoding("utf8");
    request.on("data", (chunk: string) => {
      body += chunk;
      if (body.length > MAX_REQUEST_BYTES) {
        reject(new SyntaxError("Request body too large"));
        request.destroy();
      }
    });
    request.on("end", () => {
      try {
        resolve(JSON.parse(body));
      } catch {
        reject(new SyntaxError("Malformed JSON request"));
      }
    });
    request.on("error", reject);
  });
}

function sendJson(
  response: LocalResponse,
  status: number,
  payload: unknown,
): void {
  response.statusCode = status;
  response.end(JSON.stringify(payload));
}

function finiteNumberOrNull(value: unknown): number | null {
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

function nanosecondsToMilliseconds(value: unknown): number | null {
  return typeof value === "number" && Number.isFinite(value)
    ? Math.round(value / 1_000_000)
    : null;
}
