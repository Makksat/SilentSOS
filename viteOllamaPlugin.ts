import type { Plugin } from "vite";

const OLLAMA_BASE_URL = "http://127.0.0.1:11434";
const MODEL_CANDIDATES = ["qwen3.5:0.8b", "qwen3-vl:2b-instruct"] as const;
const MAX_REQUEST_BYTES = 900_000;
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

interface Observations {
  summary: string;
  visibleActions: string[];
  limitations: string[];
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
        content: "Describe only directly visible context. Return a short visual summary, visible actions, and relevant uncertainty. Do not identify people or infer emotion, intent, medical conditions, danger, or criminal activity.",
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

function validateObservations(value: unknown): Observations {
  if (!value || typeof value !== "object") throw new Error("Malformed Ollama JSON response");
  const candidate = value as Partial<Observations>;
  if (
    typeof candidate.summary !== "string" ||
    candidate.summary.length > 300 ||
    !isShortStringArray(candidate.visibleActions) ||
    !isShortStringArray(candidate.limitations)
  ) {
    throw new Error("Ollama response failed runtime validation");
  }
  return {
    summary: candidate.summary,
    visibleActions: candidate.visibleActions,
    limitations: candidate.limitations,
  };
}

function isShortStringArray(value: unknown): value is string[] {
  return Array.isArray(value) &&
    value.length <= 3 &&
    value.every((item) => typeof item === "string" && item.length <= 180);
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
