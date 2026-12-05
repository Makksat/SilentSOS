import { readFile } from "node:fs/promises";

const imagePath = process.argv[2];
const model = process.argv[3] ?? "qwen3.5:0.8b";
if (!imagePath) {
  throw new Error("Usage: node scripts/test-ollama.mjs <image-path> [model]");
}

const image = (await readFile(imagePath)).toString("base64");
const schema = {
  type: "object",
  properties: {
    summary: { type: "string" },
    visibleActions: { type: "array", items: { type: "string" }, maxItems: 3 },
    limitations: { type: "array", items: { type: "string" }, maxItems: 3 },
  },
  required: ["summary", "visibleActions", "limitations"],
  additionalProperties: false,
};

const startedAt = performance.now();
const response = await fetch("http://127.0.0.1:11434/api/chat", {
  method: "POST",
  headers: { "content-type": "application/json" },
  signal: AbortSignal.timeout(120_000),
  body: JSON.stringify({
    model,
    stream: false,
    think: false,
    format: schema,
    keep_alive: "5m",
    options: { temperature: 0, num_predict: 160 },
    messages: [{
      role: "user",
      content: "Describe only directly visible content. Return a short summary, visible actions, and uncertainty. Do not identify people or infer emotions, intent, or medical conditions.",
      images: [image],
    }],
  }),
});

if (!response.ok) throw new Error(`Ollama returned HTTP ${response.status}: ${await response.text()}`);
const payload = await response.json();
const observations = JSON.parse(payload.message?.content ?? "");
if (
  typeof observations.summary !== "string" ||
  !Array.isArray(observations.visibleActions) ||
  !observations.visibleActions.every((item) => typeof item === "string") ||
  !Array.isArray(observations.limitations) ||
  !observations.limitations.every((item) => typeof item === "string")
) {
  throw new Error("Ollama response failed runtime validation");
}

console.log(JSON.stringify({
  model: payload.model,
  wallTimeMs: Math.round(performance.now() - startedAt),
  ollamaTotalMs: Math.round((payload.total_duration ?? 0) / 1_000_000),
  promptTokens: payload.prompt_eval_count ?? null,
  outputTokens: payload.eval_count ?? null,
  observations,
}, null, 2));
