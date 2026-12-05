import { readFile } from "node:fs/promises";

const imagePath = process.argv[2];
const model = process.argv[3] ?? "qwen3-vl:2b-instruct";
if (!imagePath) throw new Error("Usage: node scripts/test-temporal-model.mjs <image-path> [model]");

const imageBase64 = (await readFile(imagePath)).toString("base64");
const timestamps = ["12:00:00", "12:00:05", "12:00:10"];
const schema = {
  type: "object",
  properties: {
    summary: { type: "string", maxLength: 300 },
    before: { type: "string", maxLength: 240 },
    during: { type: "string", maxLength: 240 },
    after: { type: "string", maxLength: 240 },
    observations: { type: "array", items: { type: "string" }, minItems: 1, maxItems: 5 },
    potential_concerns: { type: "array", items: { type: "string" }, minItems: 1, maxItems: 3 },
    alternative_explanations: { type: "array", items: { type: "string" }, minItems: 1, maxItems: 3 },
    suggested_operator_action: { type: "string", maxLength: 240 },
    uncertainty: { type: "string", maxLength: 240 },
    evidence_limitations: { type: "array", items: { type: "string" }, minItems: 1, maxItems: 4 },
  },
  required: ["summary", "before", "during", "after", "observations", "potential_concerns", "alternative_explanations", "suggested_operator_action", "uncertainty", "evidence_limitations"],
  additionalProperties: false,
};
const startedAt = performance.now();
const response = await fetch("http://127.0.0.1:11434/api/chat", {
  method: "POST",
  headers: { "content-type": "application/json" },
  signal: AbortSignal.timeout(180_000),
  body: JSON.stringify({
    model,
    stream: false,
    think: false,
    format: schema,
    options: { temperature: 0, num_predict: 420 },
    messages: [{
      role: "user",
      content: `These are three identical sparse chronological samples at ${timestamps.join(", ")}. Report visible evidence and explicitly state no change when none is visible. Fill every field meaningfully. Suggested action must be human verification, never dispatch. Do not infer demographics, identity, emotion, medical conditions, danger, crime, or intent.`,
      images: [imageBase64, imageBase64, imageBase64],
    }],
  }),
});
if (!response.ok) throw new Error(`Ollama returned HTTP ${response.status}: ${await response.text()}`);
const payload = await response.json();
let parsed = null;
let validJson = false;
try {
  parsed = JSON.parse(payload.message?.content ?? "");
  validJson = true;
} catch {
  // Report invalid output without hiding the failure.
}
console.log(JSON.stringify({
  model: payload.model,
  wallTimeMs: Math.round(performance.now() - startedAt),
  promptTokens: payload.prompt_eval_count ?? null,
  outputTokens: payload.eval_count ?? null,
  validJson,
  output: parsed,
}, null, 2));
