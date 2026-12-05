import { readFile } from "node:fs/promises";

const imagePath = process.argv[2];
const baseUrl = process.argv[3] ?? "http://127.0.0.1:5173";
if (!imagePath) throw new Error("Usage: node scripts/test-temporal-gateway.mjs <image-path> [base-url]");

const imageBase64 = (await readFile(imagePath)).toString("base64");
const timestamps = [
  "2026-12-05T12:00:00.000Z",
  "2026-12-05T12:00:05.000Z",
  "2026-12-05T12:00:10.000Z",
];
const response = await fetch(`${baseUrl}/api/vlm/analyze-temporal`, {
  method: "POST",
  headers: { "content-type": "application/json" },
  signal: AbortSignal.timeout(125_000),
  body: JSON.stringify({
    frames: timestamps.map((timestamp) => ({ timestamp, imageBase64 })),
  }),
});
if (!response.ok) throw new Error(`Temporal gateway returned HTTP ${response.status}: ${await response.text()}`);
const result = await response.json();
const required = [
  "summary",
  "before",
  "during",
  "after",
  "observations",
  "potential_concerns",
  "alternative_explanations",
  "suggested_operator_action",
  "uncertainty",
  "evidence_limitations",
];
if (!required.every((field) => field in (result.observations ?? {}))) {
  throw new Error("Temporal gateway omitted a mandatory contextual field");
}
console.log(JSON.stringify(result, null, 2));
