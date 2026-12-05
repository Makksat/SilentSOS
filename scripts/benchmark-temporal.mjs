import { readFile } from "node:fs/promises";

const imagePath = process.argv[2];
const baseUrl = process.argv[3] ?? "http://127.0.0.1:5173";
if (!imagePath) {
  throw new Error("Usage: node scripts/benchmark-temporal.mjs <image-path> [app-base-url]");
}

const imageBase64 = (await readFile(imagePath)).toString("base64");
const timestamps = [
  "2026-12-05T12:00:00.000Z",
  "2026-12-05T12:00:05.000Z",
  "2026-12-05T12:00:10.000Z",
];
const rssBefore = process.memoryUsage().rss;

const individualStartedAt = performance.now();
const individualResults = [];
for (const timestamp of timestamps) {
  const response = await fetch(`${baseUrl}/api/vlm/analyze`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    signal: AbortSignal.timeout(125_000),
    body: JSON.stringify({ imageBase64 }),
  });
  if (!response.ok) throw new Error(`Individual request failed: HTTP ${response.status}`);
  individualResults.push({ timestamp, result: await response.json() });
}
const individualWallTimeMs = Math.round(performance.now() - individualStartedAt);

const temporalBody = JSON.stringify({
  frames: timestamps.map((timestamp) => ({ timestamp, imageBase64 })),
});
const temporalStartedAt = performance.now();
const temporalResponse = await fetch(`${baseUrl}/api/vlm/analyze-temporal`, {
  method: "POST",
  headers: { "content-type": "application/json" },
  signal: AbortSignal.timeout(125_000),
  body: temporalBody,
});
if (!temporalResponse.ok) {
  throw new Error(`Temporal request failed: HTTP ${temporalResponse.status} ${await temporalResponse.text()}`);
}
const temporalResult = await temporalResponse.json();
const temporalWallTimeMs = Math.round(performance.now() - temporalStartedAt);
const rssAfter = process.memoryUsage().rss;

const sumMetric = (name) => individualResults.reduce(
  (total, item) => total + (item.result.metrics?.[name] ?? 0),
  0,
);

console.log(JSON.stringify({
  benchmark: "three identical chronological landscape frames",
  model: temporalResult.model,
  imageBytes: Math.round(imageBase64.length * 3 / 4),
  individual: {
    requestCount: 3,
    wallTimeMs: individualWallTimeMs,
    promptTokens: sumMetric("promptTokens"),
    outputTokens: sumMetric("outputTokens"),
    requestPayloadBytes: JSON.stringify({ imageBase64 }).length * 3,
    outputValidity: individualResults.every((item) => typeof item.result.observations?.summary === "string"),
    outputs: individualResults.map((item) => item.result.observations),
  },
  temporal: {
    requestCount: 1,
    wallTimeMs: temporalWallTimeMs,
    promptTokens: temporalResult.metrics?.promptTokens ?? null,
    outputTokens: temporalResult.metrics?.outputTokens ?? null,
    requestPayloadBytes: temporalBody.length,
    outputValidity: typeof temporalResult.observations?.summary === "string",
    output: temporalResult.observations,
  },
  benchmarkClientMemory: {
    rssBeforeBytes: rssBefore,
    rssAfterBytes: rssAfter,
    rssDeltaBytes: rssAfter - rssBefore,
  },
}, null, 2));
