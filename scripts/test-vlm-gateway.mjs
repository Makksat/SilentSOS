import { readFile } from "node:fs/promises";

const imagePath = process.argv[2];
const baseUrl = process.argv[3] ?? "http://127.0.0.1:5173";
if (!imagePath) {
  throw new Error("Usage: node scripts/test-vlm-gateway.mjs <image-path> [app-base-url]");
}

const statusResponse = await fetch(`${baseUrl}/api/vlm/status`, {
  signal: AbortSignal.timeout(5_000),
});
if (!statusResponse.ok) throw new Error(`Status route returned HTTP ${statusResponse.status}`);
const status = await statusResponse.json();
if (status.available !== true || typeof status.model !== "string") {
  throw new Error("No local vision model is available through the gateway");
}

const imageBase64 = (await readFile(imagePath)).toString("base64");
const analysisResponse = await fetch(`${baseUrl}/api/vlm/analyze`, {
  method: "POST",
  headers: { "content-type": "application/json" },
  signal: AbortSignal.timeout(125_000),
  body: JSON.stringify({ imageBase64 }),
});
if (!analysisResponse.ok) {
  throw new Error(`Analysis route returned HTTP ${analysisResponse.status}: ${await analysisResponse.text()}`);
}
const analysis = await analysisResponse.json();
if (
  typeof analysis.model !== "string" ||
  typeof analysis.observations?.summary !== "string" ||
  analysis.metrics?.analyzedFrames !== 1
) {
  throw new Error("Gateway returned an invalid analysis contract");
}

console.log(JSON.stringify({ status, analysis }, null, 2));
