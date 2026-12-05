import { describe, expect, it } from "vitest";
import { FrameEvidenceBuffer, selectEvidencePreviewFrames } from "./frameEvidence";

const frame = (capturedAt: number) => ({
  capturedAt,
  imageBase64: `frame-${capturedAt}`,
  byteSize: 100,
});

describe("FrameEvidenceBuffer", () => {
  it("keeps a bounded 20-second pre-event window and 15-second post-event window", () => {
    const buffer = new FrameEvidenceBuffer();
    for (let second = 0; second <= 30; second += 1) buffer.addFrame(frame(second * 1_000));
    buffer.startIncident("incident-1", 30_000);
    for (let second = 31; second <= 45; second += 1) buffer.addFrame(frame(second * 1_000));

    const metadata = buffer.getMetadata("incident-1");
    expect(metadata.state).toBe("ready");
    expect(metadata.durationMs).toBe(35_000);
    expect(metadata.frameCount).toBe(36);
    expect(metadata.byteSize).toBe(3_600);
  });

  it("bounds retained incidents and supports explicit deletion", () => {
    const buffer = new FrameEvidenceBuffer(20_000, 15_000, 2);
    buffer.startIncident("one", 0);
    buffer.startIncident("two", 1_000);
    expect(buffer.startIncident("three", 2_000)).toEqual(["one"]);
    buffer.deleteIncident("two");
    expect(buffer.getMetadata("two").state).toBe("deleted");
  });

  it("selects chronological preview frames without retaining every frame in the UI", () => {
    const frames = Array.from({ length: 36 }, (_, index) => frame(index * 1_000));
    const selected = selectEvidencePreviewFrames(frames, 5);
    expect(selected).toHaveLength(5);
    expect(selected[0]?.capturedAt).toBe(0);
    expect(selected.at(-1)?.capturedAt).toBe(35_000);
  });
});
