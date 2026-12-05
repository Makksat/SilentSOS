export interface EvidenceFrame {
  capturedAt: number;
  imageBase64: string;
  byteSize: number;
}

export interface EvidenceMetadata {
  state: "collecting" | "ready" | "deleted" | "failed";
  frameCount: number;
  durationMs: number;
  byteSize: number;
  complete: boolean;
  note?: string;
}

interface IncidentFrames {
  confirmationAt: number;
  finishAt: number;
  frames: EvidenceFrame[];
  complete: boolean;
  completedAt: number | null;
}

export interface FrameBufferUpdate {
  completedIncidentIds: string[];
  expiredIncidentIds: string[];
}

export class FrameEvidenceBuffer {
  private rollingFrames: EvidenceFrame[] = [];
  private readonly incidents = new Map<string, IncidentFrames>();

  constructor(
    private readonly preEventMs = 20_000,
    private readonly postEventMs = 15_000,
    private readonly maximumIncidents = 3,
    private readonly retentionMs = 10 * 60_000,
  ) {}

  addFrame(frame: EvidenceFrame): FrameBufferUpdate {
    const cutoff = frame.capturedAt - this.preEventMs;
    this.rollingFrames = this.rollingFrames.filter((item) => item.capturedAt >= cutoff);
    this.rollingFrames.push(frame);

    const completedIncidentIds: string[] = [];
    const expiredIncidentIds: string[] = [];
    for (const [incidentId, incident] of this.incidents) {
      if (!incident.complete && frame.capturedAt > incident.confirmationAt) {
        incident.frames.push(frame);
        if (frame.capturedAt >= incident.finishAt) {
          incident.complete = true;
          incident.completedAt = frame.capturedAt;
          completedIncidentIds.push(incidentId);
        }
      }
      if (
        incident.completedAt !== null &&
        frame.capturedAt - incident.completedAt >= this.retentionMs
      ) {
        this.incidents.delete(incidentId);
        expiredIncidentIds.push(incidentId);
      }
    }
    return { completedIncidentIds, expiredIncidentIds };
  }

  startIncident(incidentId: string, confirmationAt: number): string[] {
    const expiredIncidentIds: string[] = [];
    while (this.incidents.size >= this.maximumIncidents) {
      const oldestId = this.incidents.keys().next().value as string | undefined;
      if (!oldestId) break;
      this.incidents.delete(oldestId);
      expiredIncidentIds.push(oldestId);
    }

    this.incidents.set(incidentId, {
      confirmationAt,
      finishAt: confirmationAt + this.postEventMs,
      frames: this.rollingFrames.filter((frame) =>
        frame.capturedAt >= confirmationAt - this.preEventMs && frame.capturedAt <= confirmationAt),
      complete: false,
      completedAt: null,
    });
    return expiredIncidentIds;
  }

  getFrames(incidentId: string): readonly EvidenceFrame[] {
    return this.incidents.get(incidentId)?.frames ?? [];
  }

  getMetadata(incidentId: string, note?: string): EvidenceMetadata {
    const incident = this.incidents.get(incidentId);
    if (!incident) {
      return { state: "deleted", frameCount: 0, durationMs: 0, byteSize: 0, complete: false };
    }
    const first = incident.frames[0];
    const last = incident.frames.at(-1);
    return {
      state: incident.complete ? "ready" : "collecting",
      frameCount: incident.frames.length,
      durationMs: first && last ? Math.max(0, last.capturedAt - first.capturedAt) : 0,
      byteSize: incident.frames.reduce((total, frame) => total + frame.byteSize, 0),
      complete: incident.complete,
      note,
    };
  }

  deleteIncident(incidentId: string): void {
    this.incidents.delete(incidentId);
  }

  clearAll(): string[] {
    const incidentIds = [...this.incidents.keys()];
    this.incidents.clear();
    this.rollingFrames = [];
    return incidentIds;
  }

  getBufferStats(): { durationMs: number; byteSize: number; frameCount: number } {
    const first = this.rollingFrames[0];
    const last = this.rollingFrames.at(-1);
    const uniqueFrames = new Set<EvidenceFrame>(this.rollingFrames);
    for (const incident of this.incidents.values()) {
      incident.frames.forEach((frame) => uniqueFrames.add(frame));
    }
    return {
      durationMs: first && last ? Math.max(0, last.capturedAt - first.capturedAt) : 0,
      byteSize: [...uniqueFrames].reduce((total, frame) => total + frame.byteSize, 0),
      frameCount: this.rollingFrames.length,
    };
  }
}

export function selectEvidencePreviewFrames(
  frames: readonly EvidenceFrame[],
  maximumFrames = 5,
): readonly EvidenceFrame[] {
  if (frames.length <= maximumFrames) return frames;
  return Array.from({ length: maximumFrames }, (_, index) => {
    const frameIndex = Math.round(index * (frames.length - 1) / (maximumFrames - 1));
    return frames[frameIndex];
  }).filter((frame): frame is EvidenceFrame => frame !== undefined);
}
