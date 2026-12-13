import type { ProcessedRecognition, RecognitionResultLike } from "./recognitionPipeline";

export interface CalibrationTraceEntry {
  timestampMs: number;
  classifier: { name: string | null; score: number; handedness: string | null };
  tracking: { handId: string | null; continuity: string };
  geometry: ProcessedRecognition["geometry"];
  classifierAgreement: ProcessedRecognition["classifierAgreement"];
  validation: {
    phase: string;
    elapsedMs: number;
    progress: number;
    smoothedConfidence: number;
    resetReason: string;
  };
  critical: { stage: string; stabilityMs: number; resetReason: string };
  imageLandmarks: RecognitionResultLike["landmarks"][number] | null;
  worldLandmarks: NonNullable<RecognitionResultLike["worldLandmarks"]>[number] | null;
}

export class CalibrationTraceRecorder {
  private entries: CalibrationTraceEntry[] = [];

  constructor(private readonly maximumEntries = 1_200) {}

  record(
    result: RecognitionResultLike,
    processed: ProcessedRecognition,
    timestampMs: number,
  ): void {
    this.entries.push({
      timestampMs,
      classifier: {
        name: processed.rawGestureName,
        score: processed.rawConfidence,
        handedness: processed.rawHandedness,
      },
      tracking: { handId: processed.handId, continuity: processed.handContinuity },
      geometry: processed.geometry,
      classifierAgreement: processed.classifierAgreement,
      validation: {
        phase: processed.phase,
        elapsedMs: processed.elapsedMs,
        progress: processed.progress,
        smoothedConfidence: processed.smoothedConfidence,
        resetReason: processed.lastResetReason,
      },
      critical: {
        stage: processed.criticalStage,
        stabilityMs: processed.criticalStageStabilityMs,
        resetReason: processed.criticalResetReason,
      },
      imageLandmarks: result.landmarks[0] ?? null,
      worldLandmarks: result.worldLandmarks?.[0] ?? null,
    });
    if (this.entries.length > this.maximumEntries) {
      this.entries.splice(0, this.entries.length - this.maximumEntries);
    }
  }

  clear(): void {
    this.entries = [];
  }

  count(): number {
    return this.entries.length;
  }

  toJson(): string {
    return JSON.stringify({
      schemaVersion: 2,
      createdAt: new Date().toISOString(),
      containsImages: false,
      entries: this.entries,
    }, null, 2);
  }
}
