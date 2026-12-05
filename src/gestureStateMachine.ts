export type ValidationPhase = "idle" | "validating" | "awaiting-release";

export type ResetReason =
  | "none"
  | "manual-reset"
  | "stale-frame"
  | "hand-changed"
  | "gesture-interrupted"
  | "conflicting-gesture"
  | "gesture-released"
  | "out-of-order-frame";

export interface GestureObservation {
  timestampMs: number;
  gestureName: string | null;
  confidence: number;
  handId: string | null;
}

export interface ValidationConfig {
  entryConfidenceThreshold: number;
  continuationConfidenceThreshold: number;
  conflictingGestureThreshold: number;
  confidenceSmoothingAlpha: number;
  confirmationMs: number;
  interruptionToleranceMs: number;
  staleFrameMs: number;
}

export interface ValidationSnapshot {
  phase: ValidationPhase;
  elapsedMs: number;
  progress: number;
  confirmedNow: boolean;
  smoothedConfidence: number;
  lastResetReason: ResetReason;
}

export const DEFAULT_VALIDATION_CONFIG: ValidationConfig = {
  entryConfidenceThreshold: 0.7,
  continuationConfidenceThreshold: 0.62,
  conflictingGestureThreshold: 0.7,
  confidenceSmoothingAlpha: 0.35,
  confirmationMs: 5_000,
  interruptionToleranceMs: 500,
  staleFrameMs: 500,
};

export class GestureValidationMachine {
  private phase: ValidationPhase = "idle";
  private accumulatedEvidenceMs = 0;
  private trackedHandId: string | null = null;
  private interruptionStartedAt: number | null = null;
  private releaseStartedAt: number | null = null;
  private lastFrameAt: number | null = null;
  private previousFrameWasEvidence = false;
  private smoothingHandId: string | null = null;
  private smoothedConfidence = 0;
  private hasSmoothedSample = false;
  private lastResetReason: ResetReason = "none";

  constructor(private readonly config: ValidationConfig = DEFAULT_VALIDATION_CONFIG) {}

  process(observation: GestureObservation): ValidationSnapshot {
    const now = observation.timestampMs;
    if (!Number.isFinite(now)) return this.snapshot(false);

    if (this.lastFrameAt !== null && now <= this.lastFrameAt) {
      this.lastResetReason = "out-of-order-frame";
      return this.snapshot(false);
    }

    const previousFrameAt = this.lastFrameAt;
    const frameGapMs = previousFrameAt === null ? 0 : now - previousFrameAt;
    const hasStaleGap = previousFrameAt !== null && frameGapMs > this.config.staleFrameMs;

    if (hasStaleGap) {
      if (this.phase === "validating") this.clearValidation("stale-frame");
      if (this.phase === "awaiting-release") this.releaseStartedAt = null;
      this.resetSmoothing();
    }
    this.lastFrameAt = now;

    const handChanged =
      this.phase === "validating" &&
      this.trackedHandId !== null &&
      observation.handId !== null &&
      observation.handId !== this.trackedHandId;

    if (handChanged) {
      this.clearValidation("hand-changed");
      this.resetSmoothing();
    }

    this.updateSmoothedConfidence(observation);
    const isOpenPalm = observation.gestureName === "Open_Palm" && observation.handId !== null;

    if (this.phase === "awaiting-release") {
      if (isOpenPalm) {
        this.releaseStartedAt = null;
      } else if (this.releaseStartedAt === null) {
        this.releaseStartedAt = now;
      } else if (now - this.releaseStartedAt >= this.config.interruptionToleranceMs) {
        this.phase = "idle";
        this.releaseStartedAt = null;
        this.accumulatedEvidenceMs = 0;
        this.lastResetReason = "gesture-released";
      }
      return this.snapshot(false);
    }

    const isConflictingGesture =
      observation.gestureName !== null &&
      observation.gestureName !== "Open_Palm" &&
      observation.confidence >= this.config.conflictingGestureThreshold;

    if (this.phase === "validating" && isConflictingGesture) {
      this.clearValidation("conflicting-gesture");
      return this.snapshot(false);
    }

    if (this.phase === "idle") {
      const canEnter =
        isOpenPalm && this.smoothedConfidence >= this.config.entryConfidenceThreshold;
      if (canEnter) {
        this.phase = "validating";
        this.trackedHandId = observation.handId;
        this.interruptionStartedAt = null;
        this.previousFrameWasEvidence = true;
      }
      return this.snapshot(false);
    }

    const isContinuationEvidence =
      isOpenPalm &&
      observation.handId === this.trackedHandId &&
      this.smoothedConfidence >= this.config.continuationConfidenceThreshold;

    if (isContinuationEvidence) {
      if (this.previousFrameWasEvidence && !hasStaleGap) {
        this.accumulatedEvidenceMs += frameGapMs;
      }
      this.previousFrameWasEvidence = true;
      this.interruptionStartedAt = null;

      if (this.accumulatedEvidenceMs >= this.config.confirmationMs) {
        this.accumulatedEvidenceMs = this.config.confirmationMs;
        this.phase = "awaiting-release";
        this.trackedHandId = null;
        this.previousFrameWasEvidence = false;
        return this.snapshot(true);
      }
    } else {
      this.previousFrameWasEvidence = false;
      if (this.interruptionStartedAt === null) this.interruptionStartedAt = now;
      if (now - this.interruptionStartedAt >= this.config.interruptionToleranceMs) {
        this.clearValidation("gesture-interrupted");
      }
    }

    return this.snapshot(false);
  }

  reset(): ValidationSnapshot {
    this.phase = "idle";
    this.accumulatedEvidenceMs = 0;
    this.trackedHandId = null;
    this.interruptionStartedAt = null;
    this.releaseStartedAt = null;
    this.lastFrameAt = null;
    this.previousFrameWasEvidence = false;
    this.resetSmoothing();
    this.lastResetReason = "manual-reset";
    return this.snapshot(false);
  }

  private clearValidation(reason: ResetReason): void {
    this.phase = "idle";
    this.accumulatedEvidenceMs = 0;
    this.trackedHandId = null;
    this.interruptionStartedAt = null;
    this.previousFrameWasEvidence = false;
    this.lastResetReason = reason;
  }

  private updateSmoothedConfidence(observation: GestureObservation): void {
    if (observation.gestureName !== "Open_Palm" || observation.handId === null) {
      this.resetSmoothing();
      return;
    }

    if (observation.handId !== this.smoothingHandId || !this.hasSmoothedSample) {
      this.smoothedConfidence = observation.confidence;
      this.smoothingHandId = observation.handId;
      this.hasSmoothedSample = true;
      return;
    }

    const alpha = this.config.confidenceSmoothingAlpha;
    this.smoothedConfidence =
      alpha * observation.confidence + (1 - alpha) * this.smoothedConfidence;
  }

  private resetSmoothing(): void {
    this.smoothedConfidence = 0;
    this.smoothingHandId = null;
    this.hasSmoothedSample = false;
  }

  private snapshot(confirmedNow: boolean): ValidationSnapshot {
    const elapsedMs = this.phase === "awaiting-release"
      ? this.config.confirmationMs
      : this.accumulatedEvidenceMs;
    return {
      phase: this.phase,
      elapsedMs,
      progress: Math.min(1, elapsedMs / this.config.confirmationMs),
      confirmedNow,
      smoothedConfidence: this.smoothedConfidence,
      lastResetReason: this.lastResetReason,
    };
  }
}
