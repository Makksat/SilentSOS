export type ValidationPhase = "idle" | "validating" | "awaiting-release";

export interface GestureObservation {
  timestampMs: number;
  gestureName: string | null;
  confidence: number;
  handId: string | null;
}

export interface ValidationConfig {
  confidenceThreshold: number;
  confirmationMs: number;
  interruptionToleranceMs: number;
  staleFrameMs: number;
}

export interface ValidationSnapshot {
  phase: ValidationPhase;
  elapsedMs: number;
  progress: number;
  confirmedNow: boolean;
}

export const DEFAULT_VALIDATION_CONFIG: ValidationConfig = {
  confidenceThreshold: 0.8,
  confirmationMs: 5_000,
  interruptionToleranceMs: 300,
  staleFrameMs: 300,
};

export class GestureValidationMachine {
  private phase: ValidationPhase = "idle";
  private validationStartedAt: number | null = null;
  private trackedHandId: string | null = null;
  private interruptionStartedAt: number | null = null;
  private releaseStartedAt: number | null = null;
  private lastFrameAt: number | null = null;

  constructor(private readonly config: ValidationConfig = DEFAULT_VALIDATION_CONFIG) {}

  process(observation: GestureObservation): ValidationSnapshot {
    const now = observation.timestampMs;
    if (!Number.isFinite(now)) return this.snapshot(false, this.lastFrameAt ?? 0);

    if (this.lastFrameAt !== null && now <= this.lastFrameAt) {
      return this.snapshot(false, this.lastFrameAt);
    }

    const hasStaleGap =
      this.lastFrameAt !== null && now - this.lastFrameAt > this.config.staleFrameMs;
    if (hasStaleGap) {
      if (this.phase === "validating") this.clearValidation();
      if (this.phase === "awaiting-release") this.releaseStartedAt = null;
    }
    this.lastFrameAt = now;

    const isValid =
      observation.gestureName === "Open_Palm" &&
      observation.confidence >= this.config.confidenceThreshold &&
      observation.handId !== null;

    if (this.phase === "awaiting-release") {
      if (isValid) {
        this.releaseStartedAt = null;
      } else if (this.releaseStartedAt === null) {
        this.releaseStartedAt = now;
      } else if (now - this.releaseStartedAt >= this.config.interruptionToleranceMs) {
        this.phase = "idle";
        this.releaseStartedAt = null;
      }
      return this.snapshot(false, now);
    }

    if (!isValid) {
      if (this.phase === "validating") {
        if (this.interruptionStartedAt === null) this.interruptionStartedAt = now;
        if (now - this.interruptionStartedAt > this.config.interruptionToleranceMs) {
          this.clearValidation();
        }
      }
      return this.snapshot(false, now);
    }

    if (this.phase === "idle" || observation.handId !== this.trackedHandId) {
      this.phase = "validating";
      this.validationStartedAt = now;
      this.trackedHandId = observation.handId;
      this.interruptionStartedAt = null;
      return this.snapshot(false, now);
    }

    this.interruptionStartedAt = null;
    const elapsed = now - (this.validationStartedAt ?? now);
    if (elapsed >= this.config.confirmationMs) {
      this.phase = "awaiting-release";
      this.validationStartedAt = null;
      this.trackedHandId = null;
      return this.snapshot(true, now);
    }

    return this.snapshot(false, now);
  }

  reset(): ValidationSnapshot {
    this.phase = "idle";
    this.validationStartedAt = null;
    this.trackedHandId = null;
    this.interruptionStartedAt = null;
    this.releaseStartedAt = null;
    this.lastFrameAt = null;
    return this.snapshot(false, 0);
  }

  private clearValidation(): void {
    this.phase = "idle";
    this.validationStartedAt = null;
    this.trackedHandId = null;
    this.interruptionStartedAt = null;
  }

  private snapshot(confirmedNow: boolean, now: number): ValidationSnapshot {
    const elapsedMs =
      this.phase === "validating" && this.validationStartedAt !== null
        ? Math.max(0, now - this.validationStartedAt)
        : this.phase === "awaiting-release"
          ? this.config.confirmationMs
          : 0;
    return {
      phase: this.phase,
      elapsedMs,
      progress: Math.min(1, elapsedMs / this.config.confirmationMs),
      confirmedNow,
    };
  }
}
