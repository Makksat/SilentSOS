import type { GeometricHandPose } from "./handGeometry";

export type CriticalSequenceStage = "idle" | "open-palm" | "thumb-folded" | "completed";

export interface CriticalSequenceObservation {
  timestampMs: number;
  handId: string | null;
  pose: GeometricHandPose;
}

export interface CriticalSequenceSnapshot {
  stage: CriticalSequenceStage;
  previousStage: CriticalSequenceStage;
  confirmedNow: boolean;
  overridesStandard: boolean;
  resetReason: string;
  candidatePose: GeometricHandPose | null;
  stageStabilityMs: number;
  sequenceElapsedMs: number;
  sequenceRemainingMs: number;
}

export class CriticalSequenceMachine {
  private stage: CriticalSequenceStage = "idle";
  private previousStage: CriticalSequenceStage = "idle";
  private handId: string | null = null;
  private sequenceStartedAt: number | null = null;
  private candidatePose: GeometricHandPose | null = null;
  private candidateStartedAt: number | null = null;
  private interruptionStartedAt: number | null = null;
  private lastFrameAt: number | null = null;
  private resetReason = "none";

  constructor(
    private readonly stableStageMs = 250,
    private readonly sequenceWindowMs = 10_000,
    private readonly interruptionToleranceMs = 700,
  ) {}

  process(observation: CriticalSequenceObservation): CriticalSequenceSnapshot {
    const now = observation.timestampMs;
    if (!Number.isFinite(now) || (this.lastFrameAt !== null && now <= this.lastFrameAt)) {
      return this.snapshot(false);
    }
    if (this.lastFrameAt !== null && now - this.lastFrameAt > this.interruptionToleranceMs) {
      this.reset("stale-frame");
    }
    this.lastFrameAt = now;

    if (this.stage === "completed") {
      if (observation.pose === "closed-fist" && observation.handId !== null) {
        this.interruptionStartedAt = null;
      } else if (this.interruptionStartedAt === null) {
        this.interruptionStartedAt = now;
      } else if (now - this.interruptionStartedAt >= this.interruptionToleranceMs) {
        this.reset("released");
      }
      return this.snapshot(false);
    }

    if (this.handId !== null && observation.handId !== null && observation.handId !== this.handId) {
      this.reset("hand-changed");
    }
    if (
      this.sequenceStartedAt !== null &&
      now - this.sequenceStartedAt > this.sequenceWindowMs
    ) {
      this.reset("sequence-timeout");
    }

    if (this.stage === "idle") {
      if (observation.pose === "open-palm" && observation.handId !== null) {
        if (this.stableCandidate("open-palm", now)) {
          this.previousStage = this.stage;
          this.stage = "open-palm";
          this.handId = observation.handId;
          this.sequenceStartedAt = this.candidateStartedAt;
          this.clearCandidate();
        }
      } else {
        this.clearCandidate();
      }
      return this.snapshot(false);
    }

    if (observation.handId !== this.handId) {
      return this.handleInterruption(now, "hand-lost");
    }

    if (this.stage === "open-palm") {
      if (observation.pose === "thumb-folded") {
        this.interruptionStartedAt = null;
        if (this.stableCandidate("thumb-folded", now)) {
          this.previousStage = this.stage;
          this.stage = "thumb-folded";
          this.clearCandidate();
        }
      } else if (observation.pose === "open-palm") {
        this.interruptionStartedAt = null;
        this.clearCandidate();
      } else if (observation.pose === "closed-fist") {
        return this.handleInterruption(now, "thumb-stage-not-observed");
      } else {
        return this.handleInterruption(now, "uncertain-pose");
      }
      return this.snapshot(false);
    }

    if (observation.pose === "closed-fist") {
      this.interruptionStartedAt = null;
      if (this.stableCandidate("closed-fist", now)) {
        this.previousStage = this.stage;
        this.stage = "completed";
        this.clearCandidate();
        return this.snapshot(true);
      }
    } else if (observation.pose === "thumb-folded") {
      this.interruptionStartedAt = null;
      this.clearCandidate();
    } else if (observation.pose === "open-palm") {
      return this.handleInterruption(now, "sequence-reversed");
    } else {
      return this.handleInterruption(now, "uncertain-pose");
    }
    return this.snapshot(false);
  }

  reset(reason = "manual-reset"): void {
    if (this.stage !== "idle") this.previousStage = this.stage;
    this.stage = "idle";
    this.handId = null;
    this.sequenceStartedAt = null;
    this.clearCandidate();
    this.interruptionStartedAt = null;
    this.resetReason = reason;
  }

  private stableCandidate(pose: GeometricHandPose, now: number): boolean {
    if (this.candidatePose !== pose) {
      this.candidatePose = pose;
      this.candidateStartedAt = now;
      return false;
    }
    return this.candidateStartedAt !== null && now - this.candidateStartedAt >= this.stableStageMs;
  }

  private handleInterruption(now: number, reason: string): CriticalSequenceSnapshot {
    this.clearCandidate();
    if (this.interruptionStartedAt === null) this.interruptionStartedAt = now;
    if (now - this.interruptionStartedAt >= this.interruptionToleranceMs) this.reset(reason);
    return this.snapshot(false);
  }

  private clearCandidate(): void {
    this.candidatePose = null;
    this.candidateStartedAt = null;
  }

  private snapshot(confirmedNow: boolean): CriticalSequenceSnapshot {
    const now = this.lastFrameAt ?? 0;
    const sequenceElapsedMs = this.sequenceStartedAt === null
      ? 0
      : Math.max(0, now - this.sequenceStartedAt);
    return {
      stage: this.stage,
      previousStage: this.previousStage,
      confirmedNow,
      // Only a completed sequence replaces the standard signal. An in-progress
      // thumb-folded stage must never cancel an open-palm countdown: a relaxed
      // thumb near the fold threshold would otherwise reset it repeatedly.
      overridesStandard: this.stage === "completed",
      resetReason: this.resetReason,
      candidatePose: this.candidatePose,
      stageStabilityMs: this.candidateStartedAt === null ? 0 : Math.max(0, now - this.candidateStartedAt),
      sequenceElapsedMs,
      sequenceRemainingMs: this.sequenceStartedAt === null
        ? this.sequenceWindowMs
        : Math.max(0, this.sequenceWindowMs - sequenceElapsedMs),
    };
  }
}
