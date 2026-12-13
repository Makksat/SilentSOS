import {
  GestureValidationMachine,
  type ValidationSnapshot,
} from "./gestureStateMachine";
import {
  SingleHandTracker,
  type HandContinuity,
} from "./handTracker";
import {
  classifyHandGeometry,
  type HandGeometryResult,
} from "./handGeometry";
import {
  CriticalSequenceMachine,
  type CriticalSequenceStage,
} from "./criticalSequence";

export interface RecognitionResultLike {
  gestures: Array<Array<{ categoryName?: string; score?: number }>>;
  landmarks: Array<Array<{ x: number; y: number; z?: number }>>;
  worldLandmarks?: Array<Array<{ x: number; y: number; z?: number }>>;
  handedness: Array<Array<{ categoryName?: string }>>;
}

export interface ProcessedRecognition extends ValidationSnapshot {
  rawGestureName: string | null;
  rawConfidence: number;
  rawHandedness: string | null;
  handId: string | null;
  handContinuity: HandContinuity;
  geometry: HandGeometryResult;
  classifierAgreement: "unavailable" | "agree" | "geometry-support" | "contradictory" | "classifier-only";
  criticalStage: CriticalSequenceStage;
  criticalPreviousStage: CriticalSequenceStage;
  criticalConfirmedNow: boolean;
  criticalStageStabilityMs: number;
  criticalSequenceRemainingMs: number;
  criticalResetReason: string;
}

export class GestureRecognitionPipeline {
  private readonly validationMachine = new GestureValidationMachine();
  private readonly handTracker = new SingleHandTracker();
  private readonly criticalSequenceMachine = new CriticalSequenceMachine();

  processResult(
    result: RecognitionResultLike,
    timestampMs: number,
    imageAspectRatio = 1,
  ): ProcessedRecognition {
    const topGesture = result.gestures[0]?.[0];
    const wrist = result.landmarks[0]?.[0];
    const rawHandedness = result.handedness[0]?.[0]?.categoryName ?? null;
    const rawGestureName = topGesture?.categoryName ?? null;
    const rawConfidence = topGesture?.score ?? 0;
    const worldLandmarks = result.worldLandmarks?.[0];
    const geometry = worldLandmarks?.length === 21
      ? classifyHandGeometry(worldLandmarks, { source: "world" })
      : classifyHandGeometry(result.landmarks[0] ?? [], { imageAspectRatio, source: "image" });

    let handId: string | null = null;
    let handContinuity: HandContinuity;
    if (wrist) {
      const identity = this.handTracker.identify(timestampMs, rawHandedness ?? "Unknown", wrist);
      handId = identity.id;
      handContinuity = identity.continuity;
    } else {
      handContinuity = this.handTracker.markMissing(timestampMs);
    }

    const classifierIsConflicting =
      rawGestureName !== null &&
      rawGestureName !== "None" &&
      rawGestureName !== "Open_Palm" &&
      rawConfidence >= 0.7;
    let criticalPose = geometry.pose;
    if (
      (geometry.pose === "open-palm" && classifierIsConflicting) ||
      (geometry.pose === "closed-fist" && !(rawGestureName === "Closed_Fist" && rawConfidence >= 0.5))
    ) {
      criticalPose = "uncertain";
    }
    const critical = this.criticalSequenceMachine.process({
      timestampMs,
      handId,
      pose: criticalPose,
    });
    let classifierAgreement: ProcessedRecognition["classifierAgreement"] = geometry.available
      ? "classifier-only"
      : "unavailable";
    let effectiveGestureName = rawGestureName;
    let effectiveConfidence = rawConfidence;

    // The standard request accepts any raised open palm: four extended fingers,
    // whether the thumb is spread or held flat against them. Only the critical
    // sequence distinguishes the thumb position.
    const palmGeometry = geometry.pose === "open-palm" || geometry.pose === "thumb-folded";
    if (palmGeometry) {
      if (classifierIsConflicting) {
        classifierAgreement = "contradictory";
      } else if (rawGestureName === "Open_Palm") {
        classifierAgreement = rawConfidence >= 0.7 ? "agree" : "geometry-support";
        if (geometry.geometryQuality >= 0.7) effectiveConfidence = Math.max(rawConfidence, 0.72);
      } else if (geometry.geometryQuality >= 0.7) {
        classifierAgreement = "geometry-support";
        effectiveGestureName = "Open_Palm";
        effectiveConfidence = 0.72;
      }
    } else if (geometry.available && rawGestureName === "Open_Palm") {
      classifierAgreement = "contradictory";
    }

    if (critical.overridesStandard) {
      effectiveGestureName = "Critical_Sequence";
      effectiveConfidence = 1;
    }

    const snapshot = this.validationMachine.process({
      timestampMs,
      gestureName: effectiveGestureName,
      confidence: effectiveConfidence,
      handId,
    });

    return {
      ...snapshot,
      rawGestureName,
      rawConfidence,
      rawHandedness,
      handId,
      handContinuity,
      geometry,
      classifierAgreement,
      criticalStage: critical.stage,
      criticalPreviousStage: critical.previousStage,
      criticalConfirmedNow: critical.confirmedNow,
      criticalStageStabilityMs: critical.stageStabilityMs,
      criticalSequenceRemainingMs: critical.sequenceRemainingMs,
      criticalResetReason: critical.resetReason,
    };
  }

  reset(): void {
    this.validationMachine.reset();
    this.handTracker.reset();
    this.criticalSequenceMachine.reset();
  }
}
