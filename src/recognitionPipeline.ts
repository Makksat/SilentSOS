import {
  GestureValidationMachine,
  type ValidationSnapshot,
} from "./gestureStateMachine";
import {
  SingleHandTracker,
  type HandContinuity,
} from "./handTracker";

export interface RecognitionResultLike {
  gestures: Array<Array<{ categoryName?: string; score?: number }>>;
  landmarks: Array<Array<{ x: number; y: number }>>;
  handedness: Array<Array<{ categoryName?: string }>>;
}

export interface ProcessedRecognition extends ValidationSnapshot {
  rawGestureName: string | null;
  rawConfidence: number;
  rawHandedness: string | null;
  handId: string | null;
  handContinuity: HandContinuity;
}

export class GestureRecognitionPipeline {
  private readonly validationMachine = new GestureValidationMachine();
  private readonly handTracker = new SingleHandTracker();

  processResult(result: RecognitionResultLike, timestampMs: number): ProcessedRecognition {
    const topGesture = result.gestures[0]?.[0];
    const wrist = result.landmarks[0]?.[0];
    const rawHandedness = result.handedness[0]?.[0]?.categoryName ?? null;
    const rawGestureName = topGesture?.categoryName ?? null;
    const rawConfidence = topGesture?.score ?? 0;

    let handId: string | null = null;
    let handContinuity: HandContinuity;
    if (wrist) {
      const identity = this.handTracker.identify(timestampMs, rawHandedness ?? "Unknown", wrist);
      handId = identity.id;
      handContinuity = identity.continuity;
    } else {
      handContinuity = this.handTracker.markMissing(timestampMs);
    }

    const snapshot = this.validationMachine.process({
      timestampMs,
      gestureName: rawGestureName,
      confidence: rawConfidence,
      handId,
    });

    return {
      ...snapshot,
      rawGestureName,
      rawConfidence,
      rawHandedness,
      handId,
      handContinuity,
    };
  }

  reset(): void {
    this.validationMachine.reset();
    this.handTracker.reset();
  }
}
