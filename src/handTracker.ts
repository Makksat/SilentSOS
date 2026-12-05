interface WristPoint {
  x: number;
  y: number;
}

interface TrackedHand {
  id: string;
  handedness: string;
  wrist: WristPoint;
  lastSeenAt: number;
}

export type HandContinuity = "new" | "continued" | "changed" | "missing" | "lost";

export interface HandIdentity {
  id: string;
  continuity: HandContinuity;
}

export class SingleHandTracker {
  private current: TrackedHand | null = null;
  private nextId = 1;

  constructor(
    private readonly missingToleranceMs = 500,
    private readonly maximumWristDistance = 0.45,
    private readonly handednessFlipDistance = 0.18,
  ) {}

  identify(timestampMs: number, handedness: string, wrist: WristPoint): HandIdentity {
    const hadTrackedHand = this.current !== null;
    const wristDistance = this.current
      ? Math.hypot(wrist.x - this.current.wrist.x, wrist.y - this.current.wrist.y)
      : Number.POSITIVE_INFINITY;
    const handednessIsContinuous =
      this.current?.handedness === handedness || wristDistance <= this.handednessFlipDistance;
    const isSameHand =
      this.current !== null &&
      timestampMs - this.current.lastSeenAt <= this.missingToleranceMs &&
      handednessIsContinuous &&
      wristDistance <= this.maximumWristDistance;

    let updated: TrackedHand;
    if (!isSameHand || this.current === null) {
      updated = {
        id: `hand-${this.nextId++}`,
        handedness,
        wrist,
        lastSeenAt: timestampMs,
      };
    } else {
      updated = {
        id: this.current.id,
        handedness: this.current.handedness,
        wrist,
        lastSeenAt: timestampMs,
      };
    }

    this.current = updated;
    return {
      id: updated.id,
      continuity: isSameHand ? "continued" : hadTrackedHand ? "changed" : "new",
    };
  }

  markMissing(timestampMs: number): HandContinuity {
    if (this.current && timestampMs - this.current.lastSeenAt > this.missingToleranceMs) {
      this.current = null;
      return "lost";
    }
    return "missing";
  }

  reset(): void {
    this.current = null;
  }
}
