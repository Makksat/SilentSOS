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

export class SingleHandTracker {
  private current: TrackedHand | null = null;
  private nextId = 1;

  constructor(
    private readonly missingToleranceMs = 300,
    private readonly maximumWristDistance = 0.35,
  ) {}

  identify(timestampMs: number, handedness: string, wrist: WristPoint): string {
    const isSameHand =
      this.current !== null &&
      timestampMs - this.current.lastSeenAt <= this.missingToleranceMs &&
      this.current.handedness === handedness &&
      Math.hypot(wrist.x - this.current.wrist.x, wrist.y - this.current.wrist.y) <=
        this.maximumWristDistance;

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
    return updated.id;
  }

  markMissing(timestampMs: number): void {
    if (this.current && timestampMs - this.current.lastSeenAt > this.missingToleranceMs) {
      this.current = null;
    }
  }

  reset(): void {
    this.current = null;
  }
}
