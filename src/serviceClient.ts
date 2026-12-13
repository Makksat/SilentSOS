// Optional connection to the local Python core service (service/).
//
// Opt-in with `?source=service` (default port 8765) or `?source=service&port=NNNN`.
// The service runs on this machine only; this client accepts loopback URLs only.
// Without the parameter the app keeps its in-browser MediaPipe pipeline.
import type { Incident } from "./incidentHistory";
import type { ProcessedRecognition } from "./recognitionPipeline";

export const DEFAULT_SERVICE_PORT = 8765;

export interface ServiceMetrics {
  fps: number | null;
  latencyMs: number | null;
  totalMs: number | null;
}

export type ServiceMessage =
  | { type: "hello"; version: string; dispatch: "simulated" }
  | { type: "status"; running: boolean; error: string | null; reason?: string }
  | {
      type: "state";
      timestampMs: number;
      processed: ProcessedRecognition;
      landmarks: Array<{ x: number; y: number }> | null;
      frame: { width: number; height: number };
      metrics: ServiceMetrics;
    }
  | { type: "incidents"; incidents: Incident[] }
  | { type: "error"; message: string };

export type ServiceCommand =
  | { type: "start" }
  | { type: "stop" }
  | { type: "subscribe-preview" }
  | { type: "manual-critical" }
  | { type: "incident-action"; id: string; action: "acknowledge" | "resolve" };

const LOOPBACK_HOSTS = new Set(["127.0.0.1", "localhost", "[::1]"]);

/** Returns the service WebSocket URL when the page opted in, otherwise null. */
export function serviceUrlFromSearch(search: string, pageHostname = "127.0.0.1"): string | null {
  const params = new URLSearchParams(search);
  if (params.get("source") !== "service") return null;
  const port = Number(params.get("port") ?? DEFAULT_SERVICE_PORT);
  if (!Number.isInteger(port) || port < 1 || port > 65_535) return null;
  const host = LOOPBACK_HOSTS.has(pageHostname) ? pageHostname : "127.0.0.1";
  return `ws://${host}:${port}/ws`;
}

const isObject = (value: unknown): value is Record<string, unknown> =>
  typeof value === "object" && value !== null && !Array.isArray(value);

function isIncident(value: unknown): value is Incident {
  return isObject(value) &&
    typeof value.id === "string" &&
    typeof value.timestamp === "string" &&
    (value.status === "new" || value.status === "acknowledged" || value.status === "resolved") &&
    value.dispatch === "simulated" &&
    (value.level === undefined || value.level === "standard" || value.level === "critical");
}

/** Validates one JSON text message. Unknown or malformed messages return null. */
export function parseServiceMessage(raw: string): ServiceMessage | null {
  let value: unknown;
  try {
    value = JSON.parse(raw);
  } catch {
    return null;
  }
  if (!isObject(value)) return null;
  switch (value.type) {
    case "hello":
      return value.dispatch === "simulated" ? value as ServiceMessage : null;
    case "status":
      return typeof value.running === "boolean" ? value as ServiceMessage : null;
    case "state": {
      const processed = value.processed;
      const frame = value.frame;
      if (!isObject(processed) || !isObject(processed.geometry) || typeof processed.phase !== "string") return null;
      if (!isObject(frame) || typeof frame.width !== "number" || typeof frame.height !== "number") return null;
      if (value.landmarks !== null && !Array.isArray(value.landmarks)) return null;
      return value as ServiceMessage;
    }
    case "incidents":
      return Array.isArray(value.incidents) && value.incidents.every(isIncident) ? value as ServiceMessage : null;
    case "error":
      return typeof value.message === "string" ? value as ServiceMessage : null;
    default:
      return null;
  }
}

export interface ServiceHandlers {
  onMessage(message: ServiceMessage): void;
  onPreview(jpeg: Blob): void;
  onConnectionChange(connected: boolean): void;
}

interface SocketLike {
  binaryType: string;
  readyState: number;
  onopen: ((event: unknown) => void) | null;
  onclose: ((event: unknown) => void) | null;
  onerror: ((event: unknown) => void) | null;
  onmessage: ((event: { data: unknown }) => void) | null;
  send(data: string): void;
  close(): void;
}

type SocketFactory = (url: string) => SocketLike;

const OPEN = 1;

export class ServiceClient {
  private socket: SocketLike | null = null;
  private retryTimer: ReturnType<typeof setTimeout> | null = null;
  private retryDelayMs = 500;
  private closedByUser = false;

  constructor(
    private readonly url: string,
    private readonly handlers: ServiceHandlers,
    private readonly createSocket: SocketFactory = (url) => new WebSocket(url) as unknown as SocketLike,
    private readonly maximumRetryDelayMs = 5_000,
  ) {}

  connect(): void {
    this.closedByUser = false;
    const socket = this.createSocket(this.url);
    socket.binaryType = "blob";
    socket.onopen = () => {
      this.retryDelayMs = 500;
      this.handlers.onConnectionChange(true);
      this.send({ type: "subscribe-preview" });
    };
    socket.onmessage = (event) => {
      if (typeof event.data === "string") {
        const message = parseServiceMessage(event.data);
        if (message) this.handlers.onMessage(message);
      } else if (event.data instanceof Blob) {
        this.handlers.onPreview(event.data);
      }
    };
    socket.onclose = () => {
      this.socket = null;
      this.handlers.onConnectionChange(false);
      if (!this.closedByUser) this.scheduleReconnect();
    };
    socket.onerror = () => {
      // onclose follows and handles the retry.
    };
    this.socket = socket;
  }

  send(command: ServiceCommand): boolean {
    if (!this.socket || this.socket.readyState !== OPEN) return false;
    this.socket.send(JSON.stringify(command));
    return true;
  }

  close(): void {
    this.closedByUser = true;
    if (this.retryTimer !== null) clearTimeout(this.retryTimer);
    this.retryTimer = null;
    this.socket?.close();
    this.socket = null;
  }

  private scheduleReconnect(): void {
    if (this.retryTimer !== null) return;
    const delay = this.retryDelayMs;
    this.retryDelayMs = Math.min(this.maximumRetryDelayMs, this.retryDelayMs * 2);
    this.retryTimer = setTimeout(() => {
      this.retryTimer = null;
      this.connect();
    }, delay);
  }
}
