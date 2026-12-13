import { afterEach, describe, expect, it, vi } from "vitest";
import { ServiceClient, parseServiceMessage, serviceUrlFromSearch, type ServiceMessage } from "./serviceClient";

describe("serviceUrlFromSearch", () => {
  it("stays in browser mode unless the page opts in", () => {
    expect(serviceUrlFromSearch("")).toBeNull();
    expect(serviceUrlFromSearch("?source=browser")).toBeNull();
  });

  it("builds a loopback WebSocket URL with an optional port", () => {
    expect(serviceUrlFromSearch("?source=service")).toBe("ws://127.0.0.1:8765/ws");
    expect(serviceUrlFromSearch("?source=service&port=9000", "localhost")).toBe("ws://localhost:9000/ws");
    expect(serviceUrlFromSearch("?source=service&port=70000")).toBeNull();
  });

  it("never points at a non-loopback host", () => {
    expect(serviceUrlFromSearch("?source=service", "192.168.1.20")).toBe("ws://127.0.0.1:8765/ws");
    expect(serviceUrlFromSearch("?source=service", "evil.example")).toBe("ws://127.0.0.1:8765/ws");
  });
});

describe("parseServiceMessage", () => {
  it("accepts the service's incident and status messages", () => {
    const incidents = parseServiceMessage(JSON.stringify({
      type: "incidents",
      incidents: [{
        id: "a", timestamp: "2026-12-12T20:00:00.000Z", gesture: "Open Palm", trigger: "gesture",
        location: "Demo Zone · Station 01", status: "new", dispatch: "simulated", level: "standard",
      }],
    }));
    expect(incidents?.type).toBe("incidents");
    expect(parseServiceMessage('{"type":"status","running":true,"error":null}')?.type).toBe("status");
  });

  it("rejects malformed, unknown and non-simulated messages", () => {
    expect(parseServiceMessage("not json")).toBeNull();
    expect(parseServiceMessage('{"type":"surprise"}')).toBeNull();
    expect(parseServiceMessage('{"type":"hello","dispatch":"real"}')).toBeNull();
    expect(parseServiceMessage(JSON.stringify({
      type: "incidents",
      incidents: [{ id: "a", timestamp: "x", status: "new", dispatch: "emergency-services" }],
    }))).toBeNull();
    expect(parseServiceMessage('{"type":"state","processed":{},"frame":{"width":1,"height":1}}')).toBeNull();
  });
});

class FakeSocket {
  static created: FakeSocket[] = [];
  binaryType = "";
  readyState = 0;
  sent: string[] = [];
  onopen: ((event: unknown) => void) | null = null;
  onclose: ((event: unknown) => void) | null = null;
  onerror: ((event: unknown) => void) | null = null;
  onmessage: ((event: { data: unknown }) => void) | null = null;
  constructor(readonly url: string) {
    FakeSocket.created.push(this);
  }
  send(data: string) {
    this.sent.push(data);
  }
  close() {
    this.readyState = 3;
  }
  open() {
    this.readyState = 1;
    this.onopen?.({});
  }
  drop() {
    this.readyState = 3;
    this.onclose?.({});
  }
}

describe("ServiceClient", () => {
  afterEach(() => {
    FakeSocket.created = [];
    vi.useRealTimers();
  });

  const makeClient = () => {
    const messages: ServiceMessage[] = [];
    const previews: Blob[] = [];
    const connection: boolean[] = [];
    const client = new ServiceClient(
      "ws://127.0.0.1:8765/ws",
      {
        onMessage: (message) => messages.push(message),
        onPreview: (jpeg) => previews.push(jpeg),
        onConnectionChange: (connected) => connection.push(connected),
      },
      (url) => new FakeSocket(url),
    );
    return { client, messages, previews, connection };
  };

  it("subscribes to the preview on open and routes text and binary messages", () => {
    const { client, messages, previews, connection } = makeClient();
    client.connect();
    const socket = FakeSocket.created[0]!;
    expect(client.send({ type: "start" })).toBe(false);
    socket.open();
    expect(socket.sent).toEqual(['{"type":"subscribe-preview"}']);
    socket.onmessage?.({ data: '{"type":"status","running":false,"error":null}' });
    socket.onmessage?.({ data: '{"type":"bogus"}' });
    socket.onmessage?.({ data: new Blob([new Uint8Array([0xff, 0xd8])]) });
    expect(messages).toHaveLength(1);
    expect(previews).toHaveLength(1);
    expect(connection).toEqual([true]);
    expect(client.send({ type: "incident-action", id: "a", action: "resolve" })).toBe(true);
  });

  it("reconnects with backoff after the service drops, but not after close()", () => {
    vi.useFakeTimers();
    const { client, connection } = makeClient();
    client.connect();
    FakeSocket.created[0]!.drop();
    expect(connection).toEqual([false]);
    vi.advanceTimersByTime(499);
    expect(FakeSocket.created).toHaveLength(1);
    vi.advanceTimersByTime(1);
    expect(FakeSocket.created).toHaveLength(2);
    FakeSocket.created[1]!.drop();
    vi.advanceTimersByTime(999);
    expect(FakeSocket.created).toHaveLength(2);
    vi.advanceTimersByTime(1);
    expect(FakeSocket.created).toHaveLength(3);
    client.close();
    vi.advanceTimersByTime(10_000);
    expect(FakeSocket.created).toHaveLength(3);
  });
});
