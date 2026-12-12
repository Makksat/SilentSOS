"""Local API for the operator screen: WebSocket /ws plus read-only HTTP GET.

Binds 127.0.0.1 only. WebSocket connections from browsers are accepted only
from allowed local origins (default: the Vite dev/preview server), so other
web pages cannot read the camera preview or drive the service.

HTTP:  GET /health   GET /incidents   GET /metrics
WS  /ws  server -> client JSON: hello, status, state, incidents, error;
         binary messages: JPEG preview frames (only after "subscribe-preview").
         client -> server JSON: start, stop, subscribe-preview,
         incident-action {id, action: acknowledge|resolve}, manual-critical.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from http import HTTPStatus
from typing import Any, Callable, Optional

import cv2
import psutil
from websockets.asyncio.server import ServerConnection, broadcast, serve
from websockets.datastructures import Headers
from websockets.exceptions import ConnectionClosed
from websockets.http11 import Request, Response

from . import __version__
from .capture import CameraError, FrameSource
from .engine import Engine
from .incidents import IncidentStore

log = logging.getLogger("silentsos.server")

DEFAULT_ORIGINS = (
    "http://127.0.0.1:5173",
    "http://localhost:5173",
    "http://127.0.0.1:4173",
    "http://localhost:4173",
)
PREVIEW_INTERVAL_S = 0.1
PREVIEW_JPEG_QUALITY = 70


class Service:
    def __init__(
        self,
        engine_factory: Callable[[Callable[[dict[str, Any]], None]], Engine],
        source_factory: Callable[[], FrameSource],
        incidents: IncidentStore,
        allowed_origins: tuple[str, ...] = DEFAULT_ORIGINS,
    ) -> None:
        self._source_factory = source_factory
        self._incidents = incidents
        self._allowed_origins = allowed_origins
        self._clients: set[ServerConnection] = set()
        self._preview_clients: set[ServerConnection] = set()
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._process = psutil.Process(os.getpid())
        self._process.cpu_percent(None)
        self._started_at = time.monotonic()
        self.engine = engine_factory(self._emit_threadsafe)

    # Events -----------------------------------------------------------------
    def _emit_threadsafe(self, event: dict[str, Any]) -> None:
        if self._loop is not None:
            self._loop.call_soon_threadsafe(self._broadcast_json, event)

    def _broadcast_json(self, event: dict[str, Any]) -> None:
        if self._clients:
            broadcast(self._clients, json.dumps(event))

    def _incidents_event(self) -> dict[str, Any]:
        return {"type": "incidents", "incidents": [i.to_wire() for i in self._incidents.list()]}

    # HTTP ---------------------------------------------------------------------
    def _cors(self, request: Request) -> list[tuple[str, str]]:
        origin = request.headers.get("Origin")
        return [("Access-Control-Allow-Origin", origin), ("Vary", "Origin")] if origin in self._allowed_origins else []

    def _json_response(self, request: Request, status: HTTPStatus, payload: Any) -> Response:
        body = json.dumps(payload).encode()
        headers = Headers(
            [("Content-Type", "application/json"), ("Content-Length", str(len(body))), ("Cache-Control", "no-store")]
            + self._cors(request)
        )
        return Response(status.value, status.phrase, headers, body)

    def metrics(self) -> dict[str, Any]:
        memory = self._process.memory_info()
        return {
            "engine": self.engine.metrics.snapshot(),
            "framesProcessed": self.engine.metrics.frames_processed,
            "process": {"cpuPercent": self._process.cpu_percent(None), "rssMb": memory.rss / 2**20},
            "uptimeS": time.monotonic() - self._started_at,
        }

    async def process_request(self, connection: ServerConnection, request: Request) -> Optional[Response]:
        path = request.path.split("?", 1)[0]
        if path == "/ws":
            origin = request.headers.get("Origin")
            if origin is not None and origin not in self._allowed_origins:
                return self._json_response(request, HTTPStatus.FORBIDDEN, {"error": "origin not allowed"})
            return None
        if path == "/health":
            return self._json_response(
                request, HTTPStatus.OK, {"ok": True, "version": __version__, **self.engine.status()}
            )
        if path == "/incidents":
            return self._json_response(request, HTTPStatus.OK, self._incidents_event()["incidents"])
        if path == "/metrics":
            return self._json_response(request, HTTPStatus.OK, self.metrics())
        return self._json_response(request, HTTPStatus.NOT_FOUND, {"error": "not found"})

    # WebSocket ------------------------------------------------------------------
    async def handler(self, connection: ServerConnection) -> None:
        self._clients.add(connection)
        try:
            await connection.send(json.dumps({"type": "hello", "version": __version__, "dispatch": "simulated"}))
            await connection.send(json.dumps({"type": "status", **self.engine.status()}))
            await connection.send(json.dumps(self._incidents_event()))
            async for message in connection:
                if isinstance(message, bytes):
                    continue
                await self._handle_command(connection, message)
        finally:
            self._clients.discard(connection)
            self._preview_clients.discard(connection)

    async def _send(self, connection: ServerConnection, payload: dict[str, Any]) -> None:
        """Reply to one client; a client that already left is not an error."""
        try:
            await connection.send(json.dumps(payload))
        except ConnectionClosed:
            pass

    async def _handle_command(self, connection: ServerConnection, raw: str) -> None:
        try:
            command = json.loads(raw)
            kind = command.get("type")
        except (json.JSONDecodeError, AttributeError):
            await self._send(connection, {"type": "error", "message": "invalid command"})
            return

        if kind == "start":
            try:
                await asyncio.to_thread(self.engine.start, self._source_factory())
            except CameraError as error:
                await self._send(connection, {"type": "error", "message": str(error)})
                self._broadcast_json({"type": "status", **self.engine.status(), "reason": "Unable to start"})
            except Exception as error:  # noqa: BLE001 - report any start failure instead of dropping the socket
                log.exception("start failed")
                await self._send(connection, {"type": "error", "message": f"Monitoring could not start: {error}"})
                self._broadcast_json({"type": "status", **self.engine.status(), "reason": "Unable to start"})
        elif kind == "stop":
            await asyncio.to_thread(self.engine.stop, "Monitoring stopped")
        elif kind == "subscribe-preview":
            self._preview_clients.add(connection)
        elif kind == "unsubscribe-preview":
            self._preview_clients.discard(connection)
        elif kind == "incident-action":
            incident_id, action = command.get("id"), command.get("action")
            if action == "acknowledge":
                self._incidents.acknowledge(str(incident_id))
            elif action == "resolve":
                self._incidents.resolve(str(incident_id))
            self._broadcast_json(self._incidents_event())
        elif kind == "manual-critical":
            self._incidents.confirm_critical("manual")
            self._broadcast_json(self._incidents_event())
        else:
            await self._send(connection, {"type": "error", "message": f"unknown command: {kind}"})

    async def _preview_loop(self) -> None:
        last_sequence = -1
        while True:
            await asyncio.sleep(PREVIEW_INTERVAL_S)
            frame = self.engine.latest_frame
            if not self._preview_clients or frame is None or frame.sequence == last_sequence:
                continue
            last_sequence = frame.sequence
            ok, jpeg = await asyncio.to_thread(
                cv2.imencode, ".jpg", frame.bgr, [int(cv2.IMWRITE_JPEG_QUALITY), PREVIEW_JPEG_QUALITY]
            )
            if ok:
                broadcast(self._preview_clients, jpeg.tobytes())

    async def serve(self, host: str = "127.0.0.1", port: int = 8765) -> None:
        if host not in ("127.0.0.1", "localhost", "::1"):
            raise ValueError("SilentSOS service binds to the local machine only")
        self._loop = asyncio.get_running_loop()
        preview = asyncio.create_task(self._preview_loop())
        try:
            async with serve(
                self.handler,
                host,
                port,
                process_request=self.process_request,
                max_size=2**16,
            ) as server:
                log.info("SilentSOS service on http://%s:%d (ws /ws)", host, port)
                await server.serve_forever()
        finally:
            preview.cancel()
            await asyncio.to_thread(self.engine.stop, "Service shut down")
