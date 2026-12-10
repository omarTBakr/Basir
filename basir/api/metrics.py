"""Prometheus metrics: the definitions, the HTTP timing middleware and the `/metrics` route.

The names are a contract with the Grafana "Basir server" dashboard; do not rename them.
"""

from __future__ import annotations

import time

from fastapi import APIRouter, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from starlette.types import ASGIApp, Message, Receive, Scope, Send

_LATENCY_BUCKETS = (0.001, 0.0025, 0.005, 0.01, 0.02, 0.035, 0.05, 0.075, 0.1, 0.15, 0.25, 0.5, 1.0, 2.5)

HTTP_REQUESTS = Counter("basir_http_requests", "HTTP requests served", ["method", "path", "status"])
HTTP_SECONDS = Histogram("basir_http_request_seconds", "HTTP request duration", buckets=_LATENCY_BUCKETS)
WS_CONNECTIONS = Gauge("basir_ws_connections", "Phones connected over WebSocket")
FRAMES_RECEIVED = Counter("basir_frames_received", "Frames received", ["device"])
FRAMES_DROPPED = Counter("basir_frames_dropped", "Frames replaced by a newer one before inference", ["device"])
QUEUE_DEPTH = Gauge("basir_queue_depth", "Frames waiting for inference", ["device"])
BATCH_SIZE = Histogram("basir_batch_size", "Frames per GPU batch", buckets=(1, 2, 3, 4, 6, 8, 12, 16, 24, 32))
INFERENCE_SECONDS = Histogram("basir_inference_seconds", "GPU worker time per batch", buckets=_LATENCY_BUCKETS)
FRAME_LATENCY = Histogram("basir_frame_latency_seconds", "Frame receipt to result sent", buckets=_LATENCY_BUCKETS)
VIEWERS = Gauge("basir_viewers", "Browser sockets watching a phone or its map", ["kind"])
MAP_VOXELS = Gauge("basir_map_voxels", "Voxels in a phone's live map", ["device"])
KEYFRAMES_FUSED = Counter("basir_keyframes_fused", "Keyframes fused into the live map", ["device"])
MAP_UPDATE_SECONDS = Histogram("basir_map_update_seconds", "Time to fuse one keyframe", buckets=_LATENCY_BUCKETS)

# Ask: questions by voice or text. Times run from the end of the question (final transcript or
# typed text) to the first answer token and to the first spoken sentence being sent.
_ASK_BUCKETS = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 20.0, 30.0)
ASK_QUESTIONS = Counter("basir_ask_questions", "Questions asked", ["lang", "mode"])
ASK_TOOL_CALLS = Counter("basir_ask_tool_calls", "Tool calls made by the Ask LLM", ["tool", "status"])
ASK_FIRST_TOKEN = Histogram("basir_ask_first_token_seconds", "Question to first answer token", buckets=_ASK_BUCKETS)
ASK_FIRST_AUDIO = Histogram("basir_ask_first_audio_seconds", "Question to first spoken sentence", buckets=_ASK_BUCKETS)
ASK_ANSWER_AUDIO = Histogram(
    "basir_ask_answer_audio_seconds", "Question to the answer's first spoken sentence", buckets=_ASK_BUCKETS
)
LOCATE_SECONDS = Histogram(
    "basir_locate_seconds", "Time per step of finding an object in memory", ["step"], buckets=_LATENCY_BUCKETS
)

DETECTION_CACHE = Counter(
    "basir_detection_cache", "Keyframes looked up in the question-time detections cache, by hit or miss", ["result"]
)
QUERY_RERANK_SECONDS = Histogram(
    "basir_query_rerank_seconds",
    "Time of the Phase 5 picture check (local Gemma over the top crops)",
    buckets=_LATENCY_BUCKETS,
)
QUERY_RERANK_TOTAL = Counter(
    "basir_query_rerank", "Phase 5 picture checks by outcome (pick, none, timeout, error, skipped)", ["outcome"]
)

GUIDANCE_CHECK_SECONDS = Histogram(
    "basir_guidance_check_seconds", "One guidance perception check", ["kind"], buckets=_LATENCY_BUCKETS
)
GUIDANCE_EVENTS = Counter("basir_guidance_events", "Guidance events sent", ["kind"])
DIRECTION_ERROR = Histogram(
    "basir_direction_error_degrees",
    "Guidance bearing from the pose minus the bearing the camera sees (absolute), per check that saw the object",
    ["trust"],
    buckets=(5, 10, 20, 30, 45, 60, 90, 135, 180),
)
DIRECTION_ARROWS = Counter(
    "basir_direction_arrows", "Checks that saw the object: was the pose's arrow the picture's arrow", ["result"]
)
GUIDANCE_TIME_TO_FOUND = Histogram(
    "basir_guidance_time_to_found_seconds",
    "From the start of guidance to 'Found it'",
    buckets=(1, 2, 5, 10, 20, 30, 60, 120),
)

router = APIRouter()


@router.get("/metrics", include_in_schema=False)
def metrics() -> Response:
    """Serve every metric in the Prometheus text format."""
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


class HTTPMetricsMiddleware:
    """Count and time HTTP requests, labelled by route template (not raw path) to bound cardinality."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        status = 500
        start = time.perf_counter()

        async def send_with_status(message: Message) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
            await send(message)

        try:
            await self.app(scope, receive, send_with_status)
        finally:
            route = scope.get("route")
            path = getattr(route, "path_format", None) or getattr(route, "path", None) or "unmatched"
            HTTP_REQUESTS.labels(scope["method"], path, str(status)).inc()
            HTTP_SECONDS.observe(time.perf_counter() - start)
