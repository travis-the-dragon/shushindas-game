"""OpenTelemetry tracing for Shushinda, exported to W&B Weave over OTLP.

The app does not use the Weave SDK. Spans follow the OpenTelemetry GenAI
semantic conventions, which Weave's agent-trace ingestion understands:

    invoke_agent Shushinda            (one per question, the trace root)
    ├── chat gpt-4o-mini              (one per LLM round-trip)
    ├── execute_tool search_library   (one per tool call)
    │   ├── embeddings text-embedding-3-small
    │   └── chroma.query
    └── chat gpt-4o-mini              (final answer)

Messages use the GenAI "parts" model: a JSON array of
``{"role": ..., "parts": [{"type": "text", "content": ...}, ...]}``.

Configuration (environment variables):
    WANDB_API_KEY          required, sent as HTTP Basic auth (user "api")
    WANDB_ENTITY           required, W&B team or username
    WEAVE_PROJECT          optional, defaults to "shushindas-game"
    WEAVE_OTEL_ENDPOINT    optional, defaults to the W&B SaaS agent-trace endpoint
"""

from __future__ import annotations

import base64
import json
import os
from typing import Any, Iterable

from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor

DEFAULT_PROJECT = "shushindas-game"
DEFAULT_ENDPOINT = "https://trace.wandb.ai/agents/otel/v1/traces"
PROVIDER = "openai"
TRACER_NAME = "shushindas-game"

_provider: TracerProvider | None = None


def setup_tracing(service_name: str = "shushindas-game") -> TracerProvider | None:
    """Install a global TracerProvider that exports to Weave. Safe to call twice."""
    global _provider
    if _provider is not None:
        return _provider

    api_key = os.getenv("WANDB_API_KEY")
    entity = os.getenv("WANDB_ENTITY")
    project = os.getenv("WEAVE_PROJECT", DEFAULT_PROJECT)
    endpoint = os.getenv("WEAVE_OTEL_ENDPOINT", DEFAULT_ENDPOINT)

    if not api_key or not entity:
        print("WANDB_API_KEY / WANDB_ENTITY not set: tracing disabled.")
        return None

    auth = base64.b64encode(f"api:{api_key}".encode()).decode()
    exporter = OTLPSpanExporter(
        endpoint=endpoint,
        headers={"Authorization": f"Basic {auth}", "project_id": f"{entity}/{project}"},
    )
    resource = Resource.create({
        "service.name": service_name,
        "wandb.entity": entity,
        "wandb.project": project,
    })
    _provider = TracerProvider(resource=resource)
    _provider.add_span_processor(BatchSpanProcessor(exporter))
    trace.set_tracer_provider(_provider)
    print(f"Tracing to Weave project {entity}/{project} via {endpoint}")
    return _provider


def shutdown_tracing() -> None:
    """Flush and stop the exporter (call before a short-lived process exits)."""
    if _provider is not None:
        _provider.force_flush()
        _provider.shutdown()


def get_tracer() -> trace.Tracer:
    return trace.get_tracer(TRACER_NAME)


def span_ref(span: trace.Span) -> str:
    """A stable id for a span: '<trace_id>:<span_id>' in hex."""
    ctx = span.get_span_context()
    return f"{ctx.trace_id:032x}:{ctx.span_id:016x}"


def span_context_from_ref(ref: str) -> trace.SpanContext | None:
    try:
        trace_id, span_id = ref.split(":")
        return trace.SpanContext(
            trace_id=int(trace_id, 16), span_id=int(span_id, 16), is_remote=True,
            trace_flags=trace.TraceFlags(trace.TraceFlags.SAMPLED),
        )
    except (AttributeError, ValueError):
        return None


# ---------------------------------------------------------------------------
# OpenAI chat messages -> GenAI semconv "parts" messages
# ---------------------------------------------------------------------------

def _content_parts(content: Any) -> list[dict]:
    if content is None:
        return []
    if isinstance(content, str):
        return [{"type": "text", "content": content}] if content else []
    parts = []
    for item in content:  # OpenAI multi-part content
        if item.get("type") == "text":
            parts.append({"type": "text", "content": item["text"]})
        elif item.get("type") == "image_url":
            url = item["image_url"]["url"]
            if url.startswith("data:") and ";base64," in url:
                header, data = url.split(";base64,", 1)
                parts.append({"type": "blob", "modality": "image",
                              "mime_type": header[len("data:"):], "content": data})
            else:
                parts.append({"type": "uri", "modality": "image", "uri": url})
    return parts


def _tool_call_parts(tool_calls: Iterable[Any] | None) -> list[dict]:
    parts = []
    for tc in tool_calls or []:
        fn = tc["function"] if isinstance(tc, dict) else tc.function
        tc_id = tc["id"] if isinstance(tc, dict) else tc.id
        name = fn["name"] if isinstance(fn, dict) else fn.name
        raw_args = fn["arguments"] if isinstance(fn, dict) else fn.arguments
        try:
            args = json.loads(raw_args) if raw_args else {}
        except json.JSONDecodeError:
            args = raw_args
        parts.append({"type": "tool_call", "id": tc_id, "name": name, "arguments": args})
    return parts


def to_semconv_message(msg: Any) -> dict:
    """Convert one OpenAI chat message (dict or SDK object) to the parts model."""
    if not isinstance(msg, dict):
        msg = msg.model_dump(exclude_none=True)
    role = msg["role"]
    if role == "tool":
        return {"role": "tool", "parts": [{
            "type": "tool_call_response", "id": msg.get("tool_call_id"),
            "response": msg.get("content"),
        }]}
    parts = _content_parts(msg.get("content")) + _tool_call_parts(msg.get("tool_calls"))
    return {"role": role, "parts": parts}


def messages_json(messages: Iterable[Any], *, skip_system: bool = True) -> str:
    out = [to_semconv_message(m) for m in messages]
    if skip_system:
        out = [m for m in out if m["role"] != "system"]
    return json.dumps(out)


def system_instructions_json(prompt: str) -> str:
    return json.dumps([{"type": "text", "content": prompt}])


def text_messages_json(role: str, text: str) -> str:
    return json.dumps([{"role": role, "parts": [{"type": "text", "content": text}]}])
