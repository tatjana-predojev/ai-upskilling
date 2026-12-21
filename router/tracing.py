"""OpenTelemetry setup for the router. A no-op unless OTEL_EXPORTER_OTLP_ENDPOINT is set.

    OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:3000/api/public/otel uv run --group router uvicorn \\
        router.app:default_app --factory

With the endpoint set, spans go over OTLP/HTTP (protobuf) to Langfuse, authenticated with
LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY (HTTP Basic). Spans never carry document text.
"""
import base64
import os

from opentelemetry import trace
from opentelemetry.trace import Tracer

SERVICE_NAME = "doc-router"


def langfuse_auth_header(public_key: str, secret_key: str) -> dict[str, str]:
    token = base64.b64encode(f"{public_key}:{secret_key}".encode()).decode()
    return {"Authorization": f"Basic {token}"}


def setup_tracing(env: dict[str, str] | None = None) -> Tracer:
    """The router's tracer. Installs an OTLP exporter when the endpoint is set; otherwise spans are no-ops."""
    env = os.environ if env is None else env
    endpoint = env.get("OTEL_EXPORTER_OTLP_ENDPOINT")
    if endpoint:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor

        headers = (langfuse_auth_header(env["LANGFUSE_PUBLIC_KEY"], env["LANGFUSE_SECRET_KEY"])
                   if env.get("LANGFUSE_PUBLIC_KEY") and env.get("LANGFUSE_SECRET_KEY") else None)
        provider = TracerProvider(resource=Resource.create({"service.name": SERVICE_NAME}))
        # The SDK appends /v1/traces to a base endpoint given through the environment variable.
        provider.add_span_processor(BatchSpanProcessor(
            OTLPSpanExporter(endpoint=endpoint.rstrip("/") + "/v1/traces", headers=headers)))
        trace.set_tracer_provider(provider)
    return trace.get_tracer(SERVICE_NAME)
