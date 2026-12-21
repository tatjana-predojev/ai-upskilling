# Langfuse on the laptop

Self-hosted [Langfuse](https://langfuse.com) v4.101.0 receives the router's traces over OpenTelemetry. It runs
on this machine only: nothing here is reachable from Modal, and no document text is ever sent to it
(spans carry ids, hashes, lengths, labels, tokens and costs).

`docker-compose.yml` is Langfuse's official file for v4.101.0 with four changes: the image tag is pinned
(the official file floats on `4`); the web UI (3000) and MinIO (9090) listen on 127.0.0.1 instead of all
interfaces; the AI gateway service is removed; `TELEMETRY_ENABLED` defaults to false.

## Start

```bash
python3 infra/langfuse/init_env.py     # once: random secrets in infra/langfuse/.env, project keys in the root .env
cd infra/langfuse && docker compose up -d
curl localhost:3000/api/public/health  # {"status":"OK","version":"4.101.0"} after about 30 seconds
```

`init_env.py` never overwrites existing values and never prints a secret. On first start Langfuse creates the
organization `doc-router`, the project `doc-router` and its API keys from the `LANGFUSE_INIT_*` values, so there
is nothing to click. The keys are `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` in the repository's `.env`.
The UI login is `admin@doc-router.local`; its password is `LANGFUSE_INIT_USER_PASSWORD` in `infra/langfuse/.env`.

Creating the project by hand instead: open http://localhost:3000, sign up, create a project, then Settings,
API Keys, and put the two keys in `.env` under the names above.

## Stop

```bash
docker compose down        # stops it, keeps the traces (named volumes)
docker compose down -v     # also deletes every trace
```

## Ports (all 127.0.0.1)

| Port | Service |
| --- | --- |
| 3000 | Langfuse web: UI, API and the OTLP endpoint `/api/public/otel` |
| 3030 | worker |
| 9090 / 9091 | MinIO (S3 API / console) |
| 5432, 6379, 8123, 9000 | Postgres, Redis, ClickHouse |

## Resources

Measured after ingesting 100 traces: about 1.7 GB of RAM in total (web 0.55, ClickHouse 0.64, worker 0.40,
the rest under 0.1 each) and 4.2 GB of images. Langfuse's own production sizing is much larger; this is a
single-user laptop setup.

## Send traces from the router

```bash
OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:3000/api/public/otel \
  uv run --group router uvicorn router.app:default_app --factory --env-file .env
uv run --group router router/client.py --set golden --n 100 --concurrency 4 --no-warmup --escalating
uv run --group router router/check_traces.py --since <ISO time before the replay>
```

Without `OTEL_EXPORTER_OTLP_ENDPOINT` tracing is off. The endpoint takes OTLP over HTTP (protobuf or JSON, not
gRPC) with HTTP Basic auth from the two keys, which `router/tracing.py` builds.

Langfuse v4 runs in "events only" mode: the old `/api/public/traces` endpoints return 404, and traces are read
through `/api/public/v2/observations` (what `router/check_traces.py` does).
