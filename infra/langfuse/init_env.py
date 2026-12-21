"""Create infra/langfuse/.env with random secrets, and add the Langfuse project keys to the root .env.

    python3 infra/langfuse/init_env.py

Langfuse creates the organization, project and API keys on its first start from the LANGFUSE_INIT_*
values, so there is nothing to click in the UI. The same keys go into the repository's .env as
LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY, which router/tracing.py reads. Never overwrites a file's
existing values, and never prints a secret.
"""
import secrets
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT_ENV = HERE.parent.parent / ".env"
USER_EMAIL = "admin@doc-router.local"  # a local login for the UI, not a real address


def langfuse_env() -> dict[str, str]:
    pg, ch, minio, redis = (secrets.token_urlsafe(24) for _ in range(4))
    return {
        "NEXTAUTH_SECRET": secrets.token_hex(32), "SALT": secrets.token_hex(32),
        "ENCRYPTION_KEY": secrets.token_hex(32),
        "POSTGRES_PASSWORD": pg, "DATABASE_URL": f"postgresql://postgres:{pg}@postgres:5432/postgres",
        "CLICKHOUSE_PASSWORD": ch, "REDIS_AUTH": redis, "MINIO_ROOT_PASSWORD": minio,
        "LANGFUSE_S3_EVENT_UPLOAD_SECRET_ACCESS_KEY": minio, "LANGFUSE_S3_MEDIA_UPLOAD_SECRET_ACCESS_KEY": minio,
        "LANGFUSE_S3_BATCH_EXPORT_SECRET_ACCESS_KEY": minio,
        "LANGFUSE_INIT_ORG_ID": "doc-router", "LANGFUSE_INIT_ORG_NAME": "doc-router",
        "LANGFUSE_INIT_PROJECT_ID": "doc-router", "LANGFUSE_INIT_PROJECT_NAME": "doc-router",
        "LANGFUSE_INIT_PROJECT_PUBLIC_KEY": f"pk-lf-{uuid.uuid4()}",
        "LANGFUSE_INIT_PROJECT_SECRET_KEY": f"sk-lf-{uuid.uuid4()}",
        "LANGFUSE_INIT_USER_EMAIL": USER_EMAIL, "LANGFUSE_INIT_USER_NAME": "doc-router",
        "LANGFUSE_INIT_USER_PASSWORD": secrets.token_urlsafe(18),
    }


def main() -> None:
    target = HERE / ".env"
    if target.exists():
        print(f"{target} exists, left as it is")
        values = dict(line.split("=", 1) for line in target.read_text().splitlines() if "=" in line)
    else:
        values = langfuse_env()
        target.write_text("".join(f"{k}={v}\n" for k, v in values.items()))
        target.chmod(0o600)
        print(f"wrote {target} (random secrets; the UI login password is in it)")
    existing = ROOT_ENV.read_text() if ROOT_ENV.exists() else ""
    add = [f"{name}={values[src]}\n" for name, src in (("LANGFUSE_PUBLIC_KEY", "LANGFUSE_INIT_PROJECT_PUBLIC_KEY"),
                                                      ("LANGFUSE_SECRET_KEY", "LANGFUSE_INIT_PROJECT_SECRET_KEY"))
           if f"{name}=" not in existing]
    if add:
        ROOT_ENV.write_text(existing + ("" if existing.endswith("\n") or not existing else "\n") + "".join(add))
        print(f"added {len(add)} key(s) to {ROOT_ENV}")
    else:
        print(f"{ROOT_ENV} already has the Langfuse keys")


if __name__ == "__main__":
    main()
