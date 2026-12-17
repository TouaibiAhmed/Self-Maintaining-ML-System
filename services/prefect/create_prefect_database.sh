#!/usr/bin/env bash
# Create the database the Prefect server keeps its flow-run history in (idempotent).
set -euo pipefail

export PGPASSWORD="${POSTGRES_PASSWORD}"
psql \
  --host=postgres \
  --port=5432 \
  --username="${POSTGRES_USER}" \
  --dbname="${POSTGRES_DB}" \
  --set=owner="${POSTGRES_USER}" <<'SQL'
SELECT format('CREATE DATABASE prefect OWNER %I', :'owner')
WHERE NOT EXISTS (SELECT 1 FROM pg_database WHERE datname = 'prefect')
\gexec
SQL
