#!/usr/bin/env bash
set -euo pipefail

export PGPASSWORD="${POSTGRES_PASSWORD}"
psql \
  --host=postgres \
  --port=5432 \
  --username="${POSTGRES_USER}" \
  --dbname="${POSTGRES_DB}" \
  --set=owner="${POSTGRES_USER}" <<'SQL'
SELECT format('CREATE DATABASE airflow OWNER %I', :'owner')
WHERE NOT EXISTS (SELECT 1 FROM pg_database WHERE datname = 'airflow')
\gexec
SQL
