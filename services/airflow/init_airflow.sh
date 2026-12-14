#!/usr/bin/env bash
set -euo pipefail

airflow db migrate

if ! airflow users list --output json | python -c \
  'import json, sys; users = json.load(sys.stdin); raise SystemExit(0 if any(user.get("username") == sys.argv[1] for user in users) else 1)' \
  "${AIRFLOW_ADMIN_USERNAME}"; then
  airflow users create \
    --role Admin \
    --username "${AIRFLOW_ADMIN_USERNAME}" \
    --password "${AIRFLOW_ADMIN_PASSWORD}" \
    --firstname MLOps \
    --lastname Admin \
    --email airflow-admin@example.invalid
fi
