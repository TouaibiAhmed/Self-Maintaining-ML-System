#!/usr/bin/env bash
set -euo pipefail

export DATABASE_URL="$(python /opt/airflow/scripts/project_db_url.py)"
export AIRFLOW__DATABASE__SQL_ALCHEMY_CONN="$(python /opt/airflow/scripts/airflow_db_url.py)"
exec /entrypoint "$@"
