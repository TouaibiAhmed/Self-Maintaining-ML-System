#!/usr/bin/env bash
set -euo pipefail

export DATABASE_URL="$(python /opt/airflow/scripts/project_db_url.py)"
export AIRFLOW__DATABASE__SQL_ALCHEMY_CONN="$(python /opt/airflow/scripts/airflow_db_url.py)"
if [[ "${1:-}" == "/opt/airflow/scripts/init_airflow.sh" ]]; then
  exec /bin/bash "$@"
fi
if [[ "${1:-}" == "webserver" && -f /opt/airflow/airflow-webserver.pid ]]; then
  webserver_pid="$(cat /opt/airflow/airflow-webserver.pid)"
  if ! kill -0 "$webserver_pid" 2>/dev/null; then
    rm -f /opt/airflow/airflow-webserver.pid
  fi
fi
exec /entrypoint "$@"
