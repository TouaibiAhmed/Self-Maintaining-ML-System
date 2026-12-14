FROM apache/airflow:2.10.5-python3.11

ARG AIRFLOW_VERSION=2.10.5
ARG PYTHON_VERSION=3.11

USER airflow

COPY services/airflow/requirements.txt /tmp/airflow-requirements.txt
RUN pip install --no-cache-dir \
    --constraint "https://raw.githubusercontent.com/apache/airflow/constraints-${AIRFLOW_VERSION}/constraints-${PYTHON_VERSION}.txt" \
    -r /tmp/airflow-requirements.txt

USER root
COPY services/airflow/app-requirements.txt /tmp/app-requirements.txt
RUN python -m venv /opt/project-venv \
    && /opt/project-venv/bin/pip install --no-cache-dir -r /tmp/app-requirements.txt
COPY --chown=airflow:root services/airflow/airflow_db_url.py /opt/airflow/scripts/airflow_db_url.py
COPY --chown=airflow:root services/airflow/project_db_url.py /opt/airflow/scripts/project_db_url.py
COPY --chown=airflow:root services/airflow/init_airflow.sh /opt/airflow/scripts/init_airflow.sh
COPY --chown=airflow:root services/airflow/airflow_entrypoint.sh /opt/airflow/scripts/airflow_entrypoint.sh
RUN chmod 755 /opt/airflow/scripts/init_airflow.sh /opt/airflow/scripts/airflow_entrypoint.sh

USER airflow
ENV PYTHONPATH="/opt/project"
ENTRYPOINT ["/opt/airflow/scripts/airflow_entrypoint.sh"]

