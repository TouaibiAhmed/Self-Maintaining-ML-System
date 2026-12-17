FROM python:3.11-slim AS base

WORKDIR /app

RUN groupadd --gid 50000 app \
    && useradd --uid 50000 --gid 50000 --create-home app \
    && mkdir -p /app/artifacts/last_known_good /app/data/processed \
        /app/data/reference /app/reports/monitoring \
    && chown -R 50000:50000 /app

ARG GIT_COMMIT=unknown

ENV GIT_COMMIT=${GIT_COMMIT} \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    HEALTHCHECK_URL=http://127.0.0.1:8000/ready


FROM base AS training

COPY requirements.txt requirements-training.txt ./
RUN python -m pip install --no-cache-dir -r requirements-training.txt

COPY --chown=50000:50000 app ./app
COPY --chown=50000:50000 scripts ./scripts
COPY --chown=50000:50000 alembic.ini params.yaml dvc.yaml ./
COPY --chown=50000:50000 data/reference/reference.parquet ./data/reference/reference.parquet

USER 50000:50000

ENTRYPOINT ["python", "scripts/docker_entrypoint.py"]
CMD ["scripts/train_initial_model.py"]


FROM training AS orchestration

USER root
COPY services/prefect/requirements.txt ./requirements-orchestration.txt
RUN python -m pip install --no-cache-dir -r requirements-training.txt -r requirements-orchestration.txt
COPY --chown=50000:50000 workflows ./workflows
USER 50000:50000

CMD ["workflows/retraining_flow.py"]


FROM base AS inference

COPY requirements-inference.txt ./requirements-inference.txt
RUN python -m pip install --no-cache-dir -r requirements-inference.txt

COPY --chown=50000:50000 app ./app
COPY --chown=50000:50000 scripts/docker_entrypoint.py scripts/initialize_db.py ./scripts/
COPY --chown=50000:50000 alembic.ini ./alembic.ini
COPY --chown=50000:50000 data/reference/reference.parquet ./data/reference/reference.parquet

EXPOSE 8000 8001

HEALTHCHECK --interval=15s --timeout=5s --start-period=30s --retries=5 \
    CMD ["python", "-c", "from os import environ; from urllib.request import urlopen; response = urlopen(environ['HEALTHCHECK_URL'], timeout=3); response.close()"]

USER 50000:50000

ENTRYPOINT ["python", "scripts/docker_entrypoint.py"]
CMD ["-m", "uvicorn", "app.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
