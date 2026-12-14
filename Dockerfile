FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt ./requirements.txt
RUN python -m pip install --no-cache-dir -r requirements.txt

RUN groupadd --gid 50000 app \
    && useradd --uid 50000 --gid 50000 --create-home app \
    && mkdir -p /app/artifacts/last_known_good /app/data/processed \
        /app/data/reference /app/reports/monitoring \
    && chown -R 50000:50000 /app

COPY --chown=50000:50000 app ./app
COPY --chown=50000:50000 scripts ./scripts
COPY --chown=50000:50000 alembic.ini ./alembic.ini
COPY --chown=50000:50000 data/reference/reference.parquet ./data/reference/reference.parquet

ARG GIT_COMMIT=unknown

ENV GIT_COMMIT=${GIT_COMMIT} \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    HEALTHCHECK_URL=http://127.0.0.1:8000/ready

EXPOSE 8000 8001

HEALTHCHECK --interval=15s --timeout=5s --start-period=30s --retries=5 \
    CMD ["python", "-c", "from os import environ; from urllib.request import urlopen; response = urlopen(environ['HEALTHCHECK_URL'], timeout=3); response.close()"]

USER 50000:50000

ENTRYPOINT ["python", "scripts/docker_entrypoint.py"]
CMD ["-m", "uvicorn", "app.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
