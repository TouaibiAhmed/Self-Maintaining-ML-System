FROM python:3.11-slim

WORKDIR /app

COPY services/demo_ui/requirements.txt ./requirements-demo-ui.txt
RUN python -m pip install --no-cache-dir -r requirements-demo-ui.txt

RUN groupadd --gid 50000 app \
    && useradd --uid 50000 --gid 50000 --create-home app \
    && mkdir -p /app/artifacts/last_known_good /app/data/processed \
        /app/data/reference /app/reports/monitoring /app/docs/figures \
    && chown -R 50000:50000 /app

COPY --chown=50000:50000 app ./app
COPY --chown=50000:50000 simulator ./simulator
COPY --chown=50000:50000 scripts ./scripts
COPY --chown=50000:50000 services/demo_ui ./services/demo_ui
COPY --chown=50000:50000 params.yaml dvc.yaml ./
COPY --chown=50000:50000 data/reference/reference.parquet ./data/reference/reference.parquet

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false \
    STREAMLIT_THEME_PRIMARY_COLOR="#2f7de1"

EXPOSE 8501

HEALTHCHECK --interval=15s --timeout=5s --start-period=30s --retries=5 \
    CMD ["python", "-c", "from urllib.request import urlopen; response = urlopen('http://127.0.0.1:8501/_stcore/health', timeout=3); response.close()"]

USER 50000:50000

ENTRYPOINT ["python", "scripts/docker_entrypoint.py"]
CMD ["-m", "streamlit", "run", "services/demo_ui/streamlit_app.py", "--server.address", "0.0.0.0", "--server.port", "8501", "--server.headless", "true"]
