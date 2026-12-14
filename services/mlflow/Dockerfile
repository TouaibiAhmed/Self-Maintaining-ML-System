FROM python:3.11-slim

RUN python -m pip install --no-cache-dir mlflow==3.18.1 \
    && mkdir -p /mlflow/backend /mlflow/artifacts

WORKDIR /mlflow
EXPOSE 5000

CMD ["mlflow", "server", "--host", "0.0.0.0", "--port", "5000", "--backend-store-uri", "sqlite:////mlflow/backend/mlflow.db", "--serve-artifacts", "--artifacts-destination", "/mlflow/artifacts"]
