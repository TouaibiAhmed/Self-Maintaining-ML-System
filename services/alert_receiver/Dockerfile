FROM python:3.11.11-slim

WORKDIR /service

COPY services/alert_receiver/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY services/alert_receiver ./services/alert_receiver

EXPOSE 8002

CMD ["uvicorn", "services.alert_receiver.main:app", "--host", "0.0.0.0", "--port", "8002"]
