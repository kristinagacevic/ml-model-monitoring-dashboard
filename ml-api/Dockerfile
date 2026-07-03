FROM python:3.11-slim

WORKDIR /app

COPY ml-api/requirements.txt /app/requirements.txt

RUN pip install --no-cache-dir -r /app/requirements.txt

COPY ml-api/app /app/app
COPY model /app/model

ENV MODEL_PATH=/app/model/model.joblib
ENV MODEL_METADATA_PATH=/app/model/model_metadata.json

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
