FROM python:3.11-slim

WORKDIR /app

COPY data-streamer/requirements.txt /app/requirements.txt

RUN pip install --no-cache-dir -r /app/requirements.txt

COPY data-streamer/streamer.py /app/streamer.py

ENV DATA_PATH=/app/data/creditcard.csv
ENV ML_API_URL=http://ml-api:8000/predict
ENV STREAM_INTERVAL_SECONDS=1
ENV MAX_ROWS=500
ENV SHUFFLE_DATA=true

CMD ["python", "streamer.py"]