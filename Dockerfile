FROM python:3.14-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt requirements-tracking.txt ./
RUN pip install --no-cache-dir -r requirements.txt -r requirements-tracking.txt
COPY prepare_data.py crop_yield.py tracking.py feature_manifest.csv ./
ENTRYPOINT ["python"]
