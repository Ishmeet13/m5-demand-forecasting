FROM python:3.11-slim

WORKDIR /app

# system deps for lightgbm / xgboost
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8000
# train once at build time so the API has a model, then serve
RUN python main.py --fast || true
CMD ["uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8000"]
