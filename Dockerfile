# ============================================================
# Production Dockerfile
# FastAPI + ML pipeline + Streamlit dashboard
# ============================================================

FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# System packages required by common scientific Python wheels
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .

RUN pip install --upgrade pip \
    && pip install -r requirements.txt

# Application source
COPY src ./src
COPY api ./api
COPY dashboard ./dashboard

# Production models
COPY models ./models

# Runtime dataset required by API & dashboard
COPY data/processed/retention_intelligence.csv ./data/processed/retention_intelligence.csv

EXPOSE 8000 8501

# Default: FastAPI
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
