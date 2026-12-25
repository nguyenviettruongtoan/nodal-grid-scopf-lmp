FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OPENBLAS_NUM_THREADS=1 \
    MPLBACKEND=Agg

RUN apt-get update && apt-get install -y --no-install-recommends \
    g++ \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY pyproject.toml setup.py README.md LICENSE ./
COPY src ./src
COPY experiments ./experiments
COPY tests ./tests
COPY reports ./reports
COPY dashboard ./dashboard
COPY PAPER.md ./

RUN python -m pip install --no-cache-dir --upgrade pip setuptools wheel pybind11 && \
    python -m pip install --no-cache-dir --no-build-isolation -e ".[test]"

CMD ["python", "-m", "pytest", "-q"]
