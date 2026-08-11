# syntax=docker/dockerfile:1

# Base image for the fraud detection pipeline. Later phases layer their own
# extras (serving, training) on top of this common runtime.
FROM python:3.12-slim AS base

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Install the package first using only the dependency metadata so Docker can
# cache the dependency layer independently of source changes.
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --upgrade pip && pip install .

# Application configuration and defaults.
COPY configs ./configs

CMD ["python", "-c", "import fraud_pipeline; print('fraud_pipeline', fraud_pipeline.__version__)"]
