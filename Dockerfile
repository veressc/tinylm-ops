FROM python:3.14-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1
WORKDIR /app
COPY requirements.txt .
RUN python -m pip install --no-cache-dir --only-binary=:all: -r requirements.txt \
    && mkdir -p /app/artifacts && chown 10001:10001 /app/artifacts
COPY tinylm/ ./tinylm/
USER 10001:10001
ENTRYPOINT ["python", "-m", "tinylm"]
CMD ["demo"]
