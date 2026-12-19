FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
RUN useradd --create-home --uid 10001 appuser && mkdir -p /app/runtime && chown -R appuser:appuser /app
COPY --chown=appuser:appuser churn churn
COPY --chown=appuser:appuser web web
COPY --chown=appuser:appuser artifacts artifacts
USER appuser
EXPOSE 8000
CMD ["uvicorn","churn.api:app","--host","0.0.0.0","--port","8000"]
