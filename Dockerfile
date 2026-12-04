
# Base Python image
FROM python:3.11-slim

# Python and deployment configuration
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app \
    PROMPTGATE_PUBLIC_DEMO=true

# Application working directory
WORKDIR /app

# Install dependencies
COPY requirements.txt .

RUN python -m pip install --upgrade pip && \
    python -m pip install -r requirements.txt

# Create non-root application user
RUN useradd --create-home --uid 1000 appuser

# Copy backend application
COPY --chown=appuser:appuser promptgate/ /app/promptgate/

# Copy dashboard
COPY --chown=appuser:appuser dashboard/ /app/dashboard/

# Copy application configuration
COPY --chown=appuser:appuser promptgate.yaml /app/promptgate.yaml

# Copy Streamlit configuration
COPY --chown=appuser:appuser .streamlit/config.toml /app/.streamlit/config.toml

# Copy prompt templates
COPY --chown=appuser:appuser prompts/ /app/prompts/

# Copy evaluation dataset
COPY --chown=appuser:appuser testset/cases.jsonl /app/testset/cases.jsonl

# Copy mutation metadata and templates
COPY --chown=appuser:appuser experiments/mutations_manifest.json /app/experiments/mutations_manifest.json

COPY --chown=appuser:appuser experiments/mutated_prompts/ /app/experiments/mutated_prompts/

# Copy approved benchmark snapshots only
COPY --chown=appuser:appuser results/benchmark_v1/ /app/results/benchmark_v1/

COPY --chown=appuser:appuser results/benchmark_v2/ /app/results/benchmark_v2/

# Configure application directory permissions
RUN chown appuser:appuser /app

# Run as non-root user
USER appuser

# Application port
EXPOSE 7860

# Application health check
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:7860/_stcore/health')"

# Start PromptGate Evaluation Studio
CMD ["python", "-m", "streamlit", "run", "dashboard/app.py", "--server.address=0.0.0.0", "--server.port=7860", "--server.headless=true"]
