# Use the official Python 3.12 slim image
FROM python:3.12-slim

# Prevent Python from writing pyc files and keep stdout unbuffered
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Create a non-root user and group with a home directory
RUN groupadd -r appuser && useradd -r -m -d /home/appuser -g appuser appuser

# Set working directory
WORKDIR /app

# Install build dependencies if needed (e.g. for asyncpg or hnswlib)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy pyproject.toml and source code
COPY pyproject.toml /app/
COPY app /app/app
COPY ingestion /app/ingestion
COPY frontend /app/frontend

# Install the application as a package
# We install torch CPU first to avoid downloading massive CUDA binaries
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir -e .

# Ensure the appuser owns the working directory
RUN chown -R appuser:appuser /app

# Switch to non-root user
USER appuser

# Expose the standard FastAPI port
EXPOSE 8080

# Run Uvicorn
CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8080", "--proxy-headers"]
