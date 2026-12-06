# Use a lightweight official Python base image
FROM python:3.11-slim

# Set system-level environment variables
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

# Set the container workspace
WORKDIR /app

# Install minimal OS dependencies for OpenCV headless and PyTorch CPU execution
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Install CPU-only PyTorch first to avoid massive CUDA packages and download issues
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu

# Install remaining python dependencies, clean up conflicting OpenCV versions, and ensure headless OpenCV is present
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt && \
    pip uninstall -y opencv-python opencv-python-headless && \
    pip install --no-cache-dir opencv-python-headless

# Copy model weights and config files
COPY best.pt .
COPY config.yaml .

# Copy API implementation source code
COPY src/ ./src/

# Expose port for FastAPI server
EXPOSE 8000

# Entrypoint command to start uvicorn
CMD ["python", "-m", "uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
