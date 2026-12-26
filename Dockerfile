# Production Dockerfile for AI Fall Detection & Activity Monitoring
# Optimized for CPU-only Headless Cloud Containers (Render, Railway, AWS EC2, GCP, Azure)

FROM python:3.11-slim

# Prevent Python from writing .pyc files and enable unbuffered logging
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV DEBIAN_FRONTEND=noninteractive

# Install system libraries needed by OpenCV, MediaPipe, and ffmpeg
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    libsm6 \
    libxext6 \
    libxrender1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install CPU-only PyTorch first to avoid multi-GB CUDA wheel bloat, then project dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
        torch>=2.4.0 torchvision>=0.19.0 && \
    pip install --no-cache-dir -r requirements.txt

# Copy application source, models, frontend, and demo videos
COPY src ./src
COPY frontend ./frontend
COPY ["Demo Videos", "./Demo Videos"]
COPY web_server.py main.py pyproject.toml alert_config.template.json ./
COPY yolov8n.pt pose_landmarker.task ./

# Ensure runtime directories exist
RUN mkdir -p fall_logs

# Expose default web server port
EXPOSE 8000

# Healthcheck against telemetry endpoint
HEALTHCHECK --interval=30s --timeout=10s --start-period=40s --retries=3 \
  CMD curl -f http://localhost:8000/api/telemetry || exit 1

# Start FastAPI web server using an included demo clip by default
CMD ["python", "-m", "src.web.web_server", "--host", "0.0.0.0", "--port", "8000", "--source", "Demo Videos/Old_man_falling_from_chair_cd1e196a.mp4"]
