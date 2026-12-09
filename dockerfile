FROM python:3.11-slim

# Prevent Python from buffering stdout/stderr (so logs appear immediately)
# and avoid writing .pyc files
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8000 \
    UPLOAD_FOLDER=/tmp/uploads

WORKDIR /app

# System libraries required by OpenCV (cv2) and Pillow on Debian slim
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies first (cached unless requirements.txt changes)
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

# Copy application code and trained model weights
COPY app.py best.pth ./
COPY templates/ ./templates/
COPY static/ ./static/

RUN mkdir -p /tmp/uploads

EXPOSE 8000

# Gunicorn runs Flask in production; 1 worker + 2 threads keeps CPU/RAM safe for PyTorch
CMD ["sh", "-c", "gunicorn --bind 0.0.0.0:${PORT:-8000} --workers 1 --threads 2 --timeout 120 app:app"]