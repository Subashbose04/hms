
# Python 3.12 lightweight Linux image
FROM python:3.12-slim

# Application working directory
WORKDIR /app

# Install FFmpeg and audio libraries
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libsndfile1 \
    build-essential \
    python3-dev \
    && rm -rf /var/lib/apt/lists/*

# Python runtime settings
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    ENQUIRY_HOST=0.0.0.0 \
    ENQUIRY_PORT=2411 \
    ENQUIRY_PROFILE=cpu \
    ENQUIRY_WHISPER_DEVICE=cpu \
    ENQUIRY_WHISPER_COMPUTE=int8 \
    ENQUIRY_SPEAKER_EMBEDDER=ecapa \
    ENQUIRY_ECAPA_DIR=/app/pretrained_models/spkrec-ecapa-voxceleb

# Install CPU-only PyTorch and Torchaudio
RUN pip install --no-cache-dir \
    --index-url https://download.pytorch.org/whl/cpu \
    torch torchaudio

# Install the remaining application dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application source and runtime resources
COPY app/ ./app/
COPY knowledge_base/ ./knowledge_base/
COPY pretrained_models/ ./pretrained_models/
COPY run_server.py .

# Application port
EXPOSE 2411

# Start FastAPI application
CMD ["python", "run_server.py"]
