#!/usr/bin/env bash
# ==============================================================================
# Production Deployment Script for Ubuntu 22.04 / 24.04 LTS
# Target location: /opt/call-enquiry
# ==============================================================================
set -euo pipefail

APP_DIR="/opt/call-enquiry"
echo "Deploying Enquiry Call Analysis API to $APP_DIR..."

cd "$APP_DIR"

# 1. System packages (ffmpeg required for audio transcoding)
sudo apt-get update -y
sudo apt-get install -y ffmpeg python3-venv python3-pip

# 2. Python virtual environment
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip

# 3. Check for NVIDIA GPU and install appropriate PyTorch
if command -v nvidia-smi &> /dev/null; then
    echo "NVIDIA GPU detected. Installing CUDA PyTorch..."
    pip install torch --index-url https://download.pytorch.org/whl/cu121
else
    echo "No GPU detected. Installing standard CPU PyTorch..."
fi

# 4. Install application requirements
pip install -r requirements.txt

# 5. Pull Ollama LLM models if Ollama is running locally
if command -v ollama &> /dev/null; then
    echo "Pulling recommended Ollama models..."
    ollama pull qwen3:1.7b || true
    ollama pull qwen2.5:3b-instruct || true
fi

# 6. Configure environment if .env is missing
if [ ! -f .env ]; then
    echo "Copying .env.example to .env..."
    cp .env.example .env
fi

# 7. Configure and start Systemd service
sudo cp deploy/ubuntu/enquiry-api.service /etc/systemd/system/enquiry-api.service
sudo systemctl daemon-reload
sudo systemctl enable enquiry-api
sudo systemctl restart enquiry-api

echo "Enquiry Call API service is active!"
echo "Check status: sudo systemctl status enquiry-api"
echo "View logs:    sudo journalctl -u enquiry-api -f"
