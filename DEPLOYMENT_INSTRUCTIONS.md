# Production Deployment Instructions - Enquiry Call Analysis API

This guide provides end-to-end instructions for deploying the **Enquiry Call Analysis Service** on an **Ubuntu 22.04 / 24.04 LTS** server in production.

---

## 1. Production Architecture Overview

```
 [HMS .NET Backend]
        |
        | HTTPS (X-Api-Key: hms-harriet-voice-ai-key-2026)
        v
 [Nginx Reverse Proxy :443]  ---> (SSL / TLS Termination & IP Whitelist)
        |
        | http://127.0.0.1:2411
        v
 [Systemd: enquiry-api.service]
        |
        +---> [FastAPI Microservice (Uvicorn)]
        |          |
        |          +---> Faster-Whisper (ASR)
        |          +---> Resemblyzer (Voice Diarization)
        |          v
        +---> [Ollama Local Service :11434] (LLM QA Analysis: qwen3:1.7b / qwen3:14b)
```

---

## 2. Server Sizing & Hardware Requirements

### Option A: Standard CPU Server (Recommended Minimum)
- **CPU**: 4 to 8 vCPU cores (Intel Xeon or AMD EPYC)
- **RAM**: 16 GB RAM
- **Disk**: 50 GB SSD / NVMe
- **Whisper Profile**: `small` or `base` (int8)
- **Ollama Model**: `qwen3:1.7b` (or `qwen2.5:3b-instruct`)
- **Latency**: ~35 to 45 seconds for a 60-second audio recording.

### Option B: GPU-Accelerated Server (High-Throughput Production)
- **GPU**: NVIDIA T4, A10, RTX 3090, or RTX 4090 (16GB+ VRAM)
- **CPU**: 4+ vCPU cores
- **RAM**: 16 GB+ RAM
- **Whisper Profile**: `large-v3` (float16 via CUDA/cuDNN)
- **Ollama Model**: `qwen3:14b`
- **Latency**: ~8 to 15 seconds for a 60-second audio recording.

---

## 3. Step-by-Step Server Setup

### Step 1: Install System Dependencies & FFmpeg
Connect to the server via SSH:
```bash
sudo apt-get update -y && sudo apt-get upgrade -y
sudo apt-get install -y git curl wget ffmpeg python3-venv python3-pip build-essential nginx
```

Verify that FFmpeg is installed:
```bash
ffmpeg -version
```

---

### Step 2: Install Ollama (Local LLM Engine)
Ollama runs locally as a systemd service and provides zero-cost, private LLM evaluation:
```bash
curl -fsSL https://ollama.com/install.sh | sh
```

Verify Ollama is active:
```bash
sudo systemctl status ollama
```

Pull the required models:
```bash
# For CPU servers (Fast & lightweight):
ollama pull qwen3:1.7b
ollama pull qwen2.5:3b-instruct

# For GPU servers (High accuracy):
ollama pull qwen3:14b
```

---

### Step 3: Copy Project Files to `/opt/call-enquiry`
Create the production directory:
```bash
sudo mkdir -p /opt/call-enquiry
sudo chown -R $USER:$USER /opt/call-enquiry
```

Copy the contents of `Call Enquiry Python` to `/opt/call-enquiry`:
```bash
# Example using rsync or scp from your deployment workstation:
# scp -r "C:\Users\Dell\Documents\Call Enquiry Python\*" user@server-ip:/opt/call-enquiry/
```

Navigate to the project root:
```bash
cd /opt/call-enquiry
```

---

### Step 4: Python Virtual Environment & Dependencies

Create and activate a virtual environment:
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
```

#### For CPU Server:
```bash
pip install -r requirements.txt
```

#### For GPU Server (CUDA):
```bash
# 1. Install CUDA PyTorch:
pip install torch --index-url https://download.pytorch.org/whl/cu121

# 2. Install remaining dependencies:
pip install -r requirements.txt
```

---

### Step 5: Configure `.env` File
Create or verify `/opt/call-enquiry/.env`:
```bash
cp .env.example .env
nano .env
```

Ensure the following production values are configured:

```ini
# Production Profile (cpu or gpu)
ENQUIRY_PROFILE=cpu

# Whisper Settings
ENQUIRY_WHISPER_MODEL=small
ENQUIRY_WHISPER_DEVICE=cpu
ENQUIRY_WHISPER_COMPUTE=int8

# Per-request deadline (seconds)
ENQUIRY_DEADLINE_SEC=240.0
ENQUIRY_MIN_BUDGET_TO_START_SEC=15.0

# Ollama Settings
ENQUIRY_LLM_PROVIDER=ollama
OLLAMA_BASE_URL=http://localhost:11434
ENQUIRY_LLM_MODEL=qwen3:1.7b
ENQUIRY_LLM_FALLBACK_MODEL=qwen2.5:3b-instruct

# Security & Authentication
ENQUIRY_API_KEY=hms-harriet-voice-ai-key-2026

# IP Whitelisting: Comma-separated list of allowed HMS server IPs (or * to allow all)
ENQUIRY_ALLOWED_IPS=*

# Hotel Domain Mapping
ENQUIRY_HOTEL_NAME=Hotel Harriet
```

---

### Step 6: Verify Test Suite
Run the automated test suite to ensure all components and contract schemas pass:
```bash
pytest tests/enquiry_call
```
All **67 tests** should pass.

---

### Step 7: Setup Systemd Service
The systemd service keeps the API running continuously in the background and auto-restarts on reboot.

Install the service file:
```bash
sudo cp deploy/ubuntu/enquiry-api.service /etc/systemd/system/enquiry-api.service
sudo systemctl daemon-reload
sudo systemctl enable enquiry-api
sudo systemctl start enquiry-api
```

Check the service status:
```bash
sudo systemctl status enquiry-api
```

Verify the health endpoint locally:
```bash
curl -s http://127.0.0.1:2411/api/v1/enquiry-call/health
# Response: {"status":"ok","ready":true,"version":"1.0.0"}
```

---

### Step 8: Setup Nginx Reverse Proxy with HTTPS

1. Create Nginx site configuration:
```bash
sudo nano /etc/nginx/sites-available/enquiry-api
```

Add the following configuration:
```nginx
server {
    server_name enquirycall.intellistay.in;

    # Maximum recording upload size
    client_max_body_size 30M;

    location / {
        proxy_pass http://127.0.0.1:2411;
        proxy_http_version 1.1;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;

        # Keep alive & timeouts for 120s audio analysis
        proxy_connect_timeout 30s;
        proxy_read_timeout 150s;
        proxy_send_timeout 150s;
    }
}
```

2. Enable the site and test configuration:
```bash
sudo ln -s /etc/nginx/sites-available/enquiry-api /etc/nginx/sites-enabled/
sudo nginx -t
sudo systemctl reload nginx
```

3. Issue Free SSL Certificate via Let's Encrypt:
```bash
sudo apt-get install -y certbot python3-certbot-nginx
sudo certbot --nginx -d enquirycall.intellistay.in
```

---

## 4. Testing the Production API

Send a test request using `curl`:
```bash
curl -X POST "https://enquirycall.intellistay.in/api/v1/enquiry-call/analyse" \
  -H "X-Api-Key: hms-harriet-voice-ai-key-2026" \
  -F "session_id=HH-5012" \
  -F "user_id=hotel-harriet" \
  -F "file=@test_audio.m4a"
```

Expected Response:
- HTTP Status: `200 OK`
- JSON payload containing all 26 contract fields.

---

## 5. Maintenance & Useful Commands

### View Live Logs:
```bash
sudo journalctl -u enquiry-api -f -n 100
```

### Restart Service:
```bash
sudo systemctl restart enquiry-api
```

### Stop Service:
```bash
sudo systemctl stop enquiry-api
```

### Check Port Usage:
```bash
sudo netstat -tulpn | grep 2411
```

### Clean Stale Audio Workdirs:
The service automatically sweeps temporary files on startup, but temporary files can also be inspected at:
```bash
ls -la /tmp/enquiry_*
```

---

## 6. Production Checklist

- [x] FFmpeg installed and verified
- [x] Ollama installed and model pulled (`qwen3:1.7b`)
- [x] Python virtual environment created with `requirements.txt`
- [x] `.env` configured with production `ENQUIRY_API_KEY` and `ENQUIRY_ALLOWED_IPS`
- [x] All 67 automated tests passing (`pytest tests/enquiry_call`)
- [x] Systemd service enabled and running (`enquiry-api.service`)
- [x] Nginx reverse proxy configured with 150s timeout and 30MB client max body size
- [x] HTTPS certificate installed and verified via Certbot
- [x] Health check endpoint `GET /api/v1/enquiry-call/health` returns `200 OK`
