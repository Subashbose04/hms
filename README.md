<<<<<<< HEAD
# Enquiry Call Analysis API (Python Microservice)

High-performance, standalone Python service for automated hotel front-desk enquiry call analysis, diarization, transcription, and QA audit. Built with **FastAPI**, **Faster-Whisper**, **SpeechBrain ECAPA-TDNN** (with Resemblyzer fallback), and local LLM evaluation via **Ollama**.

Compliant with HMS Integration Specification: **API-HMS-ECA-001 Section 22**.

---

## 1. System Overview

```
                                      +---------------------------------------------+
                                      |         Hotel Management System (.NET)      |
                                      +---------------------------------------------+
                                                             |
                                           POST /api/v1/enquiry-call/analyse
                                           (Multipart: session_id, user_id, file)
                                                             v
+-------------------------------------------------------------------------------------------------------------------+
| Python Enquiry Call Service (Port 2411)                                                                            |
|                                                                                                                   |
|  [Security Gate]           -->  [Audio Pipeline]          -->  [Voice Diarization]  -->  [LLM QA Assessment]      |
|  - X-Api-Key Header             - FFmpeg / PyAV convert        - ECAPA-TDNN Voice        - Ollama (Qwen)          |
|  - IP Whitelisting              - Faster-Whisper ASR             Encoder                 - 17 QA Metrics          |
|  - Rate-limit / Concurrency     - Phonetic Normalization       - Staff vs Guest splits   - Zero-hallucination     |
+-------------------------------------------------------------------------------------------------------------------+
                                                             |
                                                HTTP 200 OK (Frozen 26-Field JSON)
                                                             v
                                      +---------------------------------------------+
                                      | HMS Database / WhatsApp Nightly Report      |
                                      +---------------------------------------------+
```

---

## 2. API Specifications

### Endpoint
- **Method**: `POST`
- **Path**: `/api/v1/enquiry-call/analyse`
- **Full Production URL**: `https://enquirycall.intellistay.in/api/v1/enquiry-call/analyse`
- **Local Dev URL**: `http://127.0.0.1:2411/api/v1/enquiry-call/analyse`
- **Swagger Documentation**: `http://127.0.0.1:2411/docs`
- **Health Check**: `GET /api/v1/enquiry-call/health` (No authentication required)

### Authentication Options
1. **API Key Header (Recommended)**:
   - Header: `X-Api-Key: <key>`
   - Default configured key: `hms-harriet-voice-ai-key-2026`
2. **IP Whitelisting**:
   - Filter requests by client IP (configured in `.env` or Nginx reverse proxy).
3. **Optional Bearer Token**:
   - Header: `Authorization: Bearer <AES-256-CBC wrapped JWT>`

### Request Payload (`multipart/form-data`)
| Field | Type | Required | Description | Example |
|---|---|---|---|---|
| `session_id` | Text | **Yes** | Hotel code + Unique call ID | `HH-5012` |
| `user_id` | Text | **Yes** | Hotel identifier on AI server | `hotel-harriet` |
| `file` | Audio File | **Yes** | Call recording audio | `5012_recording.m4a` |
| `direction` | Integer | No | Call direction (1: Inbound, 2: Outbound, etc.) | `1` |
| `hotelName` | Text | No | Hotel display name | `Hotel Harriet` |

#### Audio File Requirements
- **Max File Size**: 25 MB
- **Supported Formats**: `.m4a`, `.mp3`, `.wav`, `.aac`, `.ogg`, `.mp4`, `.opus`, `.webm`, `.3gp`, `.amr`
- **Client Timeout**: 120 seconds maximum waiting time

---

## 3. Expected Response (Frozen 26-Field Contract)

HTTP Status: `200 OK` | Format: `application/json`

```json
{
  "session_id": "HH-5012",
  "bot_reply": "",
  "releated_questions": [
    "What is the standard check-in and check-out time?",
    "Can I request early check-in or luggage storage upon arrival?",
    "Are cab or transportation services available from Madurai or the railway station?"
  ],
  "translated_transcript": "Hello. Hello. Yes. Good morning, sir. Good Morning. I am calling from Hotel Harriet, Rameshwaram. Hotel? Harriet, Rameshwaram, sir. Okay. Today we have a booking of Mr. Alok Goyal. Yeah, yeah, yeah. We are coming around one o'clock. One o' clock. Okay sir. One PM. What is your name? What is you name? I am Amala. Okay, Amala, right. We'll be, we are starting from Madurai. We will be coming. I'll be back soon. Thank you very much.",
  "feedback": "The staff provided clear and accurate information about the guest's arrival time and hotel details. The interaction was polite and professional, with no issues arising. The guest was satisfied with the information provided and the resolution was effective.",
  "time_taken_sec": 43.94,
  "conversation_feel": "calm and professional",
  "agent_improvement_areas": "Attempt to confirm guest name and details could be more proactive. Improving response time for guest inquiries could enhance efficiency.",
  "audio_quality": "clear",
  "sentiment": "positive",
  "reason_for_sentiment_result": "Call concluded with neutral/positive tone; details regarding arrival coordination were communicated.",
  "Agent_performance_summary": "Tone: Calm and professional; Guest request: Confirming arrival time and hotel details; Staff action: Provided accurate information and confirmed booking; Resolution: Effective and clear communication.",
  "ScriptAdherenceScore": 8,
  "TalkToListenRatio": "11:21",
  "CrossSellUpsellAttempts": false,
  "CrossSellUpsellDetails": "",
  "PolitenessProfessionalismScore": 9,
  "ResolutionEffectivenessScore": 8,
  "CsatPrediction": 4.5,
  "CallDisposition": "Arrival & Check-in Coordination",
  "FollowUpRequired": false,
  "AgentName": "Amala",
  "CustomerName": "Mr. Alok Goyal",
  "audio_duration": 40.1,
  "word_count": 77,
  "diarization": [
    {
      "start": "0:00:00",
      "end": "0:00:04",
      "speaker": "Speaker 2",
      "text": "Hello. Hello. Yes."
    },
    {
      "start": "0:00:05",
      "end": "0:00:05",
      "speaker": "Speaker 1",
      "text": "Good morning, sir."
    },
    {
      "start": "0:00:06",
      "end": "0:00:07",
      "speaker": "Speaker 2",
      "text": "Good Morning."
    },
    {
      "start": "0:00:07",
      "end": "0:00:09",
      "speaker": "Speaker 1",
      "text": "I am calling from Hotel Harriet, Rameshwaram."
    },
    {
      "start": "0:00:10",
      "end": "0:00:11",
      "speaker": "Speaker 2",
      "text": "Hotel?"
    },
    {
      "start": "0:00:11",
      "end": "0:00:12",
      "speaker": "Speaker 1",
      "text": "Harriet, Rameshwaram, sir."
    },
    {
      "start": "0:00:14",
      "end": "0:00:15",
      "speaker": "Speaker 2",
      "text": "Okay."
    },
    {
      "start": "0:00:15",
      "end": "0:00:18",
      "speaker": "Speaker 1",
      "text": "Today we have a booking of Mr. Alok Goyal."
    },
    {
      "start": "0:00:18",
      "end": "0:00:22",
      "speaker": "Speaker 2",
      "text": "Yeah, yeah, yeah. We are coming around one o'clock."
    },
    {
      "start": "0:00:22",
      "end": "0:00:23",
      "speaker": "Speaker 1",
      "text": "One o' clock. Okay sir."
    },
    {
      "start": "0:00:23",
      "end": "0:00:29",
      "speaker": "Speaker 2",
      "text": "One PM. What is your name? What is you name?"
    },
    {
      "start": "0:00:29",
      "end": "0:00:30",
      "speaker": "Speaker 1",
      "text": "I am Amala."
    },
    {
      "start": "0:00:31",
      "end": "0:00:35",
      "speaker": "Speaker 2",
      "text": "Okay, Amala, right. We'll be, we are starting from Madurai."
    },
    {
      "start": "0:00:35",
      "end": "0:00:38",
      "speaker": "Speaker 1",
      "text": "We will be coming. I'll be back soon. Thank you very much."
    }
  ]
}
```

---

## 4. Key Components

- **`app/enquiry_call/asr.py`**: Faster-Whisper ASR with phonetic normalization for Indian accents, hotel aliases (`Hotel Harriet`), room tariff normalization (`houses` $\rightarrow$ `thousand`, `per month` $\rightarrow$ `per night`), and Indic transliteration (Tamil, Telugu, Malayalam, Hindi).
- **`app/enquiry_call/speaker_turns.py`**: ECAPA-TDNN voice embeddings (with Resemblyzer fallback), spherical K-Means / agglomerative clustering, voice-change splitting, and Staff vs Guest role assignment.
- **`app/enquiry_call/normalizer.py`**: Extracts `AgentName` and `CustomerName` (including honorifics like `Mr., Alok Goyal`), classifies `CallDisposition`, and ensures response fields match the contract.
- **`app/enquiry_call/llm_providers.py`**: High-speed, structured JSON generation with Ollama (`qwen3:1.7b` on CPU or `qwen3:14b` on GPU).
- **`app/enquiry_call/heuristics.py`**: Automatic non-empty fallback QA evaluator ensuring 100% uptime even if LLM service is temporarily offline.

---

## 5. Quick Start (Development)

### 1. Requirements
- Python 3.10 - 3.14
- FFmpeg installed and available on system PATH
- Ollama installed (`https://ollama.com`)

### 2. Install Dependencies
```bash
python -m venv .venv

# On Windows:
.venv\Scripts\activate
pip install -r requirements.txt

# On Linux:
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Pull Required Ollama Models
```bash
ollama pull qwen3:1.7b
ollama pull qwen2.5:3b-instruct
```

### 4. Run Tests
```bash
pytest tests/enquiry_call
```

### 5. Start the Server
```bash
# Using python script:
python run_server.py

# Or via Windows batch:
run_server.bat

# Or direct uvicorn:
uvicorn app.enquiry_call.main:app --host 0.0.0.0 --port 2411
```

---

## 6. Directory Structure

```
Call Enquiry Python/
├── app/
│   └── enquiry_call/           # Core API implementation package
│       ├── asr.py              # Whisper ASR & phonetic normalizer
│       ├── audio.py            # Audio probe, quality & convert
│       ├── auth_jwt.py         # API Key & IP whitelist auth
│       ├── concurrency.py      # Deadlines, GPU lock, deduplication cache
│       ├── errors.py           # Standardized error responses
│       ├── heuristics.py       # Non-empty fallback QA evaluator
│       ├── llm_providers.py    # Ollama / OpenAI structured generation
│       ├── llm_schema.py       # JSON schemas for QA metrics
│       ├── main.py             # FastAPI entry point & lifespan
│       ├── models.py           # Singletons for Whisper & VoiceEncoder
│       ├── normalizer.py       # Field validation, entity extractor
│       ├── pipeline.py         # End-to-end orchestration pipeline
│       ├── router.py           # /analyse and /health routes
│       ├── schemas.py          # Pydantic schema for Section 22 contract
│       ├── settings.py         # Configuration settings & profiles
│       ├── speaker_cues.py     # Staff & Guest speech markers
│       ├── speaker_turns.py    # Voice embedding diarization
│       └── tone_evidence.py    # Acoustic tone & pitch evidence
├── deploy/                     # Production deployment scripts & systemd
│   ├── env.cpu                 # Sample CPU environment
│   ├── env.gpu                 # Sample GPU environment
│   └── ubuntu/                 # Ubuntu service, Nginx conf, install script
├── docs/                       # API Contract and Word specifications
│   ├── contract/               # JSON Schema validator
│   └── Enquiry_Call_Analysis_API_Contract.docx
├── scripts/                    # Development helper & test token scripts
├── tests/                      # Automated test suite (67 unit/integration tests)
│   └── enquiry_call/
├── .env.example                # Example environment variables
├── requirements.txt            # Python dependencies
├── run_server.py               # Server startup script
├── run_server.bat              # Windows batch launcher
├── run_server.sh               # Linux bash launcher
└── DEPLOYMENT_INSTRUCTIONS.md  # Complete Ubuntu production guide
```
=======
# hms
>>>>>>> b3f1830e7cde1837e0a01d12851be9ea20d066c8
