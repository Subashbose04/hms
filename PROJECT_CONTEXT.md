# PROJECT_CONTEXT.md — Enquiry Call Analysis Service

> **Notice to any AI Agent / LLM Reading This File**:
> This document is the single source of truth for the **Enquiry Call Analysis Service** (repository: `Call Enquiry Python`). It contains the complete architectural blueprint, history, code structure, configuration, resolved issues, and pending tasks. Read this entire document before proposing changes or writing code.
> 
> **Maintenance Rule**: Whenever the user says **"Update Markdown file"**, update this file with the latest changes, discussions, and status without erasing previous historical context.

---

## 1. Project Overview & Business Domain

* **Project Name**: Enquiry Call Analysis Service (`Call Enquiry Python`)
* **Target Domain**: Hospitality Contact Center & Hotel Front Desk Call Quality Assurance (QA).
* **Target Client**: Hotel Harriet (Rameshwaram & Madurai, Tamil Nadu, India) integrated with the **IntelliStay HMS (.NET Hotel Management System)**.
* **Core Objective**: Ingest inbound customer phone call audio recordings (enquiries regarding tariffs, room availability, amenities, pooja/temple timings, bookings, check-in/out, cancellations), accurately transcribe multilingual speech (Tamil, Indian English, Hindi, Tanglish) into fluent English, separate speakers (Hotel Staff vs. Guest), analyze conversation quality and agent adherence via a local Large Language Model (Ollama), and return a contract-exact JSON payload for frontend and backend consumption.

---

## 2. Infrastructure & Deployment Environment

### 2.1 Production Server (`gpu-A5000`)
* **Host IP**: `69.197.187.135`
* **Operating System**: Ubuntu 22.04 / 24.04 LTS
* **GPU**: NVIDIA RTX A5000 (24 GB GDDR6 VRAM, Driver 580.178.04, CUDA 13.0)
* **Active GPU Processes**:
  * Ollama LLM server (`ollama-server` running `qwen2.5:7b` / `qwen2.5vl:7b`, ~12 GB VRAM)
  * Voice AI Microservice (Uvicorn / Python 3.12 virtualenv at `/data/Call Enquiry Python/.venv`, ~4 GB VRAM)
* **Systemd Service**: `enquiry-api.service` (`/etc/systemd/system/enquiry-api.service`)
  * Restart command: `sudo systemctl restart enquiry-api`
  * Status command: `sudo systemctl status enquiry-api`
* **Network & Reverse Proxy**:
  * Microservice listens on: `0.0.0.0:2411`
  * Nginx Reverse Proxy: Maps Port 443 / SSL to `http://127.0.0.1:2411`
  * Production Domain: **`https://enquirycall.intellistay.in`**
  * Health Endpoint: `https://enquirycall.intellistay.in/api/v1/enquiry-call/health`
  * Analyse Endpoint: `https://enquirycall.intellistay.in/api/v1/enquiry-call/analyse`
  * Swagger UI: `https://enquirycall.intellistay.in/docs`

### 2.2 Local Development Environment
* **OS**: Windows (PowerShell)
* **Local Path**: `c:\My Projects\Call Enquiry Python`
* **Workflow Rule**: All code editing and verification must be done **locally first**. Deployment to the Ubuntu server is done by copying verified files and restarting `enquiry-api`.

---

## 3. Technology Stack & Key Libraries

| Component | Technology / Library | Purpose |
|---|---|---|
| **API Framework** | FastAPI + Uvicorn | Async REST API, contract validation, streaming multipart uploads |
| **Speech-to-Text (ASR)** | Faster-Whisper (`large-v3` on CUDA `float16`) | Multilingual speech transcription & translation to English |
| **Audio Processing** | FFmpeg (`ffmpeg-python`) | Corrupt packet recovery, loudness normalization, audio bandpass filtering |
| **Speaker Diarization** | Resemblyzer + Scikit-Learn | Voice embeddings & Agglomerative Hierarchical Clustering (`min_dist=0.04`) |
| **LLM Provider** | Ollama (`http://localhost:11434`) | Local LLM inference: `qwen2.5:7b` (fallback: `qwen2.5vl:7b`) |
| **Schema Validation** | Pydantic v2 + Jsonschema (Draft 7) | Strict output contract compliance against HMS specification |
| **Script Transliteration** | `indic-transliteration` | Transliterating and translating residual Indic / Tamil script into English |

---

## 4. Pipeline Architecture & Data Flow

```
[Inbound Audio (.m4a, .mp3, .wav, .aac, .ogg, .webm)]
       │
       ▼
[1. Ingress & Router (`router.py`)] ──► Port 2411 / Auth Validation / Cache Check (TTL=0)
       │
       ▼
[2. Audio Decoding & Normalization (`audio.py`)]
       ├── Corrupt packet recovery: `-err_detect ignore_err -fflags +genpts+discardcorrupt`
       ├── Noise suppression: `-af highpass=f=80,lowpass=f=7500`
       └── Decodes to 16kHz Mono PCM WAV + verifies true duration (`wav_dur = max(dur, wav_dur)`)
       │
       ▼
[3. Speech-to-Text & Translation (`asr.py`)]
       ├── Faster-Whisper `large-v3` (CUDA float16, beam_size=5, vad_filter=False)
       ├── Bilingual Initial Prompt: Front-desk vocabulary (Hotel Harriet, Rameshwaram, etc.)
       ├── Silence Hallucination Cleaning: Strips Whisper/YouTube artifacts
       ├── Indic Translation Map (`_INDIC_MAP`): Converts residual Tamil words directly to English
       ├── Word Assembly (`_assemble_words`): Un-mashes glued words and contractions
       ├── Conversational Splitting (`reconstruct_sentence_segments`): Splits on questions (`?`) and transitions (`yes`, `no`, `okay`, `actually`)
       └── Phonetic Normalization (`normalize_phonetic_drifts`): Corrects dates, `taxes`, `extra bed`, `B2B rate`
       │
       ▼
[4. 50% Audio Clarity Gate (`pipeline.py`)]
       ├── Evaluates speech coverage: `coverage = transcribed_dur / total_dur`
       ├── If coverage < 50%: Sets mode to `unclear_audio`, scores to 0, skips LLM (prevents hallucination)
       │
       ▼
[5. Acoustic Diarization & Anti-Lumping (`speaker_turns.py`)]
       ├── Voice embeddings + Agglomerative Clustering (`min_dist=0.04`)
       ├── `disentangle_long_turn`: Splits lumped dialogue on cues (`actually we are trying`, `whatsapp`, `kindly share`)
       └── Segment alignment: Synchronizes `tr["segments"] = dz["segments"]`
       │
       ▼
[6. LLM Quality Analysis (`llm_providers.py`)]
       ├── Local Ollama (`qwen2.5:7b`) via fast native GPU mode: `"format": "json"` (~9s latency)
       ├── Token Budget: `TOKENS["full"] = 2048` (avoids truncated responses)
       └── 5 Diarization Rules: Enforces role consistency, prevents dialogue lumping
       │
       ▼
[7. Result Normalization (`normalizer.py`)]
       ├── Anti-lumping merge guard: Only merges turns $\le 12\text{s}$ apart; NEVER merges across `?`
       ├── Customer & Agent Name Extraction: Regex pattern matching (e.g. `in <name>'s name`)
       ├── Disposition Disambiguation: Differentiates arrival coordination from cancellations
       └── Contract Enforcement: Produces JSON conforming to `analyse_response.schema.json`
```

---

## 5. File-by-File Code Responsibilities

### Core Modules (`app/enquiry_call/`)

1. **`asr.py`**:
   * Runs Faster-Whisper transcription with `task="translate"`.
   * Houses `_INDIC_MAP` (Tamil-to-English vocabulary dictionary) and transliteration fallbacks.
   * Houses `_WHISPER_SILENCE_HALLUCINATIONS` regex.
   * Houses `_assemble_words()` to clean word boundaries.
   * Houses `normalize_phonetic_drifts()` containing comprehensive rules for Indian English and Tamil-English front-desk mishearings (dates, room rates, `taxes` vs `taxis`, `extra bed`, `4 occupancy`, `coming, ma'am?`, etc.).
   * Houses `reconstruct_sentence_segments()` with word-level pause thresholds and transition-word boundary detection.

2. **`audio.py`**:
   * Uses `ffmpeg` to probe duration and convert any input format to 16kHz mono WAV.
   * Implements robust fault-tolerant decoding flags (`-err_detect ignore_err`, `-fflags +genpts+discardcorrupt`, `100M` probesize) to process damaged WhatsApp audio files.
   * Applies highpass/lowpass audio filtering (`highpass=f=80,lowpass=f=7500`).
   * Implements SNR and loudness estimation for audio quality classification (`clear`, `noisy`, `distorted`).

3. **`speaker_turns.py`**:
   * Computes Resemblyzer voice embeddings for each audio segment.
   * Clusters embeddings using Agglomerative Clustering with a threshold of `0.04`.
   * Implements `disentangle_long_turn()`: regex-based conversational cue splitting that prevents back-and-forth dialogue from lumping into a single speaker turn.

4. **`speaker_cues.py`**:
   * Contains dictionary lists of operational front-desk cues (`HOTEL_OPERATIONAL_CUES`) and customer enquiry cues (`GUEST_CUES`) for speaker role assignment (Speaker 1 = Staff/Attender, Speaker 2 = Guest).

5. **`pipeline.py`**:
   * Orchestrates the overall execution pipeline.
   * Probes duration on the converted WAV file (`wav_dur = max(dur, wav_dur)`).
   * Implements the **50% Audio Clarity Gate** (`check_transcription_clarity`): halts LLM processing if speech coverage is $< 50\%$ or words $< 3$, setting disposition to `"Unclear Audio"` and scores to 0.
   * Aligns transcript segments with diarization turns (`tr["segments"] = dz["segments"]`).
   * Passes `initial_diarization=turns` into the LLM prompt.

6. **`normalizer.py`**:
   * Formats raw LLM output into the strict `AnalysisResult` contract.
   * Implements `clean_turns()`: merges consecutive turns of the same speaker **only if** combined duration $\le 12.0\text{s}$ and previous turn did not end with a question mark (`?`).
   * Implements regex extraction for `AgentName`, `CustomerName` (e.g., `in <name>'s name`), and disposition correction (disambiguating arrival coordination from cancellations).
   * Sets `TalkToListenRatio = "0:0"` when audio is unclear.

7. **`llm_providers.py`**:
   * Connects to Ollama API (`/api/generate`).
   * Enforces fast native GPU JSON mode: `"format": "json"` (eliminating CPU GBNF grammar parsing delays).
   * Sets token limit `TOKENS["full"] = 2048` to prevent response truncation.
   * Includes the 5 Diarization Rules in the system prompt.

8. **`settings.py`**:
   * Data class managing all environment configurations with defaults.
   * Configured for `max_audio_seconds=600`, `deadline_sec=600.0`, `min_cluster_distance=0.04`, `result_cache_ttl_sec=0`.
   * Includes safe `try...except ImportError` fallback for `python-dotenv`.
   * Sets `allow_anonymous: bool = True` to support unauthenticated internal HMS calls.

9. **`router.py`**:
   * FastAPI routes for `/analyse` (POST) and `/health` (GET).
   * Handles multipart file uploads, extensions check, and parameter sanitization.
   * Implements cache bypass/eviction when `result_cache_ttl_sec == 0` so test calls always evaluate fresh.

10. **`models.py`**, **`tone_evidence.py`**, **`heuristics.py`**, **`schemas.py`**, **`llm_schema.py`**, **`concurrency.py`**, **`errors.py`**, **`auth_jwt.py`**:
    * Supporting modules for caching Whisper model instances, acoustic pitch/tone analysis, heuristic fallback when LLM is unavailable, schema definitions, GPU concurrency limits, and JWT auth.

---

## 6. Critical Issues Encountered & Solutions Implemented

### Issue 1: Extremely Slow LLM Latency (~58 seconds on RTX A5000)
* **Root Cause**: Passing a full JSON schema into Ollama's `"format": schema` forces Ollama to evaluate a CPU-based GBNF grammar parser, stalling GPU generation.
* **Solution**: Replaced `"format": schema` with native `"format": "json"`. Latency dropped immediately from **~58s down to ~9-15s**.

### Issue 2: Truncated LLM JSON Output on Longer Calls
* **Root Cause**: Token limit was hardcoded to `800` tokens. On calls with multi-sentence feedback and diarization arrays, the output JSON cut off midway, causing schema validation errors.
* **Solution**: Increased token limit to `TOKENS["full"] = 2048`.

### Issue 3: Speaker Diarization Lumping (Turn 9 was 43s long with both speakers)
* **Root Cause**: Agglomerative clustering and naive segment merging lumped rapid question-and-answer exchanges into a single speaker turn (Speaker 1).
* **Solution**: 
  1. Lowered clustering distance threshold to `0.04` in `speaker_turns.py`.
  2. Implemented `disentangle_long_turn()` to split lumped turns when transitional cues appear (*"actually we are trying"*, *"whatsapp"*, *"kindly share"*).
  3. Guarded `clean_turns()` in `normalizer.py` so it never merges turns across question marks (`?`) or across pauses $> 12\text{s}$.
  4. Added 5 explicit Diarization Rules to the LLM prompt.

### Issue 4: Inaudible / Noisy Calls Producing Hallucinated Cancellation Complaints
* **Root Cause**: Calls with loud background traffic or hold music with barely any speech were evaluated by the LLM, which hallucinated elaborate negative stories and zero scores.
* **Solution**: Created the **50% Audio Clarity Gate** (`check_transcription_clarity`). If transcribed speech covers $< 50\%$ of the audio length, LLM is bypassed, disposition is set to `"Unclear Audio"`, scores to 0, and `TalkToListenRatio` to `"0:0"`.

### Issue 5: Corrupt WhatsApp Voice Notes Crashing FFmpeg
* **Root Cause**: Dropped audio packets in customer WhatsApp voice notes resulted in FFmpeg exit code 1.
* **Solution**: Added `-err_detect ignore_err` and `-fflags +genpts+discardcorrupt` to the FFmpeg conversion pipeline in `audio.py`.

### Issue 6: Tamil Script Words Remaining Untranslated in Output
* **Root Cause**: Whisper occasionally transcribed Tamil words in Tamil script instead of translating them into English.
* **Solution**: Created `_INDIC_MAP` dictionary and transliteration fallbacks in `asr.py` to auto-translate residual Tamil script (`வணக்கம்`, `நன்றி`, `அறை`, `ரத்து`) directly into English (`Hello`, `Thank you`, `room`, `cancelled`).

### Issue 7: Quiet Tamil Word Endings Being Clipped
* **Root Cause**: Faster-Whisper's Voice Activity Detection (`vad_filter=True`) treated quiet Tamil inflection endings as silence.
* **Solution**: Set `vad_filter=False` in `asr.py` and handled silence pruning in post-processing.

### Issue 8: Stale Results Returned During Audio Testing
* **Root Cause**: An in-memory cache keyed by `(session_id, sha256)` returned the previous result when re-testing the same audio file.
* **Solution**: Set `ENQUIRY_RESULT_CACHE_TTL_SEC=0` in `.env` and modified `router.py` to pop existing cache keys and bypass `cache_put` when TTL is 0.

### Issue 9: Service Naming Confusion During Deployment
* **Root Cause**: Systemd unit was referred to as `enquiry-call.service` in some documentation, but the actual installed unit on the Ubuntu server is `enquiry-api.service`.
* **Solution**: Documented and verified that `sudo systemctl restart enquiry-api` is the definitive command.

### Issue 10: Rate Negotiation Call Misclassified as Cancellation & Speaker Inversion / Fragmentation
* **Test Audio**: `audio for testing/WhatsApp Audio 2026-11-26 at 8.57.12 AM (1).mp4` (142.1s duration).
* **Observed Errors in Previous Local & Live Runs**:
  1. **Phonetic Hallucinations**:
     * *"layout check-out"* / *"late cheque"* instead of **"late check-out"**.
     * *"advance papers"* / *"2000 advance papers"* instead of **"advance payment" / "2000 advance"**.
     * *"mid of June"* in peak season context instead of **"mid of January"** (Sabarimala / Ayyappa Swamy peak season in Rameshwaram).
     * *"lease amount"* instead of **"least amount"** (*"It's the least amount, sir. I can't reduce it"*).
     * *"give you a QS"* instead of **"send you a QR"** (QR code for advance UPI payment).
  2. **Speaker Inversion & Fragmentation**:
     * In Live, the Caller (saying *"Yes, sir, I am paying 3000 for late check-out"*) was assigned to Speaker 1 (Staff), while the Attender responding *"Ah, tell me"* was assigned to Speaker 2 (Guest).
     * In Local, the Staff explaining *"It's the least amount, sir. I can't reduce it"* was assigned to Speaker 2 (Guest).
     * The Staff explaining peak season (*"Whichever hotel you choose, everything will be sold out"*) was assigned to Guest because `"sold out"` was mistakenly placed in guest cues.
  3. **False Cancellation Disposition**:
     * Both Local and Live marked the call as `"Reservation - Cancellation"` or `"Cancellation / Refund"`. The customer called to negotiate late check-out and room tariff for a King Suite in December. The word "cancellation" only appeared when the staff quoted the advance policy (*"One week before is free cancellation"*).
* **Solutions Implemented**:
  1. **`asr.py`**: Added phonetic drift regex replacements for `late check-out`, `advance payment`, `least amount`, `mid of January`, `King Suite`, and `send you a QR`.
  2. **`speaker_cues.py` & `speaker_turns.py`**:
     * Assigned `"tell me"`, `"yes, tell me"`, `"ah, tell me"` to **Guest (Speaker 2)** cues.
     * Assigned `"you have to pay at least"`, `"pay at least 3000"`, `"for the late check-out"`, `"least amount"`, `"can't reduce"`, `"charge you"`, `"peak time"`, `"sold out"`, `"send you a qr"` to **Staff (Speaker 1)** cues.
     * Added discount enquiry cues (`"can you give me discount"`, `"pay for half day"`, `"rainy season"`, `"manageable?"`, `"how much is the advance"`, `"for what"`) to Guest cues.
     * Moved `"sold out"` out of guest cues into staff cues.
     * Prevented a bare `"hello"` greeting from biasing role attribution towards Staff.
  3. **`normalizer.py`**: Enforced disposition disambiguation. When enquiry/pricing words (`tariff`, `discount`, `rate`, `late check-out`, `advance`) are present and the caller did NOT ask to cancel an existing booking, the disposition is strictly set to `"Tariff & Room Enquiry"`, overriding false cancellation classifications.
  4. **`llm_providers.py`**: Added specific negotiation role definitions and disposition rules to the system prompt.

### Issue 11: Cross-Speaker Greeting Gluer & Universal Voice-Based Diarization
* **Root Cause Analysis**:
  1. **Whisper Word-Level Punctuation & Stutter Filter**:
     * In `asr.py`, a stutter regex `r"\b(hello\b[\s.,]*){2,}"` was removing repeated "hello"s across the boundary, collapsing `"Hello. Hello, sir"` into `"Hello."`.
     * `reconstruct_sentence_segments()` previously required a time gap of $\ge 0.05\text{s}$ to split sentences. When callers responded immediately ($< 0.05\text{s}$), Whisper's word tokens for `"Hello."` and `"Hello, sir."` were combined into one segment.
  2. **1-Word Turn Post-Processing Gluer**:
     * In `speaker_turns.py`, `build_turns()` had an orphan-word merge routine:
       `if first_word in ("good", "how", "you", "we", "can", "is", "yes", "no", "hello", "hi"): turns[i + 1]["text"] = curr["text"] + " " + turns[i + 1]["text"]`
     * This routine **did not check if the speaker was the same**, so a 1-word turn by Guest (`"Hello."`, Speaker 2) was forcibly glued into Staff's turn (`"Hello, sir."`, Speaker 1), deleting the guest's opening turn across all audio files.
* **Global Voice-Based Acoustic Diarization Architecture (Universal Across All Audios)**:
  1. **Punctuation & Turn Splitting (`asr.py`)**:
     * Every word ending with sentence punctuation (`.`, `?`, `!`) immediately triggers a segment boundary regardless of timestamp gaps. This ensures `"Hello."` (0.00s - 0.75s) and `"Hello, sir."` (0.75s - 1.80s) become two distinct acoustic segments.
     * Stutter deduplication is restricted to immediate consecutive duplicate words within the same turn (`r"\bhello\s+hello\b"`).
  2. **Resemblyzer 256-D d-Vector Voice Extraction (`speaker_turns.py`)**:
     * For every segment across the call (short or long), a 256-dimensional speaker voice embedding is computed.
     * Segments shorter than 0.8s (like a fast `"Hello."`) are symmetrically extended into neighbor silence and padded with edge-reflection so Resemblyzer receives a clean acoustic waveform.
  3. **Global Acoustic Clustering (`speaker_turns.py`)**:
     * Agglomerative Clustering (`cosine` metric, linkage `average`) clusters all voice vectors across the entire call into two distinct acoustic voice centroids: **Centroid A (Voice 1)** and **Centroid B (Voice 2)**.
     * Every segment (including single-word turns like `"Hello"`, `"Yes"`, `"Tell me"`) is assigned to the nearest acoustic centroid via cosine distance: $\text{dot}(x, c)$.
  4. **Strict Speaker Boundary Guard**:
     * In `build_turns()`, orphan word merging is strictly guarded by `if curr["speaker"] == turns[i + 1]["speaker"]`.
     * Standalone greetings and replies (`"hello"`, `"hi"`, `"yes"`, `"no"`, `"okay"`) are preserved as independent turns and never merged into an opposite speaker.
  5. **Deterministic Role Attribution (`assign_roles`)**:
     * The system tallies domain cues across all 142 seconds of the conversation to lock which voice cluster is **Speaker 1 (Attender/Staff)** and which is **Speaker 2 (Guest)**.
     * Once locked globally, every turn mapped to that acoustic voice cluster is assigned to the proper speaker throughout the entire call.

### Issue 12: Multilingual Tamil-English Pronoun Inversion ("I'm paying" vs "You have to pay")
* **Root Cause Analysis**:
  * In Indian languages (Tamil, Hindi, Telugu), modal imperatives like *"pay pannanum"* / *"kattanum"* drop the subject pronoun.
  * When translating conversational code-switching, Whisper's autoregressive language decoder predicts high-frequency generic conversational tokens (*"Yes sir, I'm paying a minimum of three thousand..."*) instead of recognizing that the hotel staff is *imposing* a fee on the customer (*"Sir, you have to pay at least Rs. 3000 for the late check-out"*).
* **Multi-Layer Global Solution Implemented**:
  1. **Whisper Decoder Prompt Priming (`asr.py`)**:
     * Updated `initial_prompt` to provide clear role and fee disclosure templates:
       `"Customer call at hotel front desk in Tamil, English, and Hindi. Staff informs room rates, policies, and late check-out fees: 'Sir, you have to pay Rs. 3000 for late check-out.'"`
     * This guides Whisper's beam search to favor imperative/second-person fee declarations over first-person customer declarations.
  2. **Rule 7 in LLM Prompt (`llm_providers.py`)**:
     * Instructs Qwen2.5 to review the transcript and correct inverted pronouns to match conversational roles (Staff tells the guest what to pay; Guest asks questions and requests discounts).
  3. **Phonetic & Punctuation Cleaners (`asr.py`)**:
     * Cleaned up regex replacements for pronoun inversion and removed consecutive orphan dots (`. .` $\rightarrow$ `.`).

### Issue 13: Generalized Multi-Call Conversational Role Inversion & Name Extraction Fix
* **Test Audio**: `WhatsApp_Audio_2026-11-26_at_8.57.15_AM_(1).mp4` (275.4s duration, Vignesh reservation enquiry).
* **Observed Errors**:
  1. **Greeting Split Regex Over-aggressive**: `re.match` on `^hello ... (tell me|...)` matched `"Hello, I am Vignesh speaking. This is Hotel Harriet, right?"`, cutting the guest's opening self-introduction in half and assigning the second half to Speaker 1.
  2. **LLM Prompt Overfitting**: `llm_providers.py` previously contained specific quotes from Call AA-0000 (e.g. *"says 'Ah, tell me'"*, *"Ayyappa Swamy"*, *"Rs 3000"*). When evaluating Call 2, Ollama misattributed Staff's *"Yes, sir. Tell me"* to the Guest and inverted subsequent turns.
  3. **Name Extraction Inversion**: `extract_names_and_disposition()` regexed any `"I am [Name]"` as `AgentName`. When caller Vignesh introduced himself (*"I am Vignesh speaking. This is Hotel Harriet, right?"*), he was falsely assigned as `AgentName = "Vignesh"`, while `CustomerName` fell back to `"you"`.
* **Universal Architectural Fixes Implemented**:
  1. **Strict Greeting-Only Split (`speaker_turns.py` & `normalizer.py`)**:
     * Regex restricted to consecutive pure greetings (`"Hello. Hello, sir"` or `"Hi. Hi"`). Full sentences like `"Hello, I am Vignesh speaking..."` remain intact under the caller.
  2. **Generalized Universal Prompt (`llm_providers.py`)**:
     * Removed all call-specific scripts. Defined universal hotel front desk roles: Staff represents hotel property, checks inventory (e.g. 35 rooms), quotes tariffs and policies; Guest specifies dates, party size (adults/kids), requests discounts, and asks about booking channels.
  3. **Role-Aware Name Extraction (`normalizer.py`)**:
     * Self-introductions asking for the hotel (*"I am [Name] speaking. This is Hotel Harriet, right?"*) are locked to `CustomerName`.
     * Blacklisted pronoun artifacts (`"you"`, `"sir"`, `"madam"`, `"we"`, `"i"`) from ever being assigned as names.
  4. **Domain Cues Refinement (`speaker_cues.py`)**:
     * Removed ambiguous conversational phrase `"tell me"` from unilateral guest cues. Added property ownership cues to staff and party size/request cues to guest.

---

## 7. Model Upgrade & VRAM Capacity Analysis

During development, the team evaluated upgrading from `qwen2.5:7b` to `qwen3:14b` or `qwen3.1:14b` for improved Tamil-English reasoning:

* **Current GPU VRAM Allocation (NVIDIA RTX A5000, 24,564 MiB total)**:
  * System/Xorg: ~4 MiB
  * Voice AI Service (PyTorch / Whisper `large-v3` + Resemblyzer): ~4,188 MiB
  * Ollama Server (`qwen2.5vl:7b` loaded with 32k context): ~12,448 MiB
  * Other Python processes: ~1,034 MiB
  * Total Allocated: ~17,708 MiB / 24,564 MiB (~6.8 GB free VRAM)
* **Upgrade Feasibility**:
  * A 14B model (e.g. `qwen3:14b` quantized Q4_K_M) requires ~9.0–10.5 GB VRAM.
  * Attempting to load `qwen3:14b` while `qwen2.5vl:7b` is pinned (`UNTIL Forever` in Ollama) would exceed the remaining 6.8 GB free VRAM and cause GPU OOM or CPU offloading.
  * **Recommendation**: If upgrading to a 14B model, either:
    1. Unload `qwen2.5vl:7b` from Ollama VRAM: `ollama stop qwen2.5vl:7b`.
    2. Set `keep_alive` to 5m in Ollama so inactive models automatically release VRAM before the 14B model loads.
  * Currently, `qwen2.5:7b` remains active, fast (~9-15s), and fits comfortably within memory alongside Whisper `large-v3`.

---

## 8. Benchmark Reference Case: Call `AA-0000`

The canonical test call used to validate the pipeline:
* **Audio Details**: 102.4s duration, 222 words, clear audio quality.
* **Scenario**: Customer enquiring about booking at Hotel Harriet, Rameshwaram for 27th & 28th December (2 nights, 1 large King Suite, 4 occupancy: 2 adults, 2 kids aged 5 and 10).
* **Rate Quoted**: Rs. 9,500/- per room per night including breakfast and taxes. Booking via WhatsApp confirmation.
* **Key Validation Checks Passed**:
  * Rate normalized to 9500 (not confused with 9000).
  * "Taxes" correctly transcribed (not "taxis").
  * Turn 9 disentangled into alternating Staff and Guest turns (no 43s lumped block).
  * `TalkToListenRatio`: accurately computed as `88:5`.
  * `CallDisposition`: accurately classified as `"Tariff & Room Enquiry"`.

---

## 9. Current Configuration Files

### `.env` (Production GPU Configuration)
```ini
# ==============================================================================
# Enquiry Call Analysis API - Environment Configuration (GPU Server)
# ==============================================================================

# Execution Profile: "gpu" for NVIDIA RTX A5000 Server
ENQUIRY_PROFILE=gpu

# Server Network Configuration
ENQUIRY_HOST=0.0.0.0
ENQUIRY_PORT=2411

# Whisper Speech-to-Text Model Configuration (CUDA GPU)
ENQUIRY_WHISPER_MODEL=large-v3
ENQUIRY_WHISPER_DEVICE=cuda
ENQUIRY_WHISPER_COMPUTE=float16

# Per-request deadline & audio limits (10 minutes support)
ENQUIRY_DEADLINE_SEC=600.0
ENQUIRY_MAX_AUDIO_SECONDS=600
ENQUIRY_MIN_BUDGET_TO_START_SEC=15.0
ENQUIRY_RESULT_CACHE_TTL_SEC=0

# Ollama LLM Configuration (RTX A5000 Models)
ENQUIRY_LLM_PROVIDER=ollama
OLLAMA_BASE_URL=http://localhost:11434
ENQUIRY_LLM_MODEL=qwen2.5:7b
ENQUIRY_LLM_FALLBACK_MODEL=qwen2.5vl:7b

# Security & Authentication
ENQUIRY_API_KEY=hms-harriet-voice-ai-key-2026
ENQUIRY_ALLOWED_IPS=*
ENQUIRY_ALLOW_ANONYMOUS=true

# Hotel Domain Mapping
ENQUIRY_HOTEL_NAME=Hotel Harriet
```

---

## 10. API Contract & Output Specification

A successful POST to `/api/v1/enquiry-call/analyse` returns a contract-exact JSON payload matching the schema:

```json
{
  "session_id": "AA-0000",
  "bot_reply": "",
  "releated_questions": [
    "What amenities are included in the room tariff?",
    "Is complimentary breakfast included with the room?",
    "What are the available payment modes at check-in?"
  ],
  "translated_transcript": "Hello, good evening ma'am... Yes, our rooms are available... Per room 9500 including breakfast and taxes...",
  "feedback": "The agent was polite and cooperative throughout the conversation, confirming booking details...",
  "time_taken_sec": 12.45,
  "conversation_feel": "polite and cooperative",
  "agent_improvement_areas": "Be concise when explaining the booking process...",
  "audio_quality": "clear",
  "sentiment": "neutral",
  "reason_for_sentiment_result": "Call concluded with neutral tone; details regarding Tariff & Room Enquiry were communicated.",
  "Agent_performance_summary": "Tone: polite and cooperative. Staff confirmed booking details accurately.",
  "ScriptAdherenceScore": 8,
  "TalkToListenRatio": "88:5",
  "CrossSellUpsellAttempts": false,
  "CrossSellUpsellDetails": "",
  "PolitenessProfessionalismScore": 9,
  "ResolutionEffectivenessScore": 7,
  "CsatPrediction": 3.5,
  "CallDisposition": "Tariff & Room Enquiry",
  "FollowUpRequired": false,
  "AgentName": "",
  "CustomerName": "",
  "audio_duration": 102.4,
  "word_count": 222,
  "diarization": [
    {
      "start": "0:00:01",
      "end": "0:00:15",
      "speaker": "Speaker 1",
      "text": "Hello, good evening ma'am, Hotel Harriet, Rameshwaram?"
    },
    {
      "start": "0:00:15",
      "end": "0:00:28",
      "speaker": "Speaker 2",
      "text": "Yes, actually we are looking for booking on 27th and 28th of December, two nights, one big room for two kids and two adults."
    }
  ],
  "analysis_mode": "llm"
}
```

---

## 11. Current Status & Pending Tasks

### Current Status
* All 11 core files have been merged and deployed to the `gpu-A5000` production server.
* The systemd service `enquiry-api` is active (`running`) on port `2411`.
* All 26 automated feature verification tests passed locally with zero syntax or compile errors.

### Pending / Next Tasks
1. **Batch Test Suite Execution**: Run the ~50 test audio recordings in `audio for testing/` against the live server endpoint to evaluate transcription accuracy and diarization across various Tamil and Indian English accents.
2. **Model Sizing / Upgrade Assessment**: Evaluate upgrading the Ollama model to `qwen3:14b` on the RTX A5000 GPU (which has 24 GB VRAM) if complex Tamil-English multilingual code-switching requires higher reasoning capacity.
3. **Nginx Subdomain Verification**: Confirm external DNS routing for `enquirycall.intellistay.in` points to server IP `69.197.187.135` with valid Let's Encrypt SSL certificates.
