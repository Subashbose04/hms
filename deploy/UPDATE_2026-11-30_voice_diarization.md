# Deploy: Voice-based diarization update (2026-11-30)

**What this update does**
- Speakers (Staff / Guest) are decided from the **voice** (SpeechBrain ECAPA-TDNN + K-Means), not by the LLM.
- Qwen (Ollama) now only writes **feedback, scores, summary, disposition, names** — shorter prompt, faster.
- Text fixes: hotel/place names by spelling similarity, "I am paying" → "you have to pay" (staff turns),
  "17 days" → "17,000" (only when price × days matches), "Name of arrival time" → "What is your arrival time",
  Whisper spacing glitches (`Rs .3000`, `check -outs`, `p .m.`, `o 'clock`).

## Files changed (all inside `deploy/update_voice_diarization_2026-11-30.zip`)

| File | Change |
|---|---|
| `app/enquiry_call/models.py` | New ECAPA speaker-encoder loader (falls back to Resemblyzer automatically) |
| `app/enquiry_call/speaker_turns.py` | ECAPA embeddings, K-Means clustering, voice-change split, backchannel / sentence / short-clip rules, phrase protection, staff-pronoun + amount fixes, role scoring ("calling from <hotel>" vs outside caller, price quotes, guest requests) |
| `app/enquiry_call/speaker_cues.py` | Removed generic "calling from" from staff cues (travel agents say it too) |
| `app/enquiry_call/asr.py` | Hotel/place fuzzy fixes, arrival-time fix, spacing fixes, fixed broken "paying 3000" regex; Whisper settings split into reusable `whisper_kwargs()` / `process_raw_segments()` |
| `app/enquiry_call/diarize_first.py` | **NEW (optional, off by default):** split by voice first, then Whisper each speaker piece — enable with `ENQUIRY_PIPELINE_MODE=diarize_first` |
| `app/enquiry_call/settings.py` | New settings: `speaker_embedder`, `ecapa_dir`, `diarization_source` |
| `app/enquiry_call/main.py` | Preloads the speaker encoder at startup (logs which one) |
| `app/enquiry_call/pipeline.py` | `translated_transcript` built from the corrected turns; passes `diarization_source` |
| `app/enquiry_call/normalizer.py` | Final `diarization` = voice turns (LLM diarization only in legacy mode) |
| `app/enquiry_call/llm_providers.py` | Prompt no longer asks Qwen to rebuild diarization (acoustic mode) |
| `app/enquiry_call/llm_schema.py` | `diarization` no longer a required LLM field (acoustic mode) |
| `requirements.txt` | + `speechbrain`, `torchaudio`, `scikit-learn` |
| `.env.example` | Documents the 3 new settings |

## New `.env` settings

```ini
ENQUIRY_SPEAKER_EMBEDDER=ecapa            # or resemblyzer (old)
ENQUIRY_ECAPA_DIR=pretrained_models/spkrec-ecapa-voxceleb
ENQUIRY_DIARIZATION_SOURCE=acoustic       # or llm (old behaviour)
ENQUIRY_PIPELINE_MODE=transcribe_first    # or diarize_first (experimental, being tested)
```
All four default to the values above if missing.

### Trying diarize-first on the server (optional, after the normal deploy works)
```bash
cd "$APP_DIR"
sudo sed -i 's/^ENQUIRY_PIPELINE_MODE=.*/ENQUIRY_PIPELINE_MODE=diarize_first/' .env || true
grep -q ENQUIRY_PIPELINE_MODE .env || echo "ENQUIRY_PIPELINE_MODE=diarize_first" | sudo tee -a .env
sudo systemctl restart enquiry-api
# send the same test call, compare diarization + time_taken_sec; logs show "[DiarizeFirst] piece i/N"
sudo journalctl -u enquiry-api -n 80 --no-pager | grep -E "DiarizeFirst|stage seconds"
```
Switch back: set `ENQUIRY_PIPELINE_MODE=transcribe_first` and restart.

---

## Step-by-step on the Ubuntu server

### 0. Find the real app folder and service user
```bash
systemctl cat enquiry-api | grep -E "WorkingDirectory|User|ExecStart"
```
Use the `WorkingDirectory` value below (repo file says `/data/call-enquiry`; PROJECT_CONTEXT says `/data/Call Enquiry Python`).
```bash
APP_DIR="/data/Call Enquiry Python"     # <-- set to WorkingDirectory from the command above
cd "$APP_DIR"
```

### 1. Backup current code and .env
```bash
sudo tar czf ~/enquiry_backup_$(date +%F_%H%M).tgz -C "$APP_DIR" app requirements.txt .env
ls -lh ~/enquiry_backup_*.tgz
```

### 2. Upload the zip (run on your Windows PC, PowerShell)
```powershell
scp "C:\My Projects\Call Enquiry Python\deploy\update_voice_diarization_2026-11-30.zip" <user>@69.197.187.135:/tmp/
```

### 3. Unpack over the app (server)
```bash
sudo apt-get install -y unzip
cd "$APP_DIR"
sudo unzip -o /tmp/update_voice_diarization_2026-11-30.zip
```
(`.env` is NOT overwritten — only `.env.example`.)

### 4. Install new Python packages (server)
```bash
cd "$APP_DIR" && source .venv/bin/activate
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda)"
```
Install **torchaudio with the SAME version and CUDA build as torch**. Example: if it prints `torch 2.5.1+cu121`:
```bash
pip install "torchaudio==2.5.1" --index-url https://download.pytorch.org/whl/cu121
pip install speechbrain scikit-learn
python -c "import torch, torchaudio, speechbrain, sklearn; print('OK', torch.__version__, torchaudio.__version__, speechbrain.__version__)"
```

### 5. Download the ECAPA model once (server, needs internet to huggingface.co)
```bash
cd "$APP_DIR" && source .venv/bin/activate
python -c "from speechbrain.inference.speaker import EncoderClassifier; EncoderClassifier.from_hparams(source='speechbrain/spkrec-ecapa-voxceleb', savedir='pretrained_models/spkrec-ecapa-voxceleb'); print('ECAPA ready')"
```
If the service runs as a non-root user, give it the folder: `sudo chown -R <service-user> "$APP_DIR/pretrained_models"`.

### 6. Add the settings to `.env`
```bash
cd "$APP_DIR"
grep -q ENQUIRY_SPEAKER_EMBEDDER .env || echo "ENQUIRY_SPEAKER_EMBEDDER=ecapa" | sudo tee -a .env
grep -q ENQUIRY_DIARIZATION_SOURCE .env || echo "ENQUIRY_DIARIZATION_SOURCE=acoustic" | sudo tee -a .env
grep -E "SPEAKER_EMBEDDER|DIARIZATION_SOURCE|HOTEL_NAME" .env
```

### 7. Restart and check the logs
```bash
sudo systemctl restart enquiry-api
sleep 20
sudo systemctl status enquiry-api --no-pager | head -15
sudo journalctl -u enquiry-api -n 80 --no-pager | grep -Ei "speaker encoder|ECAPA|error|Traceback"
```
You must see: `[Startup] Speaker encoder ready: ecapa`.
If you see `falling back to Resemblyzer`, step 4 or 5 failed — read the error on that line.

### 8. Test with a real call
```bash
curl -s https://enquirycall.intellistay.in/api/v1/enquiry-call/health
curl -s -X POST https://enquirycall.intellistay.in/api/v1/enquiry-call/analyse \
  -H "X-Api-Key: <your key>" \
  -F "session_id=TEST-ECAPA-01" -F "user_id=hotel-harriet" \
  -F "file=@/tmp/test_call.mp4" | python3 -m json.tool | head -80
sudo journalctl -u enquiry-api -n 40 --no-pager | grep -E "engine=|Diarization\]|stage seconds"
```
Check: `diarization` alternates Speaker 1 / Speaker 2 correctly; logs show `smoothed-ecapa`.

---

## Rollback (if anything goes wrong)

**Quick switch back without code rollback** — edit `.env`, then `sudo systemctl restart enquiry-api`:
```ini
ENQUIRY_SPEAKER_EMBEDDER=resemblyzer
ENQUIRY_DIARIZATION_SOURCE=llm
```

**Full rollback**:
```bash
cd "$APP_DIR" && sudo tar xzf ~/enquiry_backup_<timestamp>.tgz -C "$APP_DIR"
sudo systemctl restart enquiry-api
```

## Known limits (still true after this update)
- Very short interjections ("Okay, sir" < 0.5 s) spoken over the other person can still be merged into the other speaker's line.
- Whisper translation errors in meaning (e.g. "65 plus 3000 is 10,000") are not fixed by rules.
- Tested locally on 3 calls (CPU). Server uses GPU float16 Whisper, so text can differ slightly. Re-check a few calls after deploy.
