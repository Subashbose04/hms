import os
import subprocess
import json
import time

URL = "https://enquirycall.intellistay.in/api/v1/enquiry-call/analyse"
API_KEY = "hms-harriet-voice-ai-key-2026"
FOLDER = r"audio for testing"

files = sorted([f for f in os.listdir(FOLDER) if f.endswith(".mp4")])

# Test files from 5 to 10
for idx, fname in enumerate(files[4:10], start=5):
    fpath = os.path.join(FOLDER, fname)
    size_kb = os.path.getsize(fpath) / 1024
    print(f"\n{'='*75}")
    print(f"[{idx}/{len(files)}] Testing: {fname} ({size_kb:.1f} KB)")
    print(f"{'='*75}")

    session_id = f"REAL-DATA-{idx:02d}"
    out_file = f"result_{idx:02d}.json"
    
    cmd = [
        "curl.exe", "-s", "-i", "-X", "POST", URL,
        "-H", f"X-Api-Key: {API_KEY}",
        "-F", f"session_id={session_id}",
        "-F", "user_id=hotel-harriet",
        "-F", f"file=@{fpath}"
    ]
    
    t0 = time.time()
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        elapsed = time.time() - t0
        output = proc.stdout
        
        # Split on the last double newline to get the JSON body (skipping any 100 Continue)
        parts = output.split("\r\n\r\n")
        if len(parts) < 2:
            parts = output.split("\n\n")
        body_part = parts[-1].strip() if len(parts) >= 2 else output.strip()
        
        try:
            res = json.loads(body_part)
            with open(out_file, "w", encoding="utf-8") as out_f:
                json.dump(res, out_f, indent=2, ensure_ascii=False)
                
            print(f"Duration: {res.get('audio_duration')}s | Word Count: {res.get('word_count')} | Round-Trip: {elapsed:.2f}s")
            print(f"Sentiment: {res.get('sentiment')} | Conversation Feel: {res.get('conversation_feel')}")
            print(f"Disposition: {res.get('CallDisposition')} | CSAT: {res.get('CsatPrediction')}")
            print(f"Agent Summary: {res.get('Agent_performance_summary')}")
            print(f"\n--- Translated Transcript ---")
            print(res.get('translated_transcript', ''))
            print(f"\n--- Diarization ({len(res.get('diarization', []))} turns) ---")
            for t in res.get('diarization', [])[:8]:
                print(f"[{t.get('start')} -> {t.get('end')}] {t.get('speaker')}: {t.get('text')}")
            if len(res.get('diarization', [])) > 8:
                print(f"... and {len(res.get('diarization', [])) - 8} more turns")
            print(f"\nSaved to: {out_file}")
        except Exception as e:
            print("Failed to parse JSON body:", e)
            print("Raw body preview:", body_part[:300])
    except Exception as e:
        print("EXCEPTION:", str(e))
