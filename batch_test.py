import os
import subprocess
import json
import time

URL = "https://enquirycall.intellistay.in/api/v1/enquiry-call/analyse"
API_KEY = "hms-harriet-voice-ai-key-2026"
FOLDER = r"audio for testing"

files = sorted([f for f in os.listdir(FOLDER) if f.endswith(".mp4")])
print(f"Total files in folder: {len(files)}")

# Let's test the first 4 real customer files
for idx, fname in enumerate(files[:4]):
    fpath = os.path.join(FOLDER, fname)
    size_kb = os.path.getsize(fpath) / 1024
    print(f"\n{'='*75}")
    print(f"[{idx+1}/{len(files[:4])}] Testing: {fname} ({size_kb:.1f} KB)")
    print(f"{'='*75}")

    session_id = f"REAL-DATA-{idx+1:02d}"
    out_file = f"result_{idx+1:02d}.json"
    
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
        # Separate HTTP headers and JSON body
        if "\r\n\r\n" in output:
            header_part, body_part = output.split("\r\n\r\n", 1)
        elif "\n\n" in output:
            header_part, body_part = output.split("\n\n", 1)
        else:
            header_part, body_part = "", output

        # Check HTTP status
        status_line = header_part.splitlines()[0] if header_part else "NO_HEADER"
        print(f"Status: {status_line} | Round-Trip: {elapsed:.2f}s")
        
        try:
            res = json.loads(body_part.strip())
            with open(out_file, "w", encoding="utf-8") as out_f:
                json.dump(res, out_f, indent=2, ensure_ascii=False)
                
            print(f"Duration: {res.get('audio_duration')}s | Word Count: {res.get('word_count')}")
            print(f"Sentiment: {res.get('sentiment')} | Conversation Feel: {res.get('conversation_feel')}")
            print(f"Disposition: {res.get('CallDisposition')} | CSAT: {res.get('CsatPrediction')}")
            print(f"Agent Summary: {res.get('Agent_performance_summary')}")
            print(f"\n--- Translated Transcript ---")
            print(res.get('translated_transcript', ''))
            print(f"\n--- Diarization ({len(res.get('diarization', []))} turns) ---")
            for t in res.get('diarization', [])[:10]:
                print(f"[{t.get('start')} -> {t.get('end')}] {t.get('speaker')}: {t.get('text')}")
            if len(res.get('diarization', [])) > 10:
                print(f"... and {len(res.get('diarization', [])) - 10} more turns")
            print(f"\nSaved to: {out_file}")
        except Exception as e:
            print("Failed to parse JSON body:", e)
            print("Raw body preview:", body_part[:300])
    except Exception as e:
        print("EXCEPTION:", str(e))
