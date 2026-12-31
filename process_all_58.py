import os
import subprocess
import json
import time
import sys

URL = "https://enquirycall.intellistay.in/api/v1/enquiry-call/analyse"
API_KEY = "hms-harriet-voice-ai-key-2026"
FOLDER = r"audio for testing"
RESULTS_FILE = "batch_58_results.jsonl"
SUMMARY_FILE = "batch_58_summary.json"

files = sorted([f for f in os.listdir(FOLDER) if f.endswith(".mp4")])
total_files = len(files)
print(f"Starting batch analysis of {total_files} audio files...")
sys.stdout.flush()

# Check existing completed files to resume if needed
completed = set()
if os.path.exists(RESULTS_FILE):
    with open(RESULTS_FILE, "r", encoding="utf-8") as rf:
        for line in rf:
            try:
                item = json.loads(line)
                completed.add(item.get("filename"))
            except Exception:
                pass

print(f"Already completed previously: {len(completed)} files")
sys.stdout.flush()

results_list = []

for idx, fname in enumerate(files, start=1):
    fpath = os.path.join(FOLDER, fname)
    size_kb = os.path.getsize(fpath) / 1024

    if fname in completed:
        print(f"[{idx}/{total_files}] Skipping already processed: {fname}")
        sys.stdout.flush()
        continue

    print(f"\n[{idx}/{total_files}] Processing: {fname} ({size_kb:.1f} KB)")
    sys.stdout.flush()

    session_id = f"BATCH-TEST-{idx:03d}"
    cmd = [
        "curl.exe", "-s", "-i", "-X", "POST", URL,
        "-H", f"X-Api-Key: {API_KEY}",
        "-F", f"session_id={session_id}",
        "-F", "user_id=hotel-harriet",
        "-F", f"file=@{fpath}"
    ]

    t0 = time.time()
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        elapsed = round(time.time() - t0, 2)
        output = proc.stdout

        parts = output.split("\r\n\r\n")
        if len(parts) < 2:
            parts = output.split("\n\n")
        body_part = parts[-1].strip() if len(parts) >= 2 else output.strip()

        try:
            res = json.loads(body_part)
            entry = {
                "index": idx,
                "filename": fname,
                "size_kb": round(size_kb, 1),
                "client_elapsed_sec": elapsed,
                "status": "success",
                "audio_duration": res.get("audio_duration", 0),
                "word_count": res.get("word_count", 0),
                "sentiment": res.get("sentiment"),
                "conversation_feel": res.get("conversation_feel"),
                "CallDisposition": res.get("CallDisposition"),
                "CsatPrediction": res.get("CsatPrediction"),
                "ScriptAdherenceScore": res.get("ScriptAdherenceScore"),
                "PolitenessProfessionalismScore": res.get("PolitenessProfessionalismScore"),
                "ResolutionEffectivenessScore": res.get("ResolutionEffectivenessScore"),
                "FollowUpRequired": res.get("FollowUpRequired"),
                "Agent_performance_summary": res.get("Agent_performance_summary"),
                "feedback": res.get("feedback"),
                "agent_improvement_areas": res.get("agent_improvement_areas"),
                "turns_count": len(res.get("diarization", [])),
                "sample_turns": res.get("diarization", [])[:4],
                "translated_transcript": res.get("translated_transcript", "")[:300]
            }

            print(f" -> OK ({elapsed}s) | Dur: {entry['audio_duration']}s | Disp: {entry['CallDisposition']} | CSAT: {entry['CsatPrediction']} | Feel: {entry['conversation_feel']} | Turns: {entry['turns_count']}")
            print(f"    Transcript: {entry['translated_transcript'][:100]}...")
            sys.stdout.flush()

            with open(RESULTS_FILE, "a", encoding="utf-8") as af:
                af.write(json.dumps(entry, ensure_ascii=False) + "\n")
            results_list.append(entry)

        except Exception as json_err:
            print(f" -> JSON Parse Error ({elapsed}s): {json_err}")
            print(f"    Raw preview: {body_part[:200]}")
            sys.stdout.flush()
            err_entry = {
                "index": idx,
                "filename": fname,
                "size_kb": round(size_kb, 1),
                "client_elapsed_sec": elapsed,
                "status": "json_error",
                "raw_output": body_part[:300]
            }
            with open(RESULTS_FILE, "a", encoding="utf-8") as af:
                af.write(json.dumps(err_entry, ensure_ascii=False) + "\n")

    except Exception as proc_err:
        print(f" -> Execution Error: {proc_err}")
        sys.stdout.flush()

print("\nBatch analysis run complete!")
sys.stdout.flush()
