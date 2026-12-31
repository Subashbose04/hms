"""Orchestration: ffprobe gate -> wav -> Whisper -> speaker turns -> LLM (or heuristic) -> contract JSON."""
import asyncio
import glob
import hashlib
import json
import logging
import os
import shutil
import tempfile
import time
from typing import Callable, Optional

from . import asr, audio, diarize_first, errors, heuristics, llm_providers, normalizer, rag, speaker_turns, tone_evidence
from .concurrency import Deadline
from .schemas import AnalysisResult
from .settings import Settings

logger = logging.getLogger(__name__)
TEMP_PREFIX = "enquiry_"


def sweep_stale_temp(max_age_sec: int = 3600) -> int:
    n = 0
    for d in glob.glob(os.path.join(tempfile.gettempdir(), TEMP_PREFIX + "*")):
        try:
            if time.time() - os.path.getmtime(d) > max_age_sec:
                shutil.rmtree(d, ignore_errors=True)
                n += 1
        except OSError:
            pass
    return n


def new_workdir() -> tempfile.TemporaryDirectory:
    return tempfile.TemporaryDirectory(prefix=TEMP_PREFIX)


def probe_duration(path: str) -> float:
    return audio.probe_duration(path)


def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def tagged_transcript(turns) -> str:
    return "\n".join(
        f"{'Speaker 1 (Marketing Agent)' if t['speaker'].startswith('Speaker 1') else 'Speaker 2 (Client)'}: {t['text']}"
        for t in turns if t.get("text"))


def check_transcription_clarity(wav: str, tr: dict, audio_dur: float) -> tuple:
    """
    Returns (is_sufficient, coverage_ratio, avg_prob).
    Enforces the threshold: At least 50% (0.50) of the audio must have transcribed speech
    for the LLM to evaluate the call. Otherwise, the audio is classified as unclear.
    """
    segs = tr.get("segments") or []
    words = tr.get("words") or []
    transcript = (tr.get("transcript") or "").strip()

    if not segs or not transcript:
        return False, 0.0, 0.0

    avg_prob = sum(float(w.get("prob", 1.0)) for w in words) / len(words) if words else 1.0
    _prompt_echo = ("all dialogue in hindi", "all dialogue is translated", "translated into fluent, accurate english")
    transcribed_dur = sum(
        max(0.0, float(s["end"]) - float(s["start"]))
        for s in segs
        if s.get("text", "").strip() and not any(p in s["text"].lower() for p in _prompt_echo)
    )
    total_dur = float(audio_dur or 0.0)
    if total_dur <= 0:
        total_dur = float(segs[-1].get("end", 0.0)) if segs else 0.0

    if total_dur <= 0:
        return True, 1.0, round(avg_prob, 2)

    coverage = min(1.0, transcribed_dur / total_dur)
    word_count = len(transcript.split())

    # Also measure actual non-silent audio frames in wav so Whisper prompt hallucinations
    # over long silence don't inflate coverage above 50%.
    active_ratio = 1.0
    try:
        import numpy as np
        import soundfile as sf

        data, sr = sf.read(wav, dtype="float32")
        if data.ndim > 1:
            data = data.mean(axis=1)
        frame_len = max(1, int(0.5 * sr))
        n_frames = len(data) // frame_len
        if n_frames >= 2:
            frames = data[: n_frames * frame_len].reshape(n_frames, frame_len)
            rms = np.sqrt(np.mean(frames ** 2, axis=1))
            ref = float(np.percentile(rms, 95))
            thresh = max(1e-4, 0.08 * ref)
            active_ratio = float(np.mean(rms >= thresh))
    except Exception:
        pass

    effective_coverage = min(coverage, active_ratio)

    # Strict 50% threshold: At least 50% of the audio duration must be active transcribed speech
    is_sufficient = (effective_coverage >= 0.50) and (word_count >= 3) and (avg_prob >= 0.20)
    return is_sufficient, round(effective_coverage, 2), round(avg_prob, 2)


async def run(
    call_id: int,
    audio_path: str,
    workdir: str,
    settings: Settings,
    deadline: Deadline,
    direction: Optional[int] = None,
    hotel_name: Optional[str] = None,
    lang: Optional[str] = None,
    disconnected: Optional[Callable[[], "asyncio.Future"]] = None,
) -> AnalysisResult:

    rag_sources = []
    async def alive():
        deadline.check()
        if disconnected is not None and await disconnected():
            raise errors.EnquiryError(499, "CLIENT_CLOSED", "Client disconnected.")

    t0 = time.monotonic()
    marks = {}

    def mark(name, since):
        marks[name] = round(time.monotonic() - since, 1)
        return time.monotonic()

    hotel = (hotel_name or settings.hotel_name).strip()
    if not hotel or hotel.lower() in ("string", "null", "none"):
        hotel = settings.hotel_name

    dur = await asyncio.to_thread(probe_duration, audio_path)
    wav = os.path.join(workdir, "call.wav")
    ok = await asyncio.to_thread(audio.convert_to_wav, audio_path, wav)
    if not ok:
        raise errors.bad_request("Audio could not be decoded.", "UNSUPPORTED_TYPE")
    await alive()

    # Verify duration directly on converted WAV file to reflect true audio length
    wav_dur = await asyncio.to_thread(probe_duration, wav)
    if wav_dur > 0:
        dur = max(dur, wav_dur)
    logger.info("[Enquiry %s] Verified audio duration: %.2fs (wav_dur=%.2fs)", call_id, dur, wav_dur)

    if dur > settings.max_audio_seconds:
        raise errors.audio_too_long(settings.max_audio_seconds)

    t = time.monotonic()
    dz = None
    try:
        if getattr(settings, "pipeline_mode", "transcribe_first") == "diarize_first":
            # voice pieces first, then Whisper per piece: a line never mixes two speakers
            tr, dz = await asyncio.to_thread(diarize_first.run, wav, hotel, settings, lang, direction, audio_path)
        else:
            tr = await asyncio.to_thread(asr.transcribe, wav, hotel, settings, lang)
    except errors.EnquiryError:
        raise
    except Exception as e:
        logger.error("[Enquiry %s] ASR failed: %s (%s)", call_id, type(e).__name__, e, exc_info=True)
        raise errors.internal("Transcription failed.")
    t = mark("asr", t)
    if not tr["segments"] or not tr["transcript"].strip():
        raise errors.no_speech()
    await alive()

    is_clear, coverage, avg_prob = await asyncio.to_thread(check_transcription_clarity, wav, tr, dur or 0.0)
    if not is_clear:
        logger.warning("[Enquiry %s] Audio unclear: coverage=%.2f avg_prob=%.2f (< 50%% threshold); skipping diarization and LLM",
                       call_id, coverage, avg_prob)
        tr["transcript"] = ""
        turns = []
        quality = await asyncio.to_thread(audio.get_audio_quality, wav)
        quality = "noisy" if quality == "clear" else quality
        llm = {
            "sentiment": "negative",
            "reason_for_sentiment_result": "Audio is unclear; less than 50% of the call audio was transcribed.",
            "conversation_feel": "unclear",
            "Agent_performance_summary": "Tone: unclear. Insufficient dialogue transcribed (< 50% audio coverage) to evaluate agent performance.",
            "feedback": "Audio is unclear. Less than 50% of the audio transcription is available, so reliable performance feedback cannot be generated.",
            "agent_improvement_areas": "Ensure call audio recording is clear with audible speech to enable automated QA analysis.",
            "related_questions": [
                "Could the call recording be re-uploaded with clearer audio?",
                "Is an alternative recording available for this call?",
            ],
            "ScriptAdherenceScore": 0,
            "PolitenessProfessionalismScore": 0,
            "ResolutionEffectivenessScore": 0,
            "CsatPrediction": 0.0,
            "CrossSellUpsellAttempts": False,
            "CrossSellUpsellDetails": "",
            "CallDisposition": "Unclear Audio",
            "FollowUpRequired": True,
            "AgentName": "",
            "CustomerName": "",
        }
        mode, model = "unclear_audio", None
        marks["llm"] = 0.0
    else:
        if dz is None:
            dz = await asyncio.to_thread(
                speaker_turns.diarize, wav, tr["segments"], audio_path, settings, direction, tr.get("words")
            )
        turns = dz["turns"]
        if dz.get("segments"):
            tr["segments"] = dz["segments"]
        if turns:
            # keep translated_transcript consistent with the speaker-aware fixes applied to the turns
            tr["transcript"] = " ".join(t["text"] for t in turns if t.get("text")).strip() or tr["transcript"]
        t = mark("diarize", t)
        await alive()

        quality = await asyncio.to_thread(audio.get_audio_quality, wav)
        on_gpu = tr["device"] == "cuda"
        tagged = tagged_transcript(turns)

        try:
            seg_speakers = [dz["role_map"].get(l, "Speaker 1 (Attender)") for l in dz["labels"]]
            ev = await asyncio.to_thread(tone_evidence.compute, tr["segments"], seg_speakers, tr.get("words", []), wav)
            block = tone_evidence.format_block(ev)
        except Exception as e:  # noqa: BLE001
            logger.warning("[Enquiry %s] tone evidence skipped: %s", call_id, type(e).__name__)
            block = ""

        t = mark("quality_tone", t)
        kb = rag.get_knowledge_base(settings.kb_dir)
        rag_context, rag_sources = kb.format_context_for_prompt(tr.get("transcript", ""), top_k=settings.rag_top_k)
        

        llm, model = await llm_providers.analyse(
            tagged, block, on_gpu, deadline, settings,
            initial_diarization=turns, rag_context=rag_context,
        )
        t = mark("llm", t)
        logger.info("[Enquiry %s] stage seconds: %s dur=%.0fs", call_id, marks, dur or 0)
        mode = "llm"
        if llm is None:
            if settings.llm_failure_mode == "error":
                raise errors.llm_failed()
            llm, mode, model = heuristics.analyse(tr["transcript"]), "heuristic", None
    deadline.check()

    if llm is not None:
        llm["_rag_context_used"] = bool(rag_sources)
        llm["_rag_sources"] = rag_sources
    result = normalizer.build_result(
        call_id, llm, turns, tr["transcript"], quality, dur or 0.0,
        time.monotonic() - t0, settings.speaker_label, mode,
        diarization_source=getattr(settings, "diarization_source", "acoustic"))
    result.llm_model = model
    result.stage_timings = json.dumps(marks)
    return result
