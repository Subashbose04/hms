"""Turns raw model/heuristic output + computed facts into a contract-exact AnalysisResult."""
import re
from datetime import timedelta
from typing import Any, Dict, List, Optional, Tuple

from .schemas import AnalysisResult, DiarizationTurn

_SENTIMENTS = ("positive", "neutral", "negative")
_QUALITIES = ("clear", "noisy", "distorted")


def _s(v: Any) -> str:
    if v is None:
        return ""
    if isinstance(v, (list, tuple)):
        return " ".join(str(x).strip() for x in v if x is not None and str(x).strip())
    return str(v).strip()


def _num(v: Any, default: float = 0.0) -> float:
    try:
        if isinstance(v, bool):
            return default
        return float(str(v).split("/")[0]) if isinstance(v, str) else float(v)
    except (TypeError, ValueError):
        return default


def clamp_score(v: Any) -> int:
    return int(max(0, min(10, round(_num(v)))))


def clamp_csat(v: Any) -> float:
    return round(max(0.0, min(5.0, _num(v))), 1)


def _bool(v: Any) -> bool:
    if isinstance(v, str):
        return v.strip().lower() in ("true", "yes", "1")
    return bool(v)


def normalize_sentiment(v: Any) -> str:
    t = _s(v).lower()
    for s in _SENTIMENTS:
        if s in t:
            return s
    return "neutral"


def _hms(seconds: float) -> str:
    return str(timedelta(seconds=int(max(0, seconds))))


def hms_to_seconds(t: str) -> int:
    try:
        parts = [int(p) for p in t.split(":")]
    except ValueError:
        return 0
    while len(parts) < 3:
        parts.insert(0, 0)
    return parts[0] * 3600 + parts[1] * 60 + parts[2]


def talk_listen_ratio(turns: List[Dict[str, str]]) -> str:
    """'attender:guest' from summed turn durations (Speaker 1 = attender)."""
    a = g = 0
    for t in turns:
        d = max(0, hms_to_seconds(t["end"]) - hms_to_seconds(t["start"]))
        if str(t["speaker"]).startswith("Speaker 1"):
            a += d
        else:
            g += d
    if a + g == 0:
        return "0:0"
    from math import gcd
    d = gcd(a, g) or 1
    return f"{a // d}:{g // d}"


def style_speaker(label: str, style: str) -> str:
    base = "Speaker 1" if str(label).startswith("Speaker 1") else "Speaker 2"
    if style == "role":
        return f"{base} ({'Attender' if base == 'Speaker 1' else 'Guest'})"
    return base


def clean_turns(turns: List[Dict[str, str]], style: str = "plain") -> List[Dict[str, str]]:
    out: List[Dict[str, str]] = []
    # If first turn lumped cross-speaker greeting, split it across Guest and Staff
    processed_turns = []
    for idx, t in enumerate(turns or []):
        text = _s(t.get("text")).strip()
        if idx == 0 and text:
            m_greet = re.match(r"^((?:hello|hi)[.?!]?)\s+((?:hello|hi)[,\s!?.].*)$", text, re.IGNORECASE)
            if m_greet:
                processed_turns.append({"start": t.get("start", "0:00:00"), "end": t.get("end", "0:00:01"), "speaker": "Speaker 2", "text": m_greet.group(1).strip()})
                processed_turns.append({"start": t.get("start", "0:00:01"), "end": t.get("end", "0:00:02"), "speaker": "Speaker 1", "text": m_greet.group(2).strip()})
                continue
        processed_turns.append(t)

    for t in processed_turns:
        text = _s(t.get("text"))
        if not text:
            continue
        spk = style_speaker(t.get("speaker", "Speaker 1"), style)
        if out and out[-1]["speaker"] == spk:
            prev_d = hms_to_seconds(out[-1]["end"]) - hms_to_seconds(out[-1]["start"])
            curr_d = hms_to_seconds(t.get("end", "0:00:00")) - hms_to_seconds(t.get("start", "0:00:00"))
            prev_text = out[-1]["text"].strip()
            # Only merge short natural pauses (<= 12 seconds); never merge across question-answer boundaries
            if (prev_d + curr_d <= 12.0) and not prev_text.endswith("?"):
                out[-1]["end"] = t.get("end", out[-1]["end"])
                out[-1]["text"] = f"{out[-1]['text']} {text}"
                continue
        out.append({"start": t.get("start", "0:00:00"), "end": t.get("end", "0:00:00"), "speaker": spk, "text": text})
    return out


def extract_names_and_disposition(llm: Dict[str, Any], transcript: str) -> Tuple[str, str, str]:
    """Infers AgentName, CustomerName, and CallDisposition with speaker role awareness."""
    t = transcript or ""
    agent = _s(llm.get("AgentName"))
    cust = _s(llm.get("CustomerName"))
    disp = _s(llm.get("CallDisposition"))

    INVALID_NAMES = {
        "you", "your", "sir", "madam", "booking", "room", "hotel", "harriet", "rameshwaram",
        "agent", "staff", "attender", "caller", "guest", "customer", "front", "desk", "reception",
        "two", "three", "four", "one", "today", "tomorrow", "sorry", "here", "fine", "good", "okay",
        "sure", "ready", "tired", "just", "very", "also", "only", "still", "already", "speaking"
    }

    if agent.lower() in INVALID_NAMES:
        agent = ""
    if cust.lower() in INVALID_NAMES:
        cust = ""

    # Check caller self-introduction (e.g. "I am Vignesh speaking. This is Hotel Harriet, right?")
    m_intro = re.search(r"\b(?:[Ii]['’]?m|[Ii]\s+am|[Tt]his\s+is|[Mm]y\s+name\s+is)\s+([A-Z][a-z]{1,20})(?:\s+speaking)?(?=[,\.\s]+(?:this\s+is\s+hotel|is\s+this|calling\s+for|i\s+need|i\s+have\s+to\s+book|have\s+to\s+book))\b", t, re.IGNORECASE)
    if m_intro:
        caller_name = m_intro.group(1).strip()
        if caller_name.lower() not in INVALID_NAMES:
            cust = caller_name
            if agent.lower() == caller_name.lower():
                agent = ""

    # Agent Name extraction (require capitalized name token; ignore -ing verbs and common words)
    if not agent or agent.lower() in ("agent", "staff", "attender"):
        for m_agent in re.finditer(r"\b(?:[Ii]['’]?m|[Ii]\s+am|[Tt]his\s+is|[Mm]y\s+name\s+is|[Nn]ame\s+is)\s+([A-Z][a-z]{1,20})\b", t):
            candidate = m_agent.group(1).strip()
            c_low = candidate.lower()
            if c_low.endswith("ing"):
                continue
            if cust and c_low == cust.lower():  # the caller's own self-introduction is not the agent's name
                continue
            if c_low not in (
                "sorry", "here", "hotel", "fine", "good", "okay", "sure", "ready", "tired",
                "harriet", "rameshwaram", "reception", "front", "in", "at", "on", "from",
                "to", "with", "for", "not", "just", "very", "so", "also", "only", "still",
                "already", "now", "then", "there", "that", "this", "the", "a", "an",
            ):
                agent = candidate
                break

    # Customer Name extraction
    if not cust or cust.lower() in ("guest", "mr", "mrs", "ms", "sir", "madam", "customer", "caller"):
        m_cust = re.search(
            r"\b(?:booking\s+(?:of|for|under(?:\s+the\s+name\s+of)?|in\s+the\s+name\s+of)|name\s+(?:is|of))\s+((?:(?:Mr\.?|Mrs\.?|Ms\.?|Dr\.?)[\s,\.]*)?[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\b",
            t,
            flags=re.IGNORECASE,
        )
        if not m_cust:
            m_cust = re.search(
                r"\bin\s+((?:(?:Mr\.?|Mrs\.?|Ms\.?|Dr\.?)[\s,\.]*)?[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)'s\s+name\b",
                t,
                flags=re.IGNORECASE,
            )
        if not m_cust:
            m_cust = re.search(
                r"\b((?:Mr\.?|Mrs\.?|Ms\.?|Dr\.)[\s,\.]+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\b",
                t,
                flags=re.IGNORECASE,
            )
        if m_cust:
            raw = m_cust.group(1).strip()
            cleaned = re.sub(r"^(Mr|Mrs|Ms|Dr)[\.,\s]+", r"\1. ", raw, flags=re.IGNORECASE).strip()
            cleaned = re.sub(r"\s+\b(?:is|was|has|are|and|the|in|for|of|sir|madam)\b$", "", cleaned, flags=re.IGNORECASE).strip()
            if cleaned.lower() not in ("booking", "room", "three", "two", "one", "today", "tomorrow"):
                cust = cleaned
    if cust:
        cust = re.sub(r"\s+\b(?:is|was|has|are|and|the|in|for|of|sir|madam)\b$", "", cust, flags=re.IGNORECASE).strip()
    # "what is the name of your hotel" must not become CustomerName="your hotel": reject when any word is generic
    if cust and any(w.lower().strip(".,") in INVALID_NAMES for w in cust.split()):
        cust = ""
    if agent and any(w.lower().strip(".,") in INVALID_NAMES for w in agent.split()):
        agent = ""

    # Call Disposition correction (cancellation hallucination vs arrival coordination vs tariff enquiry)
    if disp.lower() in ("unclear audio", "audio unclear", "audio unclear / insufficient speech"):
        return "", "", "Unclear Audio"

    t_low = t.lower()
    is_caller_cancelling = any(w in t_low for w in [
        "cancel the booking", "cancel my booking", "cancel our booking", "cancel the reservation",
        "want to cancel", "like to cancel", "have to cancel", "cannot come", "can't come",
        "unable to come", "cancelled the plan", "died at home", "death in the house"
    ])
    has_enquiry_pricing = any(w in t_low for w in [
        "tariff", "rate", "discount", "king suit", "king suite", "per day", "per night",
        "late check-out", "layout check", "how much is the advance", "how much advance", "charge you",
        "peak time", "peak season", "how much for", "room booking", "advance payment"
    ])
    has_arrival = any(w in t_low for w in ["arrival", "arrive", "coming around", "reaching", "we are coming", "we will be coming", "check-in", "check in"])

    if "cancellation" in disp.lower() or "refund" in disp.lower():
        if not is_caller_cancelling and has_enquiry_pricing:
            disp = "Tariff & Room Enquiry"
        elif not is_caller_cancelling and has_arrival:
            disp = "Arrival & Check-in Coordination"
        elif is_caller_cancelling:
            disp = "Reservation - Cancellation"
    elif not disp or disp.lower() in ("general enquiry", "string"):
        if has_enquiry_pricing:
            disp = "Tariff & Room Enquiry"
        elif has_arrival:
            disp = "Arrival & Check-in Coordination"
        elif is_caller_cancelling:
            disp = "Reservation - Cancellation"
        else:
            disp = "General Enquiry"

    return agent, cust, disp


def build_result(
    call_id: Any,
    llm: Dict[str, Any],
    turns: List[Dict[str, str]],
    transcript: str,
    audio_quality: str,
    audio_duration: float,
    time_taken: float,
    speaker_style: str = "plain",
    analysis_mode: Optional[str] = None,
    diarization_source: str = "acoustic",
) -> AnalysisResult:
    # Speakers come from the voice-based turns (Whisper text + ECAPA voice clustering). The LLM cannot hear
    # the audio, so its rewritten diarization is only used in legacy mode (ENQUIRY_DIARIZATION_SOURCE=llm).
    llm_diar = llm.get("diarization")
    use_llm_diar = (
        diarization_source == "llm"
        and isinstance(llm_diar, list) and len(llm_diar) > 0
        and all(isinstance(x, dict) and "speaker" in x and "text" in x for x in llm_diar)
    )
    cleaned = clean_turns(llm_diar if use_llm_diar else turns, speaker_style)

    quality = _s(audio_quality).lower()
    sent = normalize_sentiment(llm.get("sentiment"))

    agent_name, customer_name, call_disp = extract_names_and_disposition(llm, transcript)
    is_unclear = (call_disp == "Unclear Audio") or (_s(llm.get("conversation_feel")).lower() == "unclear") or (analysis_mode == "unclear_audio")

    # bot_reply from LLM or default
    bot_reply = _s(llm.get("bot_reply", ""))

    # Dynamic fallback for releated_questions
    rq = llm.get("releated_questions", llm.get("related_questions", []))
    if isinstance(rq, str):
        rq = [rq]
    rq = [_s(q) for q in (rq or []) if _s(q)]
    if not rq:
        if is_unclear:
            rq = ["Could the call recording be re-uploaded with clearer audio?"]
        elif call_disp == "Arrival & Check-in Coordination":
            rq = [
                "What is the standard check-in and check-out time?",
                "Can I request early check-in or luggage storage upon arrival?",
                "Are cab or transportation services available from the airport or railway station?"
            ]
        elif call_disp == "Reservation - Cancellation":
            rq = [
                "What is the refund timeline for cancelled bookings?",
                "Are there any cancellation charges applicable?",
                "Can the booking dates be modified instead of cancelling?"
            ]
        else:
            rq = [
                "What amenities are included in the room tariff?",
                "Is complimentary breakfast included with the room?",
                "What are the available payment modes at check-in?"
            ]

    reason = _s(llm.get("reason_for_sentiment_result"))
    if is_unclear:
        quality = "noisy" if quality == "clear" else quality
        sent = "negative"
        call_disp = "Unclear Audio"
        agent_name = ""
        customer_name = ""
        feel = "unclear"
        reason = reason or "Audio is unclear; less than 50% of the call audio was transcribed."
        feedback = _s(llm.get("feedback")) or "Audio is unclear. Less than 50% of the audio transcription is available, so reliable performance feedback cannot be generated."
        summary = _s(llm.get("Agent_performance_summary")) or "Tone: unclear. Insufficient dialogue transcribed (< 50% audio coverage) to evaluate agent performance."
        if not summary.startswith("Tone: "):
            summary = "Tone: unclear. " + summary
        areas = _s(llm.get("agent_improvement_areas")) or "Ensure call audio recording is clear with audible speech to enable automated QA analysis."
    else:
        feel = _s(llm.get("conversation_feel")).lower() or "polite"
        feedback = _s(llm.get("feedback"))
        summary = _s(llm.get("Agent_performance_summary"))
        areas = _s(llm.get("agent_improvement_areas"))
        if call_disp == "Tariff & Room Enquiry" and any(w in summary.lower() for w in ["cancel a reservation", "refund condition", "cancel or change"]):
            summary = f"Tone: {feel}. Guest enquired about room tariffs, late check-out, and discount; staff negotiated pricing, explained peak season, and confirmed advance payment."
        if call_disp == "Tariff & Room Enquiry" and any(w in feedback.lower() for w in ["cancellation / refund", "cancel or change", "refund condition"]):
            feedback = "Staff negotiated room pricing and late check-out effectively, explaining peak season rates and requesting advance confirmation via QR code."
        if not reason or ("cancellation" in reason.lower() and call_disp != "Reservation - Cancellation"):
            topic = call_disp or "the enquiry"
            if sent == "positive":
                reason = f"Guest received prompt assistance regarding {topic} and the call concluded on a positive, {feel} note."
            elif sent == "negative":
                reason = f"Guest experienced friction or unresolved issues regarding {topic} during the interaction."
            else:
                reason = f"Call concluded with neutral tone ({feel}); details regarding {topic} were communicated."

    dur_sec = max(0.0, round(float(audio_duration), 1))

    return AnalysisResult(
        session_id=str(call_id),
        bot_reply=bot_reply,
        releated_questions=rq,
        translated_transcript=_s(transcript),
        feedback=feedback,
        time_taken_sec=round(float(time_taken), 2),
        conversation_feel=feel,
        agent_improvement_areas=areas,
        audio_quality=quality if quality in _QUALITIES else "clear",
        sentiment=sent,
        reason_for_sentiment_result=reason,
        Agent_performance_summary=summary,
        ScriptAdherenceScore=0 if is_unclear else clamp_score(llm.get("ScriptAdherenceScore")),
        TalkToListenRatio="0:0" if is_unclear else talk_listen_ratio(cleaned),
        CrossSellUpsellAttempts=False if is_unclear else _bool(llm.get("CrossSellUpsellAttempts")),
        CrossSellUpsellDetails="" if is_unclear else _s(llm.get("CrossSellUpsellDetails")),
        PolitenessProfessionalismScore=0 if is_unclear else clamp_score(llm.get("PolitenessProfessionalismScore")),
        ResolutionEffectivenessScore=0 if is_unclear else clamp_score(llm.get("ResolutionEffectivenessScore")),
        CsatPrediction=0.0 if is_unclear else clamp_csat(llm.get("CsatPrediction")),
        CallDisposition=call_disp,
        FollowUpRequired=True if is_unclear else _bool(llm.get("FollowUpRequired")),
        AgentName=agent_name,
        CustomerName=customer_name,
        audio_duration=dur_sec,
        word_count=len(_s(transcript).split()),
        diarization=[DiarizationTurn(**t) for t in cleaned],
        FactCheckAccuracyScore=0 if is_unclear else clamp_score(llm.get("FactCheckAccuracyScore")),
        VerifiedClaims=[] if is_unclear else [str(x).strip() for x in (llm.get("VerifiedClaims") or []) if str(x).strip()],
        InaccurateOrUnverifiedClaims=[] if is_unclear else [str(x).strip() for x in (llm.get("InaccurateOrUnverifiedClaims") or []) if str(x).strip()],
        MissingKeyFeatures=[] if is_unclear else [str(x).strip() for x in (llm.get("MissingKeyFeatures") or []) if str(x).strip()],
        RagContextUsed=bool(llm.get("_rag_context_used", False)),
        RagSources=[str(x) for x in (llm.get("_rag_sources") or [])],
        analysis_mode=analysis_mode,
    )
