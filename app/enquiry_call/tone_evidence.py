"""Measured (not inferred) conversation-tone evidence per speaker. Pure python; numpy only for the optional RMS."""
import logging
import re
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

ROLES = {"attender": "Speaker 1 (Attender)", "guest": "Speaker 2 (Guest)"}
POLITE = ("please", "thank you", "thanks", "sorry", "sir", "madam", "ma'am", "certainly", "pleasure", "welcome")
_GREET_RE = re.compile(r"\b(hello|hi|good morning|good afternoon|good evening|welcome|thank you for calling|namaste)\b", re.I)
_CLOSE_RE = re.compile(r"\b(thank you|thanks|bye|goodbye|have a (nice|good|great|pleasant)|take care|safe travels|see you)\b", re.I)
INTERRUPT_GAP = 0.15


def _count_polite(text: str) -> int:
    t = text.lower()
    return sum(len(re.findall(r"(?<![\w'])" + re.escape(p) + r"(?![\w'])", t)) for p in POLITE)


def _rms_per_segment(wav_path: Optional[str], segments: List[dict]) -> Optional[List[Optional[float]]]:
    if not wav_path:
        return None
    try:
        import wave
        import numpy as np
        with wave.open(wav_path, "rb") as wf:
            sr, ch, width, n = wf.getframerate(), wf.getnchannels(), wf.getsampwidth(), wf.getnframes()
            raw = wf.readframes(n)
        if width == 2:
            y = np.frombuffer(raw, dtype="<i2").astype(float) / 32768.0
        elif width == 1:
            y = (np.frombuffer(raw, dtype=np.uint8).astype(float) - 128.0) / 128.0
        elif width == 4:
            y = np.frombuffer(raw, dtype="<i4").astype(float) / 2147483648.0
        else:
            return None
        if ch > 1:
            y = y[: len(y) - len(y) % ch].reshape(-1, ch).mean(axis=1)
        out: List[Optional[float]] = []
        for s in segments:
            a, b = int(max(0.0, float(s["start"])) * sr), int(max(0.0, float(s["end"])) * sr)
            seg = y[a:b]
            out.append(float(np.sqrt(np.mean(seg ** 2))) if len(seg) else None)
        return out
    except Exception as e:  # noqa: BLE001  (missing file, no numpy, bad wav)
        logger.debug("[Enquiry] rms unavailable: %s", type(e).__name__)
        return None


def compute(segments: List[dict], seg_speakers: List[str], words: Optional[List[dict]] = None,
            wav_path: Optional[str] = None) -> Dict[str, Any]:
    n = min(len(segments), len(seg_speakers))
    rms = _rms_per_segment(wav_path, segments[:n])
    res: Dict[str, Any] = {}
    for key, role in ROLES.items():
        idx = [i for i in range(n) if seg_speakers[i] == role]
        if not idx:
            continue
        dur = sum(max(0.0, float(segments[i]["end"]) - float(segments[i]["start"])) for i in idx)
        nw = sum(len((segments[i].get("text") or "").split()) for i in idx)
        text = " ".join(segments[i].get("text") or "" for i in idx)
        # latency / interruptions at speaker changes
        lat, intr = [], 0
        for i in idx:
            if i > 0 and seg_speakers[i - 1] != role:
                gap = float(segments[i]["start"]) - float(segments[i - 1]["end"])
                lat.append(max(0.0, gap))
                if gap < INTERRUPT_GAP:
                    intr += 1
        # longest monologue: run of consecutive same-speaker segments
        longest, i = 0.0, 0
        while i < n:
            if seg_speakers[i] == role:
                j = i
                while j + 1 < n and seg_speakers[j + 1] == role:
                    j += 1
                longest = max(longest, float(segments[j]["end"]) - float(segments[i]["start"]))
                i = j + 1
            else:
                i += 1
        head, tail = range(0, min(3, n)), range(max(0, n - 3), n)
        greeting = any(i in idx and _GREET_RE.search(segments[i].get("text") or "") for i in head)
        closing = any(i in idx and _CLOSE_RE.search(segments[i].get("text") or "") for i in tail)
        cv = None
        if rms is not None:
            vals = [rms[i] for i in idx if rms[i] is not None]
            if len(vals) >= 2:
                m = sum(vals) / len(vals)
                if m > 0:
                    var = sum((v - m) ** 2 for v in vals) / len(vals)
                    cv = round((var ** 0.5) / m, 2)
        res[key] = {
            "words_per_min": round(nw / dur * 60.0, 1) if dur > 0 else None,
            "mean_response_latency_s": round(sum(lat) / len(lat), 2) if lat else None,
            "interruptions": intr,
            "longest_monologue_s": round(longest, 1),
            "politeness_count": _count_polite(text),
            "greeting": bool(greeting),
            "closing": bool(closing),
            "rms_cv": cv,
        }
    return res


def _fmt(d: Dict[str, Any]) -> str:
    def v(x):
        return "n/a" if x is None else x
    s = (f"{v(d['words_per_min'])} wpm, latency {v(d['mean_response_latency_s'])}s, interruptions {d['interruptions']}, "
         f"longest {d['longest_monologue_s']}s, polite {d['politeness_count']}, "
         f"greeting {'yes' if d['greeting'] else 'no'}, closing {'yes' if d['closing'] else 'no'}")
    if d.get("rms_cv") is not None:
        s += f", loudness CV {d['rms_cv']}"
    return s


def format_block(ev: Dict[str, Any]) -> str:
    if not ev:
        return ""
    parts = []
    for key, label in (("attender", "Attender"), ("guest", "Guest")):
        if key in ev:
            parts.append(f"{label}: {_fmt(ev[key])}")
    out = "EVIDENCE (measured): " + " | ".join(parts)
    return out if len(out) <= 600 else out[:597] + "..."
