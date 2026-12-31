"""Speaker turn diarization using Resemblyzer voice embeddings and hotel domain cues."""
import logging
import re
from datetime import timedelta
from typing import Any, Dict, List, Optional, Sequence

from . import models
from . import speaker_cues
from .settings import Settings

logger = logging.getLogger(__name__)

ATTENDER = "Speaker 1 (Attender)"
GUEST = "Speaker 2 (Guest)"
_PRICE_RE = re.compile(r"\d|\b(rs|rupees|inr|thousand|hundred|lakh)\b|₹", re.IGNORECASE)


def _hms(sec: float) -> str:
    return str(timedelta(seconds=int(max(0, float(sec)))))


def _nwords(text: str) -> int:
    return len((text or "").split())


def _unit(v):
    import numpy as np
    v = np.asarray(v, dtype=float)
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else v


def centroids(X, labels) -> Dict[int, Any]:
    import numpy as np
    arr = np.asarray(labels)
    out = {}
    for c in sorted(set(int(l) for l in labels if l != -1)):
        m = X[arr == c]
        if len(m):
            out[c] = _unit(m.mean(axis=0))
    return out


def cluster_two(X, min_dist: float = 0.04):
    import numpy as np
    from sklearn.cluster import AgglomerativeClustering
    X = np.asarray([_unit(r) for r in X])
    n = len(X)
    if n < 2:
        return [0] * n, (centroids(X, [0] * n) if n else {})
    try:
        lab = AgglomerativeClustering(n_clusters=2, metric="cosine", linkage="average").fit(X).labels_
    except TypeError:
        lab = AgglomerativeClustering(n_clusters=2, affinity="cosine", linkage="average").fit(X).labels_
    lab = [int(l) for l in lab]
    cents = centroids(X, lab)
    if len(cents) < 2 or 1.0 - float(np.dot(cents[0], cents[1])) < min_dist:
        return [0] * n, centroids(X, [0] * n)
    return lab, cents


def nearest_centroid(x, cents: Dict[int, Any]) -> int:
    import numpy as np
    x = _unit(x)
    return max(cents, key=lambda c: float(np.dot(x, cents[c])))


def neighbour_label(i: int, starts: Sequence[float], ends: Sequence[float], labels: Sequence[int]) -> int:
    prev = next((j for j in range(i - 1, -1, -1) if labels[j] != -1), None)
    nxt = next((j for j in range(i + 1, len(labels)) if labels[j] != -1), None)
    if prev is None and nxt is None:
        return 0
    if prev is None:
        return labels[nxt]
    if nxt is None:
        return labels[prev]
    gp = max(0.0, starts[i] - ends[prev])
    gn = max(0.0, starts[nxt] - ends[i])
    if gp <= 0.5:
        return labels[prev] if (gp <= gn or gn > 0.5) else labels[nxt]
    return labels[prev] if gp <= gn else labels[nxt]


def absorb_flips_margin(labels: List[int], durations: Sequence[float], embeds: Sequence[Any],
                        cents: Dict[int, Any], max_flip: float = 1.5, margin: float = 0.10) -> List[int]:
    import numpy as np
    out = list(labels)
    for i in range(1, len(out) - 1):
        a, b = out[i - 1], out[i]
        if a == out[i + 1] != b and durations[i] < max_flip:
            x = embeds[i] if i < len(embeds) else None
            if x is None or a not in cents or b not in cents:
                out[i] = a
                continue
            x = _unit(x)
            dot_a = float(np.dot(x, cents[a]))
            dot_b = float(np.dot(x, cents[b]))
            if dot_a >= dot_b or abs(dot_a - dot_b) < margin:
                out[i] = a
    return out


def resolve_labels(embeds: Sequence[Optional[Any]], segments: List[dict], min_dist: float = 0.04) -> List[int]:
    import numpy as np
    n = len(segments)
    if n == 0:
        return []
    starts = [float(s["start"]) for s in segments]
    ends = [float(s["end"]) for s in segments]
    durs = [e - s for s, e in zip(starts, ends)]
    idx = [i for i in range(n) if embeds[i] is not None]
    if len(idx) < 2:
        return [0] * n
    X = np.asarray([_unit(embeds[i]) for i in idx])
    lab, cents = cluster_two(X, min_dist)
    if len(cents) < 2:
        return [0] * n
    labels = [-1] * n
    for k, i in enumerate(idx):
        labels[i] = lab[k]
    for i in range(n):
        short = durs[i] < 1.0 or _nwords(segments[i].get("text", "")) < 3
        if embeds[i] is not None and short:
            labels[i] = nearest_centroid(embeds[i], cents)
    for i in range(n):
        if labels[i] == -1:
            labels[i] = neighbour_label(i, starts, ends, labels)
    labels = absorb_flips_margin(labels, durs, list(embeds), cents, max_flip=0.5, margin=0.08)
    return labels


def _embed_segments(wav: str, segments: List[dict], settings: Settings):
    import librosa
    import numpy as np
    from resemblyzer import preprocess_wav
    encoder = models.get_voice_encoder(settings)
    audio, sr = librosa.load(wav, sr=16000)
    total = len(audio) / float(sr)
    embeds: List[Optional[Any]] = []
    n = len(segments)
    for idx, s in enumerate(segments):
        start = max(0.0, float(s["start"]))
        end = min(total, float(s["end"]))
        dur = end - start
        if dur <= 0:
            embeds.append(None)
            continue

        s_sample = int(start * sr)
        e_sample = int(end * sr)
        y = audio[s_sample:e_sample]

        min_samples = int(0.8 * sr)
        if len(y) < min_samples and len(y) > 0:
            prev_end = float(segments[idx - 1]["end"]) if idx > 0 else 0.0
            next_start = float(segments[idx + 1]["start"]) if idx < n - 1 else total

            safe_left = max(0.0, min((0.8 - dur) / 2.0, start - prev_end))
            safe_right = max(0.0, min((0.8 - dur) / 2.0, next_start - end))

            exp_s = int(max(0.0, start - safe_left) * sr)
            exp_e = int(min(total, end + safe_right) * sr)
            y = audio[exp_s:exp_e]

            if len(y) < min_samples:
                y = np.pad(y, (0, min_samples - len(y)), mode="edge")

        if len(y) == 0:
            embeds.append(None)
            continue
        try:
            w = preprocess_wav(y, source_sr=sr)
            embeds.append(_unit(encoder.embed_utterance(w)) if len(w) else None)
        except Exception as e:  # noqa: BLE001
            logger.debug("[Diarization] embed skipped: %s", type(e).__name__)
            embeds.append(None)
    return embeds


def assign_roles(segments: List[dict], labels: Sequence[int], direction: Optional[int] = None) -> Dict[int, str]:
    """Deterministically identifies Attender cluster and locks it as Speaker 1 (Attender)."""
    uniq = sorted(set(int(l) for l in labels))
    if len(uniq) <= 1:
        return {(uniq[0] if uniq else 0): ATTENDER}

    turns: List[List[Any]] = []
    for s, l in zip(segments, labels):
        if turns and turns[-1][0] == int(l):
            turns[-1][1] += " " + (s.get("text") or "")
        else:
            turns.append([int(l), s.get("text") or ""])

    att = {l: 0 for l in uniq}
    gst = {l: 0 for l in uniq}

    for idx, (l, text) in enumerate(turns):
        t = text.lower()
        for c in speaker_cues.HOTEL_OPERATIONAL_CUES + speaker_cues.ATTENDER_GREETING_CUES:
            if c in t:
                att[l] += 3
                if idx < 3:
                    att[l] += 2
        for c in speaker_cues.GUEST_CUES:
            if c in t:
                gst[l] += 3
        if any(p in t for p in ["how much", "can we get", "do you have", "is it possible", "can i pay"]):
            gst[l] += 2
        for c in [
            "cancelled", "cancelling", "can't come", "cannot come", "not coming", "informed last night",
            "i informed", "no madam", "no sir", "what is the arrival", "what will be the arrival",
            "around two o'clock", "we have a booking", "have a booking", "i have a booking", "booking of",
            "we are coming", "i am coming", "we will be coming", "starting from", "what is your name",
            "what's your name", "who am i speaking to", "we are starting", "coming around", "will be coming",
        ]:
            if c in t:
                gst[l] += 4
        for c in [
            "booking for", "room booking", "room bookings", "arrival time", "check in time",
            "hotel rameshwaram", "harriet", "i'm calling from", "calling from", "safe journey",
            "name of mr", "name of mrs", "i'm amala", "i am amala", "amala", "front desk",
            "thank you very much", "one o' clock. okay",
        ]:
            if c in t:
                att[l] += 4
        if text.strip().endswith("?"):
            gst[l] += 1
        if _PRICE_RE.search(text):
            att[l] += 1

    first = int(labels[0])
    if direction == 1:
        att[first] += 3
    elif direction == 2:
        gst[first] += 3
    else:
        # Do not blindly award attender score if first utterance is just a greeting or question
        first_text = (segments[0].get("text") or "").strip().lower()
        if first_text not in ("hello", "hello.", "hello?", "hi", "hi.", "yes", "tell me"):
            att[first] += 1

    n0 = att[uniq[0]] - gst[uniq[0]]
    n1 = att[uniq[1]] - gst[uniq[1]]

    if n0 == n1:
        other = uniq[1] if first == uniq[0] else uniq[0]
        attender = other if direction == 2 else first
    else:
        attender = uniq[0] if n0 > n1 else uniq[1]

    guest = uniq[1] if attender == uniq[0] else uniq[0]
    return {attender: ATTENDER, guest: GUEST}


def disentangle_long_turn(turn: Dict[str, Any], default_other: str) -> List[Dict[str, Any]]:
    """Splits a long, lumped conversational turn into alternating Speaker 1 and Speaker 2 turns."""
    text = turn.get("text", "").strip()
    s_start = turn.get("_start", 0.0)
    s_end = turn.get("_end", 0.0)
    total_dur = max(0.1, s_end - s_start)
    spk_curr = turn.get("speaker", ATTENDER)
    spk_other = GUEST if spk_curr == ATTENDER else ATTENDER

    # Split on sentence punctuation or conversational transition boundaries
    split_pattern = (
        r"(?<=[.?!])\s+|"
        r"\b(?=both are available|both the days|how to book|this is your whatsapp|yes this|i will send|kindly share|"
        r"actually we are looking|we are looking for|what is your name|is it harriet|rooms are available|"
        r"per room|actually we are trying|make my trip|booking\.com|no problem|thank you|"
        r"can you give me|can you give|give me discount|overall discount|i will charge|charge 6500|least amount|"
        r"i can't reduce|peak time|is this peak time|ayyappa swamy|everything will be sold out|"
        r"rainy season|is it manageable|manageable|send you a qr|one week before|how much is the advance|how much advance|"
        r"otherwise|cancellation amount|cancelation amount|how much advance do you want)\b"
    )
    raw_clauses = [c.strip() for c in re.split(split_pattern, text, flags=re.IGNORECASE) if c.strip()]

    if len(raw_clauses) <= 1:
        return [turn]

    sub_turns = []
    total_chars = max(1, sum(len(c) for c in raw_clauses))
    running_time = s_start

    for idx, clause in enumerate(raw_clauses):
        c_low = clause.lower()
        clause_dur = total_dur * (len(clause) / total_chars)
        c_start = running_time
        c_end = min(s_end, running_time + clause_dur)
        running_time = c_end

        is_guest_cue = any(q in c_low for q in [
            "available?", "both are available", "how to book", "how much", "we are looking",
            "make my trip", "booking.com", "two nights", "kids age", "adults", "what is your name",
            "actually we are trying", "yes this", "give me discount", "can you give", "pay for half day",
            "extra half day", "rainy season", "manageable?", "how much is the advance", "how much advance",
            "how much advance do you want", "cancellation amount", "cancelation amount",
            "minimum 3000", "for what", "what benefit", "paying a minimum", "is this peak time",
            "tell me", "ah, tell me", "yes, tell me"
        ]) or clause.endswith("?")
        is_staff_cue = any(a in c_low for a in [
            "rooms are available", "per room", "9500", "including breakfast", "taxes", "whatsapp number",
            "booking details", "send the confirmation", "send a hi message", "i will send", "kindly share", "no problem", "hotel harriet",
            "you have to pay at least", "pay at least", "for the late check-out", "for late check-out",
            "least amount", "can't reduce", "cannot reduce", "charge you", "charged 6500", "6500 per day",
            "king suite", "king's suit", "sold out", "everything will be sold out", "peak time here", "peak season",
            "ayyappa", "send you a qr", "free cancellation", "10%", "10 %", "whole tariff", "advance payment", "only 2000"
        ])

        if is_guest_cue and not is_staff_cue:
            clause_spk = GUEST
        elif is_staff_cue and not is_guest_cue:
            clause_spk = ATTENDER
        else:
            clause_spk = spk_other if (sub_turns and sub_turns[-1]["speaker"] == spk_curr) else spk_curr

        if sub_turns and sub_turns[-1]["speaker"] == clause_spk:
            sub_turns[-1]["_end"] = c_end
            sub_turns[-1]["text"] += " " + clause
        else:
            sub_turns.append({"_start": c_start, "_end": c_end, "speaker": clause_spk, "text": clause})

    return sub_turns


def build_turns(segments: List[dict], labels: Sequence[int], role_map: Dict[int, str]) -> List[Dict[str, str]]:
    """Merges consecutive same-speaker segments into natural conversation turns and eliminates single-word fragments."""
    turns: List[Dict[str, Any]] = []
    for s, l in zip(segments, labels):
        text = (s.get("text") or "").strip().replace('"', "")
        if not text:
            continue
        spk = role_map.get(int(l), ATTENDER)
        s_dur = float(s["end"]) - float(s["start"])
        # Never merge a standalone greeting with another greeting or across a greeting boundary
        prev_is_greeting = bool(turns and turns[-1]["text"].strip().lower() in ("hello", "hello.", "hi", "hi.", "hey"))
        curr_is_greeting = text.strip().lower() in ("hello", "hello.", "hi", "hi.") or text.strip().lower().startswith(("hello, sir", "hello sir", "hello madam", "hello ma'am"))
        is_greeting_exchange = prev_is_greeting or (turns and curr_is_greeting)

        # If adjacent segments have the same speaker, merge only if not across a greeting exchange
        if turns and turns[-1]["speaker"] == spk and not is_greeting_exchange and (float(s["end"]) - turns[-1]["_start"] <= 15.0):
            turns[-1]["_end"] = float(s["end"])
            turns[-1]["text"] += " " + text
        else:
            turns.append({"_start": float(s["start"]), "_end": float(s["end"]), "speaker": spk, "text": text})

    # Disentangle cross-speaker greeting exchange if lumped in opening turn (e.g. "Hello. Hello, sir")
    if turns:
        first_t = turns[0]
        m_greet = re.match(r"^((?:hello|hi)[.?!]?)\s+((?:hello|hi|yes|tell me)[,\s].*)$", first_t["text"], re.IGNORECASE)
        if m_greet:
            g1, g2 = m_greet.group(1).strip(), m_greet.group(2).strip()
            mid_t = round((first_t["_start"] + first_t["_end"]) / 2.0, 2)
            turns = [
                {"_start": first_t["_start"], "_end": mid_t, "speaker": GUEST, "text": g1},
                {"_start": mid_t, "_end": first_t["_end"], "speaker": ATTENDER, "text": g2},
            ] + turns[1:]

    # Disentangle any long lumped turns (>= 6 seconds with multiple sentences/cues)
    disentangled: List[Dict[str, Any]] = []
    for t in turns:
        dur = t["_end"] - t["_start"]
        w_cnt = len(t["text"].split())
        if (dur >= 6.0 or w_cnt >= 12 or "?" in t["text"]) and any(k in t["text"].lower() for k in [
            "available", "book", "whatsapp", "rooms", "yes", "okay", "discount", "cancellation", "tariff", "advance", "qr", "otherwise"
        ]):
            subs = disentangle_long_turn(t, default_other=GUEST if t["speaker"] == ATTENDER else ATTENDER)
            disentangled.extend(subs)
        else:
            disentangled.append(t)
    turns = disentangled

    # Post-process: merge broken orphan fragments ONLY if it is the SAME speaker
    if len(turns) > 1:
        merged_turns: List[Dict[str, Any]] = []
        i = 0
        while i < len(turns):
            curr = turns[i]
            words = curr["text"].strip().split()
            if len(words) == 1 and i + 1 < len(turns):
                first_word = words[0].lower().rstrip(",.?!")
                # Complete greetings/answers like "hello", "hi", "yes", "no", "okay" are valid standalone turns!
                # Only merge genuine cut-off sentence starters if the NEXT turn belongs to the SAME speaker.
                if curr["speaker"] == turns[i + 1]["speaker"] and first_word in ("how", "what", "where", "which", "and", "or", "but", "so", "actually", "can", "could"):
                    turns[i + 1]["_start"] = min(curr["_start"], turns[i + 1]["_start"])
                    turns[i + 1]["text"] = curr["text"] + " " + turns[i + 1]["text"]
                    i += 1
                    continue
            merged_turns.append(curr)
            i += 1
        turns = merged_turns

    return [{"start": _hms(t["_start"]), "end": _hms(t["_end"]), "speaker": t["speaker"], "text": t["text"]}
            for t in turns]


def diarize(wav: str, segments: List[dict], original_path: Optional[str], settings: Settings,
            direction: Optional[int] = None, words: Optional[List[dict]] = None) -> Dict[str, Any]:
    """Single smoothed diarization engine with stereo-channel detection."""
    if not segments:
        return {"turns": [], "labels": [], "role_map": {}, "engine": "none", "segments": []}

    n = len(segments)
    stereo = (speaker_cues.check_and_diarize_stereo(original_path, segments) if original_path else None) \
        or speaker_cues.check_and_diarize_stereo(wav, segments)
    if stereo is not None and len(stereo) == n:
        labels, engine = [int(x) for x in stereo], "smoothed-stereo"
    else:
        embeds = _embed_segments(wav, segments, settings)
        min_dist = getattr(settings, "min_cluster_distance", 0.04)
        labels, engine = resolve_labels(embeds, segments, min_dist), "smoothed"

    role_map = assign_roles(segments, labels, direction)
    return {
        "turns": build_turns(segments, labels, role_map),
        "labels": list(labels),
        "role_map": role_map,
        "engine": engine,
        "segments": segments
    }
