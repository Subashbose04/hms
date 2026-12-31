"""Diarize-first pipeline: split the call by VOICE first, then transcribe each speaker piece separately.

Why: Whisper cuts text on pauses/punctuation, not on speakers, so in fast exchanges one Whisper line can hold
both people ("...one extra check-in date, sir? December five"). Here the speaker boundaries come from the
voice model, and Whisper only ever hears one person per piece, so a line can never mix two speakers.

Flow:
  1. Silero VAD (bundled with faster-whisper) -> speech regions (generous padding; quiet Tamil endings kept).
  2. Sliding 0.8 s windows (0.2 s hop) over speech -> ECAPA voice embeddings (batched) -> K-Means(2).
  3. Window labels -> speaker runs (tiny unconfident flips absorbed) -> pieces (same speaker, short gaps merged).
  4. Each piece -> Whisper translate (same settings as asr.transcribe), with the last lines as context.
  5. Roles (Staff/Guest) from content, phrase re-joining, turns + text polish (shared with speaker_turns).

Select with ENQUIRY_PIPELINE_MODE=diarize_first (default stays transcribe_first until validated).
"""
import logging
import time
from typing import Any, Dict, List, Optional, Tuple

from . import asr, models
from . import speaker_turns as st
from .settings import Settings

logger = logging.getLogger(__name__)

SR = 16000
WIN_SEC = 0.8            # voice window length
HOP_SEC = 0.2            # window step (label resolution)
MIN_RUN_WINDOWS = 2      # a speaker change must last >= 2 windows (~0.4 s)...
STRONG_MARGIN = 0.35     # ...unless a single window is this confident
MERGE_GAP_SEC = 0.8      # same speaker, pause shorter than this -> one piece
MAX_PIECE_SEC = 25.0     # keep pieces inside Whisper's 30 s window
PAD_SEC = 0.15           # audio padding around a piece sent to Whisper
NO_SPEECH_MAX = 0.60     # Whisper "this is not speech" probability above which a segment is dropped...
NO_SPEECH_LOGPROB = -0.5 # ...when its average log-probability is also below this
# Sentence-confidence cut: OFF (0.0). Measured overlap — real "Harriet." scored 0.17, invented "Awesome." 0.12 —
# so any useful threshold also deletes real speech. Re-enable only with a labelled test set proving it is safe.
MIN_SENTENCE_CONF = 0.0


def _speech_regions(audio) -> List[Tuple[float, float]]:
    from faster_whisper.vad import VadOptions, get_speech_timestamps
    opts = VadOptions(threshold=0.35, min_silence_duration_ms=250, speech_pad_ms=150, min_speech_duration_ms=150)
    ts = get_speech_timestamps(audio, opts)
    return [(t["start"] / SR, t["end"] / SR) for t in ts]


def _window_starts(regions: List[Tuple[float, float]], total: float) -> List[float]:
    starts: List[float] = []
    for s, e in regions:
        if e - s <= WIN_SEC:
            starts.append(max(0.0, min((s + e) / 2.0 - WIN_SEC / 2.0, total - WIN_SEC)))
            continue
        t = s
        while t + WIN_SEC <= e + 1e-6:
            starts.append(t)
            t += HOP_SEC
        if starts[-1] + WIN_SEC < e - 0.05:  # cover the tail of the region
            starts.append(e - WIN_SEC)
    return starts


def _embed_windows(audio, starts: List[float], settings: Settings):
    """Batched voice embeddings for equal-length windows (unit vectors)."""
    import numpy as np
    kind, model = models.get_speaker_embedder(settings)
    n = int(WIN_SEC * SR)
    clips = []
    for t in starts:
        c = audio[int(t * SR):int(t * SR) + n]
        if len(c) < n:
            c = np.pad(c, (0, n - len(c)))
        clips.append(c.astype(np.float32))
    out = []
    if kind == "ecapa":
        import torch
        for i in range(0, len(clips), 64):
            batch = torch.from_numpy(np.stack(clips[i:i + 64]))
            with torch.no_grad():
                e = model.encode_batch(batch).squeeze(1).detach().cpu().numpy()
            out.extend(e)
    else:
        from resemblyzer import preprocess_wav
        for c in clips:
            w = preprocess_wav(c, source_sr=SR)
            out.append(model.embed_utterance(w) if len(w) else np.zeros(256, dtype=np.float32))
    X = np.asarray(out, dtype=np.float32)
    X /= np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-9)
    return kind, X


def _label_windows(X):
    """K-Means(2) on window embeddings -> (labels, margins, centroids)."""
    import numpy as np
    lab, cents = st.cluster_two(X, 0.04)
    if len(cents) < 2:
        return [0] * len(X), [1.0] * len(X), cents
    margins = []
    for x, l in zip(X, lab):
        other = [c for c in cents if c != l][0]
        margins.append(float(np.dot(x, cents[l]) - np.dot(x, cents[other])))
    return list(lab), margins, cents


def _smooth(labels: List[int], margins: List[float], region_ids: List[int]) -> List[int]:
    """Absorb short, unconfident speaker flips (< MIN_RUN_WINDOWS windows) inside a region."""
    out = list(labels)
    i = 0
    while i < len(out):
        j = i
        while j + 1 < len(out) and out[j + 1] == out[i] and region_ids[j + 1] == region_ids[i]:
            j += 1
        run = j - i + 1
        prev_ok = i > 0 and region_ids[i - 1] == region_ids[i]
        next_ok = j + 1 < len(out) and region_ids[j + 1] == region_ids[i]
        if run < MIN_RUN_WINDOWS and max(margins[i:j + 1]) < STRONG_MARGIN and (prev_ok or next_ok):
            fill = out[i - 1] if prev_ok else out[j + 1]
            for k in range(i, j + 1):
                out[k] = fill
        i = j + 1
    return out


def voice_pieces(audio, settings: Settings) -> Tuple[List[Dict[str, Any]], str]:
    """Speech -> list of {start, end, label, margin} speaker pieces, plus the embedder kind."""
    import numpy as np
    total = len(audio) / SR
    regions = _speech_regions(audio)
    if not regions:
        return [], "none"
    starts = _window_starts(regions, total)
    region_ids = []
    for t in starts:
        c = t + WIN_SEC / 2.0
        region_ids.append(next((k for k, (s, e) in enumerate(regions) if s - 0.5 <= c <= e + 0.5), -1))
    kind, X = _embed_windows(audio, starts, settings)
    labels, margins, _ = _label_windows(X)
    labels = _smooth(labels, margins, region_ids)

    # windows -> speaker runs; boundary between two windows = midpoint of their centres
    centres = [t + WIN_SEC / 2.0 for t in starts]
    pieces: List[Dict[str, Any]] = []
    for k, (c, l, m, rid) in enumerate(zip(centres, labels, margins, region_ids)):
        rs, re_ = regions[rid] if rid >= 0 else (c - HOP_SEC / 2, c + HOP_SEC / 2)
        left = rs if (k == 0 or region_ids[k - 1] != rid) else (centres[k - 1] + c) / 2.0
        right = re_ if (k + 1 == len(centres) or region_ids[k + 1] != rid) else (c + centres[k + 1]) / 2.0
        if pieces and pieces[-1]["label"] == l and left - pieces[-1]["end"] <= MERGE_GAP_SEC \
                and right - pieces[-1]["start"] <= MAX_PIECE_SEC:
            pieces[-1]["end"] = right
            pieces[-1]["_m"].append(m)
        else:
            pieces.append({"start": left, "end": right, "label": int(l), "_m": [m]})
    for p in pieces:
        p["margin"] = round(float(np.mean(p.pop("_m"))), 3)
        p["start"], p["end"] = round(max(0.0, p["start"]), 2), round(min(total, p["end"]), 2)
    return pieces, kind


_SENT_END = (".", "?", "!")


def drop_unspoken(raw) -> List[Any]:
    """Remove text Whisper produced without it being spoken. Nothing is ever added or rewritten — only dropped.

    1. Segment Whisper itself thinks is not speech: no_speech_prob > NO_SPEECH_MAX with weak avg_logprob
       (caught "Thank you for watching." ns=0.95, "Amen." ns=0.88).
    2. Sentence whose AVERAGE word confidence < MIN_SENTENCE_CONF (caught "Awesome." 0.12, "3rd, 2020." 0.03).
       Per-sentence, not per-word: real sentences can start with a low word ("Six" 0.09 in
       "Six thousand five hundred." avg 0.67), and a per-word cut would delete it.
    """
    from types import SimpleNamespace as NS
    out = []
    for r in raw:
        ns, lp = float(getattr(r, "no_speech_prob", 0.0)), float(getattr(r, "avg_logprob", 0.0))
        if ns > NO_SPEECH_MAX and lp < NO_SPEECH_LOGPROB:
            logger.info("[DiarizeFirst] dropped non-speech segment (ns=%.2f lp=%.2f): %s", ns, lp, r.text.strip())
            continue
        ws = list(getattr(r, "words", None) or [])
        if not ws:
            out.append(r)
            continue
        kept, sent = [], []
        for w in ws:
            sent.append(w)
            if (w.word or "").strip().endswith(_SENT_END) or w is ws[-1]:
                conf = sum(float(x.probability) for x in sent) / len(sent)
                if conf >= MIN_SENTENCE_CONF:
                    kept.extend(sent)
                else:
                    logger.info("[DiarizeFirst] dropped low-confidence sentence (%.2f): %s", conf,
                                "".join(x.word for x in sent).strip())
                sent = []
        if not kept:
            continue
        if len(kept) == len(ws):
            out.append(r)
        else:
            out.append(NS(start=kept[0].start, end=kept[-1].end, text="".join(x.word for x in kept), words=kept,
                          avg_logprob=lp, no_speech_prob=ns))
    return out


def _transcribe_pieces(audio, pieces, hotel: str, settings: Settings, lang: Optional[str]):
    whisper_model = models.get_whisper(settings)
    if not lang:
        try:
            lang_code, prob, _ = whisper_model.detect_language(audio=audio)
            lang = lang_code if prob >= 0.5 else None
            logger.info("[DiarizeFirst] detected language %s (p=%.2f)", lang_code, prob)
        except Exception as e:  # noqa: BLE001
            logger.debug("[DiarizeFirst] language detection failed: %s", type(e).__name__)
    total = len(audio) / SR
    segs: List[Dict[str, Any]] = []
    labels: List[int] = []
    words: List[Dict[str, Any]] = []

    def decode(s: float, e: float):
        # No dialogue context in the prompt: measured on real calls, feeding the previous lines made Whisper
        # invent text on short pieces ("3rd, 2020.", "Thank you for watching.", "Amen.").
        kwargs, _ = asr.whisper_kwargs(hotel, settings, lang)
        # Speech is ~3 words/s; cap tokens so a short/noisy clip cannot fall into a repetition loop.
        kwargs["max_new_tokens"] = min(220, int((e - s) * 12) + 16)
        gen, _info = whisper_model.transcribe(audio[int(s * SR):int(e * SR)], **kwargs)
        return drop_unspoken(list(gen))

    for i, p in enumerate(pieces):
        lo_lim = pieces[i - 1]["end"] if i > 0 else 0.0
        hi_lim = pieces[i + 1]["start"] if i + 1 < len(pieces) else total
        s = max(lo_lim, p["start"] - PAD_SEC, 0.0)
        e = min(hi_lim, p["end"] + PAD_SEC, total)
        if e - s < 0.2:
            continue
        t_piece = time.monotonic()
        raw = decode(s, e)
        p_segs, p_words = asr.process_raw_segments(raw, hotel, settings, offset=s)
        logger.info("[DiarizeFirst] piece %d/%d %.1f-%.1fs spk=%d m=%.2f %.1fs | %s", i + 1, len(pieces),
                    p["start"], p["end"], p["label"], p["margin"], time.monotonic() - t_piece,
                    " ".join(x["text"] for x in p_segs)[:80])
        for sg in p_segs:
            sg["start"], sg["end"] = max(sg["start"], p["start"]), min(max(sg["end"], sg["start"]), p["end"] + PAD_SEC)
            sg["_margin"] = p["margin"]
            segs.append(sg)
            labels.append(p["label"])
        words.extend(p_words)
    return segs, labels, words


def run(wav: str, hotel: str, settings: Settings, lang: Optional[str] = None,
        direction: Optional[int] = None, original_path: Optional[str] = None) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Returns (tr, dz) shaped exactly like asr.transcribe() and speaker_turns.diarize()."""
    import librosa
    audio, _ = librosa.load(wav, sr=SR)
    pieces, kind = voice_pieces(audio, settings)
    logger.info("[DiarizeFirst] %d voice pieces (%s)", len(pieces), kind)
    segs, labels, words = _transcribe_pieces(audio, pieces, hotel, settings, lang)

    if segs:
        first = asr.strip_prompt_hallucination(segs[0]["text"], asr.build_prompt(hotel, settings))
        if first:
            segs[0]["text"] = first
        else:
            segs.pop(0); labels.pop(0)

    role_map = st.assign_roles(segs, labels, direction) if segs else {}
    segs, labels = st.fix_glued_words(segs, labels)
    turns = st.build_turns(segs, labels, role_map) if segs else []
    clean_segs = [{k: v for k, v in s.items() if not k.startswith("_")} for s in segs]
    whisper_model = models.get_whisper(settings)
    tr = {
        "segments": clean_segs,
        "words": words or [{"word": tok, "start": s["start"], "end": s["end"], "prob": 0.9}
                           for s in clean_segs for tok in s["text"].split()],
        "transcript": " ".join(t["text"] for t in turns).strip(),
        "device": str(getattr(whisper_model, "device", "cpu")),
    }
    dz = {"turns": turns, "labels": list(labels), "role_map": role_map,
          "engine": f"diarize-first-{kind}", "segments": clean_segs,
          "margins": [s.get("_margin") for s in segs]}
    return tr, dz
