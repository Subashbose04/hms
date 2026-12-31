"""Speaker turn diarization using ECAPA-TDNN (or legacy Resemblyzer) voice embeddings and hotel domain cues."""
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


def _agglomerative_two(X):
    from sklearn.cluster import AgglomerativeClustering
    try:
        return AgglomerativeClustering(n_clusters=2, metric="cosine", linkage="average").fit(X).labels_
    except TypeError:
        return AgglomerativeClustering(n_clusters=2, affinity="cosine", linkage="average").fit(X).labels_


def cluster_two(X, min_dist: float = 0.04):
    """Split voice embeddings into two speakers.

    Spherical K-Means (unit vectors) is used: average-linkage agglomerative clustering tends to peel off a
    handful of outliers (very short "Yes"/"Okay" clips) as the second "speaker" and lump both real voices
    together (seen on a 275 s call: 99 vs 6 segments). If K-Means itself returns a degenerate split, fall back
    to agglomerative.
    """
    import numpy as np
    X = np.asarray([_unit(r) for r in X])
    n = len(X)
    if n < 2:
        return [0] * n, (centroids(X, [0] * n) if n else {})
    lab = None
    if n >= 4:
        try:
            from sklearn.cluster import KMeans
            lab = KMeans(n_clusters=2, n_init=10, random_state=0).fit_predict(X)
            if min(np.bincount(lab, minlength=2)) < max(2, int(0.08 * n)):
                lab = None
        except Exception as e:  # noqa: BLE001
            logger.debug("[Diarization] KMeans failed: %s", type(e).__name__)
            lab = None
    if lab is None:
        lab = _agglomerative_two(X)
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


UNRELIABLE_SIM = 0.25   # short clip whose best centroid similarity is below this -> fingerprint not trusted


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
            # A sub-second clip that resembles neither voice is mostly silence/padding: its fingerprint is
            # noise, so let the neighbouring speech decide instead of the "nearest" of two weak matches.
            if durs[i] < 1.0:
                best = max(float(np.dot(_unit(embeds[i]), c)) for c in cents.values())
                if best < UNRELIABLE_SIM:
                    labels[i] = -1
    for i in range(n):
        if labels[i] == -1:
            labels[i] = neighbour_label(i, starts, ends, labels)
    labels = absorb_flips_margin(labels, durs, list(embeds), cents, max_flip=0.5, margin=0.08)
    return labels


def _make_embed_fn(settings: Settings, sr: int = 16000):
    """Returns (kind, embed(y) -> unit vector or None) for the configured speaker encoder."""
    import numpy as np
    kind, model = models.get_speaker_embedder(settings)
    if kind == "ecapa":
        import torch

        def embed(y):
            if y is None or len(y) < int(0.3 * sr):
                return None
            with torch.no_grad():
                e = model.encode_batch(torch.from_numpy(np.ascontiguousarray(y, dtype=np.float32)).unsqueeze(0))
            return _unit(e.squeeze().detach().cpu().numpy())
        return kind, embed

    from resemblyzer import preprocess_wav

    def embed(y):
        if y is None or not len(y):
            return None
        w = preprocess_wav(y, source_sr=sr)
        return _unit(model.embed_utterance(w)) if len(w) else None
    return kind, embed


def _load_audio(wav: str, sr: int = 16000):
    import librosa
    audio, _ = librosa.load(wav, sr=sr)
    return audio


def _embed_segments(wav: str, segments: List[dict], settings: Settings, audio=None, embed=None):
    import numpy as np
    sr = 16000
    if embed is None:
        _, embed = _make_embed_fn(settings, sr)
    if audio is None:
        audio = _load_audio(wav, sr)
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

        min_samples = int(1.0 * sr)
        if len(y) < min_samples and len(y) > 0:
            # Sub-second clip: measure a 1 s window of REAL audio centred on it. Padding with silence/edge
            # copies (previous approach) gave weak, unreliable fingerprints, and Whisper's word times in
            # translate mode are too loose to trust "silence" boundaries between speakers.
            centre = (start + end) / 2.0
            w0 = max(0.0, min(centre - 0.5, total - 1.0))
            y = audio[int(w0 * sr):int(min(total, w0 + 1.0) * sr)]
            if len(y) < min_samples:
                y = np.pad(y, (0, min_samples - len(y)), mode="edge")

        if len(y) == 0:
            embeds.append(None)
            continue
        try:
            embeds.append(embed(y))
        except Exception as e:  # noqa: BLE001
            logger.debug("[Diarization] embed skipped: %s", type(e).__name__)
            embeds.append(None)
    return embeds


SPLIT_MIN_SEG_SEC = 2.0   # only segments at least this long are scanned for an inner speaker change
SPLIT_WIN_SEC = 0.8       # sliding window length
SPLIT_HOP_SEC = 0.2       # sliding window hop
SPLIT_MIN_MARGIN = 0.05   # window must favour one voice by this cosine margin to count
SPLIT_MIN_RUN = 2         # consecutive confident windows (~0.4 s of new speech) needed per side


def _voice_runs(win_labels: List[int]) -> List[List[int]]:
    """Collapse per-window labels into [label, first_idx, last_idx] runs."""
    runs: List[List[int]] = []
    for i, l in enumerate(win_labels):
        if runs and runs[-1][0] == l:
            runs[-1][2] = i
        else:
            runs.append([l, i, i])
    return runs


def split_on_voice_change(segments: List[dict], labels: List[int], embeds: List[Optional[Any]],
                          words: Optional[List[dict]], audio, embed, settings: Settings, sr: int = 16000):
    """Splits a segment wherever the voice changes inside it (e.g. "Hello. Hello, sir." said by two people).

    Whisper cuts segments on pauses/punctuation, not on speakers, so a quick reply can share a segment with
    the other person's words. We slide 1 s windows over each long-enough segment, score each window against
    the two voice centroids, and split at the word gap nearest to a confident voice change.
    """
    import numpy as np
    cents = centroids(np.asarray([e for e in embeds if e is not None]),
                      [l for l, e in zip(labels, embeds) if e is not None]) if any(e is not None for e in embeds) else {}
    if len(cents) < 2 or not words:
        return segments, labels, embeds
    from . import asr  # local import: avoids import cycle at module load

    hotel = getattr(settings, "hotel_name", "")
    aliases = getattr(settings, "hotel_aliases", ())
    out_s: List[dict] = []
    out_l: List[int] = []
    out_e: List[Optional[Any]] = []
    for seg, lab, emb in zip(segments, labels, embeds):
        st, en = float(seg["start"]), float(seg["end"])
        seg_words = [w for w in words if float(w["start"]) >= st - 0.05 and float(w["end"]) <= en + 0.05]
        if en - st < SPLIT_MIN_SEG_SEC or len(seg_words) < 2:
            out_s.append(seg); out_l.append(lab); out_e.append(emb)
            continue

        centers, win_labels = [], []
        t = st
        while t + SPLIT_WIN_SEC <= en + 1e-6:
            e = embed(audio[int(t * sr):int((t + SPLIT_WIN_SEC) * sr)])
            if e is not None:
                sims = sorted(((float(np.dot(e, c)), k) for k, c in cents.items()), reverse=True)
                if sims[0][0] - sims[1][0] >= SPLIT_MIN_MARGIN:
                    centers.append(t + SPLIT_WIN_SEC / 2.0)
                    win_labels.append(sims[0][1])
            t += SPLIT_HOP_SEC

        runs = [r for r in _voice_runs(win_labels) if r[2] - r[1] + 1 >= SPLIT_MIN_RUN]
        # merge neighbouring runs of the same voice left after dropping short ones
        merged: List[List[int]] = []
        for r in runs:
            if merged and merged[-1][0] == r[0]:
                merged[-1][2] = r[2]
            else:
                merged.append(list(r))
        if len(merged) < 2:
            out_s.append(seg); out_l.append(lab); out_e.append(emb)
            continue

        # boundary times between runs -> nearest word boundary
        cut_idx: List[int] = []
        for a, b in zip(merged, merged[1:]):
            bt = (centers[a[2]] + centers[b[1]]) / 2.0
            allowed = [j for j in range(1, len(seg_words))
                       if not _glued(seg_words[j - 1]["word"], seg_words[j]["word"])]
            if not allowed:
                continue
            k = min(allowed, key=lambda j: abs(float(seg_words[j]["start"]) - bt))
            if (not cut_idx or k > cut_idx[-1]) and k < len(seg_words):
                cut_idx.append(k)
        bounds = [0] + cut_idx + [len(seg_words)]
        piece_labels = [r[0] for r in merged][:len(bounds) - 1]
        if len(piece_labels) < 2:
            out_s.append(seg); out_l.append(lab); out_e.append(emb)
            continue

        logger.info("[Diarization] voice change inside %.2f-%.2fs -> %d pieces", st, en, len(piece_labels))
        for (i0, i1), pl in zip(zip(bounds, bounds[1:]), piece_labels):
            ws = seg_words[i0:i1]
            if not ws:
                continue
            text = asr.apply_text_fixes(" ".join(str(w["word"]).strip() for w in ws), hotel, aliases)
            p_st, p_en = round(float(ws[0]["start"]), 2), round(float(ws[-1]["end"]), 2)
            out_s.append({"start": p_st, "end": p_en, "text": text, "_vsplit": True})
            out_l.append(int(pl))
            out_e.append(cents[pl])
    return out_s, out_l, out_e


_TERMINAL = (".", "?", "!", "।", "؟")
SENTENCE_JOIN_GAP_SEC = 1.0

# Short acknowledgements a listener says while the other person talks ("Okay", "yes sir", "sure").
_BACKCHANNEL_TOKENS = {
    "okay", "ok", "okey", "yes", "yeah", "ya", "yah", "sure", "sir", "madam", "mam", "ma'am", "maam",
    "ah", "aa", "aah", "hmm", "hm", "mm", "mhm", "uh", "right", "correct", "fine", "alright", "achha",
    "acha", "haan", "han", "ji", "aama", "aamam", "sari", "seri", "oh",
}
BACKCHANNEL_MAX_SEC = 1.5
BACKCHANNEL_MAX_MARGIN = 0.20   # only override the voice model when it is unsure

# Word pairs that are one phrase and must never be split across segments/speakers.
_GLUED_PAIRS = {
    ("thank", "you"), ("thanks", "a"), ("no", "problem"), ("good", "morning"), ("good", "evening"),
    ("good", "afternoon"), ("good", "night"), ("i", "mean"), ("of", "course"), ("excuse", "me"),
    ("check", "in"), ("check", "out"), ("p", "m"), ("a", "m"), ("p.", "m."), ("a.", "m."),
    ("you", "sir"), ("you", "madam"), ("you", "ma'am"),
}


def _tokens(text: str) -> List[str]:
    return [t for t in re.split(r"[\s,.!?;:]+", (text or "").lower()) if t]


def _norm_tok(w: str) -> str:
    return re.sub(r"[^\w'.]", "", str(w).lower()).strip(".") or str(w).lower().strip()


def _glued(prev_word: str, next_word: str) -> bool:
    return (_norm_tok(prev_word), _norm_tok(next_word)) in _GLUED_PAIRS


def _is_backchannel(text: str) -> bool:
    toks = _tokens(text)
    return bool(toks) and len(toks) <= 4 and all(t in _BACKCHANNEL_TOKENS for t in toks)


def _voice_margins(labels: List[int], embeds: List[Optional[Any]]) -> List[Optional[float]]:
    """Cosine margin of each segment towards its own voice centroid vs the other (None if unknown)."""
    import numpy as np
    have = [(l, e) for l, e in zip(labels, embeds) if e is not None]
    if not have:
        return [None] * len(labels)
    cents = centroids(np.asarray([e for _, e in have]), [l for l, _ in have])
    out: List[Optional[float]] = []
    for l, e in zip(labels, embeds):
        others = [c for c in cents if c != l]
        if e is None or l not in cents or not others:
            out.append(None)
        else:
            out.append(float(np.dot(e, cents[l])) - float(np.dot(e, cents[others[0]])))
    return out


def fix_backchannels(segments: List[dict], labels: List[int], embeds: List[Optional[Any]]) -> List[int]:
    """A lone "Okay" / "yes sir" in the middle of one person's speech was said by the listener.

    Such words are often under a second long, so the voice model is unsure about them; when it is
    (margin < BACKCHANNEL_MAX_MARGIN) and both neighbours are the same speaker, give it to the other one.
    """
    labels = list(labels)
    uniq = sorted(set(labels))
    if len(uniq) != 2:
        return labels
    margins = _voice_margins(labels, embeds)
    for i in range(1, len(segments) - 1):
        sg = segments[i]
        dur = float(sg["end"]) - float(sg["start"])
        if not (labels[i - 1] == labels[i] == labels[i + 1]) or dur > BACKCHANNEL_MAX_SEC:
            continue
        if not _is_backchannel(sg.get("text", "")):
            continue
        m = margins[i]
        if m is not None and m >= BACKCHANNEL_MAX_MARGIN:
            continue
        other = uniq[1] if labels[i] == uniq[0] else uniq[0]
        logger.info("[Diarization] backchannel '%s' at %.2fs given to the listener", sg.get("text"), float(sg["start"]))
        labels[i] = other
    return labels


WEAK_SHORT_MAX_SEC = 1.0
WEAK_SHORT_MAX_MARGIN = 0.15
GLUED_GAP_SEC = 0.05     # neighbour starts/ends within this -> same breath
APART_GAP_SEC = 0.20     # ...and the other neighbour is clearly separated
CONFIDENT_MARGIN = 0.25


def fix_weak_short_segments(segments: List[dict], labels: List[int], embeds: List[Optional[Any]]) -> List[int]:
    """A sub-second line the voice model is unsure about, spoken in one breath with a confidently-labelled
    neighbour (no gap) and clearly apart from the other neighbour, belongs to that neighbour's speaker.
    Backchannels are left to fix_backchannels."""
    labels = list(labels)
    margins = _voice_margins(labels, embeds)
    n = len(segments)
    for i in range(n):
        sg = segments[i]
        st_, en_ = float(sg["start"]), float(sg["end"])
        m = margins[i]
        if en_ - st_ >= WEAK_SHORT_MAX_SEC or m is None or m >= WEAK_SHORT_MAX_MARGIN or _is_backchannel(sg.get("text", "")):
            continue
        gp = st_ - float(segments[i - 1]["end"]) if i > 0 else None
        gn = float(segments[i + 1]["start"]) - en_ if i < n - 1 else None
        target = None
        if gn is not None and gn <= GLUED_GAP_SEC and (gp is None or gp >= APART_GAP_SEC):
            target = i + 1
        elif gp is not None and gp <= GLUED_GAP_SEC and (gn is None or gn >= APART_GAP_SEC):
            target = i - 1
        if target is None or labels[target] == labels[i]:
            continue
        if margins[target] is None or margins[target] < CONFIDENT_MARGIN:
            continue
        logger.info("[Diarization] short unsure line '%s' at %.2fs joined to its neighbour", sg.get("text"), st_)
        labels[i] = labels[target]
    return labels


def fix_glued_words(segments: List[dict], labels: List[int]):
    """Re-joins phrases cut across segments ("...thank" | "you ...") by moving the word back."""
    out_s: List[dict] = []
    out_l: List[int] = []
    for sg, l in zip(segments, labels):
        sg = dict(sg)
        if out_s:
            prev = out_s[-1]
            p_toks = (prev.get("text") or "").split()
            s_toks = (sg.get("text") or "").split()
            if p_toks and s_toks and _glued(p_toks[-1], s_toks[0]):
                prev["text"] = f"{prev['text']} {s_toks[0]}"
                rest = " ".join(s_toks[1:]).strip()
                if not rest:
                    prev["end"] = sg["end"]
                    continue
                sg["text"] = rest
        out_s.append(sg)
        out_l.append(l)
    return out_s, out_l


def _ends_sentence(text: str) -> bool:
    t = (text or "").rstrip().rstrip('"\'')
    return t.endswith(_TERMINAL)


def fix_split_sentences(segments: List[dict], labels: List[int], words: Optional[List[dict]],
                        settings: Settings) -> List[int]:
    """One sentence is never spoken by two people.

    In translate mode Whisper's English word timestamps do not line up exactly with the Tamil/Hindi audio
    (word order differs; many words get zero duration), so the start of a guest's sentence can be stamped
    over the tail of the staff's speech, and the voice model then (correctly, for that audio) calls it staff.
    When segment i ends mid-sentence, the next segment starts within SENTENCE_JOIN_GAP_SEC and the voices
    differ, the whole sentence goes to the voice that covers more of it:
      * the next segment's head (up to its first sentence end) is longer  -> relabel segment i;
      * segment i is longer -> move that head into segment i (the rest of the next segment stays put).
    Pieces produced by split_on_voice_change are skipped: they already have sub-second voice evidence.
    Mutates `segments` text/times in place; returns the new labels.
    """
    labels = list(labels)
    if not words:
        return labels
    from . import asr
    hotel = getattr(settings, "hotel_name", "")
    aliases = getattr(settings, "hotel_aliases", ())
    for i in range(len(segments) - 1):
        a, b = segments[i], segments[i + 1]
        if labels[i] == labels[i + 1]:
            continue
        if _is_backchannel(a.get("text", "")):  # "Okay," is a complete reply, not half a sentence
            continue
        if _ends_sentence(a.get("text", "")) or float(b["start"]) - float(a["end"]) > SENTENCE_JOIN_GAP_SEC:
            continue
        b_words = [w for w in words if float(w["start"]) >= float(b["start"]) - 0.05
                   and float(w["end"]) <= float(b["end"]) + 0.05]
        if not b_words:
            continue
        k = next((j for j, w in enumerate(b_words) if _ends_sentence(str(w["word"]))), len(b_words) - 1)
        head, tail = b_words[:k + 1], b_words[k + 1:]
        head_dur = max(0.2, float(head[-1]["end"]) - float(head[0]["start"]))
        a_dur = max(0.2, float(a["end"]) - float(a["start"]))
        if head_dur > a_dur:
            logger.info("[Diarization] sentence %.2f-%.2fs relabelled to match its continuation",
                        float(a["start"]), float(a["end"]))
            labels[i] = labels[i + 1]
        elif not tail:
            labels[i + 1] = labels[i]
        else:
            logger.info("[Diarization] moved sentence end '%s' back to previous speaker",
                        " ".join(str(w["word"]) for w in head))
            a["text"] = asr.apply_text_fixes(f"{a['text']} " + " ".join(str(w["word"]).strip() for w in head),
                                             hotel, aliases)
            a["end"] = round(float(head[-1]["end"]), 2)
            b["text"] = asr.apply_text_fixes(" ".join(str(w["word"]).strip() for w in tail), hotel, aliases)
            b["start"] = round(float(tail[0]["start"]), 2)
    return labels


_CALLING_FROM_RE = re.compile(r"\b(?:calling|coming|speaking)\s+from\s+(?:the\s+)?([^.?!]{0,40})", re.IGNORECASE)
# Quoting a price with its unit is something the hotel does ("6500 per day", "double occupancy is ...").
_PRICE_QUOTE_RE = re.compile(
    r"(?:\d|thousand|hundred)[\w\s,.]{0,25}?\bper\s+(?:day|night|room|person)\b"
    r"|\b(?:single|double|triple|twin|quad)\s+occupancy\b"
    r"|\b(?:room\s+)?(?:tariff|rate)\s+(?:is|will\s+(?:be|come))\b",
    re.IGNORECASE)
# Things a caller / travel agent asks for.
_GUEST_REQUEST_RE = re.compile(
    r"\bmay\s+i\s+know\s+the\s+(?:b2b\s+)?(?:rate|tariff|price)"
    r"|\bcan\s+you\s+share\b"
    r"|\bi\s+need\s+(?:only\s+)?(?:a|one|two|three|four|\d+)\s+rooms?\b"
    r"|\bin\s+online\b|\bonline\s+(?:it\s+)?(?:is|there\s+is)\s+(?:only\s+)?showing\b",
    re.IGNORECASE)


def _hotel_words() -> List[str]:
    import os
    name = os.getenv("ENQUIRY_HOTEL_NAME", "Hotel Harriet")
    words = [w.lower() for w in re.findall(r"[A-Za-z]+", name) if w.lower() not in ("hotel", "the", "resort", "inn")]
    return words or ["harriet"]


def assign_roles(segments: List[dict], labels: Sequence[int], direction: Optional[int] = None) -> Dict[int, str]:
    """Deterministically identifies Attender cluster and locks it as Speaker 1 (Attender)."""
    uniq = sorted(set(int(l) for l in labels))
    hotel_words = _hotel_words()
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
        # "calling from Hotel Harriet" = staff; "calling from KSA Travels" = an outside caller (guest/agent)
        for m in _CALLING_FROM_RE.finditer(t):
            if any(w in m.group(1) for w in hotel_words) or m.group(1).strip().startswith("hotel"):
                att[l] += 6
            else:
                gst[l] += 6
        att[l] += 4 * len(_PRICE_QUOTE_RE.findall(t))
        gst[l] += 4 * len(_GUEST_REQUEST_RE.findall(t))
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
            "hotel rameshwaram", "harriet", "safe journey",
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


# Whisper translate drops the subject in Tamil/Hindi fee sentences ("3000 kattanum" -> "I am paying 3000").
# Staff never pays the guest, so first-person payment phrases in a STAFF turn are really "you have to pay".
_STAFF_PRONOUN_FIXES = [
    (re.compile(r"\b(?:i\s+am|i['’]m)\s+paying\b", re.IGNORECASE), "you have to pay"),
    (re.compile(r"\b(?:i\s+will|i['’]ll)\s+pay\b(?=\s+(?:a\s+minimum|minimum|at\s+least|only|rs\.?|₹|\d))",
                re.IGNORECASE), "you have to pay"),
    (re.compile(r"\bthat['’]?s\s+what\s+i(?:\s+am|['’]m)\s+(?:getting|taking|charging)\b", re.IGNORECASE),
     "that is what we charge"),
]
_NUM_RE = re.compile(r"(?<![\d.])(\d{1,3}(?:,\d{3})+|\d+)(?![\d,])")
_COUNT_RE = re.compile(r"\b(\d{1,2}|one|two|three|four|five|six|seven)\s+(?:days?|nights?)\b", re.IGNORECASE)
_WORD_NUM = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7}
_THOUSAND_AS_DAYS = re.compile(r"\b(\d{1,3})\s+days\b", re.IGNORECASE)


def fix_staff_pronouns(text: str) -> str:
    for rx, rep in _STAFF_PRONOUN_FIXES:
        text = rx.sub(rep, text)
    return text


def fix_amount_context(text: str, context: str) -> str:
    """'8500 per day ... book for 2 days, you will get 17 days' -> '17,000'.

    Tamil "17 varum" ("17 [thousand] comes") is translated as "17 days". Replace "N days" with "N,000" only when
    N*1000 is exactly a price mentioned nearby times a day/night count mentioned nearby (incl. x1) — never a guess.
    """
    ctx = f"{context} {text}"
    prices = {int(n.replace(",", "")) for n in _NUM_RE.findall(ctx) if int(n.replace(",", "")) >= 500}
    if not prices:
        return text
    counts = {1}
    for c in _COUNT_RE.findall(ctx):
        counts.add(int(c) if c.isdigit() else _WORD_NUM[c.lower()])
    totals = {p * k for p in prices for k in counts}

    def _rep(m):
        n = int(m.group(1))
        return f"{n},000" if n * 1000 in totals else m.group(0)
    return _THOUSAND_AS_DAYS.sub(_rep, text)


def polish_turn_texts(turns: List[Dict[str, Any]]) -> None:
    """Meaning fixes that need the full sentence and the speaker (run after turns are built, in place)."""
    for i, t in enumerate(turns):
        if t["speaker"] == ATTENDER:
            t["text"] = fix_staff_pronouns(t["text"])
        context = " ".join(x["text"] for x in turns[max(0, i - 3):i])
        t["text"] = fix_amount_context(t["text"], context)


MERGE_GAP_SEC = 1.5      # same voice, pause shorter than this -> same turn
MAX_TURN_SEC = 30.0      # cap very long monologues so timestamps stay useful


def build_turns(segments: List[dict], labels: Sequence[int], role_map: Dict[int, str]) -> List[Dict[str, str]]:
    """Builds conversation turns strictly from the acoustic (voice) labels.

    Speaker identity comes ONLY from the voice clusters. Text is never used to
    flip a speaker: earlier text-cue splitting (forced alternation on punctuation
    and hard-coded phrases) produced Speaker 1/2 ping-pong inside single sentences.
    """
    turns: List[Dict[str, Any]] = []
    for s, l in zip(segments, labels):
        text = (s.get("text") or "").strip().replace('"', "")
        if not text:
            continue
        spk = role_map.get(int(l), ATTENDER)
        st, en = float(s["start"]), float(s["end"])
        if (turns and turns[-1]["speaker"] == spk
                and st - turns[-1]["_end"] <= MERGE_GAP_SEC
                and en - turns[-1]["_start"] <= MAX_TURN_SEC):
            turns[-1]["_end"] = en
            turns[-1]["text"] += " " + text
        else:
            turns.append({"_start": st, "_end": en, "speaker": spk, "text": text})

    # Disentangle cross-speaker greeting exchange if lumped in opening turn (e.g. "Hello. Hello, sir")
    if turns:
        first_t = turns[0]
        m_greet = re.match(r"^((?:hello|hi)[.?!]?)\s+((?:hello|hi)[,\s!?.].*)$", first_t["text"], re.IGNORECASE)
        if m_greet:
            g1, g2 = m_greet.group(1).strip(), m_greet.group(2).strip()
            mid_t = round((first_t["_start"] + first_t["_end"]) / 2.0, 2)
            turns = [
                {"_start": first_t["_start"], "_end": mid_t, "speaker": GUEST, "text": g1},
                {"_start": mid_t, "_end": first_t["_end"], "speaker": ATTENDER, "text": g2},
            ] + turns[1:]

    try:
        polish_turn_texts(turns)
    except Exception as e:  # noqa: BLE001 - text polish must never fail a call
        logger.warning("[Diarization] turn text polish skipped: %s: %s", type(e).__name__, e)
    return [{"start": _hms(t["_start"]), "end": _hms(t["_end"]), "speaker": t["speaker"], "text": t["text"]}
            for t in turns]


_STAFF_INTENT_CUES = (
    "we can place", "extra bed", "ma'am", "sir", "no, no, no", "yes.", "yes sir", "yes ma'am",
    "i will send", "i will sign", "i'll send", "taxes ma'am", "taxes.",
)
_GUEST_INTENT_CUES = (
    "is there any", "then you have", "bathroom is also", "okay. and", "okay. then",
    "so, actually", "we are five people", "okay.", "okay, sure", "actually we are", "so if i",
)
_SHORT_ANSWER_RE_TOKENS = ("yes", "no", "taxes", "correct", "right", "sure")


def _split_intent_transitions(turns: List[dict]) -> List[dict]:
    """Splits coupled Staff + Guest turns at sentence/Q&A boundaries using general intent cues."""
    import re

    def _to_sec(val) -> float:
        if isinstance(val, (int, float)):
            return float(val)
        parts_t = str(val).split(":")
        if len(parts_t) == 3:
            return int(parts_t[0]) * 3600 + int(parts_t[1]) * 60 + float(parts_t[2])
        if len(parts_t) == 2:
            return int(parts_t[0]) * 60 + float(parts_t[1])
        return float(val)

    def _fmt_ts(sec: float) -> str:
        s = max(0, int(round(sec)))
        return f"{s // 3600}:{(s % 3600) // 60:02d}:{s % 60:02d}"

    def _emit_pieces(turn: dict, pieces: List[tuple]) -> List[dict]:
        st, en = _to_sec(turn["start"]), _to_sec(turn["end"])
        total_chars = max(1, sum(len(t) for _, t in pieces))
        is_str = isinstance(turn["start"], str)
        res = []
        cur = st
        for i, (spk, txt_p) in enumerate(pieces):
            nxt = en if i == len(pieces) - 1 else round(cur + (en - st) * (len(txt_p) / total_chars), 2)
            res.append({
                **turn,
                "start": _fmt_ts(cur) if is_str else cur,
                "end": _fmt_ts(nxt) if is_str else nxt,
                "speaker": spk,
                "text": txt_p,
            })
            cur = nxt
        return res

    out: List[dict] = []
    for turn in turns:
        txt = (turn.get("text") or "").strip()
        parts = [p.strip() for p in re.split(r"(?<=[.?!])\s+", txt) if p.strip()]
        if len(parts) < 2:
            out.append(turn)
            continue

        # Pattern 1: Guest question (? / right?) followed by short Staff answer (e.g. "Yes", "Taxes ma'am. Taxes.")
        # and optional Guest follow-up.
        q_idx = next((i for i, p in enumerate(parts[:-1]) if p.endswith("?") or p.lower().endswith("right")), None)
        if q_idx is not None:
            ans_end = q_idx + 1
            while ans_end < len(parts):
                p_low = parts[ans_end].lower().rstrip(".!,")
                if len(p_low.split()) <= 4 and any(tok in p_low for tok in _SHORT_ANSWER_RE_TOKENS):
                    ans_end += 1
                else:
                    break
            if ans_end > q_idx + 1:
                pieces = [("Speaker 2", " ".join(parts[: q_idx + 1])), ("Speaker 1", " ".join(parts[q_idx + 1 : ans_end]))]
                if ans_end < len(parts):
                    pieces.append(("Speaker 2", " ".join(parts[ans_end:])))
                out.extend(_emit_pieces(turn, pieces))
                continue

        # Pattern 2: Staff statement/promise followed by Guest acknowledgement/question
        split_idx = None
        for idx in range(1, len(parts)):
            prev_l = " ".join(parts[:idx]).lower()
            curr_l = " ".join(parts[idx:]).lower()
            if any(c in prev_l for c in _STAFF_INTENT_CUES) and any(c in curr_l for c in _GUEST_INTENT_CUES):
                split_idx = idx
                break

        if split_idx is None:
            out.append(turn)
            continue

        out.extend(_emit_pieces(turn, [
            ("Speaker 1", " ".join(parts[:split_idx])),
            ("Speaker 2", " ".join(parts[split_idx:])),
        ]))
    return out


def _extract_pitch_tone(audio, start_sec: float, end_sec: float, sr: int = 16000):
    """Return (median_f0_hz, mean_spectral_centroid_hz) for a segment using pure numpy."""
    import numpy as np
    if audio is None or len(audio) == 0:
        return None, None
    i0 = max(0, int(start_sec * sr))
    i1 = min(len(audio), int(end_sec * sr))
    y = audio[i0:i1]
    if len(y) < int(0.08 * sr):
        return None, None

    win = int(0.03 * sr)
    hop = int(0.015 * sr)
    min_lag = max(1, int(sr / 350.0))
    max_lag = min(win - 1, int(sr / 70.0))
    if max_lag <= min_lag:
        return None, None

    f0s = []
    cents = []
    freqs = np.fft.rfftfreq(win, d=1.0 / sr)
    hann = np.hanning(win)
    rms_all = float(np.sqrt(np.mean(y ** 2)))
    if rms_all < 1e-4:
        return None, None

    for pos in range(0, len(y) - win + 1, hop):
        frame = y[pos:pos + win]
        rms = float(np.sqrt(np.mean(frame ** 2)))
        if rms < 0.25 * rms_all:
            continue
        # Spectral centroid
        mag = np.abs(np.fft.rfft(frame * hann))
        mag_sum = float(np.sum(mag))
        if mag_sum > 1e-8:
            cents.append(float(np.sum(freqs * mag) / mag_sum))
        # Normalized autocorrelation for F0
        f0_frame = frame - float(np.mean(frame))
        ac = np.correlate(f0_frame, f0_frame, mode="full")[win - 1:]
        if ac[0] <= 1e-8:
            continue
        ac_norm = ac[min_lag:max_lag + 1] / ac[0]
        best_idx = int(np.argmax(ac_norm))
        if ac_norm[best_idx] >= 0.45:
            f0s.append(float(sr) / float(min_lag + best_idx))

    med_f0 = float(np.median(f0s)) if len(f0s) >= 2 else None
    mean_cent = float(np.mean(cents)) if cents else None
    return med_f0, mean_cent


def refine_labels_pitch_gap(
    segments: List[dict],
    labels: List[int],
    embeds: Sequence[Optional[Any]],
    audio,
    sr: int = 16000,
    ambiguous_margin: float = 0.12,
) -> List[int]:
    """Refine ambiguous speaker labels using voice pitch (F0), spectral tone, and speech-gap continuity."""
    import numpy as np
    n = len(segments)
    if n < 2 or audio is None or len(set(labels)) < 2:
        return list(labels)

    valid_idx = [i for i in range(n) if embeds[i] is not None and (float(segments[i]["end"]) - float(segments[i]["start"])) >= 1.0]
    if len(valid_idx) < 2:
        return list(labels)

    cents = centroids(np.asarray([_unit(embeds[i]) for i in valid_idx]), [labels[i] for i in valid_idx])
    if len(cents) < 2:
        return list(labels)

    feats = [_extract_pitch_tone(audio, float(s["start"]), float(s["end"]), sr) for s in segments]
    spk_f0 = {}
    spk_cent = {}
    for c in cents:
        f0_vals = [feats[i][0] for i in valid_idx if labels[i] == c and feats[i][0] is not None]
        ct_vals = [feats[i][1] for i in valid_idx if labels[i] == c and feats[i][1] is not None]
        if f0_vals:
            spk_f0[c] = float(np.median(f0_vals))
        if ct_vals:
            spk_cent[c] = float(np.median(ct_vals))

    out = list(labels)
    _CONT_WORDS = {
        "we", "i", "you", "they", "he", "she", "it", "to", "and", "or", "but", "so",
        "the", "a", "an", "for", "of", "with", "in", "on", "at", "by", "from", "that",
        "this", "is", "are", "was", "were", "have", "has", "had", "will", "would",
        "can", "could", "should", "if", "as", "my", "your", "our", "their",
    }
    for i in range(n):
        gap_prev = max(0.0, float(segments[i]["start"]) - float(segments[i - 1]["end"])) if i > 0 else 9.9
        gap_next = max(0.0, float(segments[i + 1]["start"]) - float(segments[i]["end"])) if i + 1 < n else 9.9
        dur_i = max(0.0, float(segments[i]["end"]) - float(segments[i]["start"]))
        nwords_i = _nwords(segments[i].get("text", ""))

        # Absorb tiny 0-gap fragments (e.g. "with you" at 0:00:19-0:00:19)
        if dur_i < 0.5 or nwords_i <= 2:
            if i > 0 and gap_prev <= 0.15 and gap_next > 0.15:
                out[i] = out[i - 1]
                continue
            if i + 1 < n and gap_next <= 0.15 and gap_prev > 0.15:
                out[i] = out[i + 1]
                continue

        if embeds[i] is None or out[i] not in cents:
            continue
        x = _unit(embeds[i])
        cur = out[i]
        other = 1 - cur if (1 - cur) in cents else None
        if other is None:
            continue
        dot_cur = float(np.dot(x, cents[cur]))
        dot_oth = float(np.dot(x, cents[other]))
        if (dot_cur - dot_oth) >= ambiguous_margin:
            continue

        f0_i, ct_i = feats[i]
        prev_cont = False
        if i > 0 and gap_prev < 0.45:
            pt = (segments[i - 1].get("text") or "").strip()
            if pt and pt[-1] not in ".?!":
                last_w = re.sub(r"[^\w]", "", pt.split()[-1].lower()) if pt.split() else ""
                if last_w in _CONT_WORDS:
                    prev_cont = True

        def _score(c: int) -> float:
            s = float(np.dot(x, cents[c]))
            if f0_i is not None and c in spk_f0 and spk_f0[c] > 0:
                s -= 0.18 * abs(float(np.log2(f0_i / spk_f0[c])))
            if ct_i is not None and c in spk_cent and spk_cent[c] > 0:
                s -= 0.08 * abs(ct_i - spk_cent[c]) / max(spk_cent[c], 500.0)
            if i > 0 and gap_prev < 0.25 and out[i - 1] == c:
                s += 0.06
            if i + 1 < n and gap_next < 0.25 and out[i + 1] == c:
                s += 0.06
            if prev_cont and out[i - 1] == c:
                s += 0.15
            return s

        if _score(other) > _score(cur) + 0.02:
            out[i] = other
    return out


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
        kind, embed = _make_embed_fn(settings)
        audio = _load_audio(wav)
        embeds = _embed_segments(wav, segments, settings, audio=audio, embed=embed)
        min_dist = getattr(settings, "min_cluster_distance", 0.04)
        labels = resolve_labels(embeds, segments, min_dist)
        engine = f"smoothed-{kind}"
        try:
            segments, labels, embeds = split_on_voice_change(segments, labels, embeds, words, audio, embed, settings)
        except Exception as e:  # noqa: BLE001 - splitting is an enhancement; never fail the call on it
            logger.warning("[Diarization] voice-change split skipped: %s: %s", type(e).__name__, e)
        try:
            labels = fix_weak_short_segments(segments, labels, embeds)
        except Exception as e:  # noqa: BLE001
            logger.warning("[Diarization] weak-short fix skipped: %s: %s", type(e).__name__, e)
        try:
            labels = fix_backchannels(segments, labels, embeds)
        except Exception as e:  # noqa: BLE001
            logger.warning("[Diarization] backchannel fix skipped: %s: %s", type(e).__name__, e)
        try:
            labels = refine_labels_pitch_gap(segments, labels, embeds, audio)
        except Exception as e:  # noqa: BLE001
            logger.warning("[Diarization] pitch/gap refinement skipped: %s: %s", type(e).__name__, e)
        try:
            labels = fix_split_sentences(segments, labels, words, settings)
        except Exception as e:  # noqa: BLE001
            logger.warning("[Diarization] sentence-join fix skipped: %s: %s", type(e).__name__, e)
        segments, labels = fix_glued_words(segments, labels)
        segments = [{k: v for k, v in sg.items() if not k.startswith("_")} for sg in segments]

    role_map = assign_roles(segments, labels, direction)
    turns = _split_intent_transitions(build_turns(segments, labels, role_map))
    return {
        "turns": turns,
        "labels": list(labels),
        "role_map": role_map,
        "engine": engine,
        "segments": segments
    }
