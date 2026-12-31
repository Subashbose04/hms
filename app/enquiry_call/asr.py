"""Whisper ASR transcription, sentence reconstruction, and domain phonetic normalization."""

name = "subash"
age =90
for i in range(age):
    print(f"Happy Birthday {name}! You are now {i + 1} years old.")


import logging
import math
import re
from typing import Any, Dict, List, Optional, Tuple

from . import models
from .settings import DEFAULT_HOTEL_VOCAB, Settings

logger = logging.getLogger(__name__)

BASE_VOCAB = list(DEFAULT_HOTEL_VOCAB)
RATE_WORDS = {"rate", "tariff", "room", "cost", "price", "rs", "rupees", "inr", "night", "thousand", "hundred", "gst", "tax"}


def to_tanglish(text: str, lang: str) -> str:
    """Transliterates Indic scripts (Telugu, Tamil, Malayalam, Hindi) to Latin script."""
    try:
        from indic_transliteration.sanscript import transliterate, TELUGU, TAMIL, MALAYALAM, DEVANAGARI, ITRANS
        if lang == "te":
            return transliterate(text, TELUGU, ITRANS)
        elif lang == "ta":
            return transliterate(text, TAMIL, ITRANS)
        elif lang in ("ma", "ml"):
            return transliterate(text, MALAYALAM, ITRANS)
        elif lang == "hi":
            return transliterate(text, DEVANAGARI, ITRANS)
    except Exception:
        pass
    return text


def build_prompt(hotel_name: str, settings: Settings) -> str:
    parts = []
    h_clean = (hotel_name or "").strip()
    if h_clean and h_clean.lower() not in ("string", "null", "none", "hotel front desk"):
        parts.append(h_clean)
        if "harriet" in h_clean.lower() or "rameshwaram" in h_clean.lower():
            parts.extend(["Rameshwaram", "Madurai"])
    parts.extend(["calling from"])
    parts.extend(getattr(settings, "hotel_vocab", BASE_VOCAB))
    parts.extend(list(settings.extra_vocab))
    seen = set()
    deduped = []
    for item in parts:
        clean = item.strip()
        key = clean.lower()
        if clean and key not in seen:
            seen.add(key)
            deduped.append(clean)
    return ", ".join(deduped) + "."


def fix_rate_context(text: str, window: int = 6) -> str:
    words = text.split()
    low = [re.sub(r"[^\w]", "", w).lower() for w in words]
    out, i = [], 0
    while i < len(words):
        if low[i] == "per" and i + 1 < len(words) and low[i + 1] == "month":
            lo, hi = max(0, i - window), min(len(words), i + 2 + window)
            ctx = low[lo:i] + low[i + 2:hi]
            if any(w in RATE_WORDS or w.isdigit() for w in ctx):
                trail = re.sub(r"^\w+", "", words[i + 1])
                out += [words[i], "night" + trail]
                i += 2
                continue
        out.append(words[i])
        i += 1
    return " ".join(out)


def normalize_phonetic_drifts(text: str, hotel_name: str = "") -> str:
    r"""
    Normalizes known phonetic accent drifts for hotel front desk interactions:
    - 'hair or total' / 'hair and total' -> target hotel
    - 'Nicaragua, Goyal' / 'Nicaragua' -> 'Nirav Goyal' / 'Nirav'
    - 'Amal Ali' / 'Amal' -> 'Amala'
    - 'Hyderababad with Ramachalam' / 'Hyderabad with Ramachuram' -> 'Hotel Harriet, Rameshwaram' (if Harriet) or 'Rameshwaram'
    - r'(\d+)\s+houses' -> r'\1 thousand'
    - 'per month' (in room rate / hotel context) -> 'per night'
    """
    if not text:
        return ""
    t = text
    # 1. Hotel name phonetic drift
    target_hotel = hotel_name if (hotel_name and hotel_name.lower() not in ("string", "null", "none", "hotel front desk")) else "Harriet Hotel"
    t = re.sub(r"\b(?:hair\s+(?:or|and)\s+total|harried\s+hotel|hari\s+hotel|harriet\s+total|model\s+harriet|hotel\s+harriot|harrier\s+tramish\w*|harrier\s+ramesh\w*|the\s+harrier\s+tramishwaram|the\s+harrier\s+hotel)\b", target_hotel, t, flags=re.IGNORECASE)
    t = re.sub(r"\b(?:area\s+total\s+only\??|area\s+total|aria\s+total|haria\s+total|haria\s+hotel|area\s+hotel|haria\s+ramesh)\b", target_hotel, t, flags=re.IGNORECASE)
    t = re.sub(r"\bwhat\s+will\s+(?:harriet\s+hotel|[A-Za-z\s]+hotel)\s+be\??", f"is this {target_hotel}?", t, flags=re.IGNORECASE)
    t = re.sub(r"\b(?:harriet|haria|hari|area)\s+hotel\s+be\??", f"is this {target_hotel}?", t, flags=re.IGNORECASE)
    t = re.sub(r"\b(?:what\s+will\s+you\s+have\s+for\s+me\??\s*|what\s+do\s+you\s+want\s+to\s+order\??\s*)", "", t, flags=re.IGNORECASE)
    t = re.sub(r"\b(?:2\s+husband\s+and\s+wife\s+and\s+2\s+children|two\s+husband\s+and\s+wife\s+and\s+two\s+children|two\s+husbands\s+and\s+two\s+children|two\s+husband\s+and\s+wife)\b", "husband, wife, and two children", t, flags=re.IGNORECASE)

    # Dates & times mishearings
    def _ord(n_str):
        n = int(n_str)
        if 11 <= (n % 100) <= 13:
            return f"{n}th"
        return f"{n}" + {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")

    def _replace_dates(m):
        d1, conj, d2, month = m.group(1), m.group(2), m.group(3), m.group(4)
        return f"{_ord(d1)} {conj} {_ord(d2)} {month}"

    t = re.sub(
        r"\b(\d{1,2})(?:st|nd|rd|th)?\s+(or|and)\s+(\d{1,2})(?:st|nd|rd|th)?\s+(January|February|March|April|May|June|July|August|September|October|November|December)\b",
        _replace_dates, t, flags=re.IGNORECASE,
    )
    t = re.sub(
        r"\b(\d{1,2})(?:st|nd|rd|th)?\s+(January|February|March|April|May|June|July|August|September|October|November|December)\b",
        lambda m: f"{_ord(m.group(1))} {m.group(2)}", t, flags=re.IGNORECASE,
    )
    t = re.sub(r"\b20\s+check-in\s+and\s+check-outs?\b", "20th check-in and check-out", t, flags=re.IGNORECASE)
    t = re.sub(r"\b20\s+check-ins?\b", "20th check-in", t, flags=re.IGNORECASE)
    t = re.sub(r"\b2021\b", "20th, 21st", t, flags=re.IGNORECASE)
    t = re.sub(r"\b20\s*,\s*21\b", "20th, 21st", t, flags=re.IGNORECASE)
    t = re.sub(r"\b12-1\s*(?:pm|p\.m\.)\b", "12 to 1 pm", t, flags=re.IGNORECASE)
    t = re.sub(r"\b12[.:]30\s+and\s+1\s*(?:o['’]?clock)?\b", "12:30 and 1:00", t, flags=re.IGNORECASE)
    t = re.sub(r"\bcheck-out\s+time\s+is\s+21(?:\s+and\s+12|\.12)?\s*pm\b", "check-out time is 12 pm", t, flags=re.IGNORECASE)
    t = re.sub(r"\b21(?:\s+and\s+12|\.12)?\s*pm\s+and\s+12\s*pm\b", "2 pm and 12 pm", t, flags=re.IGNORECASE)
    t = re.sub(r"\b21\s*(?:pm|p\.m\.)\b", "2 pm", t, flags=re.IGNORECASE)

    # Colloquial tag particles (e.g. "coming, ma?" -> "coming, ma'am?", "voucher, ma'?" -> "voucher, ma'am?")
    t = re.sub(r"\b([a-zA-Z]+)[,\s]+ma['’]?\?", r"\1, ma'am?", t, flags=re.IGNORECASE)
    t = re.sub(r"\b([a-zA-Z]+)[,\s]+ma['’]?(?=[.?!])", r"\1, ma'am", t, flags=re.IGNORECASE)
    t = re.sub(r"\b([a-zA-Z]+)[,\s]+pa['’]?(?=[.?!])", r"\1, sir", t, flags=re.IGNORECASE)

    # Spoken telephonic phrasing smoothing
    t = re.sub(r"\bma\s*['’]\s*am\b", "ma'am", t, flags=re.IGNORECASE)
    t = re.sub(r"\bSouth\s+I\s*ndia\b", "South India", t, flags=re.IGNORECASE)
    t = re.sub(r"\bcheck\s*-\s*ins?\b", lambda m: "check-ins" if m.group(0).lower().endswith("s") else "check-in", t, flags=re.IGNORECASE)
    t = re.sub(r"\bcheck\s*-\s*outs?\b", lambda m: "check-outs" if m.group(0).lower().endswith("s") else "check-out", t, flags=re.IGNORECASE)
    # Whisper word-join glitches: "Rs .3000" -> "Rs. 3000", "6 p .m." -> "6 p.m.", "o 'clock" -> "o'clock"
    t = re.sub(r"\b(Rs)\s*\.\s*(\d)", r"\1. \2", t, flags=re.IGNORECASE)
    t = re.sub(r"\b([ap])\s*\.\s*m\b\.?", lambda m: f"{m.group(1).lower()}.m.", t, flags=re.IGNORECASE)
    t = re.sub(r"\bo\s*['’]\s*clock\b", "o'clock", t, flags=re.IGNORECASE)
    t = re.sub(r"(\d)\s*%", r"\1%", t)
    t = re.sub(r"\byou\s+(?:don['’]?t\s+send|didn['’]?t\s+send|not\s+sent|haven['’]?t\s+send)\s+me\b", "you haven't sent me", t, flags=re.IGNORECASE)
    t = re.sub(r"\byou\s+(?:don['’]?t\s+send|didn['’]?t\s+send|haven['’]?t\s+send)\b", "you haven't sent", t, flags=re.IGNORECASE)
    t = re.sub(r"\bwhat\s+(?:will\s+be|is)\s+the\s+pay\s+now\??", "what will be the payment now?", t, flags=re.IGNORECASE)
    t = re.sub(r"\bwhat\s+will\s+be\s+the\s+pay\b", "what will be the payment", t, flags=re.IGNORECASE)
    t = re.sub(r"\bthe\s+pay\s+now\b", "the payment now", t, flags=re.IGNORECASE)

    # Bed & Person mishearings
    t = re.sub(
        r"\b(?:yes,?\s*sir,?\s*)?(?:i\s+am\s+|i['’]m\s+)?paying\s+a\s+minimum\s+of\s+(?:three\s+thousand|3000|rs\.?\s*3000)\s+for\s+(?:the\s+)?(?:layout|late)\s+check[\s-]?out[^\.\n]*",
        "Sir, you have to pay at least Rs. 3000 for the late check-out.",
        t,
        flags=re.IGNORECASE,
    )
    t = re.sub(r"\bthat['’]?s\s+why,?\s*sir\s+i['’]?m\s+taking\s+it\.?\b", "", t, flags=re.IGNORECASE)
    t = re.sub(r"\.\s*\.", ".", t)
    t = re.sub(
        r"\bfor\s+(?:layout|late)\s+check[\s-]?out[,\.\s]+(?:oh[,\s]+)?(?:layout|late)\s+check[\s-]?out[^\.\n]*",
        "For the late check-out, you can book one or two days and pay for late check-out.",
        t,
        flags=re.IGNORECASE,
    )
    t = re.sub(r"\b(?:layout\s+check[\s-]?outs?|layout\s+checkouts?|layout\s+checks?|late\s+cheques?)\b", "late check-out", t, flags=re.IGNORECASE)
    t = re.sub(r"\b(?:advance\s+papers?|2000\s+advance\s+papers?)\b", lambda m: "2000 advance payment" if "2000" in m.group(0) else "advance payment", t, flags=re.IGNORECASE)
    t = re.sub(r"\b(?:give\s+you\s+a\s+QS|give\s+a\s+QS|give\s+you\s+a\s+QR|give\s+a\s+QR)\b", "send you a QR", t, flags=re.IGNORECASE)
    t = re.sub(r"\b(?:lease\s+amount)\b", "least amount", t, flags=re.IGNORECASE)
    t = re.sub(r"\b(?:mid\s+of\s+June)\b(?=.*(?:peak|season|december|november))", "mid of January", t, flags=re.IGNORECASE)
    t = re.sub(r"(?:november[,\s]+december[,\s]+)mid\s+of\s+June\b", "November, December, mid of January", t, flags=re.IGNORECASE)
    t = re.sub(r"\bking['’]?s\s+suit(?:\s+room)?\b", "King Suite room", t, flags=re.IGNORECASE)
    t = re.sub(r"\bAyyappa\s*swamy\b", "Ayyappa Swamy", t, flags=re.IGNORECASE)
    t = re.sub(r"\bextra\s+bit\b", "extra bed", t, flags=re.IGNORECASE)
    t = re.sub(r"\bextra\s+percent\b", "extra person", t, flags=re.IGNORECASE)
    t = re.sub(r"\bchild\s+with\s+(?:the\s+battery|better\s+rate|bed\s+right)\b", "child with bed rate", t, flags=re.IGNORECASE)
    t = re.sub(r"\bchild\s+without\s+(?:the\s+battery|better\s+rate|bed\s+right)\b", "child without bed rate", t, flags=re.IGNORECASE)
    t = re.sub(r"\bwith\s+the\s+battery\b", "with bed rate", t, flags=re.IGNORECASE)
    t = re.sub(r"\bwithout\s+the\s+battery\b", "without bed rate", t, flags=re.IGNORECASE)

    # Meals & Rates mishearings
    t = re.sub(r"\b(?:complimentary\s+)?break\s+first[,\s]+extra\s+(?:break|bed)\b", lambda m: "complimentary breakfast, extra bed" if "complimentary" in m.group(0).lower() else "breakfast, extra bed", t, flags=re.IGNORECASE)
    t = re.sub(r"\bcomplimentary\s+break(?:\s+first)?\b", "complimentary breakfast", t, flags=re.IGNORECASE)
    t = re.sub(r"\bbreakfast[,\s]+extra\s+(?:break|bed)\b", "breakfast, extra bed", t, flags=re.IGNORECASE)
    t = re.sub(r"\bbreak\s+first[,\s]+extra\s+break\b", "breakfast, extra bed", t, flags=re.IGNORECASE)
    t = re.sub(r"\bextra\s+break\b", "extra bed", t, flags=re.IGNORECASE)
    t = re.sub(r"\bbreak\s+first\b", "breakfast", t, flags=re.IGNORECASE)
    t = re.sub(r"\b(?:b2b|b\s*2\s*b|b\s*to\s*b)\s+ratings?\b", "B2B rate", t, flags=re.IGNORECASE)
    t = re.sub(r"\b(?:b\s*2\s*b)\s+rates?\b", "B2B rate", t, flags=re.IGNORECASE)
    t = re.sub(r"\b(?:b\s*to\s*b)\s+rates?\b", "B2B rate", t, flags=re.IGNORECASE)
    t = re.sub(r"\b(?:b\s*2\s*b)\b", "B2B", t, flags=re.IGNORECASE)
    t = re.sub(r"\bis\s+the\s+bank\b", "is the base rate", t, flags=re.IGNORECASE)
    t = re.sub(r"\bbank\s+rate\b", "base rate", t, flags=re.IGNORECASE)

    # Ages & Numbers
    t = re.sub(r"\bside\s+is\s+(?:the\s+)?eight\b", "child is eight", t, flags=re.IGNORECASE)
    t = re.sub(r"\bside\s+is\s+8\b", "child is 8", t, flags=re.IGNORECASE)
    t = re.sub(r"\b6-\s*12\b", "6-12", t, flags=re.IGNORECASE)
    t = re.sub(
        r"\bchild\s+(\d{1,2}),?\s*(sir|madam|ma['’]?am)?\b",
        lambda m: f"child is {m.group(1)}, {m.group(2)}" if m.group(2) else f"child is {m.group(1)}",
        t,
        flags=re.IGNORECASE,
    )

    # Pricing & occupancy mishearings
    t = re.sub(r"\b4\s+occupanc(?:ies|y)\s+(?:is|are|means)\s+double\s+beds?\b", "4 occupancy has double beds", t, flags=re.IGNORECASE)
    t = re.sub(r"\b(?:i\s+have\s+a\s+pooja\s+room|have\s+a\s+pooja\s+room|pooja\s+room)\b", "pooja / temple darshan", t, flags=re.IGNORECASE)
    t = re.sub(r"\b(?:till\s+then\s+age|children\s+age)\s*,?\s*sir\??", "Children's age, sir?", t, flags=re.IGNORECASE)
    t = re.sub(r"\b10-\s*15\b", "10-15", t, flags=re.IGNORECASE)
    t = re.sub(r"\bfamily\s+suit\s+room\b", "Family suite room", t, flags=re.IGNORECASE)
    t = re.sub(r"\bfamily\s+suit\b", "Family suite", t, flags=re.IGNORECASE)
    t = re.sub(r"\bhow\s+much\s+room\s+is\s+this\b", "how much is this room", t, flags=re.IGNORECASE)
    t = re.sub(r"\bthis\s+room\s+has\s+7000\s+rooms\b", "this room will cost 7000 rupees", t, flags=re.IGNORECASE)
    t = re.sub(r"\b7000\s+or\s+8,00\b", "7000 or 8000", t, flags=re.IGNORECASE)
    t = re.sub(r"\b(?:hotel\s+haru\s+with\s+rameshwaram|haru\s*,\s*ramesharam\b|haru\s+rameshwaram)\b", target_hotel + ", Rameshwaram", t, flags=re.IGNORECASE)
    t = re.sub(r"\b(?:i\s+am\s+coming\s+from\s+hotel)\b", "I am calling from Hotel Harriet", t, flags=re.IGNORECASE)
    t = re.sub(r"\bHotel\s+Harriet\s+Harriet\b", "Hotel Harriet", t, flags=re.IGNORECASE)

    # 2. Specific mishearings for names & locations reported
    t = re.sub(r"\b(?:nicaragua[,\s]+goyal)\b", "Nirav Goyal", t, flags=re.IGNORECASE)
    t = re.sub(r"\bnicaragua\b(?=\s+goyal)", "Nirav", t, flags=re.IGNORECASE)

    t = re.sub(r"\b(?:i['’]?m\s+amal\s+ali|i['’]?m\s+amal\b|i\s+am\s+amal\s+ali|i\s+am\s+amal\b)", "I'm Amala", t, flags=re.IGNORECASE)
    t = re.sub(r"\b(?:okay\s+amal|ok\s+amal)\b", "Okay Amala", t, flags=re.IGNORECASE)
    t = re.sub(r"\bamal\s+ali\b", "Amala", t, flags=re.IGNORECASE)

    t = re.sub(r"\b(?:i['’]?m|i\s+am)\s+(?:coming|calling)\s+from\s+(?:hyderabad|hyderababad|hyderabu)\s+to\s+(?:rameshwaram|ramachalam)\b", "I am calling from Hotel Harriet, Rameshwaram", t, flags=re.IGNORECASE)
    t = re.sub(r"\bhotel\?\s*(?:hyderababad|hyderabad|hyderabu|haru)\s+(?:with|to)\s+(?:ramachalam|ramachuram|ramehwaram\w*|rameshwaram)\w*\b", "Hotel Harriet, Rameshwaram, sir", t, flags=re.IGNORECASE)
    t = re.sub(r"\b(?:hyderabu)\s+with\s+(?:ramehwaram\w*|rameshwaram)\w*\b", "Hotel Harriet, Rameshwaram, sir", t, flags=re.IGNORECASE)
    t = re.sub(r"\bfrom\s+(?:hyderababad|hyderabad)\s+(?:with|to)\s+(?:ramachalam|ramachuram|rameshwaram)\b", "from Hyderabad to Rameshwaram", t, flags=re.IGNORECASE)
    t = re.sub(r"\b(?:hyderababad|hyderabad)\s+(?:with|to)\s+(?:ramachalam|ramachuram|rameshwaram)\b", "Hyderabad to Rameshwaram", t, flags=re.IGNORECASE)
    t = re.sub(r"\bhyderababad\b", "Hyderabad", t, flags=re.IGNORECASE)

    # 3. 'houses' / 'orms' misheard for 'thousand' / 'rupees' (require numeric context)
    t = re.sub(r"(\d+)(?:th|st|nd|rd)?\s+houses?\b", r"\1 thousand", t, flags=re.IGNORECASE)
    t = re.sub(r"\b(\d+)\s+orms?\b", r"\1 rupees", t, flags=re.IGNORECASE)

    # 4. 'per month' in room rate / hospitality context -> 'per night' (handled contextually by fix_rate_context)
    t = re.sub(r"(\b(?:\d+|thousand|hundred|tariff|rate|room|cost)\b[^\.\n]*?)\bper month\b", r"\1per night", t, flags=re.IGNORECASE)

    # 5. Regional location & conversational drift
    t = re.sub(r"\b(?:madal\w*|madhav\w*)\s+(?:to|from)\s+(?:amish\w*|ramesh\w*)\b", "Madurai to Rameshwaram", t, flags=re.IGNORECASE)
    t = re.sub(r"\b(?:amishwaram|amishwaraam|rameshwaraam|tramashwaram|tramishwaram|tramhishwarams|tramishwarams|ramachalam|ramachuram)\b", "Rameshwaram", t, flags=re.IGNORECASE)
    t = re.sub(r"\b(?:madalharya|madhavari)\b", "Madurai", t, flags=re.IGNORECASE)
    t = re.sub(r"\broom[\s-]+bootings?\b", "room bookings", t, flags=re.IGNORECASE)
    t = re.sub(r"\b(?:booking\s+minimum|bikini\s+in\s+the\s+name|bikini)\b", "booking", t, flags=re.IGNORECASE)
    t = re.sub(r"\b(?:time\s+of\s+formation|time\s+of\s+permission)\b", "time of confirmation", t, flags=re.IGNORECASE)
    t = re.sub(r"\b(?:kadi\s+pochdiya|kadi\s+pocha|gadi\s+pocha|kedipocha)\b", "train or car arrived", t, flags=re.IGNORECASE)
    t = re.sub(r"\b(?:now\s+you\s+know|do\s+you\s+know)\s+the\s+arrival\s+time\b", "may I know the arrival time", t, flags=re.IGNORECASE)
    # Tamil "arrival time enna, sir?" ("what is the arrival time") comes out as "Name of arrival time, sir?"
    t = re.sub(r"\b(?:the\s+)?names?\s+of\s+(?:the\s+|your\s+)?(arrival|check[\s-]?in|check[\s-]?out|departure)\s+time\b",
               lambda m: f"What is your {m.group(1).lower().replace(' ', '-')} time", t, flags=re.IGNORECASE)
    if "harriet" in target_hotel.lower():
        t = re.sub(r"\b(?:koninkulam|madal\w*|madhav\w*)\s*(?:madurai)?\s*,?\s*harriet\b", target_hotel, t, flags=re.IGNORECASE)
    t = re.sub(r"\b(?:koninkulam\s+madurai)\b", "Madurai", t, flags=re.IGNORECASE)
    t = re.sub(r"\b(?:details\s+in\s+the\s+house)\b", "details to the hotel", t, flags=re.IGNORECASE)

    # Tamil-to-English hospitality & accent drift corrections
    t = re.sub(r"\b(?:we\s+are\s+going\s+for\s+some\s+(?:hot|hotel)\s+harriet|i\s+am\s+koninkaram['’]?s\s+harriet|i\s+would\s+have\s+answered\s+calling\s+from\s+hotel\s+harriet|we\s+have\s+a\s+little\s+harriet)\b", "I am calling from Hotel Harriet", t, flags=re.IGNORECASE)
    t = re.sub(r"\bsir,?\s+there\s+are\s+three\s+rooms\s+today\b", "Sir, we have three rooms booked for today", t, flags=re.IGNORECASE)
    t = re.sub(r"\b((?:Mr|Mrs|Ms|Dr)\.?\s+[A-Z][a-z]+)\s+is\s+in\s+the\s+name\s+of\b", r"in the name of \1", t, flags=re.IGNORECASE)
    t = re.sub(r"\b(?:do\s+you\s+want\s+to\s+call\s+for\s+arrival\s+time|called\s+to\s+ask\s+for\s+the\s+arrival\s+time)\b", "I called to know the arrival time", t, flags=re.IGNORECASE)
    t = re.sub(r"\b(?:he\s+died\s+at\s+home,?\s*madam\s+said|i\s+have\s+finished\s+the\s+death\s+in\s+the\s+house|i\s+died\s+in\s+(?:my|the)\s+house)\b", "a death has happened in my home, madam", t, flags=re.IGNORECASE)
    t = re.sub(r"\b(?:ok|okay),?\s*cheers\.?\s*(thank\s+you(?:\s*,?\s*(?:sir|madam))?)\b", r"Okay, \1", t, flags=re.IGNORECASE)
    t = re.sub(r"\bwe\s+can['’]?t\s+come,?\s+we\s+cancelled\s+the\s+plan\b", "we are unable to come, so we cancelled it", t, flags=re.IGNORECASE)
    t = re.sub(r"\b(?:share\s+with\s+the\s+viewers\s+on\s+google)\b", "share your reviews on Google", t, flags=re.IGNORECASE)
    t = re.sub(r"\b(?:how\s+was\s+the\s+stay\s+set\s+yet)\b", "How was the stay, sir?", t, flags=re.IGNORECASE)
    t = re.sub(r"\b(breakfast\s+and\s+)taxis\b", r"\1taxes", t, flags=re.IGNORECASE)
    t = re.sub(r"\btaxis(\s+includes?\s+breakfast)\b", r"taxes\1", t, flags=re.IGNORECASE)
    t = re.sub(r"\b(\d{3,5})\s+rooms\b", lambda m: f"{m.group(1)} rupees" if int(m.group(1)) >= 500 else m.group(0), t, flags=re.IGNORECASE)
    t = re.sub(r"\b(?:4\.5\s+pence|4\.00\s+pence|4\s+pence|four\s+pence|4\s+half\s+(?:a|of)?\s*paisa)\b", "4-person", t, flags=re.IGNORECASE)
    t = re.sub(r"\bbreak\s+pass\b", "breakfast", t, flags=re.IGNORECASE)
    t = re.sub(r"\bdouble\s+pay\b", "double bed", t, flags=re.IGNORECASE)
    t = re.sub(r"\blight\s+check[\s-]?in\b", "late check-in", t, flags=re.IGNORECASE)
    t = re.sub(r"\btake[\s-]?out\s+time\b", "check-out time", t, flags=re.IGNORECASE)
    t = re.sub(r"\badvance\s+in\s+(\d+)\b", r"advance of \1", t, flags=re.IGNORECASE)
    t = re.sub(r"\bprice\s+of\s+the\s+product\b", "price of the room", t, flags=re.IGNORECASE)
    t = re.sub(r"\badult\s+sales\b", "adult and child count", t, flags=re.IGNORECASE)

    # 6. Stutter / repetition loop & duplicate word fragment cleaning
    t = re.sub(r"\bhello\s+hello\b", "Hello", t, flags=re.IGNORECASE)
    t = re.sub(r"\bgood\s+morning\s+good\s+morning\b", "Good morning", t, flags=re.IGNORECASE)
    t = re.sub(r"\bokay\s+sir\s+okay\s+sir\b", "Okay, sir", t, flags=re.IGNORECASE)
    t = re.sub(r"\bthank\s+you\s+thank\s+you\b", "Thank you", t, flags=re.IGNORECASE)
    t = re.sub(
        r"\b(?!hello\b|okay\b|ok\b|yes\b|no\b|yeah\b)([A-Za-z]+)\s+\1\b",
        r"\1",
        t,
        flags=re.IGNORECASE,
    )
    return fix_rate_context(t)


# Places callers commonly mention (route to / around Rameshwaram & Madurai). Misspellings within
# fuzzy distance of these are corrected, e.g. "Ramesharam", "Ramehwarom" -> Rameshwaram, "Kumbakanam" -> Kumbakonam.
_PLACES = (
    "Rameshwaram", "Madurai", "Kumbakonam", "Thanjavur", "Trichy", "Tiruchirappalli", "Chennai", "Dhanushkodi",
    "Karaikudi", "Ramanathapuram", "Tirunelveli", "Kanyakumari", "Coimbatore", "Bangalore", "Bengaluru",
    "Hyderabad", "Pondicherry", "Puducherry", "Tuticorin", "Thoothukudi", "Sivaganga", "Paramakudi",
    "Mandapam", "Pamban", "Velankanni", "Nagapattinam", "Tiruchendur", "Palani", "Kodaikanal", "Rameswaram",
)
_PLACE_CANON = {"Rameswaram": "Rameshwaram", "Puducherry": "Pondicherry", "Bengaluru": "Bangalore"}
_PLACE_ANCHOR = r"(?:hotel|rameshwaram|rameswaram|madurai)"


def _hotel_core(hotel_name: str) -> str:
    words = [w for w in re.findall(r"[A-Za-z]+", hotel_name or "") if w.lower() not in ("hotel", "the", "resort", "inn")]
    return words[0] if words else ""


def fuzzy_fix_names(text: str, hotel_name: str) -> str:
    """Spelling-similarity fixes for the hotel name and place names (instead of one regex per mishearing).

    * "I'm coming from a Bihari, Rameshwaram" -> "I'm calling from Hotel Harriet, Rameshwaram": a word after
      "calling/coming from" that is close to the hotel's name (and is followed by the hotel's town) is the hotel.
    * Capitalised words of 6+ letters within 0.8 similarity of a known place become that place.
    """
    import difflib
    if not text:
        return text
    t = text
    core = _hotel_core(hotel_name)
    if core:
        target = hotel_name.strip()

        def _hotel(m):
            word = m.group(2)
            if word.lower() == core.lower() or difflib.SequenceMatcher(None, word.lower(), core.lower()).ratio() >= 0.6:
                return f"{m.group(1)}calling from {target}"
            return m.group(0)
        t = re.sub(rf"\b((?:i['’]?m\s+|i\s+am\s+|we\s+are\s+|this\s+is\s+)?)(?:coming|calling)\s+from\s+"
                   rf"(?:a\s+|the\s+|hotel\s+)?([A-Za-z]+)(?=[,\s]+{_PLACE_ANCHOR}\b)",
                   _hotel, t, flags=re.IGNORECASE)
        t = re.sub(rf"\b{re.escape(target)}\s+{re.escape(target)}\b", target, t, flags=re.IGNORECASE)
        if "hotel" in target.lower():
            t = re.sub(rf"\b({re.escape(target)})\s+hotel\b", r"\1", t, flags=re.IGNORECASE)

    def _place(m):
        w = m.group(0)
        best = difflib.get_close_matches(w, _PLACES, n=1, cutoff=0.8)
        return _PLACE_CANON.get(best[0], best[0]) if best else w
    t = re.sub(r"\b[A-Z][a-z]{5,}\b", _place, t)
    t = re.sub(r"\bking['’]?s?\s+suits?\b(\s+rooms?)?", lambda m: "King Suite" + (" room" if m.group(1) else ""), t,
               flags=re.IGNORECASE)
    return t


def apply_text_fixes(text: str, hotel_name: str, aliases) -> str:
    if not text:
        return ""
    t = text
    if hotel_name:
        for a in aliases:
            t = re.sub(rf"\b{re.escape(a)}\b", hotel_name, t, flags=re.IGNORECASE)
    t = fuzzy_fix_names(t, hotel_name)
    return normalize_phonetic_drifts(t, hotel_name)


def strip_prompt_hallucination(transcript: str, prompt: str) -> str:
    """Strips leaked or hallucinated prompt vocabulary from start of transcript."""
    if not transcript:
        return ""
    t = transcript.strip()
    prompt_clean = prompt.strip().rstrip(".,")
    if t.lower().startswith(prompt_clean.lower()):
        t = t[len(prompt_clean):].lstrip(" ,.-:")

    prompt_keywords = set(w.strip(" ,.-:").lower() for w in prompt.split() if len(w.strip(" ,.-:")) > 1)
    tokens = t.split()
    lead_idx = 0
    while lead_idx < len(tokens):
        w_clean = tokens[lead_idx].strip(" ,.-:").lower()
        if w_clean in prompt_keywords:
            lead_idx += 1
        else:
            break
    if lead_idx >= 3:
        t = " ".join(tokens[lead_idx:]).lstrip(" ,.-:")
    return t.strip()


def _assemble_words(words) -> str:
    """Assembles word tokens ensuring single space separation while attaching punctuation cleanly."""
    tokens = []
    for w in words:
        val = (w.word if hasattr(w, "word") else w.get("word", "")) if w else ""
        if not val:
            continue
        v = str(val).strip()
        if not v:
            continue
        # Un-mash glued words or merged contractions e.g. "actuallyIneed", "It'sacomplimentary"
        v = re.sub(r"([a-z])([A-Z])", r"\1 \2", v)
        v = re.sub(r"\bI([a-z]{2,})\b", r"I \1", v)
        v = re.sub(r"\b(it's|that's|there's|he's|she's|we're|they're|i'm|can't|won't)([a-zA-Z])", r"\1 \2", v, flags=re.IGNORECASE)
        for sub_v in v.split():
            if tokens and sub_v in {".", ",", "?", "!", ":", ";", "।", "؟"}:
                tokens[-1] += sub_v
            else:
                tokens.append(sub_v)
    res = " ".join(tokens).strip()
    res = re.sub(r"([a-z])([A-Z])", r"\1 \2", res)
    res = re.sub(r"\bI([a-z]{2,})\b", r"I \1", res)
    res = re.sub(r"\b(it's|that's|there's|he's|she's|we're|they're|i'm|can't|won't)([a-zA-Z])", r"\1 \2", res, flags=re.IGNORECASE)
    res = re.sub(r"\ba(complimentary|room|double|triple|single|suite|deluxe)\b", r"a \1", res, flags=re.IGNORECASE)
    res = re.sub(r"\b(it's|that's|there's|he's|she's|we're|they're|i'm|can't|won't)\s*a\s*", r"\1 a ", res, flags=re.IGNORECASE)
    res = re.sub(r"\bma\s*['’]\s*am\b", "ma'am", res, flags=re.IGNORECASE)
    res = re.sub(r"\bSouth\s+I\s*ndia\b", "South India", res, flags=re.IGNORECASE)
    res = re.sub(r"\bcheck\s*-\s*in\b", "check-in", res, flags=re.IGNORECASE)
    res = re.sub(r"\bcheck\s*-\s*out\b", "check-out", res, flags=re.IGNORECASE)
    res = re.sub(r"\s+", " ", res).strip()
    return res


def reconstruct_sentence_segments(raw_segments, max_pause: float = 0.30) -> List[Dict[str, Any]]:
    """Reconstructs fine sentence segments using Whisper word timestamps and conversational boundaries."""
    sentence_segments = []
    all_words = []
    for seg in raw_segments:
        if hasattr(seg, "words") and seg.words:
            all_words.extend(seg.words)

    if not all_words:
        for seg in raw_segments:
            txt = seg.text.strip()
            if txt:
                sentence_segments.append({
                    "start": round(float(seg.start), 2),
                    "end": round(float(seg.end), 2),
                    "text": txt
                })
        return sentence_segments

    TRANSITION_WORDS = {
        "yes", "no", "yeah", "okay", "ok", "sure", "correct", "right", "fine",
        "hello", "hi", "good", "actually", "so", "thank", "thanks", "what", "how", "where"
    }
    _ABBREV = {"mr.", "mrs.", "ms.", "dr.", "st.", "no.", "rs.", "p.m.", "a.m."}

    current_words = []
    for idx, w in enumerate(all_words):
        if not w.word:
            continue
        current_words.append(w)
        is_last = (idx == len(all_words) - 1)
        w_clean = w.word.strip()
        w_low = w_clean.lower()
        ends_with_punct = any(w_clean.endswith(p) for p in [".", "?", "!", "।", "؟"]) and (w_low not in _ABBREV)
        ends_with_question = w_clean.endswith("?")

        curr_dur = float(current_words[-1].end) - float(current_words[0].start) if current_words else 0.0

        has_split = False
        if is_last:
            has_split = True
        elif ends_with_question:
            # Questions always mark an immediate speaker transition in phone calls
            has_split = True
        elif ends_with_punct:
            # Full stop / exclamation marks the end of a spoken sentence/greeting
            has_split = True
        else:
            next_w = all_words[idx + 1]
            gap = float(next_w.start) - float(w.end)
            next_clean = (next_w.word or "").strip().lower().rstrip(".,?!")

            if gap >= 0.20:
                has_split = True
            elif next_clean in TRANSITION_WORDS and gap >= 0.05:
                has_split = True
            elif curr_dur >= 3.0 and gap >= 0.10:
                has_split = True
            elif curr_dur >= 4.0:
                has_split = True

        if has_split:
            txt = _assemble_words(current_words)
            if txt:
                sentence_segments.append({
                    "start": round(float(current_words[0].start), 2),
                    "end": round(float(current_words[-1].end), 2),
                    "text": txt
                })
            current_words = []
    return sentence_segments


def merge_short_segments(segs: List[Dict[str, Any]], min_duration: float = 1.0) -> List[Dict[str, Any]]:
    """Merges short fragments unless the previous segment ended with a question."""
    if not segs:
        return []
    merged = [dict(segs[0])]
    for s in segs[1:]:
        prev = merged[-1]
        prev_text = prev.get("text", "").strip()
        curr_text = s.get("text", "").strip()
        dur = float(s.get("end", 0)) - float(s.get("start", 0))
        if not prev_text.endswith("?") and (dur < min_duration or len(curr_text.split()) <= 1):
            prev["end"] = s.get("end", prev["end"])
            prev["text"] = f"{prev_text} {curr_text}".strip()
        else:
            merged.append(dict(s))
    return merged


_WHISPER_SILENCE_HALLUCINATIONS = re.compile(
    r"(?:please\s+)?(?:like,?\s*)?(?:share\s+(?:the|this)\s+video\s+and\s+)?subscribe\s+to\s+(?:the|my|our)\s+channel[.!]*|"
    r"thank\s+you\s+for\s+watching[.!]*|thanks\s+for\s+watching[.!]*|subtitles\s+by\s+\S+[.!]*",
    re.IGNORECASE,
)

_INDIC_MAP = {
    "नमस्ते": "Hello", "नमस्कार": "Hello", "धन्यवाद": "Thank you", "बहुत धन्यवाद": "Thank you very much",
    "हाँ": "Yes", "जी हाँ": "Yes sir", "नहीं": "No", "जी नहीं": "No sir",
    "कमरा": "room", "कमरे": "rooms", "किराया": "rate", "तारीफ": "tariff",
    "बुकिंग": "booking", "आ रहे हैं": "are coming", "आना": "coming",
    "வணக்கம்": "Hello", "நன்றி": "Thank you", "அறை": "room", "வாருங்கள்": "welcome",
    "வருகிறோம்": "we are coming", "எவ்வளவு": "how much", "ரத்து": "cancelled",
}


def translate_indic_to_english(text: str) -> str:
    """Translates any residual Indic script (Hindi, Tamil, etc.) into clean English words."""
    if not text or not re.search(r"[\u0900-\u0D7F]", text):
        return text
    t = text
    for k, v in _INDIC_MAP.items():
        t = t.replace(k, v)
    if re.search(r"[\u0900-\u0D7F]", t):
        try:
            from indic_transliteration.sanscript import transliterate, DEVANAGARI, TAMIL, ITRANS
            t = transliterate(t, DEVANAGARI, ITRANS)
            t = transliterate(t, TAMIL, ITRANS)
        except Exception:
            pass
    return t


def whisper_kwargs(hotel_name: str, settings: Settings, lang: Optional[str] = None,
                   extra_context: str = "") -> Tuple[Dict[str, Any], str]:
    """Shared Faster-Whisper decode settings (translate to English). Returns (kwargs, vocabulary prompt).
    extra_context: recent dialogue text, used by the diarize-first path so short pieces keep context."""
    prompt = build_prompt(hotel_name, settings)
    initial_prompt = (
        f"Customer call at hotel front desk in Tamil, English, and Hindi. {prompt}"
    )
    if extra_context:
        initial_prompt = f"{initial_prompt} {extra_context.strip()[-300:]}"

    hotword_items = []
    h_clean = (hotel_name or "").strip()
    if h_clean and h_clean.lower() not in ("string", "null", "none", "hotel front desk"):
        hotword_items.append(h_clean)
    hotword_items.extend(getattr(settings, "hotel_vocab", BASE_VOCAB))
    hotword_items.extend(list(settings.extra_vocab))
    seen_hw = set()
    deduped_hw = []
    for hw in hotword_items:
        c = hw.strip()
        if c and c.lower() not in seen_hw:
            seen_hw.add(c.lower())
            deduped_hw.append(c)
    hotwords = ", ".join(deduped_hw)

    beam_size = max(5, getattr(settings, "whisper_beam", 5))
    kwargs: Dict[str, Any] = dict(
        beam_size=beam_size,
        temperature=0.0,
        no_repeat_ngram_size=3,
        condition_on_previous_text=False,
        task="translate",
        initial_prompt=initial_prompt,
        word_timestamps=True,
        vad_filter=True,
        vad_parameters=dict(min_silence_duration_ms=500, speech_pad_ms=200),
        compression_ratio_threshold=2.2,
        log_prob_threshold=-1.0,
        no_speech_threshold=0.6,
    )
    if hotwords:
        kwargs["hotwords"] = hotwords
    if lang:
        lang_clean = str(lang).strip().lower()
        try:
            from faster_whisper.tokenizer import _LANGUAGE_CODES
            if lang_clean in _LANGUAGE_CODES and lang_clean != "en":
                kwargs["language"] = lang_clean
        except Exception:
            if len(lang_clean) in (2, 3) and lang_clean.isalpha() and lang_clean != "en":
                kwargs["language"] = lang_clean
    return kwargs, prompt


def process_raw_segments(raw, hotel_name: str, settings: Settings,
                         offset: float = 0.0) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Whisper raw segments -> (sentence segments, words) with text fixes; times shifted by `offset` seconds."""
    _prompt_echo = ("all dialogue in hindi", "all dialogue is translated", "translated into fluent, accurate english")
    raw = [
        s for s in raw
        if not any(p in (getattr(s, "text", "") or "").lower() for p in _prompt_echo)
        and not (float(getattr(s, "no_speech_prob", 0.0)) > 0.6 and float(getattr(s, "avg_logprob", 0.0)) < -1.0)
    ]
    raw_sentence_segs = reconstruct_sentence_segments(raw, max_pause=0.30)
    segs: List[Dict[str, Any]] = []
    words: List[Dict[str, Any]] = []
    for seg in raw:
        seg_prob = min(1.0, max(0.0, math.exp(float(getattr(seg, "avg_logprob", -0.3)))))
        if hasattr(seg, "words") and seg.words:
            for w in seg.words:
                w_txt = (getattr(w, "word", "") or "").strip()
                if w_txt:
                    w_clean = apply_text_fixes(translate_indic_to_english(w_txt), hotel_name, settings.hotel_aliases).strip()
                    words.append({
                        "word": w_clean or w_txt,
                        "start": round(float(getattr(w, "start", seg.start)) + offset, 2),
                        "end": round(float(getattr(w, "end", seg.end)) + offset, 2),
                        "prob": round(float(getattr(w, "probability", seg_prob)), 3),
                    })
    for s in raw_sentence_segs:
        txt = (s.get("text") or "").strip()
        cleaned = _WHISPER_SILENCE_HALLUCINATIONS.sub("", txt).strip()
        cleaned = translate_indic_to_english(cleaned)
        txt_fixed = apply_text_fixes(cleaned, hotel_name, settings.hotel_aliases)
        if not txt_fixed:
            continue
        segs.append({"start": round(float(s["start"]) + offset, 2), "end": round(float(s["end"]) + offset, 2),
                     "text": txt_fixed})
    return segs, words


def transcribe(wav_path: str, hotel_name: str, settings: Settings, lang: Optional[str] = None) -> Dict[str, Any]:
    """Blocking transcription with Faster-Whisper, always translating multilingual speech to English."""
    whisper_model = models.get_whisper(settings)
    kwargs, prompt = whisper_kwargs(hotel_name, settings, lang)

    gen, info = whisper_model.transcribe(wav_path, **kwargs)
    raw = list(gen)
    logger.info("[ASR] Audio stream duration: %.2fs, transcribed %d raw segments",
                getattr(info, "duration", 0.0), len(raw))

    # Reconstruct fine-grained sentence segments using word timestamps
    segs, words = process_raw_segments(raw, hotel_name, settings)

    while segs:
        first = strip_prompt_hallucination(segs[0]["text"], prompt)
        if first:
            segs[0]["text"] = first
            break
        segs.pop(0)

    if not words:
        for s in segs:
            for tok in s["text"].split():
                words.append({"word": tok, "start": s["start"], "end": s["end"], "prob": 0.9})

    transcript = " ".join(s["text"] for s in segs).strip()
    device = getattr(whisper_model, "device", "cpu")
    return {"segments": segs, "words": words, "transcript": transcript, "device": str(device)}
