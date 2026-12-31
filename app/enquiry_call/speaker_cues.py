"""Hotel conversational cues and stereo channel separation check."""
import logging
import os
from typing import List, Optional
import numpy as np

logger = logging.getLogger(__name__)

ATTENDER_GREETING_CUES = [
    "welcome to", "how can i help", "how may i help", "how can i assist", "how may i assist",
    "good morning", "good afternoon", "good evening", "thank you for calling", "thank you for choosing",
    "front desk", "reception", "receptionist", "concierge", "may i have your name", "can i have your name",
    "reservation under", "booking under", "checking in", "check in", "check out", "room number",
    "your key", "room key", "key card", "id proof", "id card", "passport", "enjoy your stay",
    "have a pleasant stay", "breakfast is served", "checkout time", "check-out time", "wifi password",
    "glad to assist", "my pleasure", "certainly sir", "certainly ma'am", "right away sir",
    "right away ma'am", "help you today", "here is your", "credit card for incidentals",
    "would you like help", "allow me to", "let me check our system", "let me verify your booking",
    "thank you for staying with us", "safe travels", "is there anything else i can help you with",
    "how can i be of service", "welcome back",
]

HOTEL_OPERATIONAL_CUES = [
    "room costs", "room cost", "check in time is", "check-in time is", "check out time is",
    "you have to pay", "you need to pay", "advance", "send you the number on whatsapp",
    "send the number on whatsapp", "share the number on whatsapp", "on whatsapp", "send whatsapp",
    "whatsapp number", "room tariff", "per night", "including breakfast", "we have rooms",
    "available", "harriet hotel", "front desk", "reception", "gpay", "google pay",
    "phonepe", "upi", "qr code", "bank details", "confirm your reservation", "booking is confirmed",
    "reserve the room", "i will send you", "double bed", "king size", "extra bed",
    "we will send", "i will send", "we will share", "i will share", "let me check",
    "checking the system", "checking our system", "checking the voucher",
    "we will check and send", "sending right away", "will send you the voucher",
    "i am sending", "we are sending", "let me verify",
    "you have to pay at least", "pay at least 3000", "pay at least rs. 3000", "for the late check-out",
    "least amount", "i can't reduce", "cannot reduce", "charge you", "i have charged", "i will charge",
    "peak time", "peak season", "mid of january", "ayyappa swamy", "ayyappaswamy", "everything will be sold out",
    "sold out if you come", "free cancellation", "send you a qr", "send you the qr", "king suite room",
    "king's suite", "you will get 17", "in our property", "rooms in our property", "there is room available",
    "cannot hold a room", "busy time", "carried for", "per day including tax", "including taxes",
]

GUEST_CUES = [
    "i have a reservation", "i have a booking", "i'd like to check in", "i want to check in",
    "we want to check in", "we are checking in", "checking out", "i want to book", "i have to book",
    "do you have a room", "how much for a room", "is breakfast included", "can i get", "could you help me with",
    "my room is", "we are staying in", "what time is breakfast", "can i have late checkout",
    "i need more towels", "ac is not working", "key is not working", "wake up call", "hot water",
    "can you send someone", "what is the wifi", "bill for room", "how much is the tariff",
    "i want to extend", "we are leaving today", "taxi for airport", "i need extra pillows",
    "room service menu", "i called this morning", "i called in the morning", "called earlier",
    "i need early check-in", "need early check-in", "two adults and one kid", "kid is 4 years",
    "my expectation", "compensate me", "it came in booking.com", "booking.com", "can you give me another discount",
    "you haven't sent", "you didn't send", "you don't send", "haven't received", "not yet received",
    "not received", "send me on whatsapp", "send to my whatsapp", "send the voucher", "send me the voucher",
    "booking details", "what will be the payment", "what will be the pay", "what is the payment",
    "voucher, ma'am", "coming, ma'am", "good evening ma'am", "yes ma'am, i called",
    "can you give me discount", "can you give discount", "give me discount", "give discount",
    "i will pay for half a day", "pay for half day", "extra half day", "is this peak time",
    "is there any rainy season", "it won't be in rainy season", "it won't rain a lot",
    "manageable", "how much is the advance", "how much advance", "minimum 3000 for what",
    "minimum three thousand for what", "for what", "i don't have any benefit", "paying a minimum",
]


def _load_stereo_audio(audio_path: str, sr: int) -> "np.ndarray":
    """Loads audio as (channels, samples) float32 array at target sample rate without audioread."""
    import soundfile as sf

    try:
        data, file_sr = sf.read(audio_path, dtype="float32", always_2d=True)
        y = data.T  # (channels, samples)
        if file_sr != sr:
            import librosa
            y = librosa.resample(y, orig_sr=file_sr, target_sr=sr)
        return y
    except Exception:
        from pydub import AudioSegment

        seg = AudioSegment.from_file(audio_path)
        if seg.frame_rate != sr:
            seg = seg.set_frame_rate(sr)
        samples = np.array(seg.get_array_of_samples(), dtype=np.float32)
        max_val = float(1 << (8 * seg.sample_width - 1))
        samples = samples / max_val
        if seg.channels > 1:
            return samples.reshape((-1, seg.channels)).T
        return samples[np.newaxis, :]


def check_and_diarize_stereo(audio_path: str, segments: List[dict], sr: int = 16000) -> Optional[List[int]]:
    """Checks if audio has 2 distinct active channels and diarizes per-segment via RMS energy."""
    if not audio_path or not os.path.exists(audio_path) or not segments:
        return None
    try:
        import numpy as np
        y_stereo = _load_stereo_audio(audio_path, sr)
        if y_stereo.ndim == 2 and y_stereo.shape[0] >= 2:
            ch0, ch1 = y_stereo[0], y_stereo[1]
            diff = float(np.mean(np.abs(ch0 - ch1)))
            energy0 = float(np.mean(ch0 ** 2))
            energy1 = float(np.mean(ch1 ** 2))
            if diff > 1e-4 and energy0 > 1e-6 and energy1 > 1e-6:
                labels = []
                for seg in segments:
                    s_idx = max(0, int(float(seg["start"]) * sr))
                    e_idx = min(len(ch0), int(float(seg["end"]) * sr))
                    if e_idx > s_idx:
                        rms0 = float(np.sqrt(np.mean(ch0[s_idx:e_idx] ** 2)))
                        rms1 = float(np.sqrt(np.mean(ch1[s_idx:e_idx] ** 2)))
                        labels.append(0 if rms0 >= rms1 else 1)
                    else:
                        labels.append(0)
                if len(set(labels)) >= 2:
                    logger.info("[Diarization] Stereo dual-channel separation detected (%d segments)", len(labels))
                    return labels
    except Exception as e:  # noqa: BLE001
        logger.debug("[Diarization] Stereo check skipped: %s", e)
    return None
