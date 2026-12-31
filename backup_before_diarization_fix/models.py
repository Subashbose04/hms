"""Model singletons (Faster-Whisper, Resemblyzer VoiceEncoder) with PyAV shim."""
import logging
import os
from typing import Optional

logger = logging.getLogger(__name__)

# PyAV compatibility shim (metadata_errors was removed in PyAV >= 14)
try:
    import av
    _orig_av_open = av.open
    def _safe_av_open(*args, **kwargs):
        kwargs.pop("metadata_errors", None)
        return _orig_av_open(*args, **kwargs)
    av.open = _safe_av_open
except Exception:  # noqa: BLE001
    pass

_whisper_instance = None
_encoder_instance = None
_cuda_warned = False


def _resolve_whisper_config(settings=None):
    profile = os.getenv("ENQUIRY_PROFILE", getattr(settings, "profile", "cpu")).strip().lower()
    default_model = "medium" if profile == "cpu" else "large-v3"
    default_device = "cpu" if profile == "cpu" else "cuda"
    default_compute = "int8" if profile == "cpu" else "float16"

    model_name = os.getenv("ENQUIRY_WHISPER_MODEL", getattr(settings, "whisper_model", default_model))
    device = os.getenv("ENQUIRY_WHISPER_DEVICE", getattr(settings, "whisper_device", default_device)).lower()
    compute = os.getenv("ENQUIRY_WHISPER_COMPUTE", getattr(settings, "whisper_compute", default_compute)).lower()

    if device == "cuda":
        import torch
        global _cuda_warned
        if not torch.cuda.is_available():
            if not _cuda_warned:
                logger.warning("[Models] CUDA requested but unavailable; falling back to CPU/int8")
                _cuda_warned = True
            device = "cpu"
            compute = "int8"

    cpu_threads = min(8, max(2, (os.cpu_count() or 4) - 2)) if device == "cpu" else 0
    return model_name, device, compute, cpu_threads


def get_whisper(settings=None):
    """Lazy singleton for Faster-Whisper."""
    global _whisper_instance
    if _whisper_instance is None:
        from faster_whisper import WhisperModel
        model_name, device, compute, cpu_threads = _resolve_whisper_config(settings)
        logger.info("[Models] Loading Whisper '%s' on %s (%s, threads=%d)",
                    model_name, device, compute, cpu_threads)
        _whisper_instance = WhisperModel(
            model_name,
            device=device,
            compute_type=compute,
            cpu_threads=cpu_threads
        )
    return _whisper_instance


def get_voice_encoder(settings=None):
    """Lazy singleton for Resemblyzer VoiceEncoder."""
    global _encoder_instance
    if _encoder_instance is None:
        import torch
        from resemblyzer import VoiceEncoder
        device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info("[Models] Loading Resemblyzer VoiceEncoder on %s", device)
        _encoder_instance = VoiceEncoder(device=device)
    return _encoder_instance
