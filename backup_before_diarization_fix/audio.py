"""Audio conversion, loudness normalization, quality assessment, and duration probe."""
import logging
import os
import shutil
import subprocess
from typing import Optional

logger = logging.getLogger(__name__)


def _resolve_ffmpeg() -> str:
    which_ffmpeg = shutil.which("ffmpeg")
    if which_ffmpeg:
        return which_ffmpeg
    try:
        import imageio_ffmpeg
        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and os.path.exists(exe):
            return exe
    except Exception:  # noqa: BLE001
        pass
    return "ffmpeg"


def convert_to_wav(input_path: str, output_path: str) -> bool:
    """Converts audio to 16kHz mono WAV decoding the full stream through corrupt packets and timestamp jumps."""
    ffmpeg_exe = _resolve_ffmpeg()
    cmd = [
        ffmpeg_exe, "-y",
        "-err_detect", "ignore_err",
        "-fflags", "+genpts+discardcorrupt",
        "-analyzeduration", "100M",
        "-probesize", "100M",
        "-i", input_path,
        "-vn",
        "-map", "0:a:0?",
        "-af", "highpass=f=80,lowpass=f=7500",
        "-ar", "16000",
        "-ac", "1",
        "-f", "wav",
        output_path
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if res.returncode != 0:
        logger.warning("[Audio] conversion with filter failed, using basic conversion: %s",
                       res.stderr.decode(errors="ignore"))
        fallback_cmd = [
            ffmpeg_exe, "-y",
            "-err_detect", "ignore_err",
            "-fflags", "+genpts+discardcorrupt",
            "-analyzeduration", "100M",
            "-probesize", "100M",
            "-i", input_path,
            "-vn",
            "-map", "0:a:0?",
            "-ar", "16000",
            "-ac", "1",
            "-f", "wav",
            output_path
        ]
        res = subprocess.run(fallback_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    if os.path.exists(output_path) and os.path.getsize(output_path) > 0:
        wav_dur = probe_duration(output_path)
        logger.info("[Audio] Decoded WAV duration: %.2fs for %s", wav_dur, output_path)
        return True
    return False


def probe_duration(path: str) -> float:
    """Probes audio duration in seconds via ffprobe or ffmpeg."""
    ffmpeg = _resolve_ffmpeg()
    ffprobe = shutil.which("ffprobe") or os.path.join(os.path.dirname(ffmpeg), "ffprobe")
    try:
        out = subprocess.run(
            [ffprobe, "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", path],
            capture_output=True, text=True, timeout=15
        )
        val = float(out.stdout.strip())
        if val > 0:
            return val
    except Exception:  # noqa: BLE001
        pass
    try:
        err = subprocess.run([ffmpeg, "-i", path], capture_output=True, text=True, timeout=15).stderr
        h, m, s = err.split("Duration:")[1].split(",")[0].strip().split(":")
        return int(h) * 3600 + int(m) * 60 + float(s)
    except Exception:  # noqa: BLE001
        return 0.0


def get_audio_quality(wav_path: str) -> str:
    """Calculates RMS energy from audio slice to gauge recording clarity."""
    try:
        import librosa
        import numpy as np
        y, _sr = librosa.load(wav_path, sr=None)
        rms = float(np.sqrt(np.mean(y**2)))
        if rms > 0.05:
            return "clear"
        if rms > 0.01:
            return "noisy"
        return "distorted"
    except Exception as e:  # noqa: BLE001
        logger.warning("[Audio] RMS quality check failed (%s), defaulting to clear", type(e).__name__)
        return "clear"
