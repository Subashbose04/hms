"""Configuration for the Enquiry Call API loaded from environment variables."""
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

import os
from dataclasses import dataclass
from typing import List, Tuple


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except (ValueError, TypeError):
        return default


def _float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except (ValueError, TypeError):
        return default


def _csv(name: str) -> Tuple[str, ...]:
    return tuple(x.strip() for x in os.getenv(name, "").split(",") if x.strip())


PROFILES = {
    "cpu": dict(
        max_audio_seconds=600,
        whisper_beam=2,
        whisper_model="medium",
        whisper_device="cpu",
        whisper_compute="int8",
        llm_model="qwen3:1.7b",
        llm_profile="compact",
    ),
    "gpu": dict(
        max_audio_seconds=600,
        whisper_beam=5,
        whisper_model="large-v3",
        whisper_device="cuda",
        whisper_compute="float16",
        llm_model="qwen3:14b",
        llm_profile="auto",
    ),
}


DEFAULT_MARKETING_VOCAB: Tuple[str, ...] = (
    "WhatsApp",
    "Product demo",
    "Pricing",
    "Subscription",
    "Discount",
    "Offer",
    "Features",
    "Free trial",
    "Onboarding",
    "Support",
    "Warranty",
    "Payment",
    "EMI",
    "UPI",
    "Invoice",
    "GST",
    "Callback",
    "Follow-up",
    "Cancellation",
    "Refund",
    "Upgrade",
    "Package",
    "Plan",
)
DEFAULT_HOTEL_VOCAB = DEFAULT_MARKETING_VOCAB


@dataclass
class Settings:
    profile: str = "cpu"
    max_file_mb: int = 25
    max_audio_seconds: int = 600
    deadline_sec: float = 360.0
    min_budget_to_start_sec: float = 15.0
    gpu_concurrency: int = 1
    result_cache_ttl_sec: int = 0
    speaker_label: str = "plain"
    llm_failure_mode: str = "heuristic"
    kb_dir: str = "knowledge_base"
    rag_top_k: int = 5
    min_cluster_distance: float = 0.04
    speaker_embedder: str = "ecapa"          # "ecapa" (SpeechBrain ECAPA-TDNN) or "resemblyzer" (legacy)
    ecapa_dir: str = "pretrained_models/spkrec-ecapa-voxceleb"
    # "acoustic" (default): final diarization = voice-based turns; the LLM only writes feedback/scores.
    # "llm": legacy — the LLM rewrites the diarization from text (it cannot hear voices).
    diarization_source: str = "acoustic"
    # "transcribe_first" (default): Whisper on the whole call, then split speakers.
    # "diarize_first": split by voice first, then Whisper each speaker piece (no mixed-speaker lines).
    pipeline_mode: str = "transcribe_first"

    # Whisper settings
    whisper_beam: int = 2
    whisper_model: str = "medium"
    whisper_device: str = "cpu"
    whisper_compute: str = "int8"

    # LLM settings
    llm_chain: str = ""
    llm_provider: str = "ollama"
    llm_model: str = "qwen3:1.7b"
    llm_fallback_model: str = "qwen2.5:3b-instruct"
    llm_profile: str = "compact"
    ollama_base_url: str = "http://localhost:11434"
    openai_base_url: str = "https://api.openai.com/v1"
    openai_api_key: str = ""

    # JWT / Auth settings
    encryption_key: str = "9cF#B^zQ&3Xp@W2Yv!Kd6%Lg*M1j$RfH"
    jwt_secret: str = ""
    jwt_issuer: str = ""
    jwt_audience: str = ""
    allowed_roles: Tuple[str, ...] = ()
    api_key: str = "hms-harriet-voice-ai-key-2026"
    allowed_ips: Tuple[str, ...] = ()
    allow_anonymous: bool = True

    # Domain vocabulary
    hotel_name: str = "Harriet Hotel"
    hotel_aliases: Tuple[str, ...] = ("hair or total", "hair and total", "harried hotel", "hari hotel")
    hotel_vocab: Tuple[str, ...] = DEFAULT_HOTEL_VOCAB
    extra_vocab: Tuple[str, ...] = ()

    def __post_init__(self):
        if self.llm_chain:
            parts = [c.split(":", 1) for c in self.llm_chain.split(",") if ":" in c]
            if parts:
                self.llm_provider = parts[0][0].strip().lower()
                self.llm_model = parts[0][1].strip()
                if len(parts) > 1:
                    self.llm_fallback_model = parts[1][1].strip()
                else:
                    self.llm_fallback_model = ""

    @property
    def max_file_bytes(self) -> int:
        return self.max_file_mb * 1024 * 1024

    @property
    def diarization(self) -> str:
        return "smoothed"

    @property
    def llm_chain_parsed(self) -> List[Tuple[str, str]]:
        if self.llm_chain:
            return [(c.split(":", 1)[0].strip().lower(), c.split(":", 1)[1].strip()) for c in self.llm_chain.split(",") if ":" in c]
        chain = [(self.llm_provider, self.llm_model)]
        if self.llm_fallback_model:
            chain.append((self.llm_provider, self.llm_fallback_model))
        return chain


def get_settings() -> Settings:
    profile = os.getenv("ENQUIRY_PROFILE", "cpu").strip().lower()
    pd = PROFILES.get(profile, PROFILES["cpu"])

    llm_provider = os.getenv("ENQUIRY_LLM_PROVIDER", "ollama").strip().lower()
    llm_model = os.getenv("ENQUIRY_LLM_MODEL", pd["llm_model"]).strip()
    llm_fallback = os.getenv("ENQUIRY_LLM_FALLBACK_MODEL", "").strip()

    # If legacy ENQUIRY_LLM_CHAIN set, parse it
    chain_env = os.getenv("ENQUIRY_LLM_CHAIN", "").strip()
    if chain_env:
        parts = [c.split(":", 1) for c in chain_env.split(",") if ":" in c]
        if parts:
            llm_provider = parts[0][0].strip().lower()
            llm_model = parts[0][1].strip()
            if len(parts) > 1:
                llm_fallback = parts[1][1].strip()
            else:
                llm_fallback = ""

    return Settings(
        profile=profile,
        max_file_mb=_int("ENQUIRY_MAX_FILE_MB", 25),
        max_audio_seconds=_int("ENQUIRY_MAX_AUDIO_SECONDS", pd["max_audio_seconds"]),
        deadline_sec=_float("ENQUIRY_DEADLINE_SEC", 240.0),
        min_budget_to_start_sec=_float("ENQUIRY_MIN_BUDGET_TO_START_SEC", 15.0),
        gpu_concurrency=max(1, _int("ENQUIRY_GPU_CONCURRENCY", 1)),
        result_cache_ttl_sec=_int("ENQUIRY_RESULT_CACHE_TTL_SEC", 0),
        speaker_label=os.getenv("ENQUIRY_SPEAKER_LABEL", "plain").lower(),
        llm_failure_mode=os.getenv("ENQUIRY_LLM_FAILURE_MODE", "heuristic").lower(),
        kb_dir=os.getenv("MARKETING_KB_DIR", "knowledge_base"),
        rag_top_k=_int("MARKETING_RAG_TOP_K", 5),
        min_cluster_distance=_float("ENQUIRY_MIN_CLUSTER_DISTANCE", 0.04),
        speaker_embedder=os.getenv("ENQUIRY_SPEAKER_EMBEDDER", "ecapa").strip().lower(),
        ecapa_dir=os.getenv("ENQUIRY_ECAPA_DIR", "pretrained_models/spkrec-ecapa-voxceleb").strip(),
        diarization_source=("llm" if os.getenv("ENQUIRY_DIARIZATION_SOURCE", "acoustic").strip().lower() == "llm"
                            else "acoustic"),
        pipeline_mode=("diarize_first" if os.getenv("ENQUIRY_PIPELINE_MODE", "").strip().lower() == "diarize_first"
                       else "transcribe_first"),

        whisper_beam=_int("ENQUIRY_WHISPER_BEAM", pd["whisper_beam"]),
        whisper_model=os.getenv("ENQUIRY_WHISPER_MODEL", pd["whisper_model"]),
        whisper_device=os.getenv("ENQUIRY_WHISPER_DEVICE", pd["whisper_device"]),
        whisper_compute=os.getenv("ENQUIRY_WHISPER_COMPUTE", pd["whisper_compute"]),

        llm_provider=llm_provider,
        llm_model=llm_model,
        llm_fallback_model=llm_fallback,
        llm_profile=os.getenv("ENQUIRY_LLM_PROFILE", pd["llm_profile"]).strip().lower(),
        ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/"),
        openai_base_url=os.getenv("ENQUIRY_OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/"),
        openai_api_key=os.getenv("ENQUIRY_OPENAI_API_KEY", "").strip(),

        encryption_key=os.getenv("ENQUIRY_ENCRYPTION_KEY", "9cF#B^zQ&3Xp@W2Yv!Kd6%Lg*M1j$RfH").strip() or "9cF#B^zQ&3Xp@W2Yv!Kd6%Lg*M1j$RfH",
        jwt_secret=os.getenv("ENQUIRY_JWT_SECRET", ""),
        jwt_issuer=os.getenv("ENQUIRY_JWT_ISSUER", ""),
        jwt_audience=os.getenv("ENQUIRY_JWT_AUDIENCE", ""),
        allowed_roles=_csv("ENQUIRY_ALLOWED_ROLES"),
        api_key=os.getenv("ENQUIRY_API_KEY", "hms-harriet-voice-ai-key-2026").strip(),
        allowed_ips=_csv("ENQUIRY_ALLOWED_IPS"),
        allow_anonymous=os.getenv("ENQUIRY_ALLOW_ANONYMOUS", "true").strip().lower() in ("true", "1", "yes"),

        hotel_name=os.getenv("ENQUIRY_HOTEL_NAME", "Harriet Hotel"),
        hotel_aliases=_csv("ENQUIRY_HOTEL_ALIASES") or (
            "hair or total", "hair and total", "harried hotel", "hari hotel"
        ),
        hotel_vocab=_csv("ENQUIRY_HOTEL_VOCAB") or DEFAULT_HOTEL_VOCAB,
        extra_vocab=_csv("ENQUIRY_EXTRA_VOCAB"),
    )
