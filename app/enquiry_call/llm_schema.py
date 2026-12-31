"""JSON Schemas for the LLM judgement object (full / compact) and the small FACTS pass."""
from typing import Any, Dict, List

FULL_KEYS: List[str] = [
    "sentiment", "reason_for_sentiment_result", "conversation_feel", "Agent_performance_summary", "feedback",
    "agent_improvement_areas", "related_questions", "ScriptAdherenceScore", "PolitenessProfessionalismScore",
    "ResolutionEffectivenessScore", "CsatPrediction", "CrossSellUpsellAttempts", "CrossSellUpsellDetails",
    "CallDisposition", "FollowUpRequired", "AgentName", "CustomerName",
    "FactCheckAccuracyScore", "VerifiedClaims", "InaccurateOrUnverifiedClaims", "MissingKeyFeatures",
]
# Legacy mode (ENQUIRY_DIARIZATION_SOURCE=llm): the LLM also returns a rewritten diarization array.
FULL_KEYS_WITH_DIARIZATION: List[str] = FULL_KEYS + ["diarization"]
COMPACT_KEYS: List[str] = [
    "sentiment", "conversation_feel", "ScriptAdherenceScore", "PolitenessProfessionalismScore",
    "ResolutionEffectivenessScore", "CsatPrediction", "Agent_performance_summary", "feedback",
    "agent_improvement_areas", "CallDisposition", "FollowUpRequired",
    "FactCheckAccuracyScore", "VerifiedClaims", "InaccurateOrUnverifiedClaims", "MissingKeyFeatures",
]

_PROPS: Dict[str, Dict[str, Any]] = {
    "sentiment": {"type": "string", "enum": ["positive", "neutral", "negative"]},
    "ScriptAdherenceScore": {"type": "integer", "minimum": 0, "maximum": 10},
    "PolitenessProfessionalismScore": {"type": "integer", "minimum": 0, "maximum": 10},
    "ResolutionEffectivenessScore": {"type": "integer", "minimum": 0, "maximum": 10},
    "CsatPrediction": {"type": "number", "minimum": 0, "maximum": 5},
    "CrossSellUpsellAttempts": {"type": "boolean"},
    "FollowUpRequired": {"type": "boolean"},
    "related_questions": {"type": "array", "items": {"type": "string"}, "maxItems": 3},
    "FactCheckAccuracyScore": {"type": "integer", "minimum": 0, "maximum": 10},
    "VerifiedClaims": {"type": "array", "items": {"type": "string"}},
    "InaccurateOrUnverifiedClaims": {"type": "array", "items": {"type": "string"}},
    "MissingKeyFeatures": {"type": "array", "items": {"type": "string"}},
    "diarization": {
        "type": "array",
        "items": {
            "type": "object",
            "properties": {
                "start": {"type": "string"},
                "end": {"type": "string"},
                "speaker": {"type": "string"},
                "text": {"type": "string"}
            },
            "required": ["start", "end", "speaker", "text"]
        }
    },
}


def _schema(keys: List[str]) -> Dict[str, Any]:
    return {
        "type": "object",
        "properties": {k: dict(_PROPS.get(k, {"type": "string"})) for k in keys},
        "required": list(keys),
        "additionalProperties": False,
    }


FULL: Dict[str, Any] = _schema(FULL_KEYS)
FULL_WITH_DIARIZATION: Dict[str, Any] = _schema(FULL_KEYS_WITH_DIARIZATION)
COMPACT: Dict[str, Any] = _schema(COMPACT_KEYS)

FACTS: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "topic": {"type": "string"},
        "rates": {"type": "array", "items": {"type": "string"}},
        "payment_channel": {"type": "string"},
        "timings": {"type": "array", "items": {"type": "string"}},
        "names": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["topic", "rates", "payment_channel", "timings", "names"],
    "additionalProperties": False,
}


def for_profile(profile: str, with_diarization: bool = False) -> Dict[str, Any]:
    if profile == "full":
        return FULL_WITH_DIARIZATION if with_diarization else FULL
    return COMPACT


def keys_for_profile(profile: str, with_diarization: bool = False) -> List[str]:
    if profile == "full":
        return FULL_KEYS_WITH_DIARIZATION if with_diarization else FULL_KEYS
    return COMPACT_KEYS
