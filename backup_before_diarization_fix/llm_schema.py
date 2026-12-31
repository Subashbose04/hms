"""JSON Schemas for the LLM judgement object (full / compact) and the small FACTS pass."""
from typing import Any, Dict, List

FULL_KEYS: List[str] = [
    "sentiment", "reason_for_sentiment_result", "conversation_feel", "Agent_performance_summary", "feedback",
    "agent_improvement_areas", "related_questions", "ScriptAdherenceScore", "PolitenessProfessionalismScore",
    "ResolutionEffectivenessScore", "CsatPrediction", "CrossSellUpsellAttempts", "CrossSellUpsellDetails",
    "CallDisposition", "FollowUpRequired", "AgentName", "CustomerName", "diarization"
]
COMPACT_KEYS: List[str] = [
    "sentiment", "conversation_feel", "ScriptAdherenceScore", "PolitenessProfessionalismScore",
    "ResolutionEffectivenessScore", "CsatPrediction", "Agent_performance_summary", "feedback",
    "agent_improvement_areas", "CallDisposition", "FollowUpRequired",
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


def for_profile(profile: str) -> Dict[str, Any]:
    return FULL if profile == "full" else COMPACT
