"""Frozen API-HMS-ECA-001 §22 result shape. Field names (incl. 'releated_questions') MUST NOT change."""
from typing import List, Optional
from pydantic import BaseModel, Field


class DiarizationTurn(BaseModel):
    start: str
    end: str
    speaker: str
    text: str


class AnalysisResult(BaseModel):
    session_id: str
    bot_reply: str = ""
    releated_questions: List[str] = []
    translated_transcript: str = ""
    feedback: str = ""
    time_taken_sec: float = 0.0
    conversation_feel: str = ""
    agent_improvement_areas: str = ""
    audio_quality: str = ""
    sentiment: str = ""
    reason_for_sentiment_result: str = ""
    Agent_performance_summary: str = ""
    ScriptAdherenceScore: int = 0
    TalkToListenRatio: str = "0:0"
    CrossSellUpsellAttempts: bool = False
    CrossSellUpsellDetails: str = ""
    PolitenessProfessionalismScore: int = 0
    ResolutionEffectivenessScore: int = 0
    CsatPrediction: float = 0.0
    CallDisposition: str = ""
    FollowUpRequired: bool = False
    AgentName: str = ""
    CustomerName: str = ""
    audio_duration: float = 0.0
    word_count: int = 0
    diarization: List[DiarizationTurn] = []
    # RAG Fact & Feature Verification fields
    FactCheckAccuracyScore: int = 0
    VerifiedClaims: List[str] = []
    InaccurateOrUnverifiedClaims: List[str] = []
    MissingKeyFeatures: List[str] = []
    RagContextUsed: bool = False
    RagSources: List[str] = []
    # Carried to response HEADERS only (X-Analysis-Mode / X-LLM-Model); never serialised into the body.
    analysis_mode: Optional[str] = Field(default=None, exclude=True)
    llm_model: Optional[str] = Field(default=None, exclude=True)
    stage_timings: Optional[str] = Field(default=None, exclude=True)


FROZEN_FIELDS = [
    "session_id", "bot_reply", "releated_questions", "translated_transcript", "feedback", "time_taken_sec",
    "conversation_feel", "agent_improvement_areas", "audio_quality", "sentiment", "reason_for_sentiment_result",
    "Agent_performance_summary", "ScriptAdherenceScore", "TalkToListenRatio", "CrossSellUpsellAttempts",
    "CrossSellUpsellDetails", "PolitenessProfessionalismScore", "ResolutionEffectivenessScore", "CsatPrediction",
    "CallDisposition", "FollowUpRequired", "AgentName", "CustomerName", "audio_duration", "word_count",
    "diarization", "FactCheckAccuracyScore", "VerifiedClaims", "InaccurateOrUnverifiedClaims",
    "MissingKeyFeatures", "RagContextUsed", "RagSources",
]
