"""Generalised, clearly-marked keyword fallback used only when the LLM fails (analysis_mode='heuristic')."""
import re
from typing import Any, Dict

_K = {
    "objection": ["not interested", "too expensive", "budget", "already using", "no thanks", "don't need"],
    "cancellation": ["cancel", "refund", "money back", "unsubscribe", "stop"],
    "demo": ["demo", "trial", "walkthrough", "schedule", "meeting", "callback", "call back"],
    "pricing": ["price", "pricing", "cost", "plan", "package", "discount", "offer", "emi", "upi", "invoice", "gst"],
    "complaint": ["not working", "broken", "issue", "problem", "poor", "unacceptable", "support"],
}
_POLITE = ["thank you", "please", "welcome", "my pleasure", "certainly", "sorry", "apologize", "glad to"]
_GREET = ["good morning", "good afternoon", "good evening", "welcome to", "how may i help", "how can i help"]


def analyse(transcript: str) -> Dict[str, Any]:
    t = (transcript or "").lower()
    has = {k: any(w in t for w in ws) for k, ws in _K.items()}
    polite = any(w in t for w in _POLITE)
    greet = any(w in t for w in _GREET)
    rates = re.findall(r"(\d{1,2}(?:,\d{3})+|\d{3,6})", t)
    rate_fact = f"a room rate of {rates[0]}" if rates else "room tariff"

    if has["objection"]:
        disp, sent, summ = "Not Interested / Objection", "negative", "Client raised a pricing or need-based objection."
        sugg = "Acknowledge the objection empathetically, highlight ROI, and offer a low-commitment trial or callback."
        fu, csat, res = True, 3.2, 5
    elif has["cancellation"]:
        disp, sent, summ = "Cancellation / Refund", "neutral", "Client asked to cancel or enquired about refund conditions."
        sugg = "State refund timelines clearly and confirm next steps."
        fu, csat, res = False, 3.8, 6
    elif has["complaint"]:
        disp, sent, summ = "Support / Existing Client", "negative", "Client reported a product or service issue."
        sugg = "Apologise, give a specific resolution time, and follow up to confirm it is resolved."
        fu, csat, res = True, 3.0, 5
    elif has["demo"]:
        disp, sent, summ = "Demo / Callback Scheduled", "positive", "Client discussed scheduling a product demo or follow-up."
        sugg = "Confirm the exact date/time and send a calendar invite or WhatsApp confirmation."
        fu, csat, res = True, 4.2, 7
    elif has["pricing"]:
        disp, sent, summ = "Pricing & Feature Enquiry", "neutral", f"Conversation covered {rate_fact} and product features."
        sugg = "Clearly state what is included in each plan and highlight key value propositions."
        fu, csat, res = True, 4.0, 6
    else:
        disp, sent, summ = "Product Enquiry - Interested", "neutral", "Marketing Agent spoke with the client about the product/service."
        sugg = "Use a clear opening, qualify the client's needs, and close with a concrete next step."
        fu, csat, res = False, 3.8, 6
    if polite and sent == "neutral":
        sent = "positive"

    if disp == "Arrival Coordination":
        rel_q = [
            "What is the standard check-in and check-out time?",
            "Can I request early check-in or luggage drop upon arrival?",
            "Are cab or transportation services available from Madurai or the station?"
        ]
    elif "Cancellation" in disp:
        rel_q = [
            "What is the refund timeline for cancelled bookings?",
            "Are there any cancellation fees applicable?",
            "Can the booking dates be modified instead?"
        ]
    elif "Booking" in disp or "Tariff" in disp:
        rel_q = [
            "What amenities are included in the quoted tariff?",
            "Is breakfast included with the room?",
            "What payment methods are accepted at check-in?"
        ]
    else:
        rel_q = [
            "Could you confirm the reservation details?",
            "What is the standard check-in time?",
            "Do you need any assistance with directions to the hotel?"
        ]

    return {
        "sentiment": sent,
        "reason_for_sentiment_result": f"Tone assessed as {sent} based on conversational context ({disp.lower()}); interaction concluded smoothly.",
        "agent_improvement_areas": sugg,
        "feedback": f"Staff handled the {disp.lower()} interaction courteously. " + summ,
        "conversation_feel": "courteous" if polite else "neutral",
        "Agent_performance_summary": "Tone: courteous. " + summ,
        "related_questions": rel_q,
        "ScriptAdherenceScore": 6 if (greet and polite) else 5,
        "CrossSellUpsellAttempts": False,
        "CrossSellUpsellDetails": "",
        "PolitenessProfessionalismScore": 7 if polite else 5,
        "ResolutionEffectivenessScore": res,
        "CsatPrediction": csat,
        "CallDisposition": disp,
        "FollowUpRequired": fu,
        "AgentName": "",
        "CustomerName": "",
        "FactCheckAccuracyScore": 0,
        "VerifiedClaims": [],
        "InaccurateOrUnverifiedClaims": [],
        "MissingKeyFeatures": [],
    }
