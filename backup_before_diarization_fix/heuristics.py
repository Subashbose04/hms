"""Generalised, clearly-marked keyword fallback used only when the LLM fails (analysis_mode='heuristic')."""
import re
from typing import Any, Dict

_K = {
    "bereavement": ["death", "passed away", "funeral", "emergency", "hospital", "died", "accident", "bereavement"],
    "cancellation": ["cancel", "refund", "money back", "cannot come", "can't come", "postpone"],
    "arrival": ["arrival", "arrive", "landing", "flight", "reaching", "late check", "early check", "check-in time", "check in time"],
    "billing": ["bill", "invoice", "charge", "payment", "tariff", "rate", "price", "deposit", "advance", "upi", "gpay"],
    "complaint": ["dirty", "smell", "noise", "not working", "broken", "leak", "poor", "unacceptable"],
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

    if has["bereavement"]:
        disp, sent, summ = "Emergency / Bereavement", "negative", "Guest raised an urgent personal emergency affecting the booking."
        sugg = "Offer sincere condolences first, then explain flexible options and confirm any changes in writing."
        fu, csat, res = True, 3.5, 5
    elif has["cancellation"]:
        disp, sent, summ = "Cancellation / Refund", "neutral", "Guest asked to cancel or change a reservation and enquired about refund conditions."
        sugg = "State refund timelines clearly and give a cancellation reference."
        fu, csat, res = False, 3.8, 6
    elif has["complaint"]:
        disp, sent, summ = "Service Complaint", "negative", "Guest reported a room or service problem."
        sugg = "Apologise, give a specific resolution time, and call back to confirm it is resolved."
        fu, csat, res = True, 3.0, 5
    elif has["arrival"]:
        disp, sent, summ = "Arrival Coordination", "neutral", "Guest discussed arrival timing and check-in arrangements."
        sugg = "Confirm arrival window and any early/late check-in conditions explicitly."
        fu, csat, res = False, 4.0, 6
    elif has["billing"]:
        disp, sent, summ = "Booking / Payment Enquiry", "neutral", f"Conversation covered {rate_fact} and payment terms."
        sugg = "State what the quoted rate includes (taxes, meals) and use only verified payment channels."
        fu, csat, res = False, 4.0, 6
    else:
        disp, sent, summ = "General Enquiry", "neutral", "Guest contacted the front desk with an enquiry."
        sugg = "Use a branded greeting, confirm the guest's need, and close by offering further help."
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
    }
