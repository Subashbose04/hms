"""Error type + JSON body: {"success": false, "code": "...", "message": "..."}."""
from typing import Optional, Dict


class EnquiryError(Exception):
    def __init__(self, status: int, code: str, message: str, headers: Optional[Dict[str, str]] = None):
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message
        self.headers = headers or {}

    def body(self) -> dict:
        return {"success": False, "code": self.code, "message": self.message}


def bad_request(message: str, code: str = "BAD_REQUEST") -> EnquiryError:
    return EnquiryError(400, code, message)


def unauthorized() -> EnquiryError:
    return EnquiryError(401, "UNAUTHORIZED", "Missing or invalid API key.")


def busy(call_id) -> EnquiryError:
    return EnquiryError(409, "BUSY", f"Call {call_id} is already being analysed.")


def too_large(limit_mb: int) -> EnquiryError:
    return EnquiryError(413, "FILE_TOO_LARGE", f"File exceeds {limit_mb} MB.")


def no_speech() -> EnquiryError:
    return EnquiryError(422, "NO_SPEECH", "No speech was detected in the recording.")


def audio_too_long(limit_s: int) -> EnquiryError:
    return EnquiryError(422, "AUDIO_TOO_LONG", f"Recording is longer than {limit_s} seconds.")


def queue_full(retry_after: int = 30) -> EnquiryError:
    return EnquiryError(503, "QUEUE_FULL", "Server is busy; try again shortly.", {"Retry-After": str(retry_after)})


def deadline_exceeded() -> EnquiryError:
    return EnquiryError(504, "DEADLINE_EXCEEDED", "Analysis did not finish within the time budget.")


def llm_failed() -> EnquiryError:
    return EnquiryError(502, "LLM_FAILED", "The language model did not return a usable analysis.")


def internal(message: str = "Unexpected error.") -> EnquiryError:
    return EnquiryError(500, "INTERNAL", message)
