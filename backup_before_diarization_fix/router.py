"""POST /analyse, GET /health. Mounted at /api/v1/enquiry-call."""
import json
import logging
import os
from typing import Optional

import jsonschema
from fastapi import APIRouter, File, Form, Request, Security, UploadFile
from fastapi.responses import JSONResponse
from fastapi.security import HTTPBearer, APIKeyHeader

from . import VERSION, auth_jwt, concurrency, errors, pipeline
from .concurrency import Deadline
from .settings import get_settings

logger = logging.getLogger(__name__)
router = APIRouter(tags=["Enquiry Call"])
bearer_scheme = HTTPBearer(auto_error=False, description="Enter the .NET JWT access token")
api_key_scheme = APIKeyHeader(name="X-Api-Key", auto_error=False, description="Optional API Key authentication")

_SCHEMA_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                            "docs", "contract", "analyse_response.schema.json")
_validator = None


def _get_validator():
    global _validator
    if _validator is None:
        path = _SCHEMA_PATH
        if not os.path.isfile(path):
            local_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "analyse_response.schema.json")
            if os.path.isfile(local_path):
                path = local_path
        with open(path, encoding="utf-8") as f:
            _validator = jsonschema.Draft7Validator(json.load(f))
    return _validator


def contract_violations(body: dict) -> list:
    probe = dict(body)
    probe["diarization"] = [dict(t, speaker=str(t.get("speaker", ""))[:9]) for t in body.get("diarization", [])]
    return ["/".join(str(p) for p in e.absolute_path) or "<root>" for e in _get_validator().iter_errors(probe)]


ALLOWED_EXT = {".m4a", ".mp3", ".aac", ".amr", ".wav", ".ogg", ".3gp", ".opus", ".mp4", ".webm", ".wma"}


def _err(e: errors.EnquiryError) -> JSONResponse:
    return JSONResponse(status_code=e.status, content=e.body(), headers=e.headers)


async def _save_upload(file: UploadFile, dest: str, limit: int) -> int:
    size = 0
    with open(dest, "wb") as out:
        while True:
            chunk = await file.read(1 << 20)
            if not chunk:
                break
            size += len(chunk)
            if size > limit:
                raise errors.too_large(limit // (1024 * 1024))
            out.write(chunk)
    return size


@router.post(
    "/analyse",
    summary="Analyse Enquiry Call",
    operation_id="analyse",
    dependencies=[Security(bearer_scheme), Security(api_key_scheme)]
)
async def analyse(
    request: Request,
    session_id: Optional[str] = Form(None, description="Hotel code + our call ID. Unique for each call (e.g. HH-5012)"),
    user_id: Optional[str] = Form(None, description="Hotel ID on the AI server (e.g. hotel-harriet)"),
    file: Optional[UploadFile] = File(None, description="Call recording file (.m4a, .mp3, .wav, .aac, .ogg)"),
    callId: Optional[str] = Form(None, include_in_schema=False),
    direction: Optional[str] = Form(None, include_in_schema=False),
    hotelName: Optional[str] = Form(None, include_in_schema=False),
    durationSec: Optional[str] = Form(None, include_in_schema=False),
    lang: Optional[str] = Form(None, include_in_schema=False),
):
    try:
        s = get_settings()
        await auth_jwt.require_auth(request, s)

        if session_id is not None and str(session_id).strip():
            effective_session_id = str(session_id).strip()
            claim_id = effective_session_id
        elif callId is not None and str(callId).strip():
            try:
                call_id_int = int(str(callId).strip())
                effective_session_id = str(call_id_int)
                claim_id = call_id_int
            except ValueError:
                raise errors.bad_request("callId must be an integer.")
        else:
            raise errors.bad_request("session_id or callId and file are required.")

        if file is None:
            raise errors.bad_request("file is required.")

        if direction is not None and str(direction).strip() not in ("", "string", "null", "none"):
            try:
                direction = int(str(direction).strip())
            except ValueError:
                raise errors.bad_request("direction must be an integer 1-4.")
            if direction not in (1, 2, 3, 4):
                raise errors.bad_request("direction must be 1-4.")
        else:
            direction = None
        if durationSec is not None and str(durationSec).strip() not in ("", "string", "null", "none"):
            try:
                int(str(durationSec).strip())
            except ValueError:
                raise errors.bad_request("durationSec must be an integer.")
        ext = os.path.splitext(file.filename or "")[1].lower()
        if ext not in ALLOWED_EXT:
            raise errors.bad_request("Unsupported audio type.", "UNSUPPORTED_TYPE")
        hotel = (hotelName or "").strip()[:60]
        if not hotel or hotel.lower() in ("string", "null", "none"):
            if user_id:
                uid = str(user_id).strip().lower()
                if uid in ("hotel-harriet", "harriet", "rl005"):
                    hotel = "Hotel Harriet"
                elif uid not in ("string", "null", "none"):
                    hotel = str(user_id).strip()
                else:
                    hotel = ""
            else:
                hotel = ""
        if lang is not None:
            lang_str = str(lang).strip().lower()
            lang = None if lang_str in ("", "string", "null", "none", "undefined", "auto") else lang_str
        deadline = Deadline(s.deadline_sec)

        with concurrency.claim(claim_id):
            with pipeline.new_workdir() as wd:
                src = os.path.join(wd, "upload" + ext)
                size = await _save_upload(file, src, s.max_file_bytes)
                if size == 0:
                    raise errors.bad_request("File is empty.", "EMPTY_FILE")

                key = (effective_session_id, pipeline.file_sha256(src))
                if s.result_cache_ttl_sec > 0:
                    hit = concurrency.cache_get(key, s.result_cache_ttl_sec)
                    if hit is not None:
                        return _ok(hit)
                else:
                    concurrency._cache.pop(key, None)

                async with concurrency.gpu_slot(s.gpu_concurrency, deadline, s.min_budget_to_start_sec):
                    result = await pipeline.run(
                        effective_session_id, src, wd, s, deadline, direction=direction, hotel_name=hotel,
                        lang=lang, disconnected=request.is_disconnected)
                if s.result_cache_ttl_sec > 0:
                    concurrency.cache_put(key, result, s.result_cache_ttl_sec)
                return _ok(result)
    except errors.EnquiryError as e:
        logger.info("[Enquiry %s] rejected: %s", callId, e.code)
        return _err(e)
    except Exception as e:
        logger.exception("[Enquiry %s] unexpected %s", callId, type(e).__name__)
        return _err(errors.internal())


def _ok(result) -> JSONResponse:
    body = result.model_dump()
    bad = contract_violations(body)
    if bad:
        logger.error("[Enquiry %s] response violates contract at: %s", result.session_id, ", ".join(sorted(set(bad))))
        return _err(errors.internal())
    headers = {}
    if result.analysis_mode:
        headers["X-Analysis-Mode"] = result.analysis_mode
    if result.llm_model:
        headers["X-LLM-Model"] = result.llm_model
    if result.stage_timings:
        headers["X-Stage-Timings"] = result.stage_timings
    return JSONResponse(content=body, headers=headers)


@router.get("/health")
async def health(request: Request):
    """Health check without auth: returns status, ready, and version."""
    return {
        "status": "ok",
        "ready": bool(getattr(request.app.state, "enquiry_ready", False)),
        "version": VERSION
    }
