"""Standalone entry point for Enquiry Call Analysis API on port 2411."""
from dotenv import load_dotenv
load_dotenv()

import asyncio
import logging
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from . import VERSION, models, pipeline, rag, router
from .settings import get_settings

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app_: FastAPI):
    app_.state.enquiry_ready = False
    s = get_settings()

    # 1. Preload Whisper and VoiceEncoder models
    try:
        await asyncio.to_thread(models.get_whisper, s)
    except Exception as e:
        logger.warning("[Startup] Whisper preload failed: %s", type(e).__name__)

    try:
        kind, _ = await asyncio.to_thread(models.get_speaker_embedder, s)
        logger.info("[Startup] Speaker encoder ready: %s", kind)
    except Exception as e:
        logger.warning("[Startup] Speaker encoder preload failed: %s", type(e).__name__)

    # 2. Warm up LLM with tiny request if using Ollama
    if s.llm_provider == "ollama" and s.llm_model:
        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                await client.post(
                    f"{s.ollama_base_url}/api/generate",
                    json={
                        "model": s.llm_model,
                        "prompt": "ok",
                        "stream": False,
                        "keep_alive": "30m",
                        "options": {"num_predict": 1}
                    }
                )
        except Exception as e:
            logger.warning("[Startup] Ollama warm-up failed: %s", type(e).__name__)

    # 3. Preload Marketing Knowledge Base (RAG)
    try:
        kb = await asyncio.to_thread(rag.get_knowledge_base, s.kb_dir, True)
        logger.info("[Startup] RAG Knowledge Base: %d chunks from %d files", len(kb.chunks), len(kb.loaded_files))
    except Exception as e:
        logger.warning("[Startup] RAG Knowledge Base load failed: %s", type(e).__name__)

    # 4. Sweep stale temporary workdirs
    try:
        pipeline.sweep_stale_temp()
    except Exception as e:
        logger.warning("[Startup] Stale temp sweep failed: %s", type(e).__name__)

    app_.state.enquiry_ready = True
    yield


def create_app() -> FastAPI:
    app_ = FastAPI(
        title="Marketing Call Analysis Service",
        version=VERSION,
        lifespan=lifespan
    )
    app_.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
        allow_credentials=True
    )
    app_.include_router(router.router, prefix="/api/v1/marketing-call")

    def custom_openapi():
        if app_.openapi_schema:
            return app_.openapi_schema
        from fastapi.openapi.utils import get_openapi
        schema = get_openapi(
            title="Marketing Call Analysis Service",
            version=VERSION,
            routes=app_.routes
        )
        body_schema = schema.get("components", {}).get("schemas", {}).get("Body_analyse", {})
        if "properties" in body_schema:
            allowed = {"session_id", "user_id", "file"}
            body_schema["properties"] = {k: v for k, v in body_schema["properties"].items() if k in allowed}
            body_schema["required"] = ["session_id", "user_id", "file"]
        app_.openapi_schema = schema
        return app_.openapi_schema

    app_.openapi = custom_openapi
    return app_


app = create_app()

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.enquiry_call.main:app", host="0.0.0.0", port=2411, reload=True)
