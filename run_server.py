"""
Enquiry Call Analysis Service Launcher
Usage:
    python run_server.py
"""
import os
import sys
import uvicorn
from dotenv import load_dotenv

if __name__ == "__main__":
    load_dotenv()
    host = os.getenv("ENQUIRY_HOST", "0.0.0.0")
    port = int(os.getenv("ENQUIRY_PORT", "2411"))
    workers = int(os.getenv("ENQUIRY_WORKERS", "1"))
    print("=" * 60)
    print(f"Starting Enquiry Call Analysis Service on http://{host}:{port}")
    print(f"Health check endpoint: http://127.0.0.1:{port}/api/v1/enquiry-call/health")
    print(f"Analyse endpoint:      http://127.0.0.1:{port}/api/v1/enquiry-call/analyse")
    print(f"Swagger UI Docs:       http://127.0.0.1:{port}/docs")
    print("=" * 60)
    uvicorn.run("app.enquiry_call.main:app", host=host, port=port, workers=workers, reload=False)
