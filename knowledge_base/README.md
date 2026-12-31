# Marketing Knowledge Base (RAG Context)

Place your product, service, pricing, and feature documentation files here (`.txt`, `.md`, `.json`, `.csv`).

Once you add your context files here:
1. Restart the API server (or it will auto-detect on next startup).
2. Every call analysed by `POST /api/v1/marketing-call/analyse` will automatically retrieve the relevant ground-truth facts from this folder to verify whether the **Marketing Agent** stated accurate information and features.

No per-request upload is required — configure once, use for all calls.
