"""Entrypoint for the Search Service API.

Run:  python main.py            (or: uvicorn main:app --reload)

python main.py also logs the link to the HTML test frontend (served by the API at /ui).
"""
import logging

import uvicorn

from ai_search_service.api import app

HOST, PORT = "127.0.0.1", 8000

if __name__ == "__main__":
    # Only this process (not the --reload worker, which imports "main:app") reaches this block,
    # so the link is logged once at startup.
    logging.getLogger("rag.main").info("HTML frontend will be at: http://%s:%s/ui", HOST, PORT)
    uvicorn.run("main:app", host=HOST, port=PORT, reload=True)
