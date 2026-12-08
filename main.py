"""Entrypoint for the RAG chatbot API.

Run:  python main.py            (or: uvicorn main:app --reload)
"""
import uvicorn

from rag_chatbot.api import app

if __name__ == "__main__":
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
