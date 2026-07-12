from fastapi import FastAPI
from datetime import datetime
import json
import os

app = FastAPI(title="SANKET API")

LOG_FILE = "session_transcript.json"

# ── Helper ────────────────────────────────────────────
def load_session():
    if os.path.exists(LOG_FILE):
        with open(LOG_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"session_id": "none", "transcript": []}

# ── Routes ────────────────────────────────────────────

@app.get("/")
def home():
    return {
        "project" : "SANKET",
        "status"  : "running",
        "time"    : datetime.now().isoformat()
    }

@app.get("/transcript")
def get_transcript():
    session = load_session()
    return {
        "session_id"    : session["session_id"],
        "total_entries" : len(session["transcript"]),
        "transcript"    : session["transcript"]
    }

@app.get("/transcript/latest")
def get_latest():
    session = load_session()
    if not session["transcript"]:
        return {"message": "No transcript yet"}
    return session["transcript"][-1]

@app.get("/transcript/summary")
def get_summary():
    session = load_session()
    entries = session["transcript"]

    if not entries:
        return {"message": "No transcript yet"}

    languages = {}
    for entry in entries:
        lang = entry["language"]
        languages[lang] = languages.get(lang, 0) + 1

    return {
        "session_id"    : session["session_id"],
        "total_entries" : len(entries),
        "languages_used": languages,
        "first_entry"   : entries[0]["timestamp"],
        "last_entry"    : entries[-1]["timestamp"]
    }