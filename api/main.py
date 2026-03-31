"""
api/main.py — FastAPI application
==================================
Three endpoints:

  POST /session
      Create a new session.  Returns {"session_id": "<uuid>"}.

  POST /session/{session_id}/message
      Body: {"text": "<user input>"}
      Passes the text through run_pipeline (from main.py) and returns
      the pipeline result — either a clarification question or a grounded
      answer with citations.

      Session state is stored by reference in the in-memory _SESSIONS dict,
      so entity_map and turn_count mutations made by run_pipeline persist
      across calls on the same session.  This is critical for the
      multi-turn clarification loop to work correctly.

  GET /session/{session_id}/history
      Returns the full list of turns recorded for the session.

Sessions: in-memory dict keyed by UUID (ephemeral — lost on server restart).
"""

import sys
import os

# Ensure the project root is on sys.path so `import main` resolves
# regardless of working directory when uvicorn is invoked.
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import uuid
from typing import Any, Dict, List

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

import main as _pipeline  # run_pipeline, new_session

# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Indian Income Tax RAG",
    description="Situation-aware Indian income tax Q&A with grounded citations.",
    version="0.1.0",
)

# CORS — allow the React dev server (port 3000) to call the API (port 8000)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# In-memory session store
# Key  : str (UUID4)
# Value: {"session": dict, "history": list[dict]}
#
# The `session` sub-dict is the mutable pipeline session object (entity_map,
# turn_count, clarification_history, situation_text).  It is passed by
# reference to run_pipeline so all mutations persist across turns.
#
# The `history` list is a separate audit log of request/response pairs that
# GET /session/{id}/history returns.
# ---------------------------------------------------------------------------

_SESSIONS: Dict[str, Dict[str, Any]] = {}


# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------

class MessageRequest(BaseModel):
    text: str


class SessionCreated(BaseModel):
    session_id: str


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.post("/session", response_model=SessionCreated, status_code=200)
def create_session() -> SessionCreated:
    """Create a new empty session and return its ID."""
    session_id = str(uuid.uuid4())
    _SESSIONS[session_id] = {
        "session": _pipeline.new_session(),
        "history": [],
    }
    return SessionCreated(session_id=session_id)


@app.post("/session/{session_id}/message", status_code=200)
def send_message(session_id: str, body: MessageRequest) -> Dict[str, Any]:
    """
    Pass the user's text through run_pipeline and return the result.

    The session dict is passed by reference — run_pipeline mutates it
    in-place (entity_map, turn_count, clarification_history) and the
    next call on the same session will see the updated state.
    """
    if session_id not in _SESSIONS:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")

    store   = _SESSIONS[session_id]
    session = store["session"]           # mutable reference — do NOT copy

    result = _pipeline.run_pipeline(body.text, session)

    # Append to history audit log
    store["history"].append({
        "turn":    session.get("turn_count", 0),
        "input":   body.text,
        "output":  result,
    })

    return result


@app.get("/session/{session_id}/history", status_code=200)
def get_history(session_id: str) -> List[Dict[str, Any]]:
    """Return all turns recorded for the session."""
    if session_id not in _SESSIONS:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")

    return _SESSIONS[session_id]["history"]
