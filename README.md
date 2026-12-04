# Sree's Personal Schedule-Aware AI Voice Assistant

A Python **FastAPI** backend for Sree's personal AI phone assistant, powered by **Sarvam AI** (STT, LLM, TTS) and schedule-aware webhook tools.

## Features

- **IST Schedule Evaluator (`app/schedule.py`)**:
  - **Sleep hours**: 11:00 PM – 7:00 AM daily
  - **Office hours**: Monday – Saturday, 9:00 AM – 6:00 PM (excluding Saturdays on odd-numbered ISO weeks, which are holidays)
  - **Evening commute**: 6:00 PM – 7:00 PM on active office days
  - **Sundays**: Mostly free / occasional travel
- **Webhook Endpoints (`app/main.py`)**:
  - `POST /webhook/schedule-context` — Returns the active schedule state and dynamic system prompt context.
  - `POST /webhook/log-callback` (`log_callback_note`) — Saves caller name, reason, phone, notes, and IST timestamp to PostgreSQL (`DATABASE_URL`) or SQLite (`data/callbacks.db`) + JSON (`data/callbacks.json`), and optionally forwards to a Google Sheets webhook.
  - `GET /callbacks` — Lists recent logged callbacks.
  - `POST /voice/turn` — Runs a conversational turn using Sarvam LLM (with `log_callback_note` tool calling) and optional Sarvam TTS.
- **Sarvam AI Client (`app/sarvam_client.py`)**:
  - Async wrappers for Sarvam Speech-to-Text, Chat Completions, and Text-to-Speech.

## Setup

1. **Create and activate a virtual environment**:
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   # macOS/Linux:
   source .venv/bin/activate
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure environment variables**:
   ```bash
   cp .env.example .env
   ```
   Edit `.env` and set `SARVAM_API_KEY` (and optionally `DATABASE_URL`, `WEBHOOK_SECRET`, `GOOGLE_SHEETS_WEBHOOK_URL`).

4. **Run the server**:
   ```bash
   uvicorn app.main:app --reload --port 8000
   ```

5. **Run tests**:
   ```bash
   pytest
   ```
