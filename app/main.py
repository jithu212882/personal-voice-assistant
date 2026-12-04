"""FastAPI application for Sree's schedule-aware AI voice assistant."""

from __future__ import annotations

import json
import re
from dataclasses import asdict
from datetime import datetime
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from app.config import settings
from app.sarvam_client import (
    LOG_CALLBACK_TOOL,
    SarvamAIClient,
    SarvamConfigError,
    SarvamUpstreamError,
)
from app.schedule import evaluate_schedule
from app.storage import CallbackStorage

app = FastAPI(
    title="Sree Personal Voice Assistant API",
    version="1.0.0",
    description="Schedule-aware AI phone assistant backend powered by Sarvam AI.",
)


def get_storage() -> CallbackStorage:
    return CallbackStorage(
        sqlite_path=settings.sqlite_db_path,
        json_path=settings.json_log_path,
        google_sheets_webhook_url=settings.google_sheets_webhook_url,
        database_url=settings.database_url,
    )


def verify_webhook_secret(
    x_webhook_secret: str | None = Header(default=None),
    authorization: str | None = Header(default=None),
) -> None:
    """Validate WEBHOOK_SECRET via X-Webhook-Secret or Authorization: Bearer <secret>."""
    expected = (settings.webhook_secret or "").strip()
    if not expected:
        return

    bearer_token = None
    if authorization and authorization.lower().startswith("bearer "):
        bearer_token = authorization[7:].strip()

    if x_webhook_secret == expected or bearer_token == expected:
        return

    raise HTTPException(status_code=401, detail="Invalid or missing webhook secret.")


def get_sarvam_client() -> SarvamAIClient:
    return SarvamAIClient()


def sanitize_for_tts(text: str) -> str:
    """Strip markdown/symbols and normalize whitespace for natural TTS synthesis."""
    if not text:
        return ""
    cleaned = re.sub(r"[*#`~_]+", "", text)
    cleaned = re.sub(r"^\s*[-•]\s+", "", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if cleaned and cleaned[-1] not in ".!?":
        cleaned += "."
    return cleaned


def detect_tts_language_code(reply_text: str, explicit_code: str | None) -> str:
    """Resolve TTS BCP-47 language code from explicit override or Unicode script detection."""
    if explicit_code and explicit_code.strip().lower() != "auto":
        return explicit_code.strip()
    if any("\u0b80" <= ch <= "\u0bff" for ch in reply_text):
        return "ta-IN"
    if any("\u0d00" <= ch <= "\u0d7f" for ch in reply_text):
        return "ml-IN"
    return "en-IN"


def _parse_timestamp(ts: str | None) -> datetime | None:
    if not ts:
        return None
    try:
        return datetime.fromisoformat(ts)
    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid ISO-8601 timestamp: {ts}",
        ) from exc


class ScheduleContextRequest(BaseModel):
    timestamp: str | None = Field(
        default=None,
        description="Optional ISO-8601 timestamp for testing/overriding current IST time.",
    )


class LogCallbackRequest(BaseModel):
    caller_name: str = Field(default="Unknown", description="Name of the caller.")
    reason: str = Field(..., min_length=1, description="Reason for calling.")
    caller_phone: str | None = Field(default=None, description="Optional callback number.")
    notes: str | None = Field(default=None, description="Optional additional context.")
    timestamp_ist: str | None = Field(default=None, description="Optional IST timestamp override.")


class VoiceTurnRequest(BaseModel):
    user_message: str | None = Field(
        default=None,
        description="Single caller utterance for this turn.",
    )
    caller_text: str | None = Field(
        default=None,
        description="Alias for user_message.",
    )
    messages: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Optional conversation history (list of role/content dicts).",
    )
    caller_phone: str | None = Field(
        default=None,
        description="Optional caller phone number.",
    )
    timestamp: str | None = Field(
        default=None,
        description="Optional ISO-8601 timestamp override for schedule evaluation.",
    )
    synthesize_tts: bool = Field(
        default=False,
        description="Whether to synthesize TTS audio via Sarvam AI.",
    )
    target_language_code: str | None = Field(
        default=None,
        description="Optional BCP-47 language code for TTS (e.g. en-IN, ta-IN, ml-IN, or 'auto').",
    )


@app.get("/")
async def root() -> dict[str, Any]:
    """Root status endpoint with active schedule summary and API links."""
    ctx = evaluate_schedule()
    return {
        "service": "Sree Personal Voice Assistant API",
        "status": "ok",
        "active_schedule": {
            "state": ctx.state,
            "label": ctx.label,
            "timestamp_ist": ctx.timestamp_ist,
            "reason_summary": ctx.reason_summary,
        },
        "endpoints": {
            "docs": "/docs",
            "health": "/health",
            "schedule_context": "/webhook/schedule-context",
            "log_callback": "/webhook/log-callback",
            "voice_turn": "/voice/turn",
        },
    }


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/webhook/schedule-context", dependencies=[Depends(verify_webhook_secret)])
async def schedule_context_webhook(
    payload: ScheduleContextRequest | None = None,
) -> dict[str, Any]:
    """Return active IST schedule state and dynamic system prompt context."""
    dt = _parse_timestamp(payload.timestamp if payload else None)
    ctx = evaluate_schedule(dt)
    return asdict(ctx)


@app.post("/webhook/log-callback", dependencies=[Depends(verify_webhook_secret)])
async def log_callback_webhook(payload: LogCallbackRequest) -> dict[str, Any]:
    """Webhook tool `log_callback_note` to persist caller details."""
    ctx = evaluate_schedule()
    storage = get_storage()
    try:
        saved = await storage.save_callback(
            caller_name=payload.caller_name,
            reason=payload.reason,
            caller_phone=payload.caller_phone,
            notes=payload.notes,
            schedule_state=ctx.state,
            timestamp_ist=payload.timestamp_ist,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return {
        "status": "saved",
        "tool": "log_callback_note",
        "callback": saved,
    }


@app.get("/callbacks")
async def list_callbacks(limit: int = 50) -> dict[str, Any]:
    """List recent callback notes from local SQLite storage."""
    storage = get_storage()
    return {"callbacks": storage.list_callbacks(limit=limit)}


@app.post("/voice/turn")
async def voice_turn(payload: VoiceTurnRequest) -> dict[str, Any]:
    """Run an assistant turn with schedule context, multi-step tool calling, and TTS."""
    dt = _parse_timestamp(payload.timestamp)
    ctx = evaluate_schedule(dt)

    utterance = (payload.user_message or "").strip() or (payload.caller_text or "").strip()
    valid_messages = [
        msg
        for msg in payload.messages
        if isinstance(msg, dict)
        and isinstance(msg.get("role"), str)
        and msg.get("role", "").strip()
        and (msg.get("content") is not None or msg.get("tool_calls"))
    ]
    if not utterance and not valid_messages:
        raise HTTPException(
            status_code=422,
            detail="Provide either user_message/caller_text or a valid messages list.",
        )

    conversation: list[dict[str, Any]] = [
        {"role": "system", "content": ctx.system_prompt},
        *valid_messages,
    ]
    if utterance:
        conversation.append({"role": "user", "content": utterance})

    client = get_sarvam_client()
    try:
        llm_resp = await client.chat_completion(
            messages=conversation,
            tools=[LOG_CALLBACK_TOOL],
        )
    except SarvamConfigError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except SarvamUpstreamError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    assistant_msg = llm_resp["choices"][0]["message"]
    tool_calls = assistant_msg.get("tool_calls") or []
    logged_callback: dict[str, Any] | None = None

    if tool_calls:
        conversation.append(assistant_msg)
        storage = get_storage()

        for call in tool_calls:
            fn = call.get("function", {})
            if fn.get("name") != "log_callback_note":
                continue

            raw_args = fn.get("arguments", "{}")
            try:
                args = json.loads(raw_args) if isinstance(raw_args, str) else (raw_args or {})
                if not isinstance(args, dict):
                    args = {}
            except json.JSONDecodeError:
                args = {}

            caller_name = str(args.get("caller_name") or "Unknown").strip()
            reason = str(args.get("reason") or "Caller requested a callback").strip()
            caller_phone = args.get("caller_phone") or payload.caller_phone
            notes = args.get("notes")

            saved = await storage.save_callback(
                caller_name=caller_name,
                reason=reason,
                caller_phone=caller_phone,
                notes=notes,
                schedule_state=ctx.state,
                timestamp_ist=ctx.timestamp_ist,
            )
            logged_callback = saved

            conversation.append(
                {
                    "role": "tool",
                    "tool_call_id": call.get("id", "call_log_callback_note"),
                    "content": json.dumps(
                        {"status": "saved", "callback_id": saved["id"]}
                    ),
                }
            )

        try:
            followup_resp = await client.chat_completion(
                messages=conversation,
                tools=[LOG_CALLBACK_TOOL],
            )
            assistant_msg = followup_resp["choices"][0]["message"]
        except SarvamConfigError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except SarvamUpstreamError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    reply_text = sanitize_for_tts(assistant_msg.get("content") or "")
    detected_language_code = detect_tts_language_code(
        reply_text, payload.target_language_code
    )
    tts_audio_base64: str | None = None
    if payload.synthesize_tts and reply_text:
        try:
            tts_resp = await client.text_to_speech(
                text=reply_text,
                target_language_code=detected_language_code,
            )
            audios = tts_resp.get("audios") or []
            if audios:
                tts_audio_base64 = audios[0]
        except SarvamConfigError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except SarvamUpstreamError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    return {
        "reply_text": reply_text,
        "schedule_state": ctx.state,
        "detected_language_code": detected_language_code,
        "logged_callback": logged_callback,
        "tts_audio_base64": tts_audio_base64,
    }
