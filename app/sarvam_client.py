"""Async Sarvam AI client for STT, LLM (with tool calling), and TTS."""

from __future__ import annotations

from typing import Any
import httpx

from app.config import settings

DEFAULT_TIMEOUT = httpx.Timeout(connect=10.0, read=20.0, write=10.0, pool=10.0)


class SarvamConfigError(RuntimeError):
    """Raised when Sarvam AI credentials are missing or invalid."""


class SarvamUpstreamError(RuntimeError):
    """Raised when Sarvam AI returns an error response or times out."""


LOG_CALLBACK_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "log_callback_note",
        "description": (
            "Save the caller's name, reason for calling, and optional details "
            "so Sree has context when he calls back."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "caller_name": {
                    "type": "string",
                    "description": "Name of the caller.",
                },
                "reason": {
                    "type": "string",
                    "description": "Brief reason for the call.",
                },
                "caller_phone": {
                    "type": "string",
                    "description": "Optional callback phone number.",
                },
                "notes": {
                    "type": "string",
                    "description": "Any extra context shared by the caller.",
                },
            },
            "required": ["caller_name", "reason"],
        },
    },
}


class SarvamAIClient:
    """Thin async wrapper around Sarvam AI REST APIs with explicit timeouts."""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: httpx.Timeout = DEFAULT_TIMEOUT,
    ) -> None:
        self.api_key = (api_key if api_key is not None else settings.sarvam_api_key).strip()
        self.base_url = (base_url or settings.sarvam_base_url).rstrip("/")
        self.timeout = timeout

    def _headers(self) -> dict[str, str]:
        if not self.api_key:
            raise SarvamConfigError("SARVAM_API_KEY is not configured.")
        return {
            "api-subscription-key": self.api_key,
        }

    async def _post(
        self,
        path: str,
        *,
        headers: dict[str, str],
        json_payload: dict[str, Any] | None = None,
        files: dict[str, Any] | None = None,
        data: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                resp = await client.post(
                    url,
                    headers=headers,
                    json=json_payload,
                    files=files,
                    data=data,
                )
        except httpx.TimeoutException as exc:
            raise SarvamUpstreamError(f"Sarvam AI request timed out: {path}") from exc
        except httpx.HTTPError as exc:
            raise SarvamUpstreamError(f"Sarvam AI network error: {exc}") from exc

        if resp.status_code in (401, 403):
            raise SarvamConfigError("Sarvam AI rejected the API key.")
        if resp.status_code >= 400:
            raise SarvamUpstreamError(
                f"Sarvam AI returned HTTP {resp.status_code}: {resp.text[:200]}"
            )
        return resp.json()

    async def speech_to_text(
        self,
        audio_bytes: bytes,
        filename: str = "audio.wav",
        language_code: str = "unknown",
        model: str | None = None,
    ) -> dict[str, Any]:
        """Transcribe caller audio using Sarvam STT."""
        files = {"file": (filename, audio_bytes, "audio/wav")}
        data = {
            "model": model or settings.sarvam_stt_model,
            "language_code": language_code,
        }
        return await self._post(
            "/speech-to-text",
            headers=self._headers(),
            files=files,
            data=data,
        )

    async def chat_completion(
        self,
        messages: list[dict[str, Any]],
        model: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.4,
    ) -> dict[str, Any]:
        """Generate assistant response using Sarvam LLM."""
        payload: dict[str, Any] = {
            "model": model or settings.sarvam_llm_model,
            "messages": messages,
            "temperature": temperature,
        }
        if tools:
            payload["tools"] = tools

        headers = {
            **self._headers(),
            "Content-Type": "application/json",
        }
        return await self._post(
            "/v1/chat/completions",
            headers=headers,
            json_payload=payload,
        )

    async def text_to_speech(
        self,
        text: str,
        target_language_code: str = "en-IN",
        speaker: str | None = None,
        model: str | None = None,
    ) -> dict[str, Any]:
        """Synthesize assistant speech using Sarvam TTS (returns base64 audio)."""
        payload = {
            "inputs": [text],
            "target_language_code": target_language_code,
            "speaker": speaker or settings.sarvam_tts_speaker,
            "model": model or settings.sarvam_tts_model,
        }
        headers = {
            **self._headers(),
            "Content-Type": "application/json",
        }
        return await self._post(
            "/text-to-speech",
            headers=headers,
            json_payload=payload,
        )
