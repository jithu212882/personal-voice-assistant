"""Tests for POST /voice/turn, multi-step tool calling, TTS sanitization, and error handling."""

import json
from fastapi.testclient import TestClient

from app import main
from app.sarvam_client import SarvamConfigError, SarvamUpstreamError
from app.storage import CallbackStorage


def test_voice_turn_direct_reply_and_tts_sanitization(monkeypatch):
    captured_messages = []

    class FakeSarvamClient:
        async def chat_completion(self, messages, tools=None, **kwargs):
            captured_messages.append(messages)
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "**Hi there!**\nSree is in the *office* right now, and he'll call you back once free",
                        }
                    }
                ]
            }

    monkeypatch.setattr(main, "get_sarvam_client", lambda: FakeSarvamClient())

    client = TestClient(main.app)
    resp = client.post(
        "/voice/turn",
        json={
            "user_message": "Hello, is Sree available?",
            "timestamp": "2026-12-04T10:15:00+05:30",
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["schedule_state"] == "office"
    assert data["logged_callback"] is None
    assert "*" not in data["reply_text"]
    assert "\n" not in data["reply_text"]
    assert data["reply_text"].endswith(".")
    assert "office" in captured_messages[0][0]["content"].lower()


def test_voice_turn_casual_opener_does_not_log_callback(monkeypatch):
    class FakeSarvamClient:
        async def chat_completion(self, messages, tools=None, **kwargs):
            system_prompt = messages[0]["content"]
            assert "casual openers" in system_prompt
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "ஸ்ரீ இப்போ வேலையா இருக்கார். நீங்க யார், என்ன விஷயம்னு சொல்ல முடியுமா?",
                        }
                    }
                ]
            }

    monkeypatch.setattr(main, "get_sarvam_client", lambda: FakeSarvamClient())

    client = TestClient(main.app)
    resp = client.post(
        "/voice/turn",
        json={
            "user_message": "Dai, Sree free-aa?",
            "timestamp": "2026-12-04T10:15:00+05:30",
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["schedule_state"] == "office"
    assert data["logged_callback"] is None
    assert data["detected_language_code"] == "ta-IN"


def test_voice_turn_clear_english_switches_to_en_in(monkeypatch):
    tts_calls = []

    class FakeSarvamClient:
        async def chat_completion(self, messages, tools=None, **kwargs):
            system_prompt = messages[0]["content"]
            assert "you MUST immediately switch and reply in polite, natural Indian English" in system_prompt
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "Sree is at work right now, and I'd be happy to pass that along. May I have your name?",
                        }
                    }
                ]
            }

        async def text_to_speech(self, text, target_language_code="en-IN", **kwargs):
            tts_calls.append((text, target_language_code))
            return {"audios": ["base64_english_audio"]}

    monkeypatch.setattr(main, "get_sarvam_client", lambda: FakeSarvamClient())

    client = TestClient(main.app)
    resp = client.post(
        "/voice/turn",
        json={
            "user_message": "Can you ask Sree to call me back about tomorrow's release?",
            "timestamp": "2026-12-04T10:15:00+05:30",
            "synthesize_tts": True,
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["detected_language_code"] == "en-IN"
    assert data["tts_audio_base64"] == "base64_english_audio"
    assert tts_calls[0][1] == "en-IN"


def test_voice_turn_plain_hello_greeting_includes_schedule_and_does_not_log(monkeypatch):
    class FakeSarvamClient:
        async def chat_completion(self, messages, tools=None, **kwargs):
            system_prompt = messages[0]["content"]
            assert "Tamil is the primary default language" in system_prompt
            assert "office" in system_prompt.lower()
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "வணக்கம்! ஸ்ரீ இப்போது வேலையில் இருக்கிறார், கால் எடுக்க முடியவில்லை. ஏதாவது தகவல் சொல்ல வேண்டுமா?",
                        }
                    }
                ]
            }

    monkeypatch.setattr(main, "get_sarvam_client", lambda: FakeSarvamClient())

    client = TestClient(main.app)
    resp = client.post(
        "/voice/turn",
        json={
            "user_message": "Hello",
            "timestamp": "2026-12-04T10:15:00+05:30",
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["schedule_state"] == "office"
    assert data["logged_callback"] is None
    assert data["detected_language_code"] == "ta-IN"


def test_voice_turn_tool_call_round_trip(tmp_path, monkeypatch):
    db_file = tmp_path / "callbacks.db"
    json_file = tmp_path / "callbacks.json"

    monkeypatch.setattr(
        main,
        "get_storage",
        lambda: CallbackStorage(
            sqlite_path=str(db_file),
            json_path=str(json_file),
            google_sheets_webhook_url="",
        ),
    )

    call_count = 0

    class FakeSarvamClient:
        async def chat_completion(self, messages, tools=None, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return {
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "call_123",
                                        "type": "function",
                                        "function": {
                                            "name": "log_callback_note",
                                            "arguments": json.dumps(
                                                {
                                                    "caller_name": "  Karthik  ",
                                                    "reason": "  Server deployment update  ",
                                                }
                                            ),
                                        },
                                    }
                                ],
                            }
                        }
                    ]
                }
            assert messages[-1]["role"] == "tool"
            tool_payload = json.loads(messages[-1]["content"])
            assert tool_payload["status"] == "saved"
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "Got it Karthik, I've noted that down and Sree will call you back once he's free.",
                        }
                    }
                ]
            }

    monkeypatch.setattr(main, "get_sarvam_client", lambda: FakeSarvamClient())

    client = TestClient(main.app)
    resp = client.post(
        "/voice/turn",
        json={
            "user_message": "This is Karthik calling about the server deployment update.",
            "caller_phone": "+919876500000",
            "timestamp": "2026-12-04T10:15:00+05:30",
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert call_count == 2
    assert data["schedule_state"] == "office"
    assert data["logged_callback"] is not None
    assert data["logged_callback"]["caller_name"] == "Karthik"
    assert data["logged_callback"]["reason"] == "Server deployment update"
    assert data["logged_callback"]["caller_phone"] == "+919876500000"
    assert data["logged_callback"]["schedule_state"] == "office"
    assert "Karthik" in data["reply_text"]


def test_voice_turn_missing_api_key_returns_503(monkeypatch):
    class MissingKeyClient:
        async def chat_completion(self, messages, tools=None, **kwargs):
            raise SarvamConfigError("SARVAM_API_KEY is not configured.")

    monkeypatch.setattr(main, "get_sarvam_client", lambda: MissingKeyClient())

    client = TestClient(main.app)
    resp = client.post(
        "/voice/turn",
        json={"user_message": "Hi"},
    )
    assert resp.status_code == 503
    assert "SARVAM_API_KEY" in resp.json()["detail"]


def test_voice_turn_upstream_timeout_returns_502(monkeypatch):
    class TimeoutClient:
        async def chat_completion(self, messages, tools=None, **kwargs):
            raise SarvamUpstreamError("Sarvam AI request timed out: /v1/chat/completions")

    monkeypatch.setattr(main, "get_sarvam_client", lambda: TimeoutClient())

    client = TestClient(main.app)
    resp = client.post(
        "/voice/turn",
        json={"user_message": "Hi"},
    )
    assert resp.status_code == 502
    assert "timed out" in resp.json()["detail"]


def test_voice_turn_accepts_caller_text_and_filters_placeholder_messages(monkeypatch):
    captured_messages = []

    class FakeSarvamClient:
        async def chat_completion(self, messages, tools=None, **kwargs):
            captured_messages.append(messages)
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "Sree is in the office right now and will reach back out once free.",
                        }
                    }
                ]
            }

    monkeypatch.setattr(main, "get_sarvam_client", lambda: FakeSarvamClient())

    client = TestClient(main.app)
    resp = client.post(
        "/voice/turn",
        json={
            "caller_text": "Is Sree around?",
            "messages": [{"additionalProp1": {}}],
            "timestamp": "2026-12-04T10:15:00+05:30",
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["schedule_state"] == "office"
    assert len(captured_messages[0]) == 2
    assert captured_messages[0][1] == {"role": "user", "content": "Is Sree around?"}


def test_voice_turn_auto_detects_tamil_tts_language(monkeypatch):
    tts_calls = []

    class FakeSarvamClient:
        async def chat_completion(self, messages, tools=None, **kwargs):
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "ஸ்ரீ இப்போ ஆபீஸ்ல இருக்கார், ஃப்ரீ ஆனதும் கால் பண்ணுவார்.",
                        }
                    }
                ]
            }

        async def text_to_speech(self, text, target_language_code="en-IN", **kwargs):
            tts_calls.append((text, target_language_code))
            return {"audios": ["base64_tamil_audio"]}

    monkeypatch.setattr(main, "get_sarvam_client", lambda: FakeSarvamClient())

    client = TestClient(main.app)
    resp = client.post(
        "/voice/turn",
        json={
            "user_message": "Sree irukkara?",
            "synthesize_tts": True,
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["detected_language_code"] == "ta-IN"
    assert data["tts_audio_base64"] == "base64_tamil_audio"
    assert tts_calls[0][1] == "ta-IN"


def test_voice_turn_auto_detects_malayalam_tts_language(monkeypatch):
    tts_calls = []

    class FakeSarvamClient:
        async def chat_completion(self, messages, tools=None, **kwargs):
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "ശ്രീ ഇപ്പോൾ ഓഫീസിലാണ്, ഫ്രീ ആകുമ്പോൾ തിരിച്ചു വിളിക്കും.",
                        }
                    }
                ]
            }

        async def text_to_speech(self, text, target_language_code="en-IN", **kwargs):
            tts_calls.append((text, target_language_code))
            return {"audios": ["base64_malayalam_audio"]}

    monkeypatch.setattr(main, "get_sarvam_client", lambda: FakeSarvamClient())

    client = TestClient(main.app)
    resp = client.post(
        "/voice/turn",
        json={
            "user_message": "Sree undo?",
            "target_language_code": "auto",
            "synthesize_tts": True,
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["detected_language_code"] == "ml-IN"
    assert data["tts_audio_base64"] == "base64_malayalam_audio"
    assert tts_calls[0][1] == "ml-IN"


def test_voice_turn_simple_availability_check_does_not_log_callback(monkeypatch):
    class FakeSarvamClient:
        async def chat_completion(self, messages, tools=None, **kwargs):
            system_prompt = messages[0]["content"]
            assert "Do NOT call `log_callback_note` on a greeting, casual opener, simple availability check" in system_prompt
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "Sree is at work right now and unable to take calls. Would you like to leave a message for him?",
                        }
                    }
                ]
            }

    monkeypatch.setattr(main, "get_sarvam_client", lambda: FakeSarvamClient())

    client = TestClient(main.app)
    resp = client.post(
        "/voice/turn",
        json={
            "user_message": "Sree ippo free aano?",
            "timestamp": "2026-12-04T10:15:00+05:30",
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["schedule_state"] == "office"
    assert data["logged_callback"] is None
