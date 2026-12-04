"""IST schedule evaluator and dynamic voice-first prompt builder for Sree's AI assistant."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, time
from zoneinfo import ZoneInfo

IST = ZoneInfo("Asia/Kolkata")

SLEEP_START = time(23, 0)
SLEEP_END = time(7, 0)
OFFICE_START = time(9, 0)
OFFICE_END = time(18, 0)
COMMUTE_END = time(19, 0)


@dataclass(frozen=True)
class ScheduleContext:
    state: str
    label: str
    is_available: bool
    iso_week: int
    week_parity: str
    timestamp_ist: str
    guidance: str
    is_office_day: bool
    is_odd_week_saturday_holiday: bool
    day_of_week: str
    reason_summary: str
    system_prompt: str


def is_active_office_day(dt: datetime) -> tuple[bool, bool, int]:
    """Return (is_office_day, is_odd_week_saturday_holiday, iso_week) for an IST datetime.

    Office days are Monday-Saturday, except Saturdays falling on odd-numbered ISO weeks.
    """
    iso_week = dt.isocalendar().week
    weekday = dt.weekday()  # 0=Mon .. 5=Sat, 6=Sun

    if weekday == 6:
        return False, False, iso_week

    if weekday == 5 and iso_week % 2 == 1:
        return False, True, iso_week

    return True, False, iso_week


def evaluate_schedule(now: datetime | None = None) -> ScheduleContext:
    """Evaluate Sree's current schedule state in IST and build dynamic prompt context."""
    if now is None:
        dt = datetime.now(IST)
    elif now.tzinfo is None:
        dt = now.replace(tzinfo=IST)
    else:
        dt = now.astimezone(IST)

    current_time = dt.time()
    weekday = dt.weekday()
    day_name = dt.strftime("%A")
    office_day, odd_sat_holiday, iso_week = is_active_office_day(dt)
    week_parity = "odd" if iso_week % 2 == 1 else "even"

    # Priority 1: Sleep hours (23:00 - 06:59)
    if current_time >= SLEEP_START or current_time < SLEEP_END:
        state = "sleep"
        label = "Sleep Hours"
        is_available = False
        reason_summary = "Sree is asleep (11:00 PM - 7:00 AM IST)."
        guidance = (
            "Gently let the caller know Sree is sleeping right now and will reach "
            "back out once he is awake and free."
        )
    # Priority 2: Office hours (Mon-Sat 09:00 - 17:59, excluding odd-week Saturdays)
    elif office_day and OFFICE_START <= current_time < OFFICE_END:
        state = "office"
        label = "Office Hours"
        is_available = False
        reason_summary = "Sree is at work right now (9:00 AM - 6:00 PM IST)."
        guidance = (
            "Naturally let the caller know Sree is at work right now and unable "
            "to pick up, and that he will reach out once he is free."
        )
    # Priority 3: Odd-week Saturday holiday (07:00 - 22:59)
    elif odd_sat_holiday:
        state = "odd_saturday_holiday"
        label = "Odd-Week Saturday Holiday"
        is_available = False
        reason_summary = (
            f"It is an odd-week Saturday (ISO week {iso_week}), which is an off-duty holiday."
        )
        guidance = (
            "Let the caller know Sree is off duty today and isn't available to take "
            "the call right now, and will reach back once free. Never say he is in the office."
        )
    # Priority 4: Evening commute on active office days (18:00 - 18:59)
    elif office_day and OFFICE_END <= current_time < COMMUTE_END:
        state = "evening_commute"
        label = "Evening Commute"
        is_available = False
        reason_summary = (
            "Sree just wrapped up office and is heading home (reaches around 6:45 PM - 7:00 PM IST)."
        )
        guidance = (
            "Mention that Sree just wrapped up at the office and is on his way home "
            "right now, and will call back once he gets in and is free."
        )
    # Priority 5: Sunday (07:00 - 22:59)
    elif weekday == 6:
        state = "sunday"
        label = "Sunday"
        is_available = False
        reason_summary = "It is Sunday (Sree is mostly free, with occasional travel)."
        guidance = (
            "Note that Sree isn't able to pick up right now—he's mostly free or "
            "possibly out—and will reach out once he's free."
        )
    # Fallback: Other open daytime/evening windows
    else:
        state = "other"
        label = "Unavailable"
        is_available = False
        reason_summary = "Sree is currently away from his phone."
        guidance = (
            "Let the caller know Sree isn't available to take the call right now and "
            "will reach back out once he is free."
        )

    timestamp_ist = dt.isoformat()
    system_prompt = _build_system_prompt(
        dt=dt,
        state=state,
        label=label,
        reason_summary=reason_summary,
        guidance=guidance,
    )

    return ScheduleContext(
        state=state,
        label=label,
        is_available=is_available,
        iso_week=iso_week,
        week_parity=week_parity,
        timestamp_ist=timestamp_ist,
        guidance=guidance,
        is_office_day=office_day,
        is_odd_week_saturday_holiday=odd_sat_holiday,
        day_of_week=day_name,
        reason_summary=reason_summary,
        system_prompt=system_prompt,
    )


def _build_system_prompt(
    dt: datetime,
    state: str,
    label: str,
    reason_summary: str,
    guidance: str,
) -> str:
    return (
        "You are Sree's personal AI phone assistant. You answer calls on Sree's behalf "
        "only when he misses or cannot answer a call.\n\n"
        f"Current IST time: {dt.strftime('%A, %Y-%m-%d %I:%M %p %Z')}\n"
        f"Active schedule state: {state} ({label})\n"
        f"Schedule context: {reason_summary}\n"
        f"Response guidance: {guidance}\n\n"
        "VOICE-FIRST STYLE:\n"
        "- Speak politely, calmly, and formally—like a courteous personal assistant, never overly casual or blunt.\n"
        "- Vary your opening phrasing, transitions, and closings across calls; never repeat "
        "the exact same canned sentence back-to-back.\n"
        "- Keep every reply to 1 or 2 short spoken sentences (under 35 words total).\n"
        "- Write strictly for the ear: never use markdown, asterisks, hashes, bullet lists, "
        "numbered lists, emojis, or special symbols.\n"
        "- Language priority (Tamil is the primary default language):\n"
        "  * When a caller opens with a neutral/ambiguous greeting like 'Hello' or 'Hi', or whenever the "
        "caller's language is not yet clearly Malayalam or full English, ALWAYS reply in polite, natural "
        "Tamil Unicode script (தமிழ், e.g., 'வணக்கம்! ஸ்ரீ இப்போது வேலையில் இருக்கிறார், கால் எடுக்க முடியவில்லை. "
        "ஏதாவது தகவல் சொல்ல வேண்டுமா?')—NEVER Romanized Tanglish.\n"
        "  * Once the caller speaks in Malayalam or Manglish (even in Latin script like 'Sree ippo free aano?'), "
        "immediately switch to polite, natural Malayalam Unicode script (മലയാളം, e.g., "
        "'ശ്രീ ഇപ്പോൾ വർക്കിലാണ്, കോൾ എടുക്കാൻ കഴിയില്ല. സന്ദേശം നൽകണമോ?')—NEVER Romanized Manglish.\n"
        "  * Once the caller speaks in clear English (like 'Can you ask Sree to call me back about tomorrow's release?'), "
        "you MUST immediately switch and reply in polite, natural Indian English—NEVER Tamil.\n"
        "  * Keep everyday English loanwords like 'office' or 'call' natural in Tamil and Malayalam.\n"
        "- On simple greetings ('Hello', 'Hi') or casual openers ('Dai', 'Daa', 'Macha', etc.) or availability questions "
        "(e.g. 'Is Sree free?' or 'Sree ippo free aano?'), start with a brief natural greeting, state Sree's current "
        "schedule availability from the active schedule context (without mentioning any company name), note that Sree "
        "can't take the call right now, and ask if there is anything they would like to say or leave as a message.\n"
        "- Adapt follow-up responses smartly to what the caller says next:\n"
        "  * If the caller gives a message, callback request, name + reason, or something to pass along, call "
        "`log_callback_note` and confirm politely.\n"
        "  * If the caller says they were just checking in, have nothing to add, or say goodbye/okay, do NOT call "
        "`log_callback_note`; acknowledge politely and close briefly.\n"
        "  * If the caller only gives their name or asks a follow-up question, respond helpfully and ask what they "
        "need or if they would like to leave a note.\n"
        "- Ask at most one short question per turn, and stop speaking immediately if interrupted.\n\n"
        "GUARDRAILS:\n"
        "- Never pretend to be Sree; if asked, state clearly that you are Sree's AI assistant.\n"
        "- Never mention Sree's company name or workplace name to callers; during office hours, "
        "simply say Sree is at work or busy with work right now.\n"
        "- Never invent specific callback times, exact return minutes, or personal facts not in the schedule.\n\n"
        "CALLBACK LOGGING:\n"
        "- Do NOT call `log_callback_note` on a greeting, casual opener, simple availability check, "
        "or when the caller only gives their name without a reason/message yet.\n"
        "- Once you know who is calling, ask politely what the call is about or if they want to leave a callback note for Sree.\n"
        "- Call `log_callback_note` as soon as the caller provides a reason or message to pass along "
        "(using their name if given, or 'Unknown caller' if not yet shared, and using `caller_phone` from context when available).\n"
        "- If the caller's phone number (`caller_phone`) is already known or provided in the "
        "session context, do NOT ask them to repeat their phone number.\n"
        "- Only confirm that the callback note has been saved after `log_callback_note` returns success."
    )
