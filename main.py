"""
Shabbat Voice Server - V20 (task counters, idempotent playback events, guarded status transitions)
Hebcal -> Hebrew announcement -> Gemini 2.5 Flash Preview TTS.

The API key must be stored in Render Environment as GEMINI_API_KEY.
Do not put the key in this file or commit it to GitHub.
"""

import asyncio
import hashlib
import hmac
import html as html_lib
import io
import json
import math
import os
import re
import secrets
import time
import wave
from urllib.parse import urlencode, quote
from datetime import date, datetime, timedelta, timezone
from typing import Optional
from uuid import UUID

from pydantic import BaseModel, Field
from psycopg.types.json import Jsonb
from zoneinfo import ZoneInfo

import httpx
import psycopg
from fastapi import Depends, FastAPI, Header, HTTPException, Query
from fastapi.responses import HTMLResponse, RedirectResponse, Response

app = FastAPI(
    title="Shabbat Voice Server",
    description=(
        "Shabbat information, Petah Tikva weather forecasts, Magen Avraham 72-minute zmanim, "
        "read-only Google Calendar event readings, weekly Parasha summaries, Hebrew announcements, Gemini TTS audio, "
        "and V20 database-backed Calendar request management. "
        "Weather forecasts are supplied by WeatherAPI.com; zmanim and candle-lighting times by Hebcal; Parasha texts by Sefaria."
    ),
    version="20.0.0",
)

HEBCAL_URL = "https://www.hebcal.com/shabbat"
WEATHERAPI_URL = "https://api.weatherapi.com/v1/forecast.json"
HEBCAL_ZMANIM_URL = "https://www.hebcal.com/zmanim"
GEMINI_MODEL = "gemini-2.5-flash-preview-tts"
GEMINI_URL = (
    "https://generativelanguage.googleapis.com/v1beta/"
    f"models/{GEMINI_MODEL}:generateContent"
)

LOCATION = {
    "name": "Petah Tikva",
    "latitude": 32.0871,
    "longitude": 34.8875,
    "timezone": "Asia/Jerusalem",
}

GEMINI_VOICE = os.getenv("GEMINI_TTS_VOICE", "Kore")
# Text-generation model used only to summarize the weekly Parasha.
# It uses the existing GEMINI_API_KEY; no additional API key is required.
GEMINI_TEXT_MODEL = os.getenv("GEMINI_TEXT_MODEL", "gemini-3.5-flash-lite")
GEMINI_TEXT_URL = (
    "https://generativelanguage.googleapis.com/v1beta/"
    f"models/{GEMINI_TEXT_MODEL}:generateContent"
)

# Dedicated model for understanding V20 Calendar requests.
# This is intentionally separate from Parasha text generation and TTS.
GEMINI_REQUEST_MODEL = os.getenv("GEMINI_REQUEST_MODEL", "gemini-3.8-flash")
GEMINI_REQUEST_URL = (
    "https://generativelanguage.googleapis.com/v1beta/"
    f"models/{GEMINI_REQUEST_MODEL}:generateContent"
)
SEFARIA_CALENDAR_URL = "https://www.sefaria.org/api/calendars"
SEFARIA_TEXTS_V3_URL = "https://www.sefaria.org/api/v3/texts"
PARASHA_MAX_CHARS = 4000
PARASHA_MAX_WORDS = 300
SAMPLE_RATE = 24000
CHANNELS = 1
SAMPLE_WIDTH_BYTES = 2  # signed 16-bit PCM


async def fetch_shabbat_data(dt: Optional[date] = None) -> dict:
    """Fetch Shabbat events from Hebcal and normalize relevant categories."""
    params = {
        "cfg": "json",
        "latitude": LOCATION["latitude"],
        "longitude": LOCATION["longitude"],
        "tzid": LOCATION["timezone"],
        "i": "on",
        "b": 20,
        "M": "on",
        "leyning": "off",
        "lg": "he",
    }
    if dt is not None:
        params["dt"] = dt.isoformat()

    try:
        async with httpx.AsyncClient(timeout=25.0) as client:
            response = await client.get(HEBCAL_URL, params=params)
            response.raise_for_status()
            data = response.json()
    except httpx.TimeoutException as exc:
        raise HTTPException(status_code=504, detail="Hebcal timed out.") from exc
    except httpx.HTTPStatusError as exc:
        try:
            detail = exc.response.json()
        except ValueError:
            detail = exc.response.text[:500]
        raise HTTPException(status_code=502, detail=detail) from exc
    except (httpx.HTTPError, ValueError) as exc:
        raise HTTPException(status_code=502, detail=f"Hebcal request failed: {exc}") from exc

    wanted = {"parashat": [], "candles": [], "havdalah": []}
    for item in data.get("items", []):
        category = item.get("category")
        if category in wanted:
            wanted[category].append({
                "title": item.get("title"),
                "date": item.get("date"),
                "hebrew": item.get("hebrew"),
                "memo": item.get("memo"),
            })

    return {
        "status": "ok",
        "source": "Hebcal.com (CC BY 4.0)",
        "location": LOCATION,
        "range": data.get("range"),
        "parashat": wanted["parashat"],
        "candle_lighting": wanted["candles"],
        "havdalah": wanted["havdalah"],
        "hebcal_title": data.get("title"),
    }


def event_time_hhmm(event: dict) -> Optional[str]:
    """Extract local HH:MM from an ISO-8601 Hebcal event."""
    value = event.get("date")
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).strftime("%H:%M")
    except (TypeError, ValueError):
        return None


async def build_announcement(dt: Optional[date] = None) -> dict:
    """Build the Hebrew announcement from current Hebcal data."""
    shabbat = await fetch_shabbat_data(dt)

    parasha = shabbat["parashat"][0].get("title") if shabbat["parashat"] else None
    candle_time = (
        event_time_hhmm(shabbat["candle_lighting"][0])
        if shabbat["candle_lighting"] else None
    )
    havdalah_time = (
        event_time_hhmm(shabbat["havdalah"][0])
        if shabbat["havdalah"] else None
    )

    parts = ["שלום וברוכים הבאים."]
    if parasha:
        parts.append(f"פרשת השבוע היא {parasha}.")
    else:
        parts.append("לא נמצא שם פרשת השבוע עבור השבת הקרובה.")

    if candle_time:
        parts.append(f"הדלקת נרות ביום שישי בשעה {candle_time}.")
    else:
        parts.append("לא נמצא זמן הדלקת נרות.")

    if havdalah_time:
        parts.append(f"צאת השבת והבדלה ביום שבת בשעה {havdalah_time}.")
    else:
        parts.append("לא נמצא זמן הבדלה.")

    parts.append("שבת שלום ומבורך.")

    return {
        "status": "ok",
        "language": "he",
        "location": shabbat["location"]["name"],
        "parashat": parasha,
        "candle_lighting_time": candle_time,
        "havdalah_time": havdalah_time,
        "text": " ".join(parts),
        "source": shabbat["source"],
        "details": shabbat,
    }


async def generate_gemini_pcm(text: str, timeout_seconds: float = 180.0) -> bytes:
    """
    Generate Hebrew speech with Gemini 2.5 Flash Preview TTS.
    The response is expected to contain raw 24kHz mono signed 16-bit PCM.
    """
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise HTTPException(
            status_code=503,
            detail="GEMINI_API_KEY is not configured in Render Environment.",
        )

    # 2.5 Preview TTS uses generateContent with AUDIO response modality.
    # Style instructions are included as prompt text (not 3.8 speech_metadata).
    prompt_text = (
        "Read the following Hebrew text aloud in clear, natural Israeli Hebrew. "
        "Use a warm, calm, respectful voice suitable for a Shabbat announcement. "
        "Speak at a moderate pace, pronounce Hebrew words clearly, and pause "
        "naturally between sentences. Read the text exactly; do not translate "
        "it, summarize it, or add words.\n\n"
        f"{text}"
    )

    request_body = {
        "contents": [
            {
                "role": "user",
                "parts": [{"text": prompt_text}],
            }
        ],
        "generationConfig": {
            "responseModalities": ["AUDIO"],
            "speechConfig": {
                "voiceConfig": {
                    "prebuiltVoiceConfig": {
                        "voiceName": GEMINI_VOICE,
                    }
                }
            },
        },
    }

    headers = {
        "x-goog-api-key": api_key,
        "Content-Type": "application/json",
        "Accept": "application/json",
    }

    try:
        async with httpx.AsyncClient(timeout=timeout_seconds) as client:
            response = await client.post(
                GEMINI_URL,
                headers=headers,
                json=request_body,
            )
            if response.is_error:
                try:
                    error_data = response.json()
                except ValueError:
                    error_data = response.text[:1000]
                raise HTTPException(
                    status_code=502,
                    detail={
                        "error": "Gemini 2.5 Flash Preview TTS request failed.",
                        "http_status": response.status_code,
                        "gemini_response": error_data,
                    },
                )
            payload = response.json()
    except httpx.TimeoutException as exc:
        raise HTTPException(status_code=504, detail="Gemini TTS timed out.") from exc
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=502, detail=f"Gemini connection failed: {exc}") from exc
    except ValueError as exc:
        raise HTTPException(status_code=502, detail="Gemini returned invalid JSON.") from exc

    try:
        candidates = payload.get("candidates", [])
        parts = candidates[0]["content"]["parts"]
        audio_part = next(
            part for part in parts
            if part.get("inlineData", {}).get("data")
            or part.get("inline_data", {}).get("data")
        )
        inline = audio_part.get("inlineData") or audio_part.get("inline_data")
        import base64
        pcm = base64.b64decode(inline["data"], validate=True)
        mime_type = inline.get("mimeType") or inline.get("mime_type") or ""
    except (IndexError, KeyError, StopIteration, TypeError, ValueError) as exc:
        raise HTTPException(
            status_code=502,
            detail={
                "error": "Gemini response did not contain an audio data part.",
                "response_keys": list(payload.keys()),
            },
        ) from exc

    if len(pcm) < 2:
        raise HTTPException(status_code=502, detail="Gemini returned an empty or very short audio payload.")

    # The previous working user test returned audio/L16;codec=pcm;rate=24000.
    # Keep this metadata in the response for diagnostics.
    if "24000" not in mime_type and mime_type:
        raise HTTPException(
            status_code=502,
            detail=f"Unexpected Gemini audio format: {mime_type}",
        )
    if len(pcm) % 2:
        raise HTTPException(
            status_code=502,
            detail="PCM byte count is not aligned to 16-bit samples.",
        )

    return pcm



def convert_pcm_24k_s16_to_16k_u8(pcm_24k_s16le: bytes) -> bytes:
    """
    Convert raw 24kHz mono signed 16-bit little-endian PCM to
    16kHz mono unsigned 8-bit PCM, matching the proven ESP32 DAC test format.

    Uses a windowed-sinc low-pass resampler before rate conversion to reduce
    aliasing. Output is headerless raw PCM (one unsigned byte per sample).
    """
    if len(pcm_24k_s16le) < 4:
        raise HTTPException(status_code=502, detail="Gemini PCM payload is too short.")
    if len(pcm_24k_s16le) % 2:
        raise HTTPException(
            status_code=502,
            detail="Gemini PCM payload is not aligned to 16-bit samples.",
        )

    # Gemini's successful 2.5 TTS response used 24kHz, mono, 16-bit PCM.
    sample_count = len(pcm_24k_s16le) // 2
    samples = [
        int.from_bytes(pcm_24k_s16le[i:i + 2], byteorder="little", signed=True)
        for i in range(0, len(pcm_24k_s16le), 2)
    ]

    input_rate = 24000.0
    output_rate = 16000.0
    ratio = input_rate / output_rate  # 1.5 input samples per output sample

    # Low-pass cutoff is slightly below the 8kHz Nyquist limit of 16kHz audio.
    cutoff_cycles_per_input_sample = 0.30  # 7.2kHz at 24kHz input
    radius = 16

    output_count = int(round(sample_count / ratio))
    output = bytearray(output_count)

    for out_index in range(output_count):
        center = out_index * ratio
        first = max(0, int(math.floor(center)) - radius + 1)
        last = min(sample_count - 1, int(math.floor(center)) + radius)

        weighted_sum = 0.0
        weight_total = 0.0

        for input_index in range(first, last + 1):
            distance = input_index - center
            abs_distance = abs(distance)
            if abs_distance >= radius:
                continue

            # Ideal low-pass impulse response.
            argument = 2.0 * cutoff_cycles_per_input_sample * distance
            if abs(argument) < 1e-12:
                sinc = 1.0
            else:
                sinc = math.sin(math.pi * argument) / (math.pi * argument)

            ideal = 2.0 * cutoff_cycles_per_input_sample * sinc

            # Raised-cosine (Hann) window.
            window = 0.5 * (1.0 + math.cos(math.pi * distance / radius))
            weight = ideal * window

            weighted_sum += samples[input_index] * weight
            weight_total += weight

        filtered = weighted_sum / weight_total if abs(weight_total) > 1e-12 else 0.0

        # Map signed 16-bit [-32768, 32767] to unsigned 8-bit [0, 255].
        value = int(round(filtered / 256.0 + 128.0))
        if value < 0:
            value = 0
        elif value > 255:
            value = 255
        output[out_index] = value

    return bytes(output)



# ---------------------------
# WEATHER FORECAST (WEATHERAPI.COM)
# ---------------------------

HEBREW_WEEKDAYS = [
    "יום שני", "יום שלישי", "יום רביעי", "יום חמישי",
    "יום שישי", "יום שבת", "יום ראשון",
]
HEBREW_MONTHS = [
    "בינואר", "בפברואר", "במרץ", "באפריל", "במאי", "ביוני",
    "ביולי", "באוגוסט", "בספטמבר", "באוקטובר", "בנובמבר", "בדצמבר",
]

# WeatherAPI does not currently list Hebrew among its supported lang codes.
# Translate the stable numeric condition codes locally instead.
WEATHERAPI_HEBREW = {
    1000: "בהיר",
    1003: "מעונן חלקית",
    1006: "מעונן",
    1009: "מעונן מאוד",
    1012: "אובך",
    1015: "אובך אבק",
    1018: "אבק נושב",
    1021: "סופת אבק",
    1024: "סופת חול",
    1027: "סופת חול חזקה",
    1030: "ערפיח קל",
    1033: "עשן",
    1036: "אובך ועשן",
    1039: "ערפיח",
    1042: "ערפיח כבד",
    1045: "אבק סהרה",
    1048: "אבק באוויר",
    1063: "ייתכן גשם מקומי",
    1066: "ייתכן שלג מקומי",
    1069: "ייתכן גשם מעורב בשלג",
    1072: "ייתכן טפטוף קופא",
    1087: "ייתכנו סופות רעמים",
    1114: "שלג נושב",
    1117: "סופת שלגים",
    1135: "ערפל",
    1147: "ערפל קופא",
    1150: "טפטוף מקומי קל",
    1153: "טפטוף קל",
    1168: "טפטוף קופא",
    1171: "טפטוף קופא חזק",
    1180: "גשם מקומי קל",
    1183: "גשם קל",
    1186: "גשם מתון לפרקים",
    1189: "גשם מתון",
    1192: "גשם חזק לפרקים",
    1195: "גשם חזק",
    1198: "גשם קופא קל",
    1201: "גשם קופא מתון עד חזק",
    1204: "גשם מעורב בשלג קל",
    1207: "גשם מעורב בשלג מתון עד חזק",
    1210: "שלג מקומי קל",
    1213: "שלג קל",
    1216: "שלג מקומי מתון",
    1219: "שלג מתון",
    1222: "שלג מקומי כבד",
    1225: "שלג כבד",
    1237: "ברד קטן",
    1240: "ממטרי גשם קלים",
    1243: "ממטרי גשם מתונים עד חזקים",
    1246: "ממטרי גשם עזים",
    1249: "ממטרי גשם מעורבים בשלג קלים",
    1252: "ממטרי גשם מעורבים בשלג מתונים עד חזקים",
    1255: "ממטרי שלג קלים",
    1258: "ממטרי שלג מתונים עד חזקים",
    1261: "ממטרי ברד קלים",
    1264: "ממטרי ברד מתונים עד חזקים",
    1273: "גשם מקומי קל עם רעמים",
    1276: "גשם מתון עד חזק עם רעמים",
    1279: "שלג מקומי קל עם רעמים",
    1282: "שלג מתון עד כבד עם רעמים",
}


def hebrew_date_phrase(value: date) -> str:
    weekday = HEBREW_WEEKDAYS[value.weekday()]
    month = HEBREW_MONTHS[value.month - 1]
    return f"{weekday}, {value.day} {month}"


# Cache the next three days for six hours. All four weather endpoints reuse it,
# preventing repeated API calls from Swagger and audio generation.
WEATHER_CACHE_TTL_SECONDS = 6 * 60 * 60
_weather_cache: Optional[dict] = None
_weather_cache_at: Optional[datetime] = None
_weather_cache_lock = asyncio.Lock()


def _weatherapi_error_payload(response: httpx.Response) -> dict:
    """Extract a safe provider error without ever echoing the API key or URL."""
    try:
        payload = response.json()
        err = payload.get("error") if isinstance(payload, dict) else None
        if isinstance(err, dict):
            return {
                "code": err.get("code"),
                "message": err.get("message", "Weather provider error"),
            }
    except ValueError:
        pass
    return {"message": f"WeatherAPI returned HTTP {response.status_code}."}


async def fetch_weather_forecast() -> dict:
    """Fetch tomorrow and the following two days from WeatherAPI with a 6-hour cache."""
    global _weather_cache, _weather_cache_at

    now = datetime.now(ZoneInfo(LOCATION["timezone"]))
    today = now.date()
    tomorrow = today + timedelta(days=1)
    expected_first_day = tomorrow.isoformat()

    async with _weather_cache_lock:
        cache_matches_current_days = bool(
            _weather_cache
            and _weather_cache.get("forecast")
            and _weather_cache["forecast"][0].get("date") == expected_first_day
            and len(_weather_cache["forecast"]) == 3
        )

        if cache_matches_current_days and _weather_cache_at is not None:
            cache_age = (now - _weather_cache_at).total_seconds()
            if cache_age < WEATHER_CACHE_TTL_SECONDS:
                return {
                    **_weather_cache,
                    "cache": {
                        "status": "fresh",
                        "age_minutes": round(cache_age / 60, 1),
                        "ttl_hours": WEATHER_CACHE_TTL_SECONDS / 3600,
                    },
                }

        api_key = os.getenv("WEATHERAPI_KEY", "").strip()
        if not api_key:
            if cache_matches_current_days:
                return {
                    **_weather_cache,
                    "cache": {"status": "stale_fallback", "reason": "WEATHERAPI_KEY is not configured"},
                }
            raise HTTPException(
                status_code=503,
                detail="WEATHERAPI_KEY is missing in Render Environment.",
            )

        # WeatherAPI's `dt` parameter restricts the returned forecast to a
        # particular date; it is NOT a start-date offset for a multi-day range.
        # Fetch four calendar days (today + the next three), then select the
        # three dates beginning tomorrow. This requires a plan that supports
        # at least four forecast days (the user's current Business trial does).
        params = {
            "key": api_key,
            "q": f"{LOCATION['latitude']},{LOCATION['longitude']}",
            "days": 4,
            "aqi": "no",
            "alerts": "no",
        }

        try:
            async with httpx.AsyncClient(timeout=20.0) as client:
                response = await client.get(WEATHERAPI_URL, params=params)

            if response.is_error:
                provider_error = _weatherapi_error_payload(response)
                provider_code = provider_error.get("code")

                if cache_matches_current_days:
                    return {
                        **_weather_cache,
                        "cache": {
                            "status": "stale_fallback",
                            "reason": "WeatherAPI request failed; returning last successful forecast",
                            "upstream_status": response.status_code,
                            "provider_error_code": provider_code,
                        },
                    }

                if provider_code == 2007:
                    status_code = 503
                    hint = "WeatherAPI monthly call allowance has been reached."
                elif provider_code in (2006, 2008):
                    status_code = 503
                    hint = "Check the WEATHERAPI_KEY in Render Environment."
                elif provider_code == 2009:
                    status_code = 503
                    hint = "The selected WeatherAPI plan does not include this forecast request."
                else:
                    status_code = 502
                    hint = "Check the WeatherAPI request and account status."

                raise HTTPException(
                    status_code=status_code,
                    detail={
                        "source": "WeatherAPI.com",
                        "upstream_status": response.status_code,
                        "provider_error": provider_error,
                        "hint": hint,
                    },
                )

            payload = response.json()

        except httpx.TimeoutException as exc:
            if cache_matches_current_days:
                return {
                    **_weather_cache,
                    "cache": {"status": "stale_fallback", "reason": "WeatherAPI timeout"},
                }
            raise HTTPException(status_code=504, detail="WeatherAPI request timed out.") from exc
        except httpx.HTTPError as exc:
            if cache_matches_current_days:
                return {
                    **_weather_cache,
                    "cache": {"status": "stale_fallback", "reason": "WeatherAPI connection error"},
                }
            raise HTTPException(status_code=502, detail="Could not connect to WeatherAPI.") from exc
        except ValueError as exc:
            if cache_matches_current_days:
                return {
                    **_weather_cache,
                    "cache": {"status": "stale_fallback", "reason": "Invalid JSON from WeatherAPI"},
                }
            raise HTTPException(status_code=502, detail="WeatherAPI returned invalid JSON.") from exc

        forecast_root = payload.get("forecast") or {}
        forecast_items = forecast_root.get("forecastday") or []

        # WeatherAPI's forecast list starts with today. We asked for four
        # calendar days so that after excluding today we have tomorrow + 2 days.
        items_by_date = {
            item.get("date"): item
            for item in forecast_items
            if isinstance(item, dict) and item.get("date")
        }
        required_dates = [tomorrow + timedelta(days=offset) for offset in range(3)]
        missing_dates = [day.isoformat() for day in required_dates if day.isoformat() not in items_by_date]
        if missing_dates:
            if cache_matches_current_days:
                return {
                    **_weather_cache,
                    "cache": {
                        "status": "stale_fallback",
                        "reason": "WeatherAPI response did not contain all three requested future dates",
                        "missing_dates": missing_dates,
                    },
                }
            raise HTTPException(
                status_code=502,
                detail={
                    "source": "WeatherAPI.com",
                    "message": "The forecast response does not include all three days starting tomorrow.",
                    "missing_dates": missing_dates,
                    "requested_days": [day.isoformat() for day in required_dates],
                    "note": "The service needs a plan that provides at least four calendar forecast days (today plus the next three).",
                },
            )

        forecast_days = []
        for requested_date in required_dates:
            item = items_by_date[requested_date.isoformat()]
            try:
                forecast_date = date.fromisoformat(item["date"])
                day_data = item["day"]
                minimum = int(round(float(day_data["mintemp_c"])))
                maximum = int(round(float(day_data["maxtemp_c"])))
                condition = day_data.get("condition") or {}
                condition_code = int(condition.get("code", -1))
                rain_probability = day_data.get("daily_chance_of_rain")
                rain_probability = int(rain_probability) if rain_probability is not None else None
            except (KeyError, TypeError, ValueError) as exc:
                raise HTTPException(status_code=502, detail="WeatherAPI returned incomplete forecast fields.") from exc

            forecast_days.append({
                "date": forecast_date.isoformat(),
                "date_hebrew": hebrew_date_phrase(forecast_date),
                "temperature_min_c": minimum,
                "temperature_max_c": maximum,
                "weather_condition_code": condition_code,
                "description_he": WEATHERAPI_HEBREW.get(condition_code, "תנאי מזג אוויר משתנים"),
                "description_original": condition.get("text"),
                "precipitation_probability_max_percent": rain_probability,
            })

        _weather_cache = {
            "status": "ok",
            "location": LOCATION["name"],
            "timezone": LOCATION["timezone"],
            "forecast": forecast_days,
            "source": "WeatherAPI.com",
            "attribution": "Weather forecast data provided by WeatherAPI.com",
        }
        _weather_cache_at = now

        return {
            **_weather_cache,
            "cache": {
                "status": "updated",
                "age_minutes": 0,
                "ttl_hours": WEATHER_CACHE_TTL_SECONDS / 3600,
            },
        }


async def build_weather_message() -> dict:
    forecast = await fetch_weather_forecast()
    parts = ["תחזית מזג האוויר בפתח תקווה לשלושת הימים הבאים."]

    for day in forecast["forecast"]:
        parts.append(
            f"{day['date_hebrew']}: {day['description_he']}. "
            f"הטמפרטורה המינימלית תהיה {day['temperature_min_c']} מעלות, "
            f"והמקסימלית {day['temperature_max_c']} מעלות."
        )
        rain_probability = day.get("precipitation_probability_max_percent")
        if rain_probability is not None and rain_probability >= 20:
            parts.append(f"סיכוי לגשם עד {rain_probability} אחוזים.")

    parts.append("נתוני התחזית באדיבות WeatherAPI.com.")
    parts.append("זוהי תחזית שעשויה להתעדכן. יום נעים!")
    return {
        "status": "ok",
        "language": "he",
        "location": LOCATION["name"],
        "text": " ".join(parts),
        "forecast": forecast["forecast"],
        "source": forecast["source"],
    }


def pcm_to_wav(pcm: bytes) -> bytes:
    """Wrap raw mono 24kHz signed 16-bit PCM in a standard WAV container."""
    output = io.BytesIO()
    with wave.open(output, "wb") as wav:
        wav.setnchannels(CHANNELS)
        wav.setsampwidth(SAMPLE_WIDTH_BYTES)
        wav.setframerate(SAMPLE_RATE)
        wav.writeframes(pcm)
    return output.getvalue()


@app.get("/")
async def root():
    return {
        "message": "Shabbat Voice Server is running",
        "stage": "V13.1: V12-compatible Shabbat + Weather + MGA 72 zmanim + Google Calendar + Weekly Parasha summary + Gemini TTS",
        "location": LOCATION["name"],
    }


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.get("/shabbat")
async def get_shabbat(
    dt: Optional[date] = Query(default=None, description="Optional date YYYY-MM-DD.")
):
    return await fetch_shabbat_data(dt)


@app.get("/message")
async def get_message(
    dt: Optional[date] = Query(default=None, description="Optional date YYYY-MM-DD.")
):
    return await build_announcement(dt)


@app.get(
    "/tts",
    response_class=Response,
    responses={200: {"content": {"audio/wav": {}}, "description": "Hebrew announcement audio WAV."}},
)
async def get_tts(
    dt: Optional[date] = Query(default=None, description="Optional date YYYY-MM-DD.")
):
    """Generate Hebrew speech using Gemini 2.5 Flash Preview TTS and return WAV."""
    announcement = await build_announcement(dt)
    pcm = await generate_gemini_pcm(announcement["text"])
    wav_data = pcm_to_wav(pcm)

    headers = {
        "Content-Disposition": 'inline; filename="shabbat_announcement.wav"',
        "Cache-Control": "no-store",
        "X-Audio-Model": GEMINI_MODEL,
        "X-Audio-Voice": GEMINI_VOICE,
        "X-Audio-Format": "PCM 24000Hz mono 16-bit wrapped as WAV",
    }
    return Response(content=wav_data, media_type="audio/wav", headers=headers)




def pcm_u8_to_wav(pcm_u8: bytes) -> bytes:
    """Wrap 16kHz mono unsigned 8-bit PCM in a standard WAV container."""
    output = io.BytesIO()
    with wave.open(output, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(1)
        wav.setframerate(16000)
        wav.writeframes(pcm_u8)
    return output.getvalue()


@app.get(
    "/tts/esp32",
    response_class=Response,
    responses={
        200: {
            "content": {"application/octet-stream": {}},
            "description": (
                "Headerless PCM for the ESP32 internal DAC: "
                "16kHz, mono, unsigned 8-bit."
            ),
        }
    },
)
async def get_tts_esp32(
    dt: Optional[date] = Query(default=None, description="Optional date YYYY-MM-DD.")
):
    """
    Generate the Hebrew Shabbat announcement with Gemini TTS,
    then convert it to the PCM format already tested successfully on ESP32:
    16kHz mono unsigned 8-bit, raw bytes without a WAV header.
    """
    announcement = await build_announcement(dt)
    source_pcm = await generate_gemini_pcm(announcement["text"])
    esp32_pcm = await asyncio.to_thread(convert_pcm_24k_s16_to_16k_u8, source_pcm)

    headers = {
        "Content-Disposition": 'attachment; filename="shabbat_16000_mono_u8.pcm"',
        "Cache-Control": "no-store",
        "X-Audio-Model": GEMINI_MODEL,
        "X-Audio-Voice": GEMINI_VOICE,
        "X-Audio-Format": "PCM unsigned 8-bit, mono, 16000 Hz, raw",
        "X-Audio-Source-Format": "PCM signed 16-bit little-endian, mono, 24000 Hz",
        "X-Audio-Sample-Count": str(len(esp32_pcm)),
        "X-Audio-Duration-Seconds": f"{len(esp32_pcm) / 16000.0:.3f}",
    }
    return Response(
        content=esp32_pcm,
        media_type="application/octet-stream",
        headers=headers,
    )



@app.get(
    "/tts/esp32.wav",
    response_class=Response,
    responses={
        200: {
            "content": {"audio/wav": {}},
            "description": "Browser-playable WAV converted to ESP32 DAC format: 16kHz mono unsigned 8-bit.",
        }
    },
)
async def get_tts_esp32_wav(
    dt: Optional[date] = Query(default=None, description="Optional date YYYY-MM-DD.")
):
    """
    Same ESP32-compatible audio as /tts/esp32, but wrapped in a WAV header
    so it can be previewed directly in a browser or desktop media player.
    """
    announcement = await build_announcement(dt)
    source_pcm = await generate_gemini_pcm(announcement["text"])
    esp32_pcm = await asyncio.to_thread(convert_pcm_24k_s16_to_16k_u8, source_pcm)
    wav_data = pcm_u8_to_wav(esp32_pcm)

    headers = {
        "Content-Disposition": 'inline; filename="shabbat_16000_mono_u8.wav"',
        "Cache-Control": "no-store",
        "X-Audio-Model": GEMINI_MODEL,
        "X-Audio-Voice": GEMINI_VOICE,
        "X-Audio-Format": "WAV containing unsigned 8-bit mono PCM, 16000 Hz",
    }
    return Response(content=wav_data, media_type="audio/wav", headers=headers)


@app.get(
    "/tts/pcm",
    response_class=Response,
    responses={200: {"content": {"application/octet-stream": {}}, "description": "Raw 24kHz mono 16-bit PCM."}},
)
async def get_tts_pcm(
    dt: Optional[date] = Query(default=None, description="Optional date YYYY-MM-DD.")
):
    """Generate Hebrew speech and return raw PCM for subsequent ESP32 conversion tests."""
    announcement = await build_announcement(dt)
    pcm = await generate_gemini_pcm(announcement["text"])
    headers = {
        "Content-Disposition": 'attachment; filename="shabbat_announcement_24000_mono_s16le.pcm"',
        "Cache-Control": "no-store",
        "X-Audio-Model": GEMINI_MODEL,
        "X-Audio-Format": "PCM 24000Hz mono 16-bit; no WAV header",
    }
    return Response(content=pcm, media_type="application/octet-stream", headers=headers)

@app.get("/weather")
async def get_weather():
    """Return the next three days of Petah Tikva weather as JSON."""
    return await fetch_weather_forecast()


async def fetch_weather_for_date(target_date: date) -> dict:
    """Fetch one exact forecast date from WeatherAPI for the configured location."""
    today = datetime.now(ZoneInfo(LOCATION["timezone"])).date()
    if target_date < today:
        raise HTTPException(status_code=400, detail="A forecast cannot be requested for a past date.")

    api_key = os.getenv("WEATHERAPI_KEY", "").strip()
    if not api_key:
        raise HTTPException(status_code=503, detail="WEATHERAPI_KEY is missing in Render Environment.")

    params = {
        "key": api_key,
        "q": f"{LOCATION['latitude']},{LOCATION['longitude']}",
        "dt": target_date.isoformat(),
        "aqi": "no",
        "alerts": "no",
    }
    try:
        async with httpx.AsyncClient(timeout=25.0) as client:
            response = await client.get(WEATHERAPI_URL, params=params)
        if response.is_error:
            provider_error = _weatherapi_error_payload(response)
            raise HTTPException(
                status_code=502,
                detail={
                    "source": "WeatherAPI.com",
                    "upstream_status": response.status_code,
                    "provider_error": provider_error,
                    "requested_date": target_date.isoformat(),
                    "hint": "Check that the WeatherAPI plan supports forecasts for the requested date.",
                },
            )
        payload = response.json()
    except HTTPException:
        raise
    except httpx.TimeoutException as exc:
        raise HTTPException(status_code=504, detail="WeatherAPI date forecast request timed out.") from exc
    except (httpx.HTTPError, ValueError) as exc:
        raise HTTPException(status_code=502, detail="Could not retrieve the requested date forecast.") from exc

    items = ((payload.get("forecast") or {}).get("forecastday") or [])
    item = next((x for x in items if x.get("date") == target_date.isoformat()), None)
    if not item:
        raise HTTPException(
            status_code=502,
            detail={"source": "WeatherAPI.com", "message": "The requested date was not present in the forecast response.", "requested_date": target_date.isoformat()},
        )
    try:
        day_data = item["day"]
        condition = day_data.get("condition") or {}
        code = int(condition.get("code", -1))
        minimum = int(round(float(day_data["mintemp_c"])))
        maximum = int(round(float(day_data["maxtemp_c"])))
        rain = day_data.get("daily_chance_of_rain")
        rain = int(rain) if rain is not None else None
    except (KeyError, TypeError, ValueError) as exc:
        raise HTTPException(status_code=502, detail="WeatherAPI returned incomplete fields for the requested date.") from exc

    return {
        "status": "ok",
        "location": LOCATION["name"],
        "timezone": LOCATION["timezone"],
        "date": target_date.isoformat(),
        "date_hebrew": hebrew_date_phrase(target_date),
        "temperature_min_c": minimum,
        "temperature_max_c": maximum,
        "weather_condition_code": code,
        "description_he": WEATHERAPI_HEBREW.get(code, "תנאי מזג אוויר משתנים"),
        "description_original": condition.get("text"),
        "precipitation_probability_max_percent": rain,
        "source": "WeatherAPI.com",
    }


def build_weather_date_message(forecast: dict) -> str:
    """Build a concise Hebrew spoken forecast for one exact date."""
    parts = [
        f"תחזית מזג האוויר ב{forecast['location']} ל{forecast['date_hebrew']}: {forecast['description_he']}.",
        f"הטמפרטורה המינימלית הצפויה היא {forecast['temperature_min_c']} מעלות, והמקסימלית {forecast['temperature_max_c']} מעלות.",
    ]
    rain = forecast.get("precipitation_probability_max_percent")
    if rain is not None:
        parts.append(f"סיכוי הגשם הוא עד {rain} אחוזים.")
    parts.append("נתוני התחזית באדיבות WeatherAPI.com. התחזית עשויה להתעדכן. יום נעים!")
    return " ".join(parts)


@app.get("/weather/message")
async def get_weather_message():
    """Return the Hebrew text that will be spoken for the 3-day forecast."""
    return await build_weather_message()


# ---------------------------
# DAILY ZMANIM - MAGEN AVRAHAM, FIXED 72 MINUTES
# ---------------------------

ZMANIM_CACHE_TTL_SECONDS = 24 * 60 * 60
_zmanim_cache: dict = {}
_zmanim_cache_at: dict = {}
_zmanim_cache_lock = asyncio.Lock()


def _parse_hebcal_time(value: str) -> datetime:
    """Parse an ISO-8601 local time returned by Hebcal."""
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=502, detail="Hebcal returned an invalid zmanim timestamp.") from exc


def _round_time_hhmm(value: datetime) -> str:
    """Round an aware local datetime to the nearest minute."""
    if value.second >= 30 or (value.second == 29 and value.microsecond >= 500000):
        value += timedelta(minutes=1)
    return value.strftime("%H:%M")


def _calculate_mga_72_times(sunrise: datetime, sunset: datetime) -> dict:
    """Calculate the requested zmanim using a 72-minute MGA day.

    The MGA day begins 72 fixed clock minutes before sunrise and ends
    72 fixed clock minutes after sunset. The resulting interval is divided
    into 12 equal sha'ot zmaniyot.
    """
    alot = sunrise - timedelta(minutes=72)
    tzeit = sunset + timedelta(minutes=72)
    day_seconds = (tzeit - alot).total_seconds()
    if day_seconds <= 0:
        raise HTTPException(status_code=502, detail="Hebcal returned an invalid sunrise/sunset interval.")

    shaah_seconds = day_seconds / 12.0

    def at_shaot(hours: float) -> datetime:
        return alot + timedelta(seconds=shaah_seconds * hours)

    raw = {
        "alot_hashachar": alot,
        "sunrise": sunrise,
        "sof_zman_shema_mga": at_shaot(3.0),
        "chatzot": at_shaot(6.0),
        "mincha_gedola_mga": at_shaot(6.5),
        "mincha_ketana_mga": at_shaot(9.5),
        "plag_hamincha_mga": at_shaot(10.75),
        "sunset": sunset,
        "tzeit_hakochavim": tzeit,
    }

    labels = {
        "alot_hashachar": "עלות השחר",
        "sunrise": "נץ החמה",
        "sof_zman_shema_mga": "סוף זמן קריאת שמע – מג״א",
        "chatzot": "חצות היום",
        "mincha_gedola_mga": "מנחה גדולה",
        "mincha_ketana_mga": "מנחה קטנה",
        "plag_hamincha_mga": "פלג המנחה",
        "sunset": "שקיעת החמה",
        "tzeit_hakochavim": "צאת הכוכבים",
    }

    times = {key: _round_time_hhmm(value) for key, value in raw.items()}
    return {
        "times": times,
        "labels_he": labels,
        "method": "Magen Avraham - fixed 72 minutes",
        "method_he": "מגן אברהם – 72 דקות קבועות לפני הנץ ואחרי השקיעה",
        "alot_minutes_before_sunrise": 72,
        "tzeit_minutes_after_sunset": 72,
        "shaah_zmanit_minutes": round(shaah_seconds / 60.0, 2),
        "mga_day_length_minutes": round(day_seconds / 60.0, 2),
    }


async def fetch_mga_zmanim(dt: Optional[date] = None) -> dict:
    """Fetch sunrise/sunset from Hebcal and calculate the day's MGA 72 zmanim."""
    local_date = dt or datetime.now(ZoneInfo(LOCATION["timezone"])).date()
    cache_key = local_date.isoformat()
    now = datetime.now(ZoneInfo(LOCATION["timezone"]))

    async with _zmanim_cache_lock:
        cached = _zmanim_cache.get(cache_key)
        cached_at = _zmanim_cache_at.get(cache_key)
        if cached and cached_at:
            age = (now - cached_at).total_seconds()
            if age < ZMANIM_CACHE_TTL_SECONDS:
                return {
                    **cached,
                    "cache": {"status": "fresh", "age_minutes": round(age / 60, 1)},
                }

        params = {
            "cfg": "json",
            "latitude": LOCATION["latitude"],
            "longitude": LOCATION["longitude"],
            "tzid": LOCATION["timezone"],
            "date": cache_key,
            "sec": 1,
        }
        try:
            async with httpx.AsyncClient(timeout=25.0) as client:
                response = await client.get(HEBCAL_ZMANIM_URL, params=params)
                response.raise_for_status()
                payload = response.json()
        except httpx.TimeoutException as exc:
            raise HTTPException(status_code=504, detail="Hebcal Zmanim request timed out.") from exc
        except httpx.HTTPStatusError as exc:
            try:
                detail = exc.response.json()
            except ValueError:
                detail = exc.response.text[:500]
            raise HTTPException(status_code=502, detail={"source": "Hebcal", "error": detail}) from exc
        except (httpx.HTTPError, ValueError) as exc:
            raise HTTPException(status_code=502, detail=f"Hebcal Zmanim request failed: {exc}") from exc

        times = payload.get("times") or {}
        if not times.get("sunrise") or not times.get("sunset"):
            raise HTTPException(
                status_code=502,
                detail={"source": "Hebcal", "error": "The sunrise or sunset time is missing from the response."},
            )

        sunrise = _parse_hebcal_time(times["sunrise"])
        sunset = _parse_hebcal_time(times["sunset"])
        calculated = _calculate_mga_72_times(sunrise, sunset)

        # If Hebcal also supplies its own MGA Shema value, expose it for
        # diagnostics. The displayed value above is calculated from the same
        # fixed-72-minute start/end interval, including all requested zmanim.
        hebcal_shema = times.get("sofZmanShmaMGA")
        if hebcal_shema:
            calculated["hebcal_reference_sof_zman_shema_mga"] = _round_time_hhmm(
                _parse_hebcal_time(hebcal_shema)
            )

        result = {
            "status": "ok",
            "date": cache_key,
            "date_hebrew": hebrew_date_phrase(local_date),
            "location": LOCATION["name"],
            "timezone": LOCATION["timezone"],
            "source": "Hebcal Zmanim API",
            "method": calculated["method"],
            "method_he": calculated["method_he"],
            "calculation": {
                "alot_minutes_before_sunrise": calculated["alot_minutes_before_sunrise"],
                "tzeit_minutes_after_sunset": calculated["tzeit_minutes_after_sunset"],
                "mga_day_length_minutes": calculated["mga_day_length_minutes"],
                "shaah_zmanit_minutes": calculated["shaah_zmanit_minutes"],
            },
            "times": calculated["times"],
            "labels_he": calculated["labels_he"],
        }
        if "hebcal_reference_sof_zman_shema_mga" in calculated:
            result["hebcal_reference_sof_zman_shema_mga"] = calculated[
                "hebcal_reference_sof_zman_shema_mga"
            ]

        _zmanim_cache[cache_key] = result
        _zmanim_cache_at[cache_key] = now
        return {**result, "cache": {"status": "updated", "age_minutes": 0}}


async def build_zmanim_message(dt: Optional[date] = None) -> dict:
    """Build a spoken Hebrew message with all requested MGA 72 zmanim."""
    data = await fetch_mga_zmanim(dt)
    times = data["times"]
    parts = [
        f"זמני היום ב{LOCATION['name']}, {data['date_hebrew']}, לפי שיטת המגן אברהם של 72 דקות."
    ]
    spoken_order = [
        ("alot_hashachar", "עלות השחר"),
        ("sunrise", "נץ החמה"),
        ("sof_zman_shema_mga", "סוף זמן קריאת שמע לפי המגן אברהם"),
        ("chatzot", "חצות היום"),
        ("mincha_gedola_mga", "מנחה גדולה לפי המגן אברהם"),
        ("mincha_ketana_mga", "מנחה קטנה לפי המגן אברהם"),
        ("plag_hamincha_mga", "פלג המנחה לפי המגן אברהם"),
        ("sunset", "שקיעת החמה"),
        ("tzeit_hakochavim", "צאת הכוכבים לפי 72 דקות"),
    ]
    for key, label in spoken_order:
        parts.append(f"{label}, בשעה {times[key]}.")
    parts.append("הזמנים מחושבים לפי מגן אברהם, מעלות השחר 72 דקות לפני הנץ ועד צאת הכוכבים 72 דקות לאחר השקיעה.")
    return {
        "status": "ok",
        "language": "he",
        "location": LOCATION["name"],
        "date": data["date"],
        "date_hebrew": data["date_hebrew"],
        "method": data["method_he"],
        "text": " ".join(parts),
        "times": times,
        "source": data["source"],
    }


@app.get("/zmanim")
async def get_zmanim(
    dt: Optional[date] = Query(default=None, description="Optional date YYYY-MM-DD; defaults to today in Petah Tikva."),
):
    """Return Petah Tikva daily zmanim using Magen Avraham fixed 72 minutes."""
    return await fetch_mga_zmanim(dt)


@app.get("/zmanim/message")
async def get_zmanim_message(
    dt: Optional[date] = Query(default=None, description="Optional date YYYY-MM-DD."),
):
    """Return the Hebrew spoken text for today's MGA 72 zmanim."""
    return await build_zmanim_message(dt)


# ---------------------------
# ZMANIM AUDIO JOB + CACHE
# ---------------------------
ZMANIM_AUDIO_CACHE_TTL_SECONDS = 24 * 60 * 60
_zmanim_audio_lock = asyncio.Lock()
_zmanim_audio_task: Optional[asyncio.Task] = None
_zmanim_audio_task_key: Optional[str] = None
_zmanim_audio_pcm: Optional[bytes] = None
_zmanim_audio_source_pcm: Optional[bytes] = None
_zmanim_audio_cache_key: Optional[str] = None
_zmanim_audio_cache_at: Optional[datetime] = None
_zmanim_audio_state: dict = {"status": "idle", "error": None}


def _zmanim_audio_key(message: dict) -> str:
    return hashlib.sha256(message["text"].encode("utf-8")).hexdigest()


def _zmanim_audio_cache_is_fresh(key: str) -> bool:
    if not _zmanim_audio_pcm or _zmanim_audio_cache_key != key or not _zmanim_audio_cache_at:
        return False
    age = (datetime.now(ZoneInfo(LOCATION["timezone"])) - _zmanim_audio_cache_at).total_seconds()
    return age < ZMANIM_AUDIO_CACHE_TTL_SECONDS


async def _run_zmanim_audio_job(message: dict, key: str) -> Optional[tuple[bytes, bytes]]:
    global _zmanim_audio_pcm, _zmanim_audio_source_pcm
    global _zmanim_audio_cache_key, _zmanim_audio_cache_at, _zmanim_audio_state
    started = datetime.now(ZoneInfo(LOCATION["timezone"]))
    try:
        _zmanim_audio_state = {"status": "generating", "phase": "gemini_tts", "error": None}
        source_pcm = await generate_gemini_pcm(message["text"])
        _zmanim_audio_state = {"status": "generating", "phase": "pcm_conversion", "error": None}
        esp32_pcm = await asyncio.to_thread(convert_pcm_24k_s16_to_16k_u8, source_pcm)
        _zmanim_audio_source_pcm = source_pcm
        _zmanim_audio_pcm = esp32_pcm
        _zmanim_audio_cache_key = key
        _zmanim_audio_cache_at = datetime.now(ZoneInfo(LOCATION["timezone"]))
        _zmanim_audio_state = {
            "status": "ready",
            "phase": "ready",
            "error": None,
            "duration_seconds": round(len(esp32_pcm) / 16000.0, 2),
            "generated_at": _zmanim_audio_cache_at.isoformat(),
            "generation_seconds": round((_zmanim_audio_cache_at - started).total_seconds(), 2),
            "cache_ttl_hours": ZMANIM_AUDIO_CACHE_TTL_SECONDS / 3600,
        }
        return source_pcm, esp32_pcm
    except HTTPException as exc:
        _zmanim_audio_state = {"status": "error", "error": str(exc.detail)[:500]}
        return None
    except Exception as exc:
        _zmanim_audio_state = {
            "status": "error",
            "error": f"Zmanim audio generation failed: {type(exc).__name__}: {str(exc)[:300]}",
        }
        return None


async def _get_or_start_zmanim_audio(message: dict):
    global _zmanim_audio_task, _zmanim_audio_task_key, _zmanim_audio_state
    key = _zmanim_audio_key(message)
    async with _zmanim_audio_lock:
        if _zmanim_audio_cache_is_fresh(key):
            _zmanim_audio_state = {**_zmanim_audio_state, "status": "ready", "error": None}
            return (_zmanim_audio_source_pcm, _zmanim_audio_pcm), None, True
        if (
            _zmanim_audio_task is not None
            and not _zmanim_audio_task.done()
            and _zmanim_audio_task_key == key
        ):
            return None, _zmanim_audio_task, False
        _zmanim_audio_task_key = key
        _zmanim_audio_state = {"status": "generating", "phase": "starting", "error": None}
        _zmanim_audio_task = asyncio.create_task(_run_zmanim_audio_job(message, key))
        return None, _zmanim_audio_task, False


@app.get("/zmanim/prepare")
async def prepare_zmanim_audio():
    """Start generating the Hebrew zmanim voice without holding HTTP open."""
    message = await build_zmanim_message()
    cached_audio, task, cached = await _get_or_start_zmanim_audio(message)
    if cached:
        return {"status": "ready", "cached": True, **_zmanim_audio_state}
    return {
        "status": "generating",
        "cached": False,
        "message": "Zmanim voice generation started. Poll /zmanim/status.",
    }


@app.get("/zmanim/status")
async def zmanim_audio_status():
    """Return the status of the most recent zmanim audio generation job."""
    return dict(_zmanim_audio_state)


async def get_or_generate_zmanim_pcm() -> tuple[dict, bytes, bytes]:
    message = await build_zmanim_message()
    cached_audio, task, cached = await _get_or_start_zmanim_audio(message)
    if cached:
        return message, cached_audio[0], cached_audio[1]
    if task is None:
        raise HTTPException(status_code=503, detail="Zmanim audio generation did not start.")
    audio_pair = await task
    if not audio_pair:
        raise HTTPException(status_code=502, detail={"error": "Zmanim audio generation failed.", **_zmanim_audio_state})
    return message, audio_pair[0], audio_pair[1]


@app.get("/zmanim/tts", response_class=Response, responses={200: {"content": {"audio/wav": {}}, "description": "Hebrew MGA 72 zmanim WAV."}})
async def get_zmanim_tts():
    """Generate or reuse browser-playable Hebrew zmanim WAV."""
    message, source_pcm, esp32_pcm = await get_or_generate_zmanim_pcm()
    wav_data = pcm_to_wav(source_pcm)
    headers = {
        "Content-Disposition": 'inline; filename="petah_tikva_zmanim.wav"',
        "Cache-Control": "no-store",
        "X-Audio-Model": GEMINI_MODEL,
        "X-Audio-Voice": GEMINI_VOICE,
        "X-Audio-Format": "PCM signed 16-bit mono 24000Hz wrapped as WAV",
    }
    return Response(content=wav_data, media_type="audio/wav", headers=headers)


@app.get("/zmanim/tts/esp32", response_class=Response, responses={200: {"content": {"application/octet-stream": {}}, "description": "Headerless 16kHz mono unsigned 8-bit PCM for ESP32 DAC."}})
async def get_zmanim_tts_esp32():
    """Return cached/generated MGA 72 zmanim voice as ESP32-compatible PCM."""
    message, source_pcm, esp32_pcm = await get_or_generate_zmanim_pcm()
    headers = {
        "Content-Disposition": 'attachment; filename="petah_tikva_zmanim_16000_mono_u8.pcm"',
        "Cache-Control": "no-store",
        "X-Audio-Model": GEMINI_MODEL,
        "X-Audio-Voice": GEMINI_VOICE,
        "X-Audio-Format": "PCM unsigned 8-bit, mono, 16000 Hz, raw",
        "X-Audio-Sample-Count": str(len(esp32_pcm)),
        "X-Audio-Duration-Seconds": f"{len(esp32_pcm) / 16000.0:.3f}",
    }
    return Response(content=esp32_pcm, media_type="application/octet-stream", headers=headers)


# ---------------------------
# WEEKLY PARASHA SUMMARY (V13.0)
# ---------------------------
# Calendar and Hebrew source text are retrieved from Sefaria. diaspora=0 selects
# the Israel reading schedule. Gemini text generation creates a Hebrew summary
# capped at 4,000 characters; Gemini TTS then speaks the complete summary in one
# TTS request (no chunking). Audio is cached in memory for up to six days.

PARASHA_CACHE_TTL_SECONDS = 6 * 24 * 60 * 60
_parasha_summary_lock = asyncio.Lock()
_parasha_summary_cache: Optional[dict] = None
_parasha_summary_cache_key: Optional[str] = None
_parasha_summary_cache_at: Optional[datetime] = None

_parasha_audio_lock = asyncio.Lock()
_parasha_audio_task: Optional[asyncio.Task] = None
_parasha_audio_task_key: Optional[str] = None
_parasha_audio_pcm: Optional[bytes] = None
_parasha_audio_source_pcm: Optional[bytes] = None
_parasha_audio_cache_key: Optional[str] = None
_parasha_audio_cache_at: Optional[datetime] = None
_parasha_audio_state: dict = {"status": "idle", "error": None}


def _parasha_cache_key(info: dict) -> str:
    value = f"{info.get('ref', '')}|{info.get('display_name_he', '')}|Israel"
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


async def fetch_weekly_parasha_info() -> dict:
    """Resolve this week's Israeli Parasha and its Sefaria reference."""
    local_today = datetime.now(ZoneInfo(LOCATION["timezone"])).date()
    params = {
        "diaspora": "0",  # Israel calendar, not diaspora calendar.
        "timezone": LOCATION["timezone"],
        "year": local_today.year,
        "month": local_today.month,
        "day": local_today.day,
    }
    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.get(SEFARIA_CALENDAR_URL, params=params)
            response.raise_for_status()
            payload = response.json()
    except httpx.TimeoutException as exc:
        raise HTTPException(status_code=504, detail="Sefaria calendar request timed out.") from exc
    except httpx.HTTPStatusError as exc:
        raise HTTPException(
            status_code=502,
            detail={"error": "Sefaria calendar request failed.", "http_status": exc.response.status_code,
                    "response": exc.response.text[:500]},
        ) from exc
    except (httpx.HTTPError, ValueError) as exc:
        raise HTTPException(status_code=502, detail=f"Could not retrieve the weekly Parasha from Sefaria: {exc}") from exc

    items = payload.get("calendar_items", [])
    parasha_item = None
    for item in items:
        title = item.get("title") or {}
        title_en = str(title.get("en", "")).strip().lower()
        title_he = str(title.get("he", "")).strip()
        if title_en in {"parashat hashavua", "parashat hashavua (israel)"} or title_he == "פרשת השבוע":
            parasha_item = item
            break

    if not parasha_item:
        raise HTTPException(
            status_code=502,
            detail="Sefaria did not return a weekly Parasha item for the current Israel date.",
        )

    ref = parasha_item.get("ref")
    if not ref:
        # Sefaria calendar entries also expose a URL-style Ref in many responses.
        ref = str(parasha_item.get("url", "")).replace("_", " ")
    if not ref:
        raise HTTPException(status_code=502, detail="Sefaria returned a Parasha without a text reference.")

    display_value = parasha_item.get("displayValue") or {}
    display_name_he = display_value.get("he") or parasha_item.get("heRef") or "פרשת השבוע"
    display_name_en = display_value.get("en") or "Weekly Parasha"
    return {
        "status": "ok",
        "date": payload.get("date") or local_today.isoformat(),
        "calendar": "Israel",
        "parasha_he": display_name_he,
        "parasha_en": display_name_en,
        "ref": ref,
        "sefaria_url": "https://www.sefaria.org/" + str(parasha_item.get("url") or quote(ref, safe="")),
        "source": "Sefaria Calendar API",
    }


def _flatten_sefaria_text(value) -> list[str]:
    """Flatten Sefaria's nested text arrays into a list of Hebrew text segments."""
    if isinstance(value, str):
        return [value] if value.strip() else []
    if isinstance(value, list):
        result: list[str] = []
        for item in value:
            result.extend(_flatten_sefaria_text(item))
        return result
    if isinstance(value, dict):
        # Handle common text containers without accidentally including metadata.
        for key in ("text", "he", "contents"):
            if key in value:
                return _flatten_sefaria_text(value[key])
    return []


async def fetch_parasha_source_text(info: dict) -> str:
    """Retrieve the original Hebrew Torah text for the Sefaria Parasha Ref."""
    encoded_ref = quote(str(info["ref"]), safe="")
    url = f"{SEFARIA_TEXTS_V3_URL}/{encoded_ref}"
    params = {"version": "hebrew", "return_format": "text_only"}
    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            response = await client.get(url, params=params)
            response.raise_for_status()
            payload = response.json()
    except httpx.TimeoutException as exc:
        raise HTTPException(status_code=504, detail="Sefaria Torah text request timed out.") from exc
    except httpx.HTTPStatusError as exc:
        raise HTTPException(
            status_code=502,
            detail={"error": "Sefaria Torah text request failed.", "http_status": exc.response.status_code,
                    "response": exc.response.text[:500], "ref": info["ref"]},
        ) from exc
    except (httpx.HTTPError, ValueError) as exc:
        raise HTTPException(status_code=502, detail=f"Could not retrieve Torah text from Sefaria: {exc}") from exc

    versions = payload.get("versions") or []
    text_value = None
    if versions and isinstance(versions, list):
        text_value = versions[0].get("text")
    if text_value is None:
        text_value = payload.get("text") or payload.get("he")

    segments = _flatten_sefaria_text(text_value)
    cleaned_segments = []
    for segment in segments:
        segment = html_lib.unescape(re.sub(r"<[^>]+>", " ", str(segment)))
        segment = re.sub(r"\s+", " ", segment).strip()
        if segment:
            cleaned_segments.append(segment)
    source_text = " ".join(cleaned_segments).strip()
    if len(source_text) < 300:
        raise HTTPException(
            status_code=502,
            detail={"error": "Sefaria returned an empty or unexpectedly short Parasha text.",
                    "ref": info["ref"], "text_chars": len(source_text)},
        )
    if len(source_text) > 180000:
        raise HTTPException(status_code=413, detail="The retrieved Parasha text is unexpectedly large; refusing to send it to Gemini.")
    return source_text


def _enforce_parasha_summary_limit(text: str) -> str:
    """Normalize and enforce both the 300-word and 4,000-character limits."""
    text = re.sub(r"\s+", " ", text).strip()
    text = text.strip('"“” ״')

    # First apply the word limit. Python whitespace splitting counts each Hebrew
    # word (including attached punctuation) as one spoken word.
    words = text.split()
    if len(words) > PARASHA_MAX_WORDS:
        shortened_words = " ".join(words[:PARASHA_MAX_WORDS])
        stops = [shortened_words.rfind(mark) for mark in (".", "!", "?", "׃")]
        last_stop = max(stops)
        # Prefer a complete sentence when the cut point is reasonably close
        # to the word limit; otherwise keep the 300-word hard maximum.
        if last_stop >= int(len(shortened_words) * 0.75):
            text = shortened_words[: last_stop + 1].rstrip()
        else:
            text = shortened_words.rstrip(" ,;:") + "…"

    # Then enforce the strict character cap as a second, independent guard.
    if len(text) > PARASHA_MAX_CHARS:
        shortened = text[:PARASHA_MAX_CHARS]
        stops = [shortened.rfind(mark) for mark in (".", "!", "?", "׃")]
        last_stop = max(stops)
        if last_stop >= int(PARASHA_MAX_CHARS * 0.75):
            text = shortened[: last_stop + 1].rstrip()
        else:
            text = shortened[: PARASHA_MAX_CHARS - 1].rstrip() + "…"

    # Final defensive checks ensure that future prompt changes cannot bypass limits.
    words = text.split()
    if len(words) > PARASHA_MAX_WORDS:
        text = " ".join(words[:PARASHA_MAX_WORDS]).rstrip(" ,;:") + "…"
    if len(text) > PARASHA_MAX_CHARS:
        text = text[:PARASHA_MAX_CHARS - 1].rstrip() + "…"
    return text


async def generate_parasha_summary_text(info: dict, source_text: str) -> str:
    """Ask Gemini text generation for a faithful Hebrew summary of up to 4,000 chars."""
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise HTTPException(status_code=503, detail="GEMINI_API_KEY is not configured in Render Environment.")

    prompt = (
        "אתה מסכם את פרשת השבוע בעברית. קרא את הטקסט המקראי המצורף וסכם אותו בעברית ברורה, "
        "מדויקת וטבעית להקראה בקול.\n"
        f"שם הפרשה: {info['parasha_he']} ({info['parasha_en']}).\n"
        "כללים מחייבים:\n"
        "1. כתוב תקציר של כ-300 מילים, אך לעולם אל תעבור 300 מילים או 4,000 תווים כולל רווחים.\n"
        "2. התבסס על הטקסט המצורף בלבד. אל תמציא אירועים, דמויות או פרטים שאינם בפרשה.\n"
        "3. הצג את רצף האירועים המרכזיים, הדמויות, ההחלטות והתוצאות החשובות.\n"
        "4. כתוב ברצף של פסקאות קצרות, בלי טבלאות, בלי Markdown ובלי רשימות ארוכות.\n"
        "5. אל תוסיף פרשנות אישית או מדרש שאינם מופיעים במפורש במקור.\n"
        "6. פתח במשפט המציין את שם הפרשה וסיים במשפט מסכם קצר.\n"
        "7. אין לצטט פסוקים ארוכים. התקציר מיועד להקראה קולית.\n"
        "8. העדף להגיע לכ-300 מילים, אך אל תאריך מעבר לכך ואל תחרוג מ-4,000 תווים.\n\n"
        "טקסט הפרשה המלא מתוך Sefaria:\n"
        f"{source_text}"
    )
    request_body = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.2, "maxOutputTokens": 1400},
    }
    headers = {"x-goog-api-key": api_key, "Content-Type": "application/json", "Accept": "application/json"}
    try:
        async with httpx.AsyncClient(timeout=240.0) as client:
            response = await client.post(GEMINI_TEXT_URL, headers=headers, json=request_body)
            if response.is_error:
                try:
                    details = response.json()
                except ValueError:
                    details = response.text[:1000]
                raise HTTPException(
                    status_code=502,
                    detail={"error": "Gemini Parasha summary generation failed.",
                            "model": GEMINI_TEXT_MODEL, "http_status": response.status_code,
                            "gemini_response": details},
                )
            payload = response.json()
    except httpx.TimeoutException as exc:
        raise HTTPException(
            status_code=504,
            detail={"error": "Gemini Parasha summary request timed out.",
                    "model": GEMINI_TEXT_MODEL, "timeout_seconds": 240},
        ) from exc
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=502, detail=f"Gemini summary connection failed: {exc}") from exc
    except ValueError as exc:
        raise HTTPException(status_code=502, detail="Gemini returned invalid JSON for the Parasha summary.") from exc

    try:
        candidate = payload["candidates"][0]
        parts = candidate["content"]["parts"]
        summary = "\n".join(part.get("text", "") for part in parts if part.get("text"))
    except (IndexError, KeyError, TypeError) as exc:
        raise HTTPException(
            status_code=502,
            detail={"error": "Gemini did not return a text summary.", "response_keys": list(payload.keys())},
        ) from exc

    summary = _enforce_parasha_summary_limit(summary)
    if len(summary) < 300:
        raise HTTPException(status_code=502, detail="Gemini returned an unexpectedly short Parasha summary.")
    return summary


async def build_parasha_summary(info: Optional[dict] = None) -> dict:
    """Return the cached weekly summary or generate a fresh one."""
    global _parasha_summary_cache, _parasha_summary_cache_key, _parasha_summary_cache_at
    if info is None:
        info = await fetch_weekly_parasha_info()
    key = _parasha_cache_key(info)
    async with _parasha_summary_lock:
        now = datetime.now(ZoneInfo(LOCATION["timezone"]))
        if (
            _parasha_summary_cache is not None
            and _parasha_summary_cache_key == key
            and _parasha_summary_cache_at is not None
            and (now - _parasha_summary_cache_at).total_seconds() < PARASHA_CACHE_TTL_SECONDS
        ):
            return dict(_parasha_summary_cache)

        source_text = await fetch_parasha_source_text(info)
        summary = await generate_parasha_summary_text(info, source_text)
        result = {
            **info,
            "summary": summary,
            "char_count": len(summary),
            "max_chars": PARASHA_MAX_CHARS,
            "generated_at": now.isoformat(),
            "summary_model": GEMINI_TEXT_MODEL,
            "source_text_provider": "Sefaria",
        }
        _parasha_summary_cache = result
        _parasha_summary_cache_key = key
        _parasha_summary_cache_at = datetime.now(ZoneInfo(LOCATION["timezone"]))
        return dict(result)


@app.get("/parasha")
async def get_weekly_parasha():
    """Return this week's Israeli Parasha name and Sefaria source reference."""
    return await fetch_weekly_parasha_info()


@app.get("/parasha/summary")
async def get_weekly_parasha_summary():
    """Generate or reuse a Hebrew weekly Parasha summary capped at 4,000 characters."""
    return await build_parasha_summary()


def _parasha_audio_cache_is_fresh(key: str) -> bool:
    if not _parasha_audio_pcm or _parasha_audio_cache_key != key or not _parasha_audio_cache_at:
        return False
    age = (datetime.now(ZoneInfo(LOCATION["timezone"])) - _parasha_audio_cache_at).total_seconds()
    return age < PARASHA_CACHE_TTL_SECONDS


async def _run_parasha_audio_job(info: dict, key: str) -> Optional[tuple[bytes, bytes]]:
    global _parasha_audio_pcm, _parasha_audio_source_pcm
    global _parasha_audio_cache_key, _parasha_audio_cache_at, _parasha_audio_state
    started = datetime.now(ZoneInfo(LOCATION["timezone"]))
    try:
        _parasha_audio_state = {"status": "generating", "phase": "summary", "error": None,
                                "parasha": info.get("parasha_he"), "ref": info.get("ref")}
        summary_data = await build_parasha_summary(info)
        summary = summary_data["summary"]
        _parasha_audio_state = {"status": "generating", "phase": "gemini_tts", "error": None,
                                "parasha": info.get("parasha_he"), "char_count": len(summary)}
        # One TTS request for the entire summary; the 4,000-character cap prevents chunking.
        source_pcm = await generate_gemini_pcm(summary, timeout_seconds=240.0)
        _parasha_audio_state = {"status": "generating", "phase": "pcm_conversion", "error": None,
                                "parasha": info.get("parasha_he"), "char_count": len(summary)}
        esp32_pcm = await asyncio.to_thread(convert_pcm_24k_s16_to_16k_u8, source_pcm)
        _parasha_audio_source_pcm = source_pcm
        _parasha_audio_pcm = esp32_pcm
        _parasha_audio_cache_key = key
        _parasha_audio_cache_at = datetime.now(ZoneInfo(LOCATION["timezone"]))
        _parasha_audio_state = {
            "status": "ready", "phase": "ready", "error": None,
            "parasha": info.get("parasha_he"), "ref": info.get("ref"),
            "summary_char_count": len(summary), "summary_max_chars": PARASHA_MAX_CHARS,
            "duration_seconds": round(len(esp32_pcm) / 16000.0, 2),
            "generated_at": _parasha_audio_cache_at.isoformat(),
            "generation_seconds": round((_parasha_audio_cache_at - started).total_seconds(), 2),
            "cache_ttl_hours": PARASHA_CACHE_TTL_SECONDS / 3600,
        }
        return source_pcm, esp32_pcm
    except HTTPException as exc:
        _parasha_audio_state = {"status": "error", "error": str(exc.detail)[:1000]}
        return None
    except Exception as exc:
        _parasha_audio_state = {
            "status": "error",
            "error": f"Parasha audio generation failed: {type(exc).__name__}: {str(exc)[:500]}",
        }
        return None


async def _get_or_start_parasha_audio(info: dict):
    global _parasha_audio_task, _parasha_audio_task_key, _parasha_audio_state
    key = _parasha_cache_key(info)
    async with _parasha_audio_lock:
        if _parasha_audio_cache_is_fresh(key):
            _parasha_audio_state = {**_parasha_audio_state, "status": "ready", "error": None}
            return (_parasha_audio_source_pcm, _parasha_audio_pcm), None, True
        if (
            _parasha_audio_task is not None
            and not _parasha_audio_task.done()
            and _parasha_audio_task_key == key
        ):
            return None, _parasha_audio_task, False
        _parasha_audio_task_key = key
        _parasha_audio_state = {"status": "generating", "phase": "starting", "error": None,
                                "parasha": info.get("parasha_he"), "ref": info.get("ref")}
        _parasha_audio_task = asyncio.create_task(_run_parasha_audio_job(info, key))
        return None, _parasha_audio_task, False


@app.get("/parasha/prepare")
async def prepare_parasha_audio():
    """Start weekly Parasha summary and its single TTS generation job asynchronously."""
    info = await fetch_weekly_parasha_info()
    cached_audio, task, cached = await _get_or_start_parasha_audio(info)
    if cached:
        return {"status": "ready", "cached": True, **_parasha_audio_state}
    return {
        "status": "generating", "cached": False,
        "parasha": info.get("parasha_he"), "ref": info.get("ref"),
        "message": "Parasha summary and voice generation started. Poll /parasha/status.",
    }


@app.get("/parasha/status")
async def parasha_audio_status():
    """Return status of the current weekly Parasha summary and audio job."""
    return dict(_parasha_audio_state)


async def get_or_generate_parasha_pcm() -> tuple[dict, bytes, bytes]:
    info = await fetch_weekly_parasha_info()
    cached_audio, task, cached = await _get_or_start_parasha_audio(info)
    if cached:
        return _parasha_summary_cache or info, cached_audio[0], cached_audio[1]
    if task is None:
        raise HTTPException(status_code=503, detail="Parasha audio generation did not start.")
    audio_pair = await task
    if not audio_pair:
        raise HTTPException(status_code=502, detail={"error": "Parasha audio generation failed.", **_parasha_audio_state})
    return _parasha_summary_cache or info, audio_pair[0], audio_pair[1]


@app.get("/parasha/tts", response_class=Response,
         responses={200: {"content": {"audio/wav": {}}, "description": "Weekly Parasha summary as Hebrew WAV."}})
async def get_parasha_tts():
    """Return the weekly Parasha summary as browser-playable WAV."""
    summary_data, source_pcm, esp32_pcm = await get_or_generate_parasha_pcm()
    return Response(
        content=pcm_to_wav(source_pcm), media_type="audio/wav",
        headers={"Content-Disposition": 'inline; filename="weekly_parasha_summary.wav"',
                 "Cache-Control": "no-store", "X-Audio-Model": GEMINI_MODEL,
                 "X-Audio-Voice": GEMINI_VOICE,
                 "X-Parasha-Name": str(summary_data.get("parasha_en", "")),
                 "X-Parasha-Summary-Characters": str(summary_data.get("char_count", ""))},
    )


@app.get("/parasha/tts/esp32", response_class=Response,
         responses={200: {"content": {"application/octet-stream": {}},
                         "description": "Headerless 16kHz mono unsigned 8-bit PCM for ESP32 DAC."}})
async def get_parasha_tts_esp32():
    """Return the weekly Parasha summary as ESP32-compatible raw PCM."""
    summary_data, source_pcm, esp32_pcm = await get_or_generate_parasha_pcm()
    return Response(
        content=esp32_pcm, media_type="application/octet-stream",
        headers={"Content-Disposition": 'attachment; filename="weekly_parasha_summary_16000_mono_u8.pcm"',
                 "Cache-Control": "no-store", "X-Audio-Model": GEMINI_MODEL,
                 "X-Audio-Voice": GEMINI_VOICE,
                 "X-Audio-Format": "PCM unsigned 8-bit mono 16000 Hz raw",
                 "X-Audio-Sample-Count": str(len(esp32_pcm)),
                 "X-Audio-Duration-Seconds": f"{len(esp32_pcm) / 16000.0:.3f}",
                 "X-Parasha-Summary-Characters": str(summary_data.get("char_count", ""))},
    )


# ---------------------------
# WEATHER AUDIO JOB + CACHE
# ---------------------------
# Gemini TTS can take longer than the ESP32 HTTP client's practical read
# timeout. The ESP32 therefore starts generation with /weather/prepare,
# polls /weather/status, and downloads the already-generated PCM afterwards.
# Browser endpoints continue to work and share the same in-memory audio cache.

WEATHER_AUDIO_CACHE_TTL_SECONDS = 6 * 60 * 60
_weather_audio_lock = asyncio.Lock()
_weather_audio_task: Optional[asyncio.Task] = None
_weather_audio_task_key: Optional[str] = None
_weather_audio_pcm: Optional[bytes] = None
_weather_audio_source_pcm: Optional[bytes] = None
_weather_audio_cache_key: Optional[str] = None
_weather_audio_cache_at: Optional[datetime] = None
_weather_audio_state: dict = {"status": "idle", "error": None}


def _weather_audio_key(message: dict) -> str:
    return hashlib.sha256(message["text"].encode("utf-8")).hexdigest()


def _weather_audio_cache_is_fresh(key: str) -> bool:
    if not _weather_audio_pcm or _weather_audio_cache_key != key or not _weather_audio_cache_at:
        return False
    age = (datetime.now(ZoneInfo(LOCATION["timezone"])) - _weather_audio_cache_at).total_seconds()
    return age < WEATHER_AUDIO_CACHE_TTL_SECONDS


async def _run_weather_audio_job(message: dict, key: str) -> Optional[tuple[bytes, bytes]]:
    global _weather_audio_pcm, _weather_audio_source_pcm
    global _weather_audio_cache_key, _weather_audio_cache_at, _weather_audio_state
    started = datetime.now(ZoneInfo(LOCATION["timezone"]))
    try:
        _weather_audio_state = {
            "status": "generating",
            "phase": "gemini_tts",
            "message": "Gemini is generating the Hebrew weather voice.",
            "error": None,
        }
        source_pcm = await generate_gemini_pcm(message["text"])

        # The high-quality windowed-sinc resampler is CPU-intensive for a
        # 50-60 second recording. Running it in a worker thread keeps the
        # FastAPI/uvicorn event loop responsive to /weather/status polling.
        _weather_audio_state = {
            "status": "generating",
            "phase": "pcm_conversion",
            "message": "Converting Gemini audio to ESP32 DAC format.",
            "error": None,
        }
        esp32_pcm = await asyncio.to_thread(
            convert_pcm_24k_s16_to_16k_u8, source_pcm
        )
        _weather_audio_source_pcm = source_pcm
        _weather_audio_pcm = esp32_pcm
        _weather_audio_cache_key = key
        _weather_audio_cache_at = datetime.now(ZoneInfo(LOCATION["timezone"]))
        _weather_audio_state = {
            "status": "ready",
            "phase": "ready",
            "error": None,
            "duration_seconds": round(len(esp32_pcm) / 16000.0, 2),
            "generated_at": _weather_audio_cache_at.isoformat(),
            "generation_seconds": round((_weather_audio_cache_at - started).total_seconds(), 2),
            "cache_ttl_hours": WEATHER_AUDIO_CACHE_TTL_SECONDS / 3600,
        }
        return (source_pcm, esp32_pcm)
    except HTTPException as exc:
        _weather_audio_state = {
            "status": "error",
            "error": str(exc.detail)[:500],
        }
        return None
    except Exception as exc:
        _weather_audio_state = {
            "status": "error",
            "error": f"Weather audio generation failed: {type(exc).__name__}: {str(exc)[:300]}",
        }
        return None


async def _get_or_start_weather_audio(message: dict):
    global _weather_audio_task, _weather_audio_task_key, _weather_audio_state
    key = _weather_audio_key(message)

    async with _weather_audio_lock:
        if _weather_audio_cache_is_fresh(key):
            _weather_audio_state = {**_weather_audio_state, "status": "ready", "error": None}
            return (_weather_audio_source_pcm, _weather_audio_pcm), None, True

        if (
            _weather_audio_task is not None
            and not _weather_audio_task.done()
            and _weather_audio_task_key == key
        ):
            return None, _weather_audio_task, False

        _weather_audio_task_key = key
        _weather_audio_state = {"status": "generating", "error": None}
        _weather_audio_task = asyncio.create_task(_run_weather_audio_job(message, key))
        return None, _weather_audio_task, False


@app.get("/weather/prepare")
async def prepare_weather_audio():
    """Start Gemini weather-voice generation without holding the HTTP request open."""
    message = await build_weather_message()
    cached_audio, task, cached = await _get_or_start_weather_audio(message)
    if cached:
        return {"status": "ready", "cached": True, **_weather_audio_state}
    return {
        "status": "generating",
        "cached": False,
        "message": "Weather voice generation started. Poll /weather/status.",
    }


@app.get("/weather/status")
async def weather_audio_status():
    """Return the status of the most recent weather-voice generation job."""
    return dict(_weather_audio_state)


async def get_or_generate_weather_pcm() -> tuple[dict, bytes, bytes]:
    """Wait for the current forecast voice and return source plus ESP32 PCM."""
    message = await build_weather_message()
    cached_audio, task, cached = await _get_or_start_weather_audio(message)
    if cached:
        return message, cached_audio[0], cached_audio[1]
    if task is None:
        raise HTTPException(status_code=503, detail="Weather audio generation did not start.")
    audio_pair = await task
    if not audio_pair:
        raise HTTPException(
            status_code=502,
            detail={"error": "Weather audio generation failed.", **_weather_audio_state},
        )
    return message, audio_pair[0], audio_pair[1]


@app.get(
    "/weather/tts",
    response_class=Response,
    responses={200: {"content": {"audio/wav": {}}, "description": "Hebrew weather forecast WAV."}},
)
async def get_weather_tts():
    """Generate or reuse the cached browser-playable Hebrew weather forecast WAV."""
    message, source_pcm, esp32_pcm = await get_or_generate_weather_pcm()
    # Preserve the original higher-quality 24kHz signed 16-bit source for browser playback.
    wav_data = pcm_to_wav(source_pcm)
    headers = {
        "Content-Disposition": 'inline; filename="petah_tikva_weather.wav"',
        "Cache-Control": "no-store",
        "X-Audio-Model": GEMINI_MODEL,
        "X-Audio-Voice": GEMINI_VOICE,
        "X-Audio-Format": "PCM signed 16-bit mono 24000Hz wrapped as WAV",
    }
    return Response(content=wav_data, media_type="audio/wav", headers=headers)


@app.get(
    "/weather/tts/esp32",
    response_class=Response,
    responses={
        200: {
            "content": {"application/octet-stream": {}},
            "description": "Headerless 16kHz mono unsigned 8-bit PCM for ESP32 DAC.",
        }
    },
)
async def get_weather_tts_esp32():
    """Return generated/cached 3-day Hebrew weather forecast as ESP32-compatible PCM."""
    message, source_pcm, esp32_pcm = await get_or_generate_weather_pcm()
    headers = {
        "Content-Disposition": 'attachment; filename="petah_tikva_weather_16000_mono_u8.pcm"',
        "Cache-Control": "no-store",
        "X-Audio-Model": GEMINI_MODEL,
        "X-Audio-Voice": GEMINI_VOICE,
        "X-Audio-Format": "PCM unsigned 8-bit, mono, 16000 Hz, raw",
        "X-Audio-Sample-Count": str(len(esp32_pcm)),
        "X-Audio-Duration-Seconds": f"{len(esp32_pcm) / 16000.0:.3f}",
    }
    return Response(content=esp32_pcm, media_type="application/octet-stream", headers=headers)



# ---------------------------
# GOOGLE CALENDAR - READ-ONLY INTEGRATION (V12.0)
# ---------------------------
# Only the primary calendar is read. Event titles and descriptions are spoken.
# Google OAuth refresh token and client secret must live in Render Environment.

GOOGLE_AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
GOOGLE_TOKEN_URL = "https://oauth2.googleapis.com/token"
GOOGLE_EVENTS_URL = "https://www.googleapis.com/calendar/v3/calendars/primary/events"
GOOGLE_CALENDAR_SCOPE = "https://www.googleapis.com/auth/calendar.events.readonly"
GOOGLE_DEFAULT_REDIRECT_URI = "https://shabbat-voice-server.onrender.com/google/oauth2callback"
GOOGLE_CALENDAR_AUDIO_TTL_SECONDS = 10 * 60
CALENDAR_ACCESS_TOKEN_ENV = "CALENDAR_ACCESS_TOKEN"

_google_used_oauth_states: set[str] = set()


def _google_oauth_config() -> dict:
    client_id = os.getenv("GOOGLE_CLIENT_ID", "").strip()
    client_secret = os.getenv("GOOGLE_CLIENT_SECRET", "").strip()
    redirect_uri = os.getenv("GOOGLE_REDIRECT_URI", GOOGLE_DEFAULT_REDIRECT_URI).strip()
    state_secret = os.getenv("GOOGLE_OAUTH_STATE_SECRET", "").strip() or client_secret
    missing = []
    if not client_id:
        missing.append("GOOGLE_CLIENT_ID")
    if not client_secret:
        missing.append("GOOGLE_CLIENT_SECRET")
    if not redirect_uri:
        missing.append("GOOGLE_REDIRECT_URI")
    if not state_secret:
        missing.append("GOOGLE_OAUTH_STATE_SECRET (or GOOGLE_CLIENT_SECRET)")
    if missing:
        raise HTTPException(
            status_code=503,
            detail={
                "error": "Google Calendar OAuth is not configured.",
                "missing_environment_variables": missing,
            },
        )
    return {
        "client_id": client_id,
        "client_secret": client_secret,
        "redirect_uri": redirect_uri,
        "state_secret": state_secret,
    }


def _make_google_oauth_state(state_secret: str) -> str:
    payload = f"{int(time.time())}.{secrets.token_urlsafe(24)}"
    signature = hmac.new(state_secret.encode("utf-8"), payload.encode("utf-8"), hashlib.sha256).hexdigest()
    return f"{payload}.{signature}"


def _verify_google_oauth_state(state: str, state_secret: str) -> bool:
    try:
        timestamp_text, nonce, supplied_signature = state.split(".", 2)
        timestamp = int(timestamp_text)
    except (ValueError, AttributeError):
        return False
    payload = f"{timestamp_text}.{nonce}"
    expected_signature = hmac.new(
        state_secret.encode("utf-8"), payload.encode("utf-8"), hashlib.sha256
    ).hexdigest()
    if not hmac.compare_digest(supplied_signature, expected_signature):
        return False
    if abs(int(time.time()) - timestamp) > 10 * 60:
        return False
    if state in _google_used_oauth_states:
        return False
    _google_used_oauth_states.add(state)
    if len(_google_used_oauth_states) > 1000:
        _google_used_oauth_states.clear()
        _google_used_oauth_states.add(state)
    return True


def _oauth_result_page(title: str, message: str, refresh_token: Optional[str] = None) -> HTMLResponse:
    safe_title = html_lib.escape(title)
    safe_message = html_lib.escape(message)
    token_block = ""
    if refresh_token:
        safe_token = html_lib.escape(refresh_token)
        token_block = f"""
        <h2>Refresh token — copy this value to Render Environment</h2>
        <p><strong>Variable name:</strong> GOOGLE_CALENDAR_REFRESH_TOKEN</p>
        <textarea readonly rows="4" style="width:100%;font-family:monospace">{safe_token}</textarea>
        <p><strong>Important:</strong> Treat this token like a password. Do not send it to anyone and do not put it in GitHub.</p>
        """
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{safe_title}</title><style>body{{font-family:Arial,sans-serif;max-width:760px;margin:40px auto;padding:0 18px;line-height:1.6}}textarea{{padding:12px;box-sizing:border-box}}.ok{{color:#147d36}}</style></head>
<body><h1>{safe_title}</h1><p>{safe_message}</p>{token_block}</body></html>"""
    return HTMLResponse(content=page, headers={"Cache-Control": "no-store"})


@app.get("/google/auth")
async def google_calendar_auth():
    """Start Google OAuth consent for read-only access to the primary calendar."""
    config = _google_oauth_config()
    state = _make_google_oauth_state(config["state_secret"])
    params = {
        "client_id": config["client_id"],
        "redirect_uri": config["redirect_uri"],
        "response_type": "code",
        "scope": GOOGLE_CALENDAR_SCOPE,
        "access_type": "offline",
        "prompt": "consent",
        "include_granted_scopes": "true",
        "state": state,
    }
    return RedirectResponse(f"{GOOGLE_AUTH_URL}?{urlencode(params)}", status_code=302)


@app.get("/google/oauth2callback", response_class=HTMLResponse)
async def google_calendar_oauth_callback(
    code: Optional[str] = Query(default=None),
    state: Optional[str] = Query(default=None),
    error: Optional[str] = Query(default=None),
):
    """Exchange the OAuth authorization code and display the refresh token once."""
    if error:
        return _oauth_result_page("Google authorization was not completed", f"Google returned: {error}")
    if not code or not state:
        return _oauth_result_page("Google authorization incomplete", "The callback did not contain both code and state. Start again at /google/auth.")
    try:
        config = _google_oauth_config()
    except HTTPException as exc:
        return _oauth_result_page("Server configuration problem", str(exc.detail))
    if not _verify_google_oauth_state(state, config["state_secret"]):
        return _oauth_result_page("Authorization state rejected", "The security state is invalid or expired. Start again at /google/auth.")

    form = {
        "code": code,
        "client_id": config["client_id"],
        "client_secret": config["client_secret"],
        "redirect_uri": config["redirect_uri"],
        "grant_type": "authorization_code",
    }
    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.post(GOOGLE_TOKEN_URL, data=form)
            payload = response.json()
    except (httpx.HTTPError, ValueError) as exc:
        return _oauth_result_page("Google token exchange failed", f"The server could not complete the token exchange: {type(exc).__name__}.")

    if response.is_error:
        error_description = payload.get("error_description") or payload.get("error") or "Unknown Google token error"
        return _oauth_result_page("Google token exchange failed", str(error_description))
    refresh_token = payload.get("refresh_token")
    if not refresh_token:
        return _oauth_result_page(
            "Google did not return a refresh token",
            "Try again from /google/auth. If Google still omits the token, remove this app's existing access in your Google Account security settings, then authorize again.",
        )
    return _oauth_result_page(
        "Google Calendar connected successfully",
        "Copy the refresh token below and add it to Render Environment as GOOGLE_CALENDAR_REFRESH_TOKEN. Then redeploy the service and test /calendar/status.",
        refresh_token=refresh_token,
    )


async def _google_calendar_access_token() -> str:
    config = _google_oauth_config()
    refresh_token = os.getenv("GOOGLE_CALENDAR_REFRESH_TOKEN", "").strip()
    if not refresh_token:
        raise HTTPException(
            status_code=503,
            detail="Google Calendar is not connected yet. Open /google/auth, authorize the calendar, then save GOOGLE_CALENDAR_REFRESH_TOKEN in Render Environment.",
        )
    form = {
        "client_id": config["client_id"],
        "client_secret": config["client_secret"],
        "refresh_token": refresh_token,
        "grant_type": "refresh_token",
    }
    try:
        async with httpx.AsyncClient(timeout=25.0) as client:
            response = await client.post(GOOGLE_TOKEN_URL, data=form)
            payload = response.json()
    except (httpx.HTTPError, ValueError) as exc:
        raise HTTPException(status_code=502, detail=f"Google token refresh request failed: {type(exc).__name__}.") from exc
    if response.is_error or not payload.get("access_token"):
        error = payload.get("error_description") or payload.get("error") or "Google did not return an access token"
        status = 401 if payload.get("error") == "invalid_grant" else 502
        raise HTTPException(status_code=status, detail=f"Google Calendar authorization failed: {error}")
    return payload["access_token"]


async def require_calendar_device_token(
    x_calendar_token: Optional[str] = Header(default=None, alias="X-Calendar-Token"),
):
    """Protect private calendar endpoints from public, unauthenticated access."""
    # Backward compatibility: this server intentionally does not impose a
    # minimum length on CALENDAR_ACCESS_TOKEN. It compares the exact value
    # received in X-Calendar-Token with the value stored in Render. The ESP32
    # sketch separately accepts the user's existing 10-character token.
    expected = os.getenv(CALENDAR_ACCESS_TOKEN_ENV, "").strip()
    if not expected:
        raise HTTPException(
            status_code=503,
            detail="Calendar endpoints are not enabled yet. Set CALENDAR_ACCESS_TOKEN in Render Environment.",
        )
    if not x_calendar_token or not hmac.compare_digest(x_calendar_token, expected):
        raise HTTPException(status_code=401, detail="Missing or invalid X-Calendar-Token header.")


@app.get("/calendar/status", dependencies=[Depends(require_calendar_device_token)])
async def google_calendar_status():
    """Verify that the saved Google Calendar refresh token can be used."""
    token = await _google_calendar_access_token()
    return {
        "status": "connected",
        "calendar": "primary",
        "access": "read-only",
        "scope": GOOGLE_CALENDAR_SCOPE,
        "token_refresh": "successful",
    }


def _calendar_clean_text(value: Optional[str]) -> str:
    if not value:
        return ""
    text = str(value)
    text = re.sub(r"(?i)<br\s*/?>", "\n", text)
    text = re.sub(r"(?i)</(?:p|div|li|tr|h[1-6])\s*>", "\n", text)
    text = re.sub(r"<[^>]*>", " ", text)
    text = html_lib.unescape(text)
    text = re.sub(r"https?://\S+", "קישור מצורף", text)
    text = re.sub(r"[ \t\f\v]+", " ", text)
    text = re.sub(r"\s*\n\s*", " ", text)
    return text.strip()


def _calendar_parse_datetime(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    tz = ZoneInfo(LOCATION["timezone"])
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=tz)
    return parsed.astimezone(tz)


def _hebrew_weekday(value: date) -> str:
    return {
        0: "יום שני", 1: "יום שלישי", 2: "יום רביעי",
        3: "יום חמישי", 4: "יום שישי", 5: "יום שבת", 6: "יום ראשון",
    }[value.weekday()]


def _normalize_google_event(event: dict) -> Optional[dict]:
    if event.get("status") == "cancelled":
        return None
    start = event.get("start") or {}
    title = _calendar_clean_text(event.get("summary")) or "אירוע ללא כותרת"
    description = _calendar_clean_text(event.get("description"))
    if "dateTime" in start:
        start_dt = _calendar_parse_datetime(start["dateTime"])
        event_date = start_dt.date()
        time_text = start_dt.strftime("%H:%M")
        all_day = False
        event_start_at = start_dt
    elif "date" in start:
        event_date = date.fromisoformat(start["date"])
        time_text = None
        all_day = True
        event_start_at = None
    else:
        return None
    return {
        "id": event.get("id"),
        "title": title,
        "description": description,
        "date": event_date.isoformat(),
        "weekday_he": _hebrew_weekday(event_date),
        "time": time_text,
        "all_day": all_day,
        "start_at": event_start_at.isoformat() if event_start_at else None,
    }


async def _google_list_calendar_events(start: datetime, end: datetime) -> list[dict]:
    access_token = await _google_calendar_access_token()
    headers = {"Authorization": f"Bearer {access_token}"}
    params = {
        "timeMin": start.isoformat(timespec="seconds"),
        "timeMax": end.isoformat(timespec="seconds"),
        "singleEvents": "true",
        "orderBy": "startTime",
        "maxResults": 2500,
        "timeZone": LOCATION["timezone"],
    }
    raw_events: list[dict] = []
    page_token = None
    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            while True:
                page_params = dict(params)
                if page_token:
                    page_params["pageToken"] = page_token
                response = await client.get(GOOGLE_EVENTS_URL, headers=headers, params=page_params)
                response.raise_for_status()
                payload = response.json()
                raw_events.extend(payload.get("items", []))
                page_token = payload.get("nextPageToken")
                if not page_token:
                    break
    except httpx.HTTPStatusError as exc:
        try:
            detail = exc.response.json()
        except ValueError:
            detail = exc.response.text[:500]
        status = 401 if exc.response.status_code == 401 else 502
        raise HTTPException(status_code=status, detail={"source": "Google Calendar", "error": detail}) from exc
    except (httpx.HTTPError, ValueError) as exc:
        raise HTTPException(status_code=502, detail=f"Google Calendar request failed: {type(exc).__name__}: {str(exc)[:250]}") from exc

    normalized = [_normalize_google_event(item) for item in raw_events]
    return [item for item in normalized if item is not None]


async def _next_shabbat_candle_lighting(now: datetime) -> datetime:
    """Find the next candle-lighting event strictly after now using Hebcal."""
    local_now = now.astimezone(ZoneInfo(LOCATION["timezone"]))
    for offset in range(0, 9):
        query_date = local_now.date() + timedelta(days=offset)
        shabbat = await fetch_shabbat_data(query_date)
        future = []
        for event in shabbat.get("candle_lighting", []):
            value = event.get("date")
            if not value:
                continue
            candle_dt = _calendar_parse_datetime(value)
            if candle_dt > local_now:
                future.append(candle_dt)
        if future:
            return min(future)
    raise HTTPException(status_code=502, detail="Hebcal did not return an upcoming candle-lighting time in the next 8 days.")


async def fetch_calendar_today() -> dict:
    tz = ZoneInfo(LOCATION["timezone"])
    now = datetime.now(tz)
    start = datetime.combine(now.date(), datetime.min.time(), tzinfo=tz)
    end = start + timedelta(days=1)
    events = await _google_list_calendar_events(start, end)
    return {
        "status": "ok",
        "calendar": "primary",
        "location_timezone": LOCATION["timezone"],
        "date": now.date().isoformat(),
        "range_start": start.isoformat(),
        "range_end_exclusive": end.isoformat(),
        "event_count": len(events),
        "events": events,
    }


async def fetch_calendar_until_shabbat() -> dict:
    tz = ZoneInfo(LOCATION["timezone"])
    now = datetime.now(tz)
    candle = await _next_shabbat_candle_lighting(now)
    events = await _google_list_calendar_events(now, candle)
    return {
        "status": "ok",
        "calendar": "primary",
        "location_timezone": LOCATION["timezone"],
        "range_start": now.isoformat(),
        "until_shabbat_candle_lighting": candle.isoformat(),
        "event_count": len(events),
        "events": events,
    }


async def build_calendar_message(mode: str) -> dict:
    tz = ZoneInfo(LOCATION["timezone"])
    if mode == "today":
        data = await fetch_calendar_today()
        day = datetime.now(tz).date()
        parts = [f"אלה האירועים וההודעות הרשומים ביומן Google שלך להיום, {_hebrew_weekday(day)}, {day.strftime('%d/%m/%Y')}."]
        if not data["events"]:
            parts.append("לא נמצאו אירועים ביומן להיום.")
        for index, event in enumerate(data["events"], start=1):
            when = "לאורך כל היום" if event["all_day"] else f"בשעה {event['time']}"
            parts.append(f"אירוע מספר {index}, {when}. {event['title']}.")
            if event["description"]:
                parts.append(f"בהודעה או בתיאור האירוע נכתב: {event['description']}.")
        parts.append("אלה כל האירועים שנמצאו ביומן להיום.")
        return {"status": "ok", "mode": mode, "event_count": data["event_count"], "events": data["events"], "text": " ".join(parts)}

    if mode == "until_shabbat":
        data = await fetch_calendar_until_shabbat()
        candle = _calendar_parse_datetime(data["until_shabbat_candle_lighting"])
        parts = [
            "אלה האירועים וההודעות העתידיים הרשומים ביומן Google שלך, מעכשיו ועד כניסת השבת הקרובה.",
            f"כניסת השבת ביום {_hebrew_weekday(candle.date())}, בשעה {candle.strftime('%H:%M')}.",
        ]
        if not data["events"]:
            parts.append("לא נמצאו אירועים נוספים ביומן עד כניסת השבת.")
        for index, event in enumerate(data["events"], start=1):
            event_day = date.fromisoformat(event["date"])
            date_phrase = f"{_hebrew_weekday(event_day)}, {event_day.strftime('%d/%m')}"
            when = "לאורך כל היום" if event["all_day"] else f"בשעה {event['time']}"
            parts.append(f"אירוע מספר {index}, ביום {date_phrase}, {when}. {event['title']}.")
            if event["description"]:
                parts.append(f"בהודעה או בתיאור האירוע נכתב: {event['description']}.")
        parts.append("סיימתי לעבור על האירועים עד כניסת השבת.")
        return {
            "status": "ok", "mode": mode, "event_count": data["event_count"],
            "until_shabbat_candle_lighting": data["until_shabbat_candle_lighting"],
            "events": data["events"], "text": " ".join(parts),
        }
    raise HTTPException(status_code=400, detail="Unknown calendar reading mode.")


@app.get("/calendar/today", dependencies=[Depends(require_calendar_device_token)])
async def get_calendar_today():
    """Return all primary-calendar events for the current local calendar day."""
    return await fetch_calendar_today()


@app.get("/calendar/today/message", dependencies=[Depends(require_calendar_device_token)])
async def get_calendar_today_message():
    return await build_calendar_message("today")


@app.get("/calendar/until-shabbat", dependencies=[Depends(require_calendar_device_token)])
async def get_calendar_until_shabbat():
    """Return upcoming primary-calendar events from now until next candle lighting."""
    return await fetch_calendar_until_shabbat()


@app.get("/calendar/until-shabbat/message", dependencies=[Depends(require_calendar_device_token)])
async def get_calendar_until_shabbat_message():
    return await build_calendar_message("until_shabbat")


# Calendar audio jobs use the same Gemini source PCM and ESP32 conversion as
# the existing Shabbat, weather, and zmanim features. Each mode has its own cache.
_calendar_audio_jobs = {
    "today": {
        "lock": asyncio.Lock(), "task": None, "task_key": None,
        "pcm": None, "source_pcm": None, "cache_key": None, "cache_at": None, "message": None,
        "state": {"status": "idle", "error": None},
    },
    "until_shabbat": {
        "lock": asyncio.Lock(), "task": None, "task_key": None,
        "pcm": None, "source_pcm": None, "cache_key": None, "cache_at": None, "message": None,
        "state": {"status": "idle", "error": None},
    },
}


def _calendar_audio_cache_fresh(job: dict, key: str) -> bool:
    if not job["pcm"] or job["cache_key"] != key or not job["cache_at"]:
        return False
    age = (datetime.now(ZoneInfo(LOCATION["timezone"])) - job["cache_at"]).total_seconds()
    return age < GOOGLE_CALENDAR_AUDIO_TTL_SECONDS


async def _run_calendar_audio_job(mode: str, message: dict, key: str):
    job = _calendar_audio_jobs[mode]
    started = datetime.now(ZoneInfo(LOCATION["timezone"]))
    try:
        job["state"] = {"status": "generating", "phase": "gemini_tts", "error": None, "mode": mode}
        source_pcm = await generate_gemini_pcm(message["text"])
        job["state"] = {"status": "generating", "phase": "pcm_conversion", "error": None, "mode": mode}
        esp32_pcm = await asyncio.to_thread(convert_pcm_24k_s16_to_16k_u8, source_pcm)
        job["source_pcm"] = source_pcm
        job["pcm"] = esp32_pcm
        job["cache_key"] = key
        job["cache_at"] = datetime.now(ZoneInfo(LOCATION["timezone"]))
        job["state"] = {
            "status": "ready", "phase": "ready", "error": None, "mode": mode,
            "event_count": message.get("event_count", 0),
            "duration_seconds": round(len(esp32_pcm) / 16000.0, 2),
            "generation_seconds": round((job["cache_at"] - started).total_seconds(), 2),
            "cache_ttl_minutes": GOOGLE_CALENDAR_AUDIO_TTL_SECONDS / 60,
        }
        return source_pcm, esp32_pcm
    except HTTPException as exc:
        job["state"] = {"status": "error", "mode": mode, "error": str(exc.detail)[:700]}
        return None
    except Exception as exc:
        job["state"] = {
            "status": "error", "mode": mode,
            "error": f"Calendar audio generation failed: {type(exc).__name__}: {str(exc)[:300]}",
        }
        return None


async def _get_or_start_calendar_audio(mode: str, message: dict):
    job = _calendar_audio_jobs[mode]
    key = hashlib.sha256(message["text"].encode("utf-8")).hexdigest()
    async with job["lock"]:
        if _calendar_audio_cache_fresh(job, key):
            job["state"] = {**job["state"], "status": "ready", "error": None}
            return (job["source_pcm"], job["pcm"]), None, True
        if job["task"] is not None and not job["task"].done() and job["task_key"] == key:
            return None, job["task"], False
        job["task_key"] = key
        job["message"] = message
        job["state"] = {"status": "generating", "mode": mode, "error": None}
        job["task"] = asyncio.create_task(_run_calendar_audio_job(mode, message, key))
        return None, job["task"], False


async def _prepare_calendar_audio(mode: str) -> dict:
    message = await build_calendar_message(mode)
    cached, task, was_cached = await _get_or_start_calendar_audio(mode, message)
    state = dict(_calendar_audio_jobs[mode]["state"])
    return {
        **state,
        "status": "ready" if was_cached else state.get("status", "generating"),
        "cached": was_cached,
        "event_count": message.get("event_count", 0),
    }


async def _get_calendar_audio(mode: str) -> tuple[dict, bytes, bytes]:
    job = _calendar_audio_jobs[mode]
    # Prefer the exact recording prepared by the preceding /prepare + /status flow.
    if job["task"] is not None and not job["task"].done():
        pair = await job["task"]
        if not pair:
            raise HTTPException(status_code=502, detail={"error": "Google Calendar audio generation failed.", **job["state"]})
        return job["message"], pair[0], pair[1]
    if job["state"].get("status") == "ready" and job["cache_at"] is not None:
        age = (datetime.now(ZoneInfo(LOCATION["timezone"])) - job["cache_at"]).total_seconds()
        if age < GOOGLE_CALENDAR_AUDIO_TTL_SECONDS and job["source_pcm"] and job["pcm"]:
            return job["message"], job["source_pcm"], job["pcm"]

    message = await build_calendar_message(mode)
    cached, task, was_cached = await _get_or_start_calendar_audio(mode, message)
    if was_cached:
        return message, cached[0], cached[1]
    if task is None:
        raise HTTPException(status_code=503, detail="Google Calendar audio generation did not start.")
    pair = await task
    if not pair:
        raise HTTPException(status_code=502, detail={"error": "Google Calendar audio generation failed.", **job["state"]})
    return message, pair[0], pair[1]


@app.get("/calendar/today/prepare", dependencies=[Depends(require_calendar_device_token)])
async def prepare_calendar_today_audio():
    """Start asynchronous TTS generation for today's calendar messages."""
    return await _prepare_calendar_audio("today")


@app.get("/calendar/today/status", dependencies=[Depends(require_calendar_device_token)])
async def calendar_today_audio_status():
    return dict(_calendar_audio_jobs["today"]["state"])


@app.get("/calendar/today/tts", response_class=Response, responses={200: {"content": {"audio/wav": {}}, "description": "Today's Google Calendar messages as Hebrew WAV."}}, dependencies=[Depends(require_calendar_device_token)])
async def get_calendar_today_tts():
    message, source_pcm, esp32_pcm = await _get_calendar_audio("today")
    return Response(content=pcm_to_wav(source_pcm), media_type="audio/wav", headers={"Content-Disposition": 'inline; filename="google_calendar_today.wav"', "Cache-Control": "no-store"})


@app.get("/calendar/today/tts/esp32", response_class=Response, responses={200: {"content": {"application/octet-stream": {}}, "description": "Today's Google Calendar messages as raw ESP32 PCM."}}, dependencies=[Depends(require_calendar_device_token)])
async def get_calendar_today_tts_esp32():
    message, source_pcm, esp32_pcm = await _get_calendar_audio("today")
    return Response(content=esp32_pcm, media_type="application/octet-stream", headers={"Content-Disposition": 'attachment; filename="google_calendar_today_16000_mono_u8.pcm"', "Cache-Control": "no-store", "X-Audio-Format": "PCM unsigned 8-bit mono 16000 Hz"})


@app.get("/calendar/until-shabbat/prepare", dependencies=[Depends(require_calendar_device_token)])
async def prepare_calendar_until_shabbat_audio():
    """Start asynchronous TTS generation for all calendar messages until Shabbat."""
    return await _prepare_calendar_audio("until_shabbat")


@app.get("/calendar/until-shabbat/status", dependencies=[Depends(require_calendar_device_token)])
async def calendar_until_shabbat_audio_status():
    return dict(_calendar_audio_jobs["until_shabbat"]["state"])


@app.get("/calendar/until-shabbat/tts", response_class=Response, responses={200: {"content": {"audio/wav": {}}, "description": "Google Calendar messages until Shabbat as Hebrew WAV."}}, dependencies=[Depends(require_calendar_device_token)])
async def get_calendar_until_shabbat_tts():
    message, source_pcm, esp32_pcm = await _get_calendar_audio("until_shabbat")
    return Response(content=pcm_to_wav(source_pcm), media_type="audio/wav", headers={"Content-Disposition": 'inline; filename="google_calendar_until_shabbat.wav"', "Cache-Control": "no-store"})


@app.get("/calendar/until-shabbat/tts/esp32", response_class=Response, responses={200: {"content": {"application/octet-stream": {}}, "description": "Google Calendar messages until Shabbat as raw ESP32 PCM."}}, dependencies=[Depends(require_calendar_device_token)])
async def get_calendar_until_shabbat_tts_esp32():
    message, source_pcm, esp32_pcm = await _get_calendar_audio("until_shabbat")
    return Response(content=esp32_pcm, media_type="application/octet-stream", headers={"Content-Disposition": 'attachment; filename="google_calendar_until_shabbat_16000_mono_u8.pcm"', "Cache-Control": "no-store", "X-Audio-Format": "PCM unsigned 8-bit mono 16000 Hz"})

# ---------------------------
# V20 DATABASE CONNECTIVITY CHECK (temporary diagnostic)
# ---------------------------

def _check_neon_database_sync() -> dict:
    """Run a minimal PostgreSQL connectivity check without exposing credentials."""
    database_url = os.getenv("DATABASE_URL", "").strip()
    if not database_url:
        raise HTTPException(
            status_code=503,
            detail="DATABASE_URL is not configured in the server environment.",
        )

    try:
        # The Neon connection string includes its SSL requirements.
        with psycopg.connect(database_url, connect_timeout=8) as connection:
            with connection.cursor() as cursor:
                cursor.execute("SELECT 1")
                result = cursor.fetchone()
                cursor.execute("SHOW server_version")
                server_version = cursor.fetchone()[0]
        if not result or result[0] != 1:
            raise RuntimeError("Unexpected database test result")
        return {
            "status": "connected",
            "database": "Neon PostgreSQL",
            "test_query": "SELECT 1",
            "test_result": result[0],
            "postgresql_version": server_version,
        }
    except HTTPException:
        raise
    except Exception as exc:
        # Do not return the exception text: connection errors can contain
        # host, username, or other connection details.
        raise HTTPException(
            status_code=503,
            detail={
                "status": "connection_failed",
                "error_type": type(exc).__name__,
                "message": "Could not connect to Neon PostgreSQL. Check DATABASE_URL and Neon availability.",
            },
        ) from exc


@app.get("/v20/db-test", dependencies=[Depends(require_calendar_device_token)])
async def v20_database_connectivity_test():
    """Temporarily verify Neon connectivity; protected by the existing device token."""
    return await asyncio.to_thread(_check_neon_database_sync)



# ---------------------------
# V20 TASK API (initial database-backed task management)
# ---------------------------

V20_TASK_STATUSES = {
    "pending", "preparing", "ready", "downloaded", "completed",
    "failed", "needs_confirmation", "cancelled",
}


async def require_v20_device_token(
    x_v20_device_token: Optional[str] = Header(default=None, alias="X-V20-Device-Token"),
):
    """Protect V20 device/task APIs with a dedicated token, separate from Calendar OAuth/token."""
    expected = os.getenv("V20_DEVICE_TOKEN", "").strip()
    if not expected:
        raise HTTPException(
            status_code=503,
            detail="V20 API is not enabled. Set V20_DEVICE_TOKEN in Render Environment.",
        )
    if not x_v20_device_token or not hmac.compare_digest(x_v20_device_token, expected):
        raise HTTPException(status_code=401, detail="Missing or invalid X-V20-Device-Token header.")


class V20TaskCreate(BaseModel):
    calendar_id: str = Field(default="primary", min_length=1, max_length=512)
    calendar_event_id: str = Field(min_length=1, max_length=1024)
    instruction: str = Field(min_length=1, max_length=12000)
    event_start_at: Optional[datetime] = None
    scheduled_at: datetime
    timezone: str = Field(default="Asia/Jerusalem", min_length=1, max_length=100)
    parsed_action: Optional[dict] = None


class V20TaskPatch(BaseModel):
    status: Optional[str] = None
    audio_filename: Optional[str] = Field(default=None, max_length=1024)
    audio_format: Optional[str] = Field(default=None, max_length=100)
    audio_size_bytes: Optional[int] = Field(default=None, ge=0)
    audio_sha256: Optional[str] = Field(default=None, max_length=128)
    duration_seconds: Optional[float] = Field(default=None, ge=0)
    downloaded_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    last_error: Optional[str] = Field(default=None, max_length=4000)


class V20TaskEvent(BaseModel):
    """Idempotent device event. The ESP32 reuses event_id when retrying a report."""
    event_id: UUID
    event_type: str = Field(min_length=1, max_length=50)
    details: Optional[dict] = None


def _v20_task_row_to_dict(cursor, row) -> dict:
    return {column.name: value for column, value in zip(cursor.description, row)}


def _v20_db_connect():
    database_url = os.getenv("DATABASE_URL", "").strip()
    if not database_url:
        raise HTTPException(status_code=503, detail="DATABASE_URL is not configured.")
    return psycopg.connect(database_url, connect_timeout=8)


def _v20_create_task_sync(payload: dict) -> dict:
    try:
        # Validate the requested IANA timezone before storing it.
        ZoneInfo(payload["timezone"])
        with _v20_db_connect() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    """
                    INSERT INTO tasks (
                        calendar_id, calendar_event_id, instruction,
                        event_start_at, scheduled_at, timezone, parsed_action, status
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, 'pending')
                    ON CONFLICT (calendar_event_id) DO NOTHING
                    RETURNING *
                    """,
                    (
                        payload["calendar_id"], payload["calendar_event_id"],
                        payload["instruction"], payload.get("event_start_at"),
                        payload["scheduled_at"], payload["timezone"],
                        Jsonb(payload["parsed_action"]) if payload.get("parsed_action") is not None else None,
                    ),
                )
                row = cursor.fetchone()
                created = row is not None
                if row is None:
                    cursor.execute(
                        "SELECT * FROM tasks WHERE calendar_event_id = %s",
                        (payload["calendar_event_id"],),
                    )
                    row = cursor.fetchone()
                if row is None:
                    raise RuntimeError("Task insert conflict occurred but existing task was not found.")
                result = _v20_task_row_to_dict(cursor, row)
                result["created"] = created
                return result
    except HTTPException:
        raise
    except Exception as exc:
        if isinstance(exc, ValueError):
            raise HTTPException(status_code=400, detail="Invalid timezone. Use an IANA timezone such as Asia/Jerusalem.") from exc
        raise HTTPException(status_code=503, detail={"error": "task_database_operation_failed", "type": type(exc).__name__}) from exc


def _v20_list_tasks_sync(status: Optional[str], limit: int, offset: int) -> list:
    try:
        with _v20_db_connect() as connection:
            with connection.cursor() as cursor:
                if status:
                    cursor.execute(
                        "SELECT * FROM tasks WHERE status = %s ORDER BY scheduled_at ASC LIMIT %s OFFSET %s",
                        (status, limit, offset),
                    )
                else:
                    cursor.execute(
                        "SELECT * FROM tasks ORDER BY scheduled_at ASC LIMIT %s OFFSET %s",
                        (limit, offset),
                    )
                return [_v20_task_row_to_dict(cursor, row) for row in cursor.fetchall()]
    except Exception as exc:
        raise HTTPException(status_code=503, detail={"error": "task_database_operation_failed", "type": type(exc).__name__}) from exc


def _v20_get_task_sync(task_id: UUID) -> Optional[dict]:
    try:
        with _v20_db_connect() as connection:
            with connection.cursor() as cursor:
                cursor.execute("SELECT * FROM tasks WHERE task_id = %s", (task_id,))
                row = cursor.fetchone()
                return _v20_task_row_to_dict(cursor, row) if row else None
    except Exception as exc:
        raise HTTPException(status_code=503, detail={"error": "task_database_operation_failed", "type": type(exc).__name__}) from exc


def _v20_save_analysis_sync(task_id: UUID, analysis: dict, new_status: str) -> Optional[dict]:
    """Persist Gemini's structured analysis without overwriting Calendar metadata."""
    if new_status not in {"pending", "needs_confirmation"}:
        raise HTTPException(status_code=400, detail="Invalid analysis status.")

    try:
        with _v20_db_connect() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    """
                    UPDATE tasks
                    SET parsed_action =
                        COALESCE(parsed_action, '{}'::jsonb)
                        || jsonb_build_object(
                            'analysis', %s::jsonb,
                            'analysis_retry_count', 0,
                            'analysis_last_error', NULL
                        ),
                        status = %s,
                        last_error = NULL,
                        updated_at = NOW()
                    WHERE task_id = %s
                    RETURNING *
                    """,
                    (json.dumps(analysis, ensure_ascii=False), new_status, task_id),
                )
                row = cursor.fetchone()
                return _v20_task_row_to_dict(cursor, row) if row else None
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail={
                "error": "task_analysis_persistence_failed",
                "type": type(exc).__name__,
            },
        ) from exc


def _v20_patch_task_sync(task_id: UUID, changes: dict) -> Optional[dict]:
    allowed = {
        "status", "audio_filename", "audio_format", "audio_size_bytes",
        "audio_sha256", "duration_seconds", "downloaded_at", "completed_at", "last_error",
    }
    changes = {key: value for key, value in changes.items() if key in allowed}
    if "status" in changes and changes["status"] not in V20_TASK_STATUSES:
        raise HTTPException(status_code=400, detail="Invalid task status.")
    if not changes:
        raise HTTPException(status_code=400, detail="No supported task fields were supplied.")

    try:
        with _v20_db_connect() as connection:
            with connection.cursor() as cursor:
                # Serialize status changes so concurrent requests cannot move a task
                # backwards or overwrite a terminal state.
                cursor.execute("SELECT status FROM tasks WHERE task_id = %s FOR UPDATE", (task_id,))
                current = cursor.fetchone()
                if current is None:
                    return None
                current_status = current[0]
                requested_status = changes.get("status")
                if requested_status is not None:
                    allowed_transitions = {
                        "ready": {"downloaded"},
                        "downloaded": {"completed", "failed"},
                        "completed": set(),
                        "cancelled": set(),
                    }
                    if requested_status != current_status and requested_status not in allowed_transitions.get(current_status, set()):
                        raise HTTPException(
                            status_code=409,
                            detail={
                                "error": "invalid_task_status_transition",
                                "current_status": current_status,
                                "requested_status": requested_status,
                            },
                        )

                assignments = [f"{column} = %s" for column in changes]
                values = list(changes.values())
                if changes.get("status") == "downloaded" and "downloaded_at" not in changes:
                    assignments.append("downloaded_at = COALESCE(downloaded_at, NOW())")
                if changes.get("status") == "completed" and "completed_at" not in changes:
                    assignments.append("completed_at = COALESCE(completed_at, NOW())")
                assignments.append("updated_at = NOW()")
                values.append(task_id)
                sql = f"UPDATE tasks SET {', '.join(assignments)} WHERE task_id = %s RETURNING *"
                cursor.execute(sql, values)
                row = cursor.fetchone()
                return _v20_task_row_to_dict(cursor, row) if row else None
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=503, detail={"error": "task_database_operation_failed", "type": type(exc).__name__}) from exc


def _v20_increment_download_attempt_sync(task_id: UUID) -> Optional[str]:
    """Count every authenticated download request for an existing task, including rejected attempts."""
    try:
        with _v20_db_connect() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    "UPDATE tasks SET download_attempts = download_attempts + 1, updated_at = NOW() "
                    "WHERE task_id = %s RETURNING status",
                    (task_id,),
                )
                row = cursor.fetchone()
                return row[0] if row else None
    except Exception as exc:
        raise HTTPException(status_code=503, detail={"error": "download_attempt_counter_failed", "type": type(exc).__name__}) from exc


def _v20_record_task_event_sync(task_id: UUID, event: dict) -> dict:
    """Persist an idempotent device event and increment playback attempts exactly once."""
    if event.get("event_type") != "playback_started":
        raise HTTPException(status_code=400, detail="Unsupported task event. Allowed event_type: playback_started.")
    try:
        with _v20_db_connect() as connection:
            with connection.cursor() as cursor:
                cursor.execute("SELECT status FROM tasks WHERE task_id = %s FOR UPDATE", (task_id,))
                task = cursor.fetchone()
                if task is None:
                    return {"found": False}

                cursor.execute(
                    """
                    INSERT INTO v20_task_events (event_id, task_id, event_type, details)
                    VALUES (%s, %s, %s, %s)
                    ON CONFLICT (event_id) DO NOTHING
                    RETURNING event_id
                    """,
                    (event["event_id"], task_id, event["event_type"], Jsonb(event.get("details") or {})),
                )
                inserted = cursor.fetchone()
                if inserted is None:
                    cursor.execute(
                        "SELECT task_id, event_type FROM v20_task_events WHERE event_id = %s",
                        (event["event_id"],),
                    )
                    prior = cursor.fetchone()
                    if prior is None or prior[0] != task_id or prior[1] != event["event_type"]:
                        raise HTTPException(status_code=409, detail="event_id_conflict")
                    cursor.execute("SELECT playback_attempts FROM tasks WHERE task_id = %s", (task_id,))
                    attempts = cursor.fetchone()[0]
                    return {"found": True, "duplicate": True, "playback_attempts": attempts}

                if task[0] != "downloaded":
                    raise HTTPException(
                        status_code=409,
                        detail={"error": "playback_event_requires_downloaded_task", "current_status": task[0]},
                    )

                cursor.execute(
                    "UPDATE tasks SET playback_attempts = playback_attempts + 1, updated_at = NOW() "
                    "WHERE task_id = %s RETURNING playback_attempts",
                    (task_id,),
                )
                attempts = cursor.fetchone()[0]
                return {"found": True, "duplicate": False, "playback_attempts": attempts}
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=503, detail={"error": "task_event_record_failed", "type": type(exc).__name__}) from exc


@app.get("/v20/health", dependencies=[Depends(require_v20_device_token)])
async def v20_health():
    """Check V20 API and database availability."""
    result = await asyncio.to_thread(_check_neon_database_sync)
    return {"status": "ok", "v20": "ready", "database": result}


@app.post("/v20/tasks", dependencies=[Depends(require_v20_device_token)])
async def v20_create_task(payload: V20TaskCreate):
    """Create a Calendar-derived task; repeated event IDs return the existing task."""
    result = await asyncio.to_thread(_v20_create_task_sync, payload.model_dump())
    return result


@app.get("/v20/tasks", dependencies=[Depends(require_v20_device_token)])
async def v20_list_tasks(
    status: Optional[str] = Query(default=None),
    limit: int = Query(default=50, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
):
    """List tasks, optionally filtered by status."""
    if status is not None and status not in V20_TASK_STATUSES:
        raise HTTPException(status_code=400, detail="Invalid task status.")
    items = await asyncio.to_thread(_v20_list_tasks_sync, status, limit, offset)
    return {"count": len(items), "limit": limit, "offset": offset, "tasks": items}


@app.get("/v20/tasks/{task_id}", dependencies=[Depends(require_v20_device_token)])
async def v20_get_task(task_id: UUID):
    result = await asyncio.to_thread(_v20_get_task_sync, task_id)
    if result is None:
        raise HTTPException(status_code=404, detail="Task not found.")
    return result


def _v20_record_analysis_failure_sync(task_id: UUID, message: str) -> dict:
    """Persist an ANALYZE failure and return an explicit persistence result for diagnostics."""
    safe_message = str(message)[:4000]
    try:
        with _v20_db_connect() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    """
                    UPDATE public.tasks
                    SET parsed_action =
                            COALESCE(parsed_action, '{}'::jsonb)
                            || jsonb_build_object(
                                'analysis_retry_count',
                                CASE
                                    WHEN COALESCE(parsed_action->>'analysis_retry_count', '') ~ '^[0-9]+$'
                                    THEN (parsed_action->>'analysis_retry_count')::integer + 1
                                    ELSE 1
                                END,
                                'analysis_last_error', %s::text,
                                'analysis_last_attempt_at', NOW()::text
                            ),
                        last_error = %s::text,
                        updated_at = NOW()
                    WHERE task_id = %s::uuid
                    RETURNING
                        (parsed_action->>'analysis_retry_count')::integer,
                        parsed_action->>'analysis_last_error',
                        last_error,
                        updated_at
                    """,
                    (safe_message, safe_message, task_id),
                )
                row = cursor.fetchone()
                if row is None:
                    result = {"saved": False, "retry_count": None, "error": "task_not_found"}
                    print(f"[V20_ANALYSIS_PERSISTENCE] task_id={task_id} result={result}", flush=True)
                    return result
                result = {
                    "saved": True,
                    "retry_count": int(row[0]),
                    "analysis_last_error": row[1],
                    "last_error": row[2],
                    "updated_at": row[3].isoformat() if row[3] else None,
                }
                print(f"[V20_ANALYSIS_PERSISTENCE] task_id={task_id} result={result}", flush=True)
                return result
    except Exception as exc:
        # Preserve the original Gemini/API error, but never hide a failed DB write.
        result = {"saved": False, "retry_count": None, "error": type(exc).__name__, "message": str(exc)[:1000]}
        print(f"[V20_ANALYSIS_PERSISTENCE_ERROR] task_id={task_id} result={result}", flush=True)
        return result


@app.post("/v20/tasks/{task_id}/analyze", dependencies=[Depends(require_v20_device_token)])
async def v20_analyze_task(task_id: UUID):
    """Analyze a Calendar request using Gemini; planning only, with no execution or TTS."""
    task = await asyncio.to_thread(_v20_get_task_sync, task_id)
    if task is None:
        raise HTTPException(status_code=404, detail="Task not found.")

    if task.get("status") not in {"pending", "needs_confirmation"}:
        raise HTTPException(
            status_code=409,
            detail=f"Task cannot be analyzed in status '{task.get('status')}'.",
        )

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise HTTPException(status_code=503, detail="GEMINI_API_KEY is not configured.")

    event_start = task.get("event_start_at")
    scheduled = task.get("scheduled_at")
    event_start_text = event_start.isoformat() if event_start else None
    scheduled_text = scheduled.isoformat() if scheduled else None

    prompt = f"""You are the request-understanding and planning engine of Shabbat Voice V20.

Analyze the user's Hebrew or multilingual instruction. Do not execute anything and do not generate audio.
Return one valid JSON object only.

USER INSTRUCTION:
{task['instruction']}

CALENDAR EVENT START:
{event_start_text}

SCHEDULED EXECUTION TIME:
{scheduled_text}

TIMEZONE:
{task.get('timezone', 'Asia/Jerusalem')}

SUPPORTED EXECUTABLE REQUEST TYPES:
A. DATE-SPECIFIC WEATHER FORECAST READ ALOUD:
   - intent: "get_weather_forecast_and_read_aloud"
   - parameters: date (YYYY-MM-DD), location (use the configured default location unless the user explicitly specifies it), read_aloud=true
   - required_services: ["weather_service", "tts_service"]
B. MAGEN AVRAHAM ZMANIM (ONE OR MORE TIMES, OR ALL TIMES) READ ALOUD:
   - intent: "get_zmanim"
   - parameters.date: date in YYYY-MM-DD format; resolve words such as today/tomorrow relative to Asia/Jerusalem.
   - parameters.zmanim: an array containing ONLY canonical keys from this exact allow-list:
     ["alot_hashachar", "sunrise", "sof_zman_shema_mga", "chatzot", "mincha_gedola_mga", "mincha_ketana_mga", "plag_hamincha_mga", "sunset", "tzeit_hakochavim"]
   - Select only the requested times. If the user asks for all daily zmanim, include all nine keys in the array.
   - parameters.method: "magen_avraham_72"; parameters.location: configured default location; parameters.read_aloud=true.
   - required_services: ["zmanim_service"]
   - Do not create separate intents for individual zmanim. Use "get_zmanim" for a single time, multiple times, or all times.
   - For backward compatibility, the executor also recognizes older saved intent "get_tzait_hakochavim" with parameters.zman="tzeit_hakochavim".
C. PLAY USER-PROVIDED TEXT ALOUD:
   - intent: "play_custom_text"
   - parameters.text: the exact text the user asked to hear; preserve its language and wording.
   - parameters.read_aloud=true
   - required_services: ["tts_service"]
   - Do not add weather or zmanim services, do not rewrite or summarize the text, and do not invent extra spoken content.

IMPORTANT RULES:
1. Understand natural language; do not restrict requests to a fixed command list, but only identify executable services that actually exist above or in the server.
2. Identify existing server services, content generation, or combinations of services that may be needed.
3. Do not invent services, APIs, capabilities, dates, or successful actions.
4. Do not change the scheduled execution time.
5. If the requested time conflicts with Calendar event time, or timing is ambiguous, set clarification_needed=true.
6. Routine, clear, low-risk requests may be planned without confirmation.
7. Critical, destructive, costly, privacy-sensitive, or external actions require_confirmation=true.
8. If information is missing, ask one short, specific clarification question.
9. This stage only creates a plan. No service may be called here.
10. When a user requests one or more zmanim, never silently replace the requested subset with all times; only use all nine when the user explicitly asks for all daily zmanim.

Return a JSON object with these fields:
{{
  "intent": "short descriptive intent",
  "language": "he",
  "user_instruction_summary": "short summary",
  "parameters": {{}},
  "required_services": [],
  "execution_plan": [
    {{"step": 1, "action": "planned step description", "service": "service name or content_generation"}}
  ],
  "requires_confirmation": false,
  "clarification_needed": false,
  "clarification_question": null,
  "safety_reason": null
}}
"""

    request_body = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.2,
            "responseMimeType": "application/json",
        },
    }
    headers = {
        "x-goog-api-key": api_key,
        "Content-Type": "application/json",
        "Accept": "application/json",
    }

    try:
        # Gemini request analysis: allow up to 180 seconds and retry one time
        # for temporary upstream availability/rate-limit HTTP errors.
        transient_status_codes = {429, 500, 502, 503, 504}
        async with httpx.AsyncClient(timeout=180.0) as client:
            for attempt in range(2):
                try:
                    response = await client.post(
                        GEMINI_REQUEST_URL,
                        headers=headers,
                        json=request_body,
                    )
                    response.raise_for_status()
                    break
                except httpx.TimeoutException:
                    # Do not retry a full 180-second timeout inside the same
                    # Render request; persist it through the existing handler.
                    raise
                except httpx.HTTPStatusError as retry_exc:
                    status_code = retry_exc.response.status_code
                    if attempt >= 1 or status_code not in transient_status_codes:
                        raise
                    print(
                        f"[V20_GEMINI_RETRY] task_id={task_id} "
                        f"reason=http_{status_code} retry=1/1 delay_seconds=3",
                        flush=True,
                    )
                    await asyncio.sleep(3)

            gemini_data = response.json()

        candidates = gemini_data.get("candidates", [])
        if not candidates:
            raise ValueError("Gemini returned no candidates.")
        parts = candidates[0].get("content", {}).get("parts", [])
        response_text = "".join(part.get("text", "") for part in parts).strip()
        if not response_text:
            raise ValueError("Gemini returned an empty response.")

        analysis = json.loads(response_text)
        required_fields = {
            "intent", "language", "user_instruction_summary", "parameters",
            "required_services", "execution_plan", "requires_confirmation",
            "clarification_needed",
        }
        if not isinstance(analysis, dict) or not required_fields.issubset(analysis):
            raise ValueError("Gemini response is missing required fields.")
        if not isinstance(analysis["parameters"], dict):
            raise ValueError("Invalid parameters object.")
        if not isinstance(analysis["required_services"], list):
            raise ValueError("Invalid required_services list.")
        if not isinstance(analysis["execution_plan"], list):
            raise ValueError("Invalid execution_plan list.")
        if not isinstance(analysis["requires_confirmation"], bool):
            raise ValueError("Invalid requires_confirmation value.")
        if not isinstance(analysis["clarification_needed"], bool):
            raise ValueError("Invalid clarification_needed value.")

        # Calendar timestamps remain authoritative; Gemini cannot alter them.
        analysis["calendar_context"] = {
            "event_start_at": event_start_text,
            "scheduled_at": scheduled_text,
            "timezone": task.get("timezone", "Asia/Jerusalem"),
        }
        needs_confirmation = (
            analysis["requires_confirmation"] or analysis["clarification_needed"]
        )
        new_status = "needs_confirmation" if needs_confirmation else "pending"

        saved_task = await asyncio.to_thread(
            _v20_save_analysis_sync, task_id, analysis, new_status
        )
        if saved_task is None:
            raise HTTPException(status_code=404, detail="Task not found.")

        return {
            "status": "ok",
            "model": GEMINI_REQUEST_MODEL,
            "task_id": str(task_id),
            "task_status": new_status,
            "analysis": analysis,
            "execution_performed": False,
            "audio_generated": False,
        }

    except HTTPException:
        raise
    except httpx.TimeoutException as exc:
        persistence = await asyncio.to_thread(
            _v20_record_analysis_failure_sync, task_id, "Gemini request timed out."
        )
        detail = {
            "error": "gemini_timeout",
            "message": "Gemini request timed out.",
            "analysis_error_saved": persistence.get("saved", False),
            "analysis_retry_count": persistence.get("retry_count"),
            "persistence_error": persistence.get("message") if not persistence.get("saved") else None,
        }
        raise HTTPException(status_code=504, detail=detail) from exc
    except httpx.HTTPStatusError as exc:
        detail = {"error": "gemini_request_failed", "http_status": exc.response.status_code}
        persistence = await asyncio.to_thread(
            _v20_record_analysis_failure_sync, task_id, json.dumps(detail, ensure_ascii=False)
        )
        detail["analysis_error_saved"] = persistence.get("saved", False)
        detail["analysis_retry_count"] = persistence.get("retry_count")
        if not persistence.get("saved"):
            detail["persistence_error"] = persistence.get("message")
        raise HTTPException(status_code=502, detail=detail) from exc
    except (ValueError, json.JSONDecodeError) as exc:
        detail = {"error": "gemini_invalid_response", "message": str(exc)}
        persistence = await asyncio.to_thread(
            _v20_record_analysis_failure_sync, task_id, json.dumps(detail, ensure_ascii=False)
        )
        detail["analysis_error_saved"] = persistence.get("saved", False)
        detail["analysis_retry_count"] = persistence.get("retry_count")
        if not persistence.get("saved"):
            detail["persistence_error"] = persistence.get("message")
        raise HTTPException(status_code=502, detail=detail) from exc
    except httpx.HTTPError as exc:
        message = f"Gemini communication error: {type(exc).__name__}"
        persistence = await asyncio.to_thread(
            _v20_record_analysis_failure_sync, task_id, message
        )
        detail = {
            "error": "gemini_communication_error",
            "message": "Could not communicate with Gemini.",
            "analysis_error_saved": persistence.get("saved", False),
            "analysis_retry_count": persistence.get("retry_count"),
        }
        if not persistence.get("saved"):
            detail["persistence_error"] = persistence.get("message")
        raise HTTPException(status_code=502, detail=detail) from exc


@app.patch("/v20/tasks/{task_id}", dependencies=[Depends(require_v20_device_token)])
async def v20_update_task(task_id: UUID, payload: V20TaskPatch):
    result = await asyncio.to_thread(_v20_patch_task_sync, task_id, payload.model_dump(exclude_unset=True))
    if result is None:
        raise HTTPException(status_code=404, detail="Task not found.")
    return result


@app.post("/v20/tasks/{task_id}/events", dependencies=[Depends(require_v20_device_token)])
async def v20_record_task_event(task_id: UUID, payload: V20TaskEvent):
    """Record an idempotent ESP32 event such as playback_started."""
    result = await asyncio.to_thread(_v20_record_task_event_sync, task_id, payload.model_dump())
    if not result.get("found"):
        raise HTTPException(status_code=404, detail="Task not found.")
    return {"status": "ok", "task_id": str(task_id), **result}


# ---------------------------
# V20 TASK EXECUTOR - weather + full Magen Avraham zmanim + TTS
# ---------------------------

V20_EXECUTABLE_SERVICES = {"weather_service", "tts_service", "zmanim_service"}
V20_ESP32_AUDIO_FORMAT = "PCM unsigned 8-bit, mono, 16000 Hz, raw"

V20_ZMANIM_ORDER = [
    ("alot_hashachar", "עלות השחר"),
    ("sunrise", "נץ החמה"),
    ("sof_zman_shema_mga", "סוף זמן קריאת שמע לפי המגן אברהם"),
    ("chatzot", "חצות היום"),
    ("mincha_gedola_mga", "מנחה גדולה לפי המגן אברהם"),
    ("mincha_ketana_mga", "מנחה קטנה לפי המגן אברהם"),
    ("plag_hamincha_mga", "פלג המנחה לפי המגן אברהם"),
    ("sunset", "שקיעת החמה"),
    ("tzeit_hakochavim", "צאת הכוכבים לפי 72 דקות"),
]
V20_ZMANIM_KEYS = {key for key, _ in V20_ZMANIM_ORDER}
V20_ZMANIM_ALIASES = {
    "alot_hashachar": "alot_hashachar", "alot": "alot_hashachar", "dawn": "alot_hashachar",
    "עלות השחר": "alot_hashachar", "עלות": "alot_hashachar",
    "sunrise": "sunrise", "netz": "sunrise", "netz_hachama": "sunrise",
    "נץ החמה": "sunrise", "הנץ": "sunrise", "נץ": "sunrise",
    "sof_zman_shema_mga": "sof_zman_shema_mga", "sof_zman_shema": "sof_zman_shema_mga",
    "סוף זמן קריאת שמע": "sof_zman_shema_mga", "סוף זמן שמע": "sof_zman_shema_mga",
    "chatzot": "chatzot", "chatzos": "chatzot", "חצות": "chatzot", "חצות היום": "chatzot",
    "mincha_gedola_mga": "mincha_gedola_mga", "mincha_gedola": "mincha_gedola_mga",
    "מנחה גדולה": "mincha_gedola_mga",
    "mincha_ketana_mga": "mincha_ketana_mga", "mincha_ketana": "mincha_ketana_mga",
    "מנחה קטנה": "mincha_ketana_mga",
    "plag_hamincha_mga": "plag_hamincha_mga", "plag_hamincha": "plag_hamincha_mga",
    "plag": "plag_hamincha_mga", "פלג המנחה": "plag_hamincha_mga", "פלג": "plag_hamincha_mga",
    "sunset": "sunset", "shkia": "sunset", "shkiah": "sunset",
    "שקיעה": "sunset", "שקיעת החמה": "sunset",
    "tzeit_hakochavim": "tzeit_hakochavim", "tzait_hakochavim": "tzeit_hakochavim",
    "tzeit": "tzeit_hakochavim", "tzait": "tzeit_hakochavim",
    "צאת הכוכבים": "tzeit_hakochavim", "צאת": "tzeit_hakochavim",
}


def _v20_normalize_zmanim_selection(params: dict, intent: str) -> list[str]:
    """Validate and normalize Gemini's requested zmanim against the server allow-list."""
    requested = params.get("zmanim")
    if requested is None:
        # Compatibility with the first Zmanim analysis which emitted one `zman` field.
        requested = params.get("zman")
    if requested is None and intent == "get_tzait_hakochavim":
        requested = "tzeit_hakochavim"
    if isinstance(requested, str):
        normalized_text = requested.strip().casefold()
        if normalized_text in {"all", "all_zmanim", "all_daily_zmanim", "הכל", "כל הזמנים", "כל זמני היום"}:
            return [key for key, _ in V20_ZMANIM_ORDER]
        requested = [requested]
    if not isinstance(requested, list) or not requested:
        raise HTTPException(
            status_code=422,
            detail={
                "error": "missing_zmanim_selection",
                "message": "Specify one or more zmanim keys, or explicitly request all daily zmanim.",
                "allowed_zmanim": [key for key, _ in V20_ZMANIM_ORDER],
            },
        )
    selected = []
    invalid = []
    for item in requested:
        if not isinstance(item, str):
            invalid.append(str(item))
            continue
        key = V20_ZMANIM_ALIASES.get(item.strip().casefold())
        if key is None:
            invalid.append(item)
        elif key not in selected:
            selected.append(key)
    if invalid:
        raise HTTPException(
            status_code=422,
            detail={"error": "unsupported_zmanim", "invalid_values": invalid,
                    "allowed_zmanim": [key for key, _ in V20_ZMANIM_ORDER]},
        )
    # Keep canonical daytime order, regardless of the order Gemini returned.
    return [key for key, _ in V20_ZMANIM_ORDER if key in selected]


def _v20_parse_target_date(value, fallback: Optional[date] = None) -> date:
    """Parse ISO dates and common Hebrew relative-date values in Israel time."""
    if value in (None, ""):
        return fallback or datetime.now(ZoneInfo(LOCATION["timezone"])).date()
    if isinstance(value, date) and not isinstance(value, datetime):
        return value
    raw = str(value).strip()
    try:
        return date.fromisoformat(raw)
    except ValueError:
        normalized = raw.casefold()
        today = datetime.now(ZoneInfo(LOCATION["timezone"])).date()
        if normalized in {"today", "היום"}:
            return today
        if normalized in {"tomorrow", "מחר"}:
            return today + timedelta(days=1)
        if normalized in {"day after tomorrow", "מחרתיים"}:
            return today + timedelta(days=2)
        raise HTTPException(status_code=422, detail="Date must be YYYY-MM-DD, today, tomorrow, or מחרתיים.")


def _v20_build_selected_zmanim_message(data: dict, selected_keys: list[str]) -> tuple[str, dict]:
    """Build a Hebrew spoken message and a compact response for selected MGA times."""
    times = data.get("times") or {}
    labels = data.get("labels_he") or {}
    selected_items = []
    missing = []
    for key, fallback_label in V20_ZMANIM_ORDER:
        if key not in selected_keys:
            continue
        time_value = times.get(key)
        if not time_value:
            missing.append(key)
            continue
        selected_items.append({"key": key, "label": labels.get(key, fallback_label), "time": time_value})
    if missing or not selected_items:
        raise HTTPException(status_code=502, detail={"error": "zmanim_data_incomplete", "missing": missing})

    intro = (
        f"זמני היום ב{LOCATION['name']}, {data.get('date_hebrew')}, "
        "לפי שיטת המגן אברהם של 72 דקות."
    )
    spoken_parts = [intro]
    for item in selected_items:
        spoken_parts.append(f"{item['label']}, בשעה {item['time']}.")
    spoken_parts.append(
        "הזמנים מחושבים לפי מגן אברהם, מעלות השחר 72 דקות לפני הנץ ועד צאת הכוכבים 72 דקות לאחר השקיעה."
    )
    return " ".join(spoken_parts), {
        item["key"]: {"label": item["label"], "time": item["time"]}
        for item in selected_items
    }


def _v20_claim_task_for_execution_sync(task_id: UUID) -> Optional[dict]:
    """Atomically claim a pending task so two requests cannot execute it concurrently."""
    try:
        with _v20_db_connect() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    """
                    UPDATE tasks
                    SET status = 'preparing', last_error = NULL, updated_at = NOW()
                    WHERE task_id = %s AND status = 'pending'
                    RETURNING *
                    """,
                    (task_id,),
                )
                row = cursor.fetchone()
                return _v20_task_row_to_dict(cursor, row) if row else None
    except Exception as exc:
        raise HTTPException(status_code=503, detail={"error": "task_claim_failed", "type": type(exc).__name__}) from exc


def _v20_store_task_audio_sync(task_id: UUID, pcm_u8: bytes, duration: float) -> dict:
    """Persist audio separately from tasks so ordinary task reads never return a large BYTEA."""
    digest = hashlib.sha256(pcm_u8).hexdigest()
    filename = f"v20_{task_id}_16000_mono_u8.pcm"
    try:
        with _v20_db_connect() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    """
                    CREATE TABLE IF NOT EXISTS task_audio (
                        task_id UUID PRIMARY KEY REFERENCES tasks(task_id) ON DELETE CASCADE,
                        audio_data BYTEA NOT NULL,
                        audio_format VARCHAR(100) NOT NULL,
                        audio_size_bytes BIGINT NOT NULL,
                        audio_sha256 VARCHAR(64) NOT NULL,
                        duration_seconds DOUBLE PRECISION NOT NULL,
                        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                    )
                    """
                )
                cursor.execute(
                    """
                    INSERT INTO task_audio
                        (task_id, audio_data, audio_format, audio_size_bytes, audio_sha256, duration_seconds)
                    VALUES (%s, %s, %s, %s, %s, %s)
                    ON CONFLICT (task_id) DO UPDATE SET
                        audio_data = EXCLUDED.audio_data,
                        audio_format = EXCLUDED.audio_format,
                        audio_size_bytes = EXCLUDED.audio_size_bytes,
                        audio_sha256 = EXCLUDED.audio_sha256,
                        duration_seconds = EXCLUDED.duration_seconds,
                        created_at = NOW()
                    """,
                    (task_id, pcm_u8, V20_ESP32_AUDIO_FORMAT, len(pcm_u8), digest, duration),
                )
                cursor.execute(
                    """
                    UPDATE tasks SET
                        status = 'ready', audio_filename = %s, audio_format = %s,
                        audio_size_bytes = %s, audio_sha256 = %s, duration_seconds = %s,
                        last_error = NULL, updated_at = NOW()
                    WHERE task_id = %s RETURNING task_id
                    """,
                    (filename, V20_ESP32_AUDIO_FORMAT, len(pcm_u8), digest, duration, task_id),
                )
                if cursor.fetchone() is None:
                    raise RuntimeError("Task disappeared while saving audio.")
        return {
            "audio_filename": filename,
            "audio_format": V20_ESP32_AUDIO_FORMAT,
            "audio_size_bytes": len(pcm_u8),
            "audio_sha256": digest,
            "duration_seconds": round(duration, 3),
        }
    except Exception as exc:
        raise HTTPException(status_code=503, detail={"error": "task_audio_persistence_failed", "type": type(exc).__name__}) from exc


def _v20_mark_task_failed_sync(task_id: UUID, message: str) -> None:
    try:
        with _v20_db_connect() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    "UPDATE tasks SET status = 'failed', last_error = %s, updated_at = NOW() WHERE task_id = %s",
                    (message[:4000], task_id),
                )
    except Exception:
        # Preserve the original execution error; database failure is reflected by the API response.
        pass


def _v20_get_task_audio_sync(task_id: UUID) -> Optional[tuple[bytes, dict]]:
    try:
        with _v20_db_connect() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    "SELECT audio_data, audio_format, audio_size_bytes, audio_sha256, duration_seconds FROM task_audio WHERE task_id = %s",
                    (task_id,),
                )
                row = cursor.fetchone()
                if not row:
                    return None
                return bytes(row[0]), {
                    "audio_format": row[1], "audio_size_bytes": row[2],
                    "audio_sha256": row[3], "duration_seconds": row[4],
                }
    except Exception as exc:
        raise HTTPException(status_code=503, detail={"error": "task_audio_read_failed", "type": type(exc).__name__}) from exc



@app.post("/v20/tasks/{task_id}/execute", dependencies=[Depends(require_v20_device_token)])
async def v20_execute_task(task_id: UUID):
    """Prepare task audio for supported weather, Magen Avraham zmanim, or custom text playback."""
    original = await asyncio.to_thread(_v20_get_task_sync, task_id)
    if original is None:
        raise HTTPException(status_code=404, detail="Task not found.")
    if original.get("status") == "ready":
        return {"status": "ready", "task_id": str(task_id), "already_prepared": True, "audio_generated": True}
    if original.get("status") != "pending":
        raise HTTPException(status_code=409, detail=f"Task cannot be executed from status '{original.get('status')}'.")

    parsed = original.get("parsed_action") or {}
    analysis = parsed.get("analysis") if isinstance(parsed, dict) else None
    if not isinstance(analysis, dict):
        raise HTTPException(status_code=409, detail="Task has no saved Gemini analysis. Run /analyze first.")
    if analysis.get("requires_confirmation") or analysis.get("clarification_needed"):
        raise HTTPException(status_code=409, detail="Task requires confirmation or clarification before execution.")

    intent = str(analysis.get("intent", "")).strip().casefold()
    params = analysis.get("parameters") or {}
    if not isinstance(params, dict):
        raise HTTPException(status_code=422, detail="Gemini analysis parameters must be an object.")

    service_aliases = {
        "weather": "weather_service", "weather_service": "weather_service",
        "tts": "tts_service", "tts_service": "tts_service",
        "zmanim": "zmanim_service", "zmanim_service": "zmanim_service",
        "mga_zmanim": "zmanim_service", "magen_avraham": "zmanim_service",
    }
    services = analysis.get("required_services") or []
    if not isinstance(services, list) or not all(isinstance(item, str) for item in services):
        raise HTTPException(status_code=422, detail={"error": "unsupported_service_plan", "allowed_services": sorted(V20_EXECUTABLE_SERVICES)})
    normalized_services = {service_aliases.get(item.strip().casefold()) for item in services}
    if None in normalized_services:
        raise HTTPException(status_code=422, detail={"error": "unsupported_service_plan", "allowed_services": sorted(V20_EXECUTABLE_SERVICES)})

    is_weather = intent == "get_weather_forecast_and_read_aloud"
    is_zmanim = intent in {"get_zmanim", "get_mga_zmanim", "get_tzait_hakochavim"}
    is_custom_text = intent == "play_custom_text"

    if not (is_weather or is_zmanim or is_custom_text):
        raise HTTPException(
            status_code=422,
            detail={
                "error": "unsupported_intent",
                "message": "This executor supports date-specific weather forecasts, Magen Avraham zmanim, and custom text playback.",
                "supported_intents": ["get_weather_forecast_and_read_aloud", "get_zmanim", "play_custom_text"],
            },
        )

    if is_custom_text:
        if normalized_services != {"tts_service"}:
            raise HTTPException(
                status_code=422,
                detail={"error": "unsupported_service_plan", "expected_services": ["tts_service"]},
            )
        if params.get("read_aloud", True) is not True:
            raise HTTPException(status_code=422, detail="Custom text playback requires read_aloud=true.")
        spoken_text = params.get("text")
        if not isinstance(spoken_text, str) or not spoken_text.strip():
            raise HTTPException(status_code=422, detail="play_custom_text requires a non-empty parameters.text string.")
        spoken_text = spoken_text.strip()
        if len(spoken_text) > 4000:
            raise HTTPException(status_code=422, detail="Custom text is too long; maximum length is 4000 characters.")
        target_date = None
        selected_zmanim = None
    else:
        if is_weather and params.get("read_aloud") is not True:
            raise HTTPException(status_code=422, detail="The current weather executor requires read_aloud=true.")
        if is_zmanim and params.get("read_aloud", True) is not True:
            raise HTTPException(status_code=422, detail="The current Zmanim executor prepares spoken audio; read_aloud must be true.")

        # Resolve known aliases to the configured default location.
        location = params.get("location", "default")
        normalized_location = (
            str(location or "default")
            .strip()
            .casefold()
            .replace("_", " ")
        )

        allowed_default_location_aliases = {
            "default",
            "default user location",
            "user default location",
            "configured default location",
            LOCATION["name"].casefold(),
            "petah tikva",
            "פתח תקווה",
        }

        if normalized_location not in allowed_default_location_aliases:
            raise HTTPException(
                status_code=422,
                detail={
                    "error": "unsupported_location",
                    "message": "The V20 executor only supports the configured default location.",
                    "configured_location": LOCATION["name"],
                    "received_location": location,
                },
            )

        # Keep the existing weather contract unchanged; Zmanim accepts the older single-zman schema too.
        if is_weather:
            if normalized_services != {"weather_service", "tts_service"}:
                raise HTTPException(status_code=422, detail={"error": "unsupported_service_plan", "expected_services": ["weather_service", "tts_service"]})
            target_date = _v20_parse_target_date(params.get("date"))
            selected_zmanim = None
        else:
            if normalized_services not in ({"zmanim_service"}, {"zmanim_service", "tts_service"}):
                raise HTTPException(status_code=422, detail={"error": "unsupported_service_plan", "expected_services": ["zmanim_service"]})
            target_date = _v20_parse_target_date(params.get("date"))
            selected_zmanim = _v20_normalize_zmanim_selection(params, intent)

    claimed = await asyncio.to_thread(_v20_claim_task_for_execution_sync, task_id)
    if claimed is None:
        latest = await asyncio.to_thread(_v20_get_task_sync, task_id)
        raise HTTPException(status_code=409, detail=f"Task was already claimed or changed status to '{latest.get('status') if latest else 'missing'}'.")

    try:
        if is_custom_text:
            # Preserve the user's exact requested words; do not append an announcement.
            result_payload = {"custom_text": spoken_text, "language": analysis.get("language", "he")}
        elif is_weather:
            forecast = await fetch_weather_for_date(target_date)
            spoken_text = build_weather_date_message(forecast)
            result_payload = {"forecast": forecast}
        else:
            zmanim_data = await fetch_mga_zmanim(target_date)
            spoken_text, selected_times = _v20_build_selected_zmanim_message(zmanim_data, selected_zmanim)
            result_payload = {
                "date": zmanim_data.get("date"),
                "date_hebrew": zmanim_data.get("date_hebrew"),
                "location": LOCATION["name"],
                "method": zmanim_data.get("method_he"),
                "requested_zmanim": selected_zmanim,
                "zmanim": selected_times,
            }

        source_pcm = await generate_gemini_pcm(spoken_text, timeout_seconds=180.0)
        esp32_pcm = await asyncio.to_thread(convert_pcm_24k_s16_to_16k_u8, source_pcm)
        duration = len(esp32_pcm) / 16000.0
        audio_info = await asyncio.to_thread(_v20_store_task_audio_sync, task_id, esp32_pcm, duration)
        return {
            "status": "ready",
            "task_id": str(task_id),
            "intent": intent,
            **result_payload,
            "spoken_text": spoken_text,
            "audio_generated": True,
            "audio_stored_in": "Neon PostgreSQL task_audio",
            "playback_performed": False,
            "scheduled_at": claimed.get("scheduled_at").isoformat() if claimed.get("scheduled_at") else None,
            **audio_info,
        }
    except HTTPException as exc:
        await asyncio.to_thread(_v20_mark_task_failed_sync, task_id, str(exc.detail))
        raise
    except Exception as exc:
        await asyncio.to_thread(_v20_mark_task_failed_sync, task_id, f"{type(exc).__name__}: {str(exc)[:500]}")
        raise HTTPException(status_code=500, detail={"error": "task_execution_failed", "type": type(exc).__name__}) from exc


@app.get("/v20/tasks/{task_id}/audio", dependencies=[Depends(require_v20_device_token)])
async def v20_download_task_audio(task_id: UUID):
    """Download prepared ESP32 raw PCM; the task remains ready until the device reports download."""
    task = await asyncio.to_thread(_v20_get_task_sync, task_id)
    if task is None:
        raise HTTPException(status_code=404, detail="Task not found.")
    # Count each authenticated request for a real task, even if the task is not
    # currently downloadable or the audio row is missing.
    counted_status = await asyncio.to_thread(_v20_increment_download_attempt_sync, task_id)
    if counted_status is None:
        raise HTTPException(status_code=404, detail="Task not found.")
    task["status"] = counted_status
    if task.get("status") not in {"ready", "downloaded"}:
        raise HTTPException(status_code=409, detail=f"Audio is not ready (task status: {task.get('status')}).")
    stored = await asyncio.to_thread(_v20_get_task_audio_sync, task_id)
    if stored is None:
        raise HTTPException(status_code=404, detail="Audio file not found for this task.")
    audio_bytes, metadata = stored
    return Response(
        content=audio_bytes,
        media_type="application/octet-stream",
        headers={
            "Content-Disposition": f'attachment; filename="{task.get("audio_filename") or str(task_id) + ".pcm"}"',
            "Cache-Control": "no-store",
            "X-Audio-Format": metadata["audio_format"],
            "X-Audio-SHA256": metadata["audio_sha256"],
            "X-Audio-Duration-Seconds": str(metadata["duration_seconds"]),
        },
    )



# ---------------------------
# V20 GOOGLE CALENDAR REQUEST SCANNER
# ---------------------------

V20_CALENDAR_SCAN_DAYS = 7
V20_CALENDAR_REQUEST_PREFIX = "בקשה:"
V20_LOCAL_TZ = ZoneInfo("Asia/Jerusalem")


def _v20_parse_title_datetime(title: str, event_date: date, now: datetime) -> tuple[Optional[datetime], str]:
    """Parse explicit date/time hints in a Hebrew Calendar request title.

    Supported time forms include 08:30, בשעה 8, ב-8:00, and
    בשעה 8 בערב / בשעה 8 בבוקר. Ambiguous bare numbers are not treated as times.
    """
    local_now = now.astimezone(V20_LOCAL_TZ)
    normalized = title.strip()

    # Find an explicit clock time first (24-hour notation).
    time_match = re.search(r"(?<!\d)([01]?\d|2[0-3]):([0-5]\d)(?!\d)", normalized)
    hour = minute = None
    if time_match:
        hour, minute = int(time_match.group(1)), int(time_match.group(2))
    else:
        # Hebrew 12-hour forms: "בשעה 8", "ב-8 בערב", "בשעה 8 בבוקר".
        hebrew_time = re.search(
            r"(?:בשעה\s*|\bב[- ]\s*)(\d{1,2})(?:\s*)(בבוקר|בבקר|בצהריים|אחה\"צ|אחר\s*הצהריים|בערב|בלילה)?",
            normalized,
        )
        if hebrew_time:
            raw_hour = int(hebrew_time.group(1))
            period = (hebrew_time.group(2) or "").replace(" ", "")
            if 1 <= raw_hour <= 12:
                hour = raw_hour
                minute = 0
                if period in ("בערב", "בלילה", "אחה\"צ", "בצהריים", "אחרהצהריים"):
                    if hour != 12:
                        hour += 12
                elif period in ("בבוקר", "בבקר") and hour == 12:
                    hour = 0

    if hour is None:
        return None, "no_explicit_time"

    # Explicit full dates: DD/MM/YYYY, DD.MM.YYYY, DD-MM-YYYY, or YYYY-MM-DD.
    parsed_date = None
    date_patterns = [
        r"(?<!\d)(\d{1,2})[./-](\d{1,2})[./-](\d{4})(?!\d)",
        r"(?<!\d)(\d{4})-(\d{2})-(\d{2})(?!\d)",
    ]
    for index, pattern in enumerate(date_patterns):
        match = re.search(pattern, normalized)
        if not match:
            continue
        try:
            if index == 0:
                day, month, year = map(int, match.groups())
            else:
                year, month, day = map(int, match.groups())
            parsed_date = date(year, month, day)
        except ValueError:
            return None, "invalid_explicit_date"
        break

    if parsed_date is None:
        if re.search(r"מחרתיים", normalized):
            parsed_date = local_now.date() + timedelta(days=2)
        elif re.search(r"מחר", normalized):
            parsed_date = local_now.date() + timedelta(days=1)
        elif re.search(r"היום", normalized):
            parsed_date = local_now.date()

    target_date = parsed_date or event_date
    candidate = datetime(
        target_date.year, target_date.month, target_date.day,
        hour, minute, tzinfo=V20_LOCAL_TZ,
    )

    if candidate <= local_now:
        return candidate, "title_datetime_not_future"
    if parsed_date is not None and parsed_date != event_date:
        return candidate, "title_date_conflicts_with_calendar"
    return candidate, "title_explicit_time"


def _v20_resolve_schedule(event: dict, now: datetime) -> tuple[Optional[datetime], str, str]:
    """Return (scheduled_at, reason, status); conflicts are never auto-executed."""
    event_date = date.fromisoformat(event["date"])
    event_start_text = event.get("start_at")
    event_start = _calendar_parse_datetime(event_start_text) if event_start_text else None

    title_candidate, reason = _v20_parse_title_datetime(event["title"], event_date, now)

    # No explicit time in the title: Calendar's event start is the sole schedule.
    if reason == "no_explicit_time":
        if event_start is None:
            return None, "all_day_event_without_title_time", "needs_confirmation"
        if event_start <= now.astimezone(V20_LOCAL_TZ):
            return event_start, "calendar_event_time_already_passed", "needs_confirmation"
        return event_start, "calendar_event_time_used", "pending"

    # An invalid or already-passed title time must not silently fall back to a
    # different Calendar time and accidentally trigger an unintended action.
    if title_candidate is None or reason in ("invalid_explicit_date",):
        if event_start is None:
            return None, reason, "needs_confirmation"
        return event_start, reason, "needs_confirmation"

    if reason == "title_datetime_not_future":
        if event_start is None:
            return title_candidate, reason, "needs_confirmation"
        return event_start, reason, "needs_confirmation"

    if reason == "title_date_conflicts_with_calendar":
        return (event_start or title_candidate), reason, "needs_confirmation"

    # If both sources specify a time, require an exact minute match. Even a
    # small difference is surfaced for confirmation instead of being guessed.
    if event_start is not None:
        same_minute = (
            event_start.date() == title_candidate.date()
            and event_start.hour == title_candidate.hour
            and event_start.minute == title_candidate.minute
        )
        if not same_minute:
            return event_start, "title_time_conflicts_with_calendar", "needs_confirmation"

    return title_candidate, reason, "pending"


def _v20_store_scanned_task_sync(task: dict) -> tuple[dict, bool]:
    """Insert one scanned event exactly once; return task row and whether newly created."""
    try:
        with _v20_db_connect() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    """
                    INSERT INTO tasks (
                        calendar_id, calendar_event_id, instruction,
                        event_start_at, scheduled_at, timezone, parsed_action, status
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (calendar_event_id) DO NOTHING
                    RETURNING *
                    """,
                    (
                        task["calendar_id"], task["calendar_event_id"], task["instruction"],
                        task.get("event_start_at"), task["scheduled_at"], task["timezone"],
                        Jsonb(task["parsed_action"]) if task.get("parsed_action") is not None else None,
                        task["status"],
                    ),
                )
                row = cursor.fetchone()
                created = row is not None
                if row is None:
                    cursor.execute(
                        "SELECT * FROM tasks WHERE calendar_event_id = %s",
                        (task["calendar_event_id"],),
                    )
                    row = cursor.fetchone()
                if row is None:
                    raise RuntimeError("Calendar task conflict occurred but existing task was not found.")
                result = _v20_task_row_to_dict(cursor, row)
                return result, created
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail={"error": "calendar_task_persistence_failed", "type": type(exc).__name__},
        ) from exc


@app.post("/v20/calendar/scan", dependencies=[Depends(require_v20_device_token)])
async def v20_scan_calendar_requests(
    dry_run: bool = Query(default=True, description="Preview matching requests without writing them to Neon."),
):
    """Scan the next 7 days of the primary Google Calendar for titles beginning with 'בקשה:'."""
    tz = V20_LOCAL_TZ
    now = datetime.now(tz)
    scan_end = now + timedelta(days=V20_CALENDAR_SCAN_DAYS)
    events = await _google_list_calendar_events(now, scan_end)
    # V20 policy: all-day events are invisible to the request scanner.
    # Exclude them before counting, title matching, scheduling, or reporting.
    events = [event for event in events if not event.get("all_day", False)]

    matched = []
    skipped = []
    for event in events:
        title = event.get("title", "")
        if not title.startswith(V20_CALENDAR_REQUEST_PREFIX):
            continue
        event_id = event.get("id")
        if not event_id:
            skipped.append({"title": title, "reason": "missing_google_event_id"})
            continue
        title_instruction = title[len(V20_CALENDAR_REQUEST_PREFIX):].strip()
        description = (event.get("description") or "").strip()
        if not title_instruction:
            skipped.append({"event_id": event_id, "reason": "empty_request_title"})
            continue
        instruction = title_instruction
        if description:
            instruction += "\nפרטים נוספים: " + description

        scheduled_at, schedule_reason, status = _v20_resolve_schedule(event, now)
        if scheduled_at is None:
            skipped.append({
                "event_id": event_id,
                "title": title,
                "reason": schedule_reason,
                "message": "לא ניתן לקבוע שעה לאירוע יום שלם ללא שעה מפורשת בכותרת.",
            })
            continue

        matched.append({
            "calendar_id": "primary",
            "calendar_event_id": event_id,
            "instruction": instruction,
            "event_start_at": event.get("start_at"),
            "scheduled_at": scheduled_at,
            "timezone": "Asia/Jerusalem",
            "parsed_action": {
                "source": "google_calendar",
                "title": title,
                "schedule_reason": schedule_reason,
                "event_date": event.get("date"),
            },
            "status": status,
        })

    created_count = 0
    duplicate_count = 0
    persisted = []
    if not dry_run:
        for task in matched:
            row, created = await asyncio.to_thread(_v20_store_scanned_task_sync, task)
            created_count += int(created)
            duplicate_count += int(not created)
            persisted.append({
                "task_id": str(row["task_id"]),
                "calendar_event_id": row["calendar_event_id"],
                "status": row["status"],
                "scheduled_at": row["scheduled_at"].isoformat() if row.get("scheduled_at") else None,
                "created": created,
            })

    preview = [
        {
            "calendar_event_id": task["calendar_event_id"],
            "instruction": task["instruction"],
            "event_start_at": task["event_start_at"],
            "scheduled_at": task["scheduled_at"].isoformat(),
            "status": task["status"],
            "schedule_reason": task["parsed_action"]["schedule_reason"],
        }
        for task in matched
    ]
    return {
        "status": "ok",
        "dry_run": dry_run,
        "calendar": "primary",
        "timezone": "Asia/Jerusalem",
        "scan_days": V20_CALENDAR_SCAN_DAYS,
        "scan_started_at": now.isoformat(),
        "scan_ends_at": scan_end.isoformat(),
        "events_scanned": len(events),
        "requests_matched": len(matched),
        "created": created_count,
        "duplicates": duplicate_count,
        "skipped": skipped,
        "preview": preview if dry_run else persisted,
        "note": "No Gemini processing or audio playback is performed by this scanner.",
    }


# ---------------------------
# V20 AUTOMATED CALENDAR PIPELINE
# ---------------------------

_v20_calendar_pipeline_lock = asyncio.Lock()


def _v20_cancel_expired_tasks_sync(now_utc: datetime) -> list:
    """Cancel tasks whose scheduled time has passed; they must never be played late."""
    try:
        with _v20_db_connect() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    """
                    UPDATE tasks
                    SET status = 'cancelled',
                        last_error = 'Skipped automatically: scheduled_at has already passed.',
                        updated_at = NOW()
                    WHERE scheduled_at < %s
                      AND status IN ('pending', 'preparing', 'ready', 'downloaded', 'needs_confirmation')
                    RETURNING task_id, scheduled_at, status
                    """,
                    (now_utc,),
                )
                return [
                    {
                        "task_id": str(row[0]),
                        "scheduled_at": row[1].isoformat() if row[1] else None,
                        "status": row[2],
                        "reason": "scheduled_time_passed",
                    }
                    for row in cursor.fetchall()
                ]
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail={"error": "expired_task_cleanup_failed", "type": type(exc).__name__},
        ) from exc


@app.post("/v20/calendar/process", dependencies=[Depends(require_v20_device_token)])
async def v20_process_calendar_requests():
    """Run SCAN -> ANALYZE -> EXECUTE for new, safe Calendar requests.

    This endpoint prepares audio only. Playback remains the responsibility of the ESP32
    at each task's scheduled_at time. Repeated calls are safe: Calendar event IDs are
    unique in Neon, and execution uses the existing atomic task-claim operation.
    """
    if _v20_calendar_pipeline_lock.locked():
        return {
            "status": "already_running",
            "message": "A V20 Calendar processing cycle is already in progress.",
        }

    async with _v20_calendar_pipeline_lock:
        scan_result = await v20_scan_calendar_requests(dry_run=False)
        analyzed = []
        executed = []
        skipped = []
        failed = []

        # User policy: never execute or play a task after its scheduled time.
        # Cancel expired queued tasks before taking the pending-task snapshot.
        expired_tasks = await asyncio.to_thread(
            _v20_cancel_expired_tasks_sync, datetime.now(timezone.utc)
        )
        skipped.extend(expired_tasks)

        # Process only tasks represented in this Calendar scan. This includes
        # newly created tasks and duplicates that are still pending, but excludes
        # unrelated historical pending tasks elsewhere in Neon.
        pending_tasks = []
        for scanned in scan_result.get("preview", []):
            scanned_id = scanned.get("task_id")
            if not scanned_id:
                continue
            current = await asyncio.to_thread(_v20_get_task_sync, UUID(str(scanned_id)))
            if current and current.get("status") == "pending":
                pending_tasks.append(current)

        MAX_ANALYSIS_ATTEMPTS = 5
        for task in pending_tasks:
            task_id = task.get("task_id")
            if not task_id:
                continue
            task_id_text = str(task_id)
            try:
                parsed_action = task.get("parsed_action") or {}
                saved_analysis = parsed_action.get("analysis") if isinstance(parsed_action, dict) else None

                if not isinstance(saved_analysis, dict):
                    retry_count = int(parsed_action.get("analysis_retry_count", 0)) if isinstance(parsed_action, dict) else 0
                    if retry_count >= MAX_ANALYSIS_ATTEMPTS:
                        skipped.append({
                            "task_id": task_id_text,
                            "reason": "analysis_retry_limit_reached",
                            "attempts": retry_count,
                            "last_error": (parsed_action.get("analysis_last_error") if isinstance(parsed_action, dict) else None),
                        })
                        continue
                    analysis_result = await v20_analyze_task(UUID(task_id_text))
                    analyzed.append({
                        "task_id": task_id_text,
                        "status": analysis_result.get("task_status"),
                    })
                    if analysis_result.get("task_status") != "pending":
                        skipped.append({
                            "task_id": task_id_text,
                            "reason": "confirmation_or_clarification_required",
                        })
                        continue
                    saved_analysis = analysis_result.get("analysis") or {}

                if saved_analysis.get("requires_confirmation") or saved_analysis.get("clarification_needed"):
                    skipped.append({"task_id": task_id_text, "reason": "confirmation_or_clarification_required"})
                    continue

                execute_result = await v20_execute_task(UUID(task_id_text))
                executed.append({
                    "task_id": task_id_text,
                    "status": execute_result.get("status"),
                    "audio_generated": execute_result.get("audio_generated", False),
                    "scheduled_at": execute_result.get("scheduled_at"),
                })
            except HTTPException as exc:
                # A concurrent device/client may have changed the task status.
                # Record the task-level failure and continue processing other tasks.
                failed.append({
                    "task_id": task_id_text,
                    "http_status": exc.status_code,
                    "detail": exc.detail,
                })
            except Exception as exc:
                failed.append({
                    "task_id": task_id_text,
                    "error": type(exc).__name__,
                })


        return {
            "status": "ok" if not failed else "completed_with_errors",
            "pipeline": ["SCAN", "ANALYZE", "EXECUTE"],
            "scan": scan_result,
            "analyzed": analyzed,
            "executed": executed,
            "expired_tasks_cancelled": expired_tasks,
            "skipped": skipped,
            "failed": failed,
            "playback": "ESP32 handles download and scheduled playback separately.",
        }
