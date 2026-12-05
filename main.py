"""
Shabbat Voice Server - V10.7 (non-blocking PCM conversion)
Hebcal -> Hebrew announcement -> Gemini 2.5 Flash Preview TTS.

The API key must be stored in Render Environment as GEMINI_API_KEY.
Do not put the key in this file or commit it to GitHub.
"""

import asyncio
import hashlib
import io
import math
import os
import wave
from datetime import date, datetime, timedelta
from typing import Optional
from zoneinfo import ZoneInfo

import httpx
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import Response

app = FastAPI(
    title="Shabbat Voice Server",
    description=(
        "Shabbat information, Petah Tikva weather forecasts, Magen Avraham 72-minute zmanim, "
        "Hebrew announcements, and Gemini TTS audio. Weather forecasts are supplied by WeatherAPI.com; zmanim by Hebcal."
    ),
    version="1.0.0",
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


async def generate_gemini_pcm(text: str) -> bytes:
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
        async with httpx.AsyncClient(timeout=120.0) as client:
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
        "stage": "V11.0: Shabbat + WeatherAPI + MGA 72 zmanim + async Gemini TTS + ESP32 PCM",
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

