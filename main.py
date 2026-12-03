"""
Shabbat Voice Server - Stage 2
Hebcal integration + Hebrew announcement text.
Location: Petah Tikva, Israel.
Gemini TTS and ESP32 audio streaming will be added in Stage 3/4.
"""

from datetime import date, datetime
from typing import Optional

import httpx
from fastapi import FastAPI, HTTPException, Query

app = FastAPI(
    title="Shabbat Voice Server",
    description=(
        "Shabbat information and Hebrew announcement text for Petah Tikva. "
        "Shabbat data supplied by Hebcal.com (CC BY 4.0)."
    ),
    version="0.3.0",
)

HEBCAL_URL = "https://www.hebcal.com/shabbat"

LOCATION = {
    "name": "Petah Tikva",
    "latitude": 32.0871,
    "longitude": 34.8875,
    "timezone": "Asia/Jerusalem",
}


async def fetch_shabbat_data(dt: Optional[date] = None) -> dict:
    """Fetch Shabbat details from Hebcal and return normalized event categories."""
    params = {
        "cfg": "json",
        "latitude": LOCATION["latitude"],
        "longitude": LOCATION["longitude"],
        "tzid": LOCATION["timezone"],
        "i": "on",          # Israel calendar schedule
        "b": 20,             # Candle lighting: 20 minutes before sunset
        "M": "on",          # Havdalah at nightfall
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
        raise HTTPException(
            status_code=504,
            detail="Hebcal timed out; please try again.",
        ) from exc
    except httpx.HTTPStatusError as exc:
        try:
            detail = exc.response.json()
        except ValueError:
            detail = exc.response.text[:500]
        raise HTTPException(status_code=502, detail=detail) from exc
    except (httpx.HTTPError, ValueError) as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Hebcal request failed: {exc}",
        ) from exc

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
    """Extract local HH:MM from an ISO-8601 event date returned by Hebcal."""
    value = event.get("date")
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).strftime("%H:%M")
    except (TypeError, ValueError):
        return None


@app.get("/")
async def root():
    return {
        "message": "Shabbat Voice Server is running",
        "stage": "Hebcal + Hebrew message",
        "location": LOCATION["name"],
    }


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.get("/shabbat")
async def get_shabbat(
    dt: Optional[date] = Query(
        default=None,
        description="Optional date YYYY-MM-DD; leave empty for the current Shabbat week.",
    )
):
    """Return the weekly Torah portion, candle-lighting and Havdalah times."""
    return await fetch_shabbat_data(dt)


@app.get("/message")
async def get_message(
    dt: Optional[date] = Query(
        default=None,
        description="Optional date YYYY-MM-DD; leave empty for the current Shabbat week.",
    )
):
    """
    Build a Hebrew announcement from live Hebcal data.
    This endpoint returns text only; TTS generation is added in the next stage.
    """
    shabbat = await fetch_shabbat_data(dt)

    parasha = (
        shabbat["parashat"][0].get("title")
        if shabbat["parashat"]
        else None
    )
    candle_time = (
        event_time_hhmm(shabbat["candle_lighting"][0])
        if shabbat["candle_lighting"]
        else None
    )
    havdalah_time = (
        event_time_hhmm(shabbat["havdalah"][0])
        if shabbat["havdalah"]
        else None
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

    announcement = " ".join(parts)

    return {
        "status": "ok",
        "language": "he",
        "location": shabbat["location"]["name"],
        "parashat": parasha,
        "candle_lighting_time": candle_time,
        "havdalah_time": havdalah_time,
        "text": announcement,
        "source": shabbat["source"],
        "details": shabbat,
        "note": "Text only. Gemini TTS will be added in the next stage.",
    }
