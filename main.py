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
