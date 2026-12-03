"""
Shabbat Voice Server - Stage 1
Hebcal integration for Petah Tikva. Gemini TTS and ESP32 audio transfer
will be added in later stages.
"""
from datetime import date
from typing import Optional

import httpx
from fastapi import FastAPI, HTTPException, Query

app = FastAPI(
    title="Shabbat Voice Server",
    description="Shabbat details for Petah Tikva, Israel. Data source: Hebcal.com (CC BY 4.0).",
    version="0.2.0",
)

HEBCAL_URL = "https://www.hebcal.com/shabbat"

# Approximate Petah Tikva city-center coordinates
LOCATION = {
    "name": "Petah Tikva",
    "latitude": 32.0871,
    "longitude": 34.8875,
    "timezone": "Asia/Jerusalem",
}


@app.get("/")
async def root():
    return {
        "message": "Shabbat Voice Server is running",
        "stage": "Hebcal integration",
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
    params = {
        "cfg": "json",
        "latitude": LOCATION["latitude"],
        "longitude": LOCATION["longitude"],
        "tzid": LOCATION["timezone"],
        "i": "on",          # Israel Torah/holiday schedule
        "b": 20,             # Candle lighting, 20 minutes before sunset
        "M": "on",          # Havdalah at nightfall
        "leyning": "off",   # Omit detailed Torah reading aliyot
        "lg": "he",         # Hebrew event titles
    }
    if dt is not None:
        params["dt"] = dt.isoformat()

    try:
        async with httpx.AsyncClient(timeout=25.0) as client:
            response = await client.get(HEBCAL_URL, params=params)
            response.raise_for_status()
            data = response.json()
    except httpx.TimeoutException as exc:
        raise HTTPException(status_code=504, detail="Hebcal timed out; please try again.") from exc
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
