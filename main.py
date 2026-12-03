"""
Shabbat Voice Server - Stage 3.1
Hebcal -> Hebrew announcement -> Gemini 2.5 Flash Preview TTS.

The API key must be stored in Render Environment as GEMINI_API_KEY.
Do not put the key in this file or commit it to GitHub.
"""

import io
import math
import os
import wave
from datetime import date, datetime
from typing import Optional

import httpx
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import Response

app = FastAPI(
    title="Shabbat Voice Server",
    description=(
        "Shabbat information, Hebrew announcement text, and Gemini 2.5 TTS "
        "audio for Petah Tikva. Shabbat data supplied by Hebcal.com (CC BY 4.0)."
    ),
    version="0.5.1",
)

HEBCAL_URL = "https://www.hebcal.com/shabbat"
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
        "stage": "Hebcal + Gemini 2.5 TTS + ESP32-compatible PCM",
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
    esp32_pcm = convert_pcm_24k_s16_to_16k_u8(source_pcm)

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
    esp32_pcm = convert_pcm_24k_s16_to_16k_u8(source_pcm)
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
