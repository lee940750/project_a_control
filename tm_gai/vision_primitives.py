"""Headless Gemini and foreground extraction from the classroom vision UI."""

import asyncio
import json

import cv2


DETECTION_SCHEMA = {
    "type": "OBJECT",
    "required": ["objects"],
    "properties": {
        "objects": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "required": ["label", "bbox"],
                "properties": {
                    "label": {"type": "STRING"},
                    "bbox": {
                        "type": "ARRAY", "items": {"type": "NUMBER"},
                        "min_items": 4, "max_items": 4,
                        "description": "[x_min, y_min, x_max, y_max], scaled from 0 to 1000",
                    },
                },
            },
        },
    },
}


def query_vision(frame, prompt, system_prompt, *, model, api_key, timeout, temperature=0.0):
    from google import genai
    from google.genai import types

    ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise ValueError("Could not encode the camera image")

    async def generate():
        client = genai.Client(api_key=api_key).aio
        try:
            return await client.models.generate_content(
                model=model,
                contents=[
                    types.Part.from_text(text=prompt),
                    types.Part.from_bytes(data=encoded.tobytes(), mime_type="image/jpeg"),
                ],
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    temperature=temperature,
                    response_mime_type="application/json",
                    response_schema=DETECTION_SCHEMA,
                    http_options=types.HttpOptions(
                        timeout=max(1, int(timeout * 1000)),
                        retry_options=types.HttpRetryOptions(attempts=1),
                    ),
                ),
            )
        finally:
            await client.aclose()

    async def bounded():
        return await asyncio.wait_for(generate(), timeout=timeout)

    response = asyncio.run(bounded())
    return json.loads(response.text or "")


def compute_image_difference(bg, fg, min_thresh, max_thresh, sensitivity):
    fg_value = cv2.cvtColor(fg, cv2.COLOR_BGR2HSV)[:, :, 2]
    bg_value = cv2.cvtColor(bg, cv2.COLOR_BGR2HSV)[:, :, 2]
    difference = cv2.GaussianBlur(cv2.absdiff(bg_value, fg_value), (5, 5), 0)
    threshold, mask = cv2.threshold(
        difference, min_thresh, max_thresh, cv2.THRESH_BINARY | cv2.THRESH_OTSU
    )
    if threshold < sensitivity:
        mask.fill(0)
    return mask
