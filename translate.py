"""Batch translation for the live dubber — context-aware, length-aware (DeepSeek via
OpenRouter). Same approach as the offline dubber's LLM translator, async for the server.
"""
from __future__ import annotations

import asyncio
import json
import os

import httpx

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
LANG = {
    "en": "English", "es": "Spanish", "hi": "Hindi", "fr": "French", "de": "German",
    "it": "Italian", "pt": "Portuguese", "ja": "Japanese", "ko": "Korean", "zh": "Chinese",
    "ru": "Russian", "ar": "Arabic", "tr": "Turkish",
}


def _lang(c: str) -> str:
    return LANG.get(c, c)


def _loads_lenient(text: str):
    text = text.strip()
    try:
        return json.loads(text)
    except Exception:
        i, j = text.find("{"), text.rfind("}")
        return json.loads(text[i : j + 1])


CHUNK = 20          # lines per LLM call — small enough for fast, reliable, complete JSON
CONCURRENCY = 8     # how many chunk-calls run at once (latency-bound, so parallelism helps a lot)


def _style_note(tgt_n: str, style: str) -> str:
    if style != "localize":
        return f"Translate faithfully into natural spoken {tgt_n}."
    return (
        f"DUB it — don't translate it. Write what a native {tgt_n} actor would naturally SAY out "
        f"loud: everyday conversational {tgt_n}, the common spoken words real people use, with "
        f"contractions and natural rhythm. AVOID stiff, literary, textbook or overly formal "
        f"vocabulary (for Hindi: natural spoken Hindustani, NOT Sanskritised 'shuddh' Hindi)."
    )


async def _translate_chunk(client, chunk, src_n, tgt_n, style_note, model, api_key):
    """One LLM call for up to CHUNK lines -> {id: translated_text}."""
    payload = [{"i": l["id"], "dur": round(l.get("dur", 0), 2), "text": l["text"]} for l in chunk]
    user = (
        f"Adapt this {src_n} speech into a {tgt_n} DUB — a spoken voice track, NOT a subtitle. "
        "The lines are consecutive pieces of one continuous video; use the whole sequence for "
        "context, tone and flow.\n"
        f"- {style_note}\n"
        "- Match the speaker's TONE and EMOTION (casual, excited, serious, funny) — convey HOW "
        "they say it, not just the literal words.\n"
        "- Adapt idioms, jokes and references so they land naturally in the culture; never "
        "word-for-word.\n"
        "- Keep proper names and well-known brands as people say them, but ALWAYS in the native "
        "script.\n"
        f"- Write EVERY word in {tgt_n}'s native script (Devanagari for Hindi), INCLUDING English "
        "loanwords (e.g. deadline → डेडलाइन, monkey → बंदर). NEVER output Latin/English letters. "
        f"Do not leave any word untranslated in English.\n"
        f"- Spell out numbers, years and symbols as spoken {tgt_n} WORDS (e.g. 2024 → दो हज़ार "
        "चौबीस, 50% → पचास प्रतिशत) so the voice pronounces them correctly. No digits or symbols.\n"
        '- TIMING: each line is spoken on screen in about its "dur" seconds. It MUST be '
        "comfortably speakable within that time — tight, punchy, natural; never longer than the "
        "original or the dub drifts out of sync. Better slightly terse than too long.\n"
        "- It must sound SPOKEN, not written.\n"
        '- Return STRICT JSON only: {"lines":[{"i":<int>,"text":"<line>"}]} with the same indices.\n\n'
        f"Lines:\n{json.dumps(payload, ensure_ascii=False)}"
    )
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": (
                "You are a professional dubbing dialogue writer. You adapt speech into another "
                "language so it sounds like a native actor naturally saying it — matching tone, "
                "emotion and timing, exactly like real film and TV dubs — never a literal "
                "translation."
            )},
            {"role": "user", "content": user},
        ],
        "temperature": 0.3,
        "response_format": {"type": "json_object"},
    }
    r = await client.post(OPENROUTER_URL, headers={"Authorization": f"Bearer {api_key}"}, json=body)
    r.raise_for_status()
    content = r.json()["choices"][0]["message"]["content"]
    data = _loads_lenient(content)
    out = data.get("lines", data) if isinstance(data, dict) else data
    return {int(x["i"]): x.get("text", "") for x in out if "i" in x}


async def translate_lines(lines, src, tgt, model, api_key, style="localize"):
    """lines: [{"id","text","dur"}] -> {id: translated_text}.

    Chunked: a single huge call for hundreds of lines is slow and often returns truncated JSON,
    so we split into small chunks translated concurrently (bounded), then merge. A failed chunk
    degrades to the source text (so that line still dubs) rather than failing the whole request.
    """
    if not lines:
        return {}
    src_n, tgt_n = _lang(src), _lang(tgt)
    style_note = _style_note(tgt_n, style)
    chunks = [lines[i : i + CHUNK] for i in range(0, len(lines), CHUNK)]
    sem = asyncio.Semaphore(CONCURRENCY)
    merged: dict[int, str] = {}
    async with httpx.AsyncClient(timeout=60) as client:
        async def run(chunk):
            async with sem:
                for attempt in range(3):  # retry before the last-resort English fallback
                    try:
                        return await _translate_chunk(client, chunk, src_n, tgt_n, style_note, model, api_key)
                    except Exception:  # noqa: BLE001
                        if attempt == 2:
                            return {l["id"]: l["text"] for l in chunk}  # last resort: source text

        for d in await asyncio.gather(*[run(c) for c in chunks]):
            merged.update(d)
    return merged


async def translate_chunk(client, chunk, src, tgt, model, api_key, style="localize"):
    """Translate ONE chunk -> {id: text}, for the streaming path. A failed chunk degrades to
    source text so that line still dubs (caller keeps the stream flowing)."""
    src_n, tgt_n = _lang(src), _lang(tgt)
    note = _style_note(tgt_n, style)
    for attempt in range(3):  # retry before the last-resort English fallback
        try:
            return await _translate_chunk(client, chunk, src_n, tgt_n, note, model, api_key)
        except Exception:  # noqa: BLE001
            if attempt == 2:
                return {l["id"]: l["text"] for l in chunk}
