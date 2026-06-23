"""Process-ahead voice-CLONE backend (separate from the live edge-tts one).

Given a YouTube video id + its caption lines, this:
  1. downloads the video's audio (yt-dlp) and extracts a clean reference clip of the speaker,
  2. translates the lines (DeepSeek/gpt via OpenRouter, same chunked translator as live),
  3. voice-clones each line in the SPEAKER'S voice with Coqui XTTS v2,
and STREAMS the clips back as NDJSON in playhead order, so the extension can start playing
after a small buffer while the rest clones ahead (XTTS ~2s/line on CPU < the line's own
playback time, so it stays ahead).

Runs on the `~/dubber` venv (which has torch + coqui-tts + yt-dlp). Port 8724 (the live
edge-tts backend stays on 8723). XTTS is loaded + warmed at startup.
"""
from __future__ import annotations

import asyncio
import base64
import json
import os
import shutil
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

import httpx  # noqa: F401  (used transitively by translate)
import numpy as np
import yt_dlp
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

# Reuse the live backend's chunked translator (same folder).
sys.path.insert(0, str(Path(__file__).resolve().parent))
from translate import translate_lines  # noqa: E402


def _minimal_torch_compat():
    """XTTS checkpoints need torch.load(weights_only=False) on torch>=2.6. Minimal shim used
    when the full ~/dubber compat module isn't present (e.g. in the GPU container)."""
    import torch
    _orig = torch.load
    def _load(*a, **k):
        k.setdefault("weights_only", False)
        return _orig(*a, **k)
    torch.load = _load


# Prefer the dubber's full compat shims locally; fall back to the minimal one in the container.
try:
    sys.path.insert(0, str(Path.home() / "dubber" / "src"))
    from dubber import _compat as _dubber_compat  # noqa: E402
    _PATCH = _dubber_compat.patch_all
except Exception:  # noqa: BLE001
    _PATCH = _minimal_torch_compat

FFMPEG = os.environ.get("DUB_FFMPEG") or shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"
MODEL = os.environ.get("DUB_LLM_MODEL", "openai/gpt-4o-mini")
CACHE = Path(os.environ.get("DUB_CACHE", Path(tempfile.gettempdir()) / "dub-clone-cache"))
CACHE.mkdir(parents=True, exist_ok=True)


def _device() -> str:
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"

app = FastAPI(title="video-dub-clone")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

_TTS = None  # loaded at startup


def _load_xtts():
    global _TTS
    if _TTS is not None:
        return _TTS
    _PATCH()
    from TTS.api import TTS  # lazy; coqui-tts
    dev = _device()
    print(f"[clone] loading XTTS v2 on {dev}…", flush=True)
    _TTS = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(dev)
    return _TTS


def _xtts_model():
    return _load_xtts().synthesizer.tts_model  # the underlying Xtts model (for direct inference)


def _trim_speech(x, text="", sr=24000, win=0.05, sil_th=0.012, min_gap=0.28):
    """XTTS (especially in Hindi) speaks the sentence, then after a silence gap appends a
    hallucinated REPEAT/ramble — so a 3s line comes out 7-9s and sounds wrong. We estimate the
    real spoken length from the text (~12 Devanagari chars/sec) and cut at the first clear
    silence gap at/after ~that point, so an early pause INSIDE the sentence isn't mistaken for
    the end (which would drop words)."""
    x = np.asarray(x, dtype=np.float32)
    h = int(sr * win)
    nfr = len(x) // h
    if nfr < 3:
        return x
    rms = np.array([np.sqrt((x[i * h:(i + 1) * h] ** 2).mean()) for i in range(nfr)])
    expected = max(0.8, len(text) / 12.0)
    search0 = int((expected * 0.8) / win)  # don't look for the end-gap before ~80% (keep words)
    gap = max(1, int(min_gap / win))
    cut, found, run = nfr, False, 0
    for i in range(search0, nfr):
        if rms[i] < sil_th:
            run += 1
            if run >= gap:
                cut, found = i - run + 1, True
                break
        else:
            run = 0
    if not found:  # no clear end-gap — hard cap near the expected length so a tail can't run away
        cut = min(nfr, int((expected * 1.4) / win))
    above = np.where(rms > 0.04)[0]
    start = int(above[0]) if len(above) else 0
    s = max(0, start * h - int(0.03 * sr))
    e = max(s + h, cut * h)
    return x[s:e]


def _write_wav24k(path: str, wav, text: str = "") -> None:
    """Trim the hallucinated tail (text-guided), then write XTTS float output (24kHz) to PCM."""
    arr = np.clip(_trim_speech(np.asarray(wav, dtype=np.float32), text), -1.0, 1.0)
    pcm = (arr * 32767.0).astype("<i2")
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(24000)
        w.writeframes(pcm.tobytes())


def _fit_to_slot(wav_path: str, slot: float, max_tempo: float = 1.6) -> str:
    """Time-stretch the clip to fit its caption slot WITHOUT changing pitch (ffmpeg atempo) — so
    the cloned voice finishes within the speaker's window (no overlap / cut-off) yet stays
    natural (no chipmunk speed-up). Only compresses when the clip overruns; capped so it never
    sounds rushed. Returns the path to use (fitted, or the original if it already fits)."""
    if slot <= 0.1:
        return wav_path
    try:
        with wave.open(wav_path) as w:
            dur = w.getnframes() / w.getframerate()
    except Exception:  # noqa: BLE001
        return wav_path
    if dur <= slot * 1.03:
        return wav_path
    tempo = min(max_tempo, dur / slot)
    out = wav_path[:-4] + "_fit.wav"
    r = subprocess.run(
        [FFMPEG, "-y", "-i", wav_path, "-filter:a", f"atempo={tempo:.3f}", "-ar", "24000", "-ac", "1", out],
        capture_output=True,
    )
    return out if (r.returncode == 0 and os.path.exists(out)) else wav_path


@app.on_event("startup")
async def _startup():
    # Load + warm up XTTS so the first real clone isn't slow (first synth JITs ~16s).
    tts = await asyncio.to_thread(_load_xtts)
    ref = CACHE / "_warm_ref.wav"
    if not ref.exists():
        subprocess.run([FFMPEG, "-y", "-f", "lavfi", "-i", "sine=frequency=180:duration=6",
                        "-ar", "22050", "-ac", "1", str(ref)], check=False, capture_output=True)
    try:
        await asyncio.to_thread(tts.tts_to_file, text="नमस्ते", speaker_wav=str(ref),
                                language="hi", file_path=str(CACHE / "_warm_out.wav"))
        print("[clone] XTTS warmed, ready.", flush=True)
    except Exception as e:  # noqa: BLE001
        print("[clone] warmup failed (non-fatal):", e, flush=True)


class Line(BaseModel):
    id: int
    text: str
    start: float
    end: float
    speaker: int = 0


class PrepareRequest(BaseModel):
    video_id: str
    lines: list[Line]
    src: str = "en"
    tgt: str = "hi"
    style: str = "localize"
    ref_b64: str | None = None  # browser-captured speaker audio (any format) — avoids yt-dlp/YouTube


@app.get("/health")
def health():
    return {"ok": True, "model": MODEL, "xtts": _TTS is not None, "device": _device()}


def _download_audio(video_id: str) -> str:
    """Download the video's audio to a cached wav; return its path. YouTube often blocks the
    default 'web' client from datacenter IPs (Colab/cloud) with a bot check — so try several
    player clients (android/ios/tv) which usually get through."""
    final = CACHE / f"{video_id}.wav"
    if final.exists():
        return str(final)
    base = {
        "format": "bestaudio/best",
        "outtmpl": str(CACHE / f"{video_id}.%(ext)s"),
        "quiet": True,
        "no_warnings": True,
        "ffmpeg_location": os.path.dirname(FFMPEG),
        "postprocessors": [{"key": "FFmpegExtractAudio", "preferredcodec": "wav"}],
    }
    url = f"https://www.youtube.com/watch?v={video_id}"
    last = None
    for clients in (["android", "web"], ["ios"], ["tv"], None):
        opts = dict(base)
        if clients:
            opts["extractor_args"] = {"youtube": {"player_client": clients}}
        try:
            with yt_dlp.YoutubeDL(opts) as ydl:
                ydl.download([url])
            if final.exists():
                return str(final)
        except Exception as e:  # noqa: BLE001 — try the next client
            last = e
            print(f"[clone] yt-dlp client {clients} failed: {e}", flush=True)
    raise RuntimeError(f"yt-dlp could not download {video_id} (YouTube may be blocking this IP): {last}")


def _extract_reference(audio_wav: str, lines: list[Line], video_id: str) -> str:
    """Slice a clean ~8s reference of the speaker from ~25% into the talk (past any intro)."""
    ref = CACHE / f"{video_id}_ref.wav"
    if ref.exists():
        return str(ref)
    if not lines:
        return audio_wav
    ordered = sorted(lines, key=lambda l: l.start)
    start_idx = max(0, int(len(ordered) * 0.25))
    seg = ordered[start_idx:]
    t0 = seg[0].start
    # accumulate consecutive lines until ~8s of speech
    t1 = t0
    for l in seg:
        t1 = l.end
        if t1 - t0 >= 8.0:
            break
    subprocess.run([FFMPEG, "-y", "-ss", str(t0), "-t", str(max(4.0, t1 - t0)), "-i", audio_wav,
                    "-ar", "22050", "-ac", "1", str(ref)], check=False, capture_output=True)
    return str(ref) if ref.exists() else audio_wav


def _reference_from_b64(b64: str, video_id: str) -> str | None:
    """Decode a browser-captured audio clip (any format) into a clean 22kHz mono reference wav.
    This is the speaker's voice grabbed in the user's browser — no yt-dlp, no YouTube bot check."""
    try:
        raw = base64.b64decode(b64)
    except Exception:  # noqa: BLE001
        return None
    src = CACHE / f"{video_id}_browref.bin"
    src.write_bytes(raw)
    ref = CACHE / f"{video_id}_ref.wav"
    subprocess.run(
        [FFMPEG, "-y", "-i", str(src), "-ar", "22050", "-ac", "1", "-t", "14", str(ref)],
        capture_output=True,
    )
    return str(ref) if ref.exists() and ref.stat().st_size > 2000 else None


@app.post("/prepare")
async def prepare(req: PrepareRequest):
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise HTTPException(500, "OPENROUTER_API_KEY not set on the server")
    xtts = _xtts_model()

    # Audio download (for the reference) and translation are independent — overlap them.
    async def get_ref():
        # Prefer the browser-captured reference (no YouTube download / bot check). Fall back to
        # yt-dlp only if the browser didn't send one.
        if req.ref_b64:
            r = await asyncio.to_thread(_reference_from_b64, req.ref_b64, req.video_id)
            if r:
                return r
        audio = await asyncio.to_thread(_download_audio, req.video_id)
        return await asyncio.to_thread(_extract_reference, audio, req.lines, req.video_id)

    payload = [{"id": l.id, "text": l.text, "dur": max(0.0, l.end - l.start)} for l in req.lines]
    # Setup (download + reference + translate + voice embedding) runs before streaming — wrap it
    # so a failure returns a clear reason to the extension instead of a bare HTTP 500.
    try:
        ref_path, translations = await asyncio.gather(
            get_ref(),
            translate_lines(payload, req.src, req.tgt, MODEL, key, req.style),
        )
        # Compute the speaker's voice embedding ONCE from the reference (this was the per-line
        # bottleneck) and reuse it for every line — then each line is just GPT inference (~2s).
        gpt_cond_latent, speaker_embedding = await asyncio.to_thread(
            xtts.get_conditioning_latents, [ref_path]
        )
    except Exception as e:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        raise HTTPException(500, f"{type(e).__name__}: {e}")

    async def gen():
        ordered = sorted(req.lines, key=lambda x: x.start)
        for idx, l in enumerate(ordered):
            ttext = (translations.get(l.id, "") or "").strip()
            audio_b64 = ""
            if ttext:
                out = CACHE / f"{req.video_id}_clip_{l.id}.wav"
                try:
                    res = await asyncio.to_thread(
                        xtts.inference, ttext[:240], req.tgt, gpt_cond_latent, speaker_embedding,
                        temperature=0.6, repetition_penalty=10.0,  # tamps down the hallucinated tail
                    )
                    await asyncio.to_thread(_write_wav24k, str(out), res["wav"], ttext)
                    # Pitch-preserving fit to the real window — the time until the NEXT line starts,
                    # not just this cue's length — so the cloned voice finishes before the next dub
                    # begins (no overlap, no cut-off) without speeding up more than needed.
                    nxt = ordered[idx + 1].start if idx + 1 < len(ordered) else l.end + 3.0
                    slot = max(0.8, nxt - l.start)
                    fitted = await asyncio.to_thread(_fit_to_slot, str(out), slot)
                    audio_b64 = base64.b64encode(Path(fitted).read_bytes()).decode("ascii")
                except Exception as e:  # noqa: BLE001 — skip a bad line, keep streaming
                    print("[clone] synth failed line", l.id, e, flush=True)
            clip = {"id": l.id, "start": l.start, "end": l.end, "text": ttext,
                    "mime": "audio/wav", "audio_b64": audio_b64}
            yield json.dumps(clip, ensure_ascii=False) + "\n"

    return StreamingResponse(gen(), media_type="application/x-ndjson")
