"""faster-whisper large-v3 with its built-in Silero VAD. Word times are original-media milliseconds."""
from __future__ import annotations

import gc

import pandas as pd

from config import Config

PROMPT = ("Nifty, Bank Nifty, Sensex, call, put, CE, PE, buy, sell, entry, exit, stop loss, "
          "target, trail, book profit, strike, premium, breakout.")
_MODEL = None


def _model(cfg: Config):
    global _MODEL
    if _MODEL is None:
        from faster_whisper import WhisperModel
        _MODEL = WhisperModel(cfg.whisper_model, device=cfg.whisper_device,
                              compute_type=cfg.whisper_compute)
    return _MODEL


def release() -> None:
    """Drop Whisper so a local LLM can use the GPU memory."""
    global _MODEL
    _MODEL = None
    gc.collect()


def transcribe(cfg: Config, wav_path: str, video_id: str, window_start_ms: int) -> tuple[pd.DataFrame, dict]:
    segments, info = _model(cfg).transcribe(
        wav_path, beam_size=cfg.whisper_beam, word_timestamps=True, multilingual=True,
        vad_filter=True, vad_parameters={"min_silence_duration_ms": cfg.vad_min_silence_ms},
        condition_on_previous_text=False, initial_prompt=PROMPT)
    rows = []
    for seg in segments:
        for w in seg.words or []:
            rows.append({"video_id": video_id, "word": w.word.strip(),
                         "start_ms": window_start_ms + int(round(w.start * 1000)),
                         "end_ms": window_start_ms + int(round(w.end * 1000)),
                         "prob": round(float(w.probability), 3)})
    words = pd.DataFrame(rows, columns=["video_id", "word", "start_ms", "end_ms", "prob"])
    if cfg.llm_provider == "ollama":
        release()
    return words, {"speech_s": round(info.duration_after_vad, 1), "audio_s": round(info.duration, 1)}
