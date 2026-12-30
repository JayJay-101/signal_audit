"""faster-whisper large-v3 with its built-in Silero VAD. Word times are original-media milliseconds."""
from __future__ import annotations

import ctypes
import gc
import glob
import importlib.util
import wave

import numpy as np
import pandas as pd

from config import Config

PROMPT = ("Nifty, Bank Nifty, Sensex, call, put, CE, PE, buy, sell, entry, exit, stop loss, "
          "target, trail, book profit, strike, premium, breakout.")
_MODEL = None


def preload_cuda() -> list[str]:
    """CTranslate2 needs the CUDA 12 libcublas/libcudnn, which newer Colab images lack. Load the copies from
    the nvidia-* pip packages up front; changing LD_LIBRARY_PATH inside a running kernel has no effect."""
    pending = []
    for package in ("nvidia.cublas", "nvidia.cudnn"):
        try:
            spec = importlib.util.find_spec(package)
        except ModuleNotFoundError:
            continue
        for root in spec.submodule_search_locations if spec else []:
            pending += sorted(glob.glob(f"{root}/lib/lib*.so*"))
    loaded = []
    for _ in range(3):  # some libraries depend on ones later in the list
        for path in list(pending):
            try:
                ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)
            except OSError:
                continue
            pending.remove(path)
            loaded.append(path)
    return loaded


def _model(cfg: Config):
    global _MODEL
    if _MODEL is None:
        if cfg.whisper_device == "cuda":
            preload_cuda()
        from faster_whisper import WhisperModel
        _MODEL = WhisperModel(cfg.whisper_model, device=cfg.whisper_device,
                              compute_type=cfg.whisper_compute)
    return _MODEL


def release() -> None:
    """Drop Whisper so a local LLM can use the GPU memory."""
    global _MODEL
    _MODEL = None
    gc.collect()


def load_wav(path: str) -> np.ndarray:
    """16 kHz mono PCM (as written by fetch.extract_wav) -> float32. Passing samples to faster-whisper
    avoids its PyAV decoder, which breaks with av>=19."""
    with wave.open(path, "rb") as f:
        assert (f.getframerate(), f.getnchannels(), f.getsampwidth()) == (16000, 1, 2)
        return np.frombuffer(f.readframes(f.getnframes()), np.int16).astype(np.float32) / 32768.0


def transcribe(cfg: Config, wav_path: str, video_id: str, window_start_ms: int) -> tuple[pd.DataFrame, dict]:
    segments, info = _model(cfg).transcribe(
        load_wav(wav_path), beam_size=cfg.whisper_beam, word_timestamps=True, multilingual=True,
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
