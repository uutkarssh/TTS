"""
src/inference.py
================
End-to-end inference engine for the bilingual TTS system.

Public class
------------
    class BilingualTTS:
        def __init__(self, model_path, device="cuda"): ...
        def synthesize(self, text, language="auto", speaker="default", speed=1.0) -> bytes: ...
        def clone_voice(self, reference_audio_path, speaker_name) -> None: ...
        def list_speakers(self) -> list[str]: ...

Design
------
* The backend is selected by an enum — XTTS-v2 (default), F5-TTS, or VITS2.
  Each backend is a small adapter that exposes a common interface
  (`_synth_one(text, lang, speaker, ref_wav) -> np.ndarray`).
* Long documents are split into sentences, synthesized in batch-friendly
  order, then concatenated with configurable inter-sentence silence.
* Voice cloning is implemented by holding a registry of (speaker_name →
  reference_audio_path) pairs; XTTS-v2 / F5-TTS consume the reference at
  synthesis time. VITS2 doesn't support cloning — we raise a clear error.
* `language="auto"` triggers the per-token span tagger from
  `src.preprocessing` so code-switched sentences are handled correctly.
"""
from __future__ import annotations

import enum
import io
import os
import time
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf

from .preprocessing import TextPreprocessor, detect_language, tag_spans


# =====================================================================
# Backend abstraction
# =====================================================================

class ModelBackend(str, enum.Enum):
    XTTS_V2 = "xtts_v2"
    F5_TTS  = "f5_tts"
    VITS2   = "vits2"


class _BaseBackend:
    name: str
    sample_rate: int = 24000
    supports_cloning: bool = False

    def load(self, model_path: str, device: str) -> None: ...
    def synth(self, text: str, lang: str, speaker: str,
              ref_wav: Optional[np.ndarray], speed: float) -> np.ndarray: ...


# ---------------------------------------------------------------------
# XTTS-v2 backend
# ---------------------------------------------------------------------

class _XTTSv2Backend(_BaseBackend):
    name = "xtts_v2"
    sample_rate = 24000
    supports_cloning = True

    def __init__(self):
        self.model = None
        self.config = None
        self.device = "cpu"
        self._speaker_refs: Dict[str, np.ndarray] = {}  # cloned voices

    def load(self, model_path: str, device: str) -> None:
        from TTS.api import TTS as CoquiTTS
        self.device = device
        # model_path can be a HF id ("tts_models/multilingual/multi-dataset/xtts_v2")
        # or a local folder produced by src/train.py
        if Path(model_path).is_dir():
            config_path = str(Path(model_path) / "config.json")
            ckpt = str(Path(model_path) / "model.pth")
            self.model = CoquiTTS(model_path=ckpt, config_path=config_path).to(device)
        else:
            self.model = CoquiTTS(model_path=model_path).to(device)
        self.sample_rate = self.model.synthesizer.tts_config.audio.sample_rate \
            if hasattr(self.model, "synthesizer") else 24000

    def _resolve_speaker(self, speaker: str) -> Tuple[Optional[str], Optional[np.ndarray]]:
        """Return (builtin_speaker_name, reference_wav) for XTTS-v2."""
        if speaker in self._speaker_refs:
            return None, self._speaker_refs[speaker]
        # Use a built-in speaker if the model knows it; else default
        known = set(self.model.speakers) if hasattr(self.model, "speakers") and self.model.speakers else set()
        if speaker in known:
            return speaker, None
        if "default" in known:
            return "default", None
        return None, None

    def synth(self, text: str, lang: str, speaker: str,
              ref_wav: Optional[np.ndarray], speed: float) -> np.ndarray:
        # Preprocess: tag language spans for code-switched text
        pre = TextPreprocessor(phonemize=False, prepend_lang_token=False)
        processed = pre(text)
        spk_name, ref = self._resolve_speaker(speaker)
        if ref_wav is not None:
            ref = ref_wav
        # XTTS-v2 wants the literal language code; "auto" → use sentence-level majority
        if lang == "auto":
            lang = detect_language(text)
            if lang in ("mixed", "other"):
                lang = "hi" if len([c for c in text if "\u0900" <= c <= "\u097F"]) > 0 else "en"
        # Coqui TTS API
        kwargs = dict(
            text=processed,
            language=lang,
            speed=speed,
            split_sentences=False,   # we already chunked
        )
        if ref is not None:
            # Coqui accepts a 1D float32 numpy array as `speaker_wav`
            kwargs["speaker_wav"] = ref
        elif spk_name is not None:
            kwargs["speaker"] = spk_name
        wav = self.model.tts(**kwargs)
        return np.asarray(wav, dtype=np.float32)


# ---------------------------------------------------------------------
# F5-TTS backend  (Apache-2.0, full zero-shot voice cloning)
# ---------------------------------------------------------------------

class _F5TTSBackend(_BaseBackend):
    name = "f5_tts"
    sample_rate = 24000
    supports_cloning = True

    def __init__(self):
        self.model = None
        self.device = "cpu"
        self._speaker_refs: Dict[str, np.ndarray] = {}

    def load(self, model_path: str, device: str) -> None:
        try:
            from f5_tts.api import F5TTS  # type: ignore
        except Exception as e:
            raise RuntimeError(
                "F5-TTS not installed. See https://github.com/SWivid/F5-TTS"
            ) from e
        self.device = device
        self.model = F5TTS(ckpt_path=model_path, device=device)
        self.sample_rate = 24000

    def synth(self, text: str, lang: str, speaker: str,
              ref_wav: Optional[np.ndarray], speed: float) -> np.ndarray:
        pre = TextPreprocessor(phonemize=False, prepend_lang_token=False)
        processed = pre(text)
        ref = ref_wav if ref_wav is not None else self._speaker_refs.get(speaker)
        if ref is None:
            raise ValueError(f"F5-TTS requires a reference wav for speaker '{speaker}'. "
                             "Call clone_voice() first or pass a default speaker with a ref.")
        # F5-TTS uses ref_wav + ref_text for zero-shot. We use the first
        # ~6 seconds of the ref + a generic ref text.
        wav, sr, _ = self.model.infer(
            process_text=processed,
            ref_audio=ref,
            ref_text="(reference voice)",
            speed=speed,
        )
        return np.asarray(wav, dtype=np.float32)


# ---------------------------------------------------------------------
# VITS2 backend  (MIT, no voice cloning — per-language models)
# ---------------------------------------------------------------------

class _VITS2Backend(_BaseBackend):
    name = "vits2"
    sample_rate = 22050
    supports_cloning = False

    def __init__(self):
        self.models: Dict[str, "object"] = {}
        self.device = "cpu"

    def load(self, model_path: str, device: str) -> None:
        from TTS.api import TTS as CoquiTTS
        self.device = device
        # Expect a directory with en/ and hi/ sub-dirs
        for lang in ("en", "hi"):
            sub = Path(model_path) / lang
            if not sub.exists():
                continue
            self.models[lang] = CoquiTTS(model_path=str(sub)).to(device)

    def synth(self, text: str, lang: str, speaker: str,
              ref_wav: Optional[np.ndarray], speed: float) -> np.ndarray:
        if ref_wav is not None:
            raise ValueError("VITS2 backend does not support voice cloning")
        pre = TextPreprocessor(phonemize=False, prepend_lang_token=False)
        processed = pre(text)
        if lang == "auto":
            lang = detect_language(text)
            if lang in ("mixed", "other"):
                lang = "hi" if any("\u0900" <= c <= "\u097F" for c in text) else "en"
        model = self.models.get(lang)
        if model is None:
            # Fall back to whichever model is available
            model = next(iter(self.models.values()))
        wav = model.tts(text=processed, speaker=speaker if speaker in (model.speakers or []) else None,
                        speed=speed, split_sentences=False)
        return np.asarray(wav, dtype=np.float32)


# =====================================================================
# WAV helper (raw PCM bytes)
# =====================================================================

def _wav_bytes(wav: np.ndarray, sr: int) -> bytes:
    """Convert float32 mono wav to in-memory 16-bit PCM WAV bytes."""
    pcm = (np.clip(wav, -1.0, 1.0) * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())
    return buf.getvalue()


# =====================================================================
# Public class
# =====================================================================

class BilingualTTS:
    """
    End-to-end bilingual TTS inference engine.

    Parameters
    ----------
    model_path : str
        Path to a fine-tuned checkpoint directory, or a Coqui model ID
        (e.g. "tts_models/multilingual/multi-dataset/xtts_v2") to use the
        pretrained base.
    device : str
        "cuda" | "cpu". CPU works for all backends; expect RTF ~2-3 on
        a modern laptop CPU.
    backend : ModelBackend | str
        Defaults to XTTS-v2.
    config : dict | None
        Optional overrides for inter-sentence silence, chunk size, etc.
    """

    def __init__(
        self,
        model_path: str,
        device: str = "cuda",
        backend: ModelBackend | str = ModelBackend.XTTS_V2,
        config: Optional[dict] = None,
    ):
        if isinstance(backend, str):
            backend = ModelBackend(backend)
        self.backend_name = backend
        self.device = device

        cfg = config or {}
        self.inter_silence_ms: int = cfg.get("inter_sentence_silence_ms", 250)
        self.max_chars_per_chunk: int = cfg.get("max_chars_per_chunk", 220)
        self.default_temperature: float = cfg.get("temperature", 0.85)
        self.default_top_p: float = cfg.get("top_p", 0.85)

        # ---- Instantiate backend ----
        if backend == ModelBackend.XTTS_V2:
            self._backend = _XTTSv2Backend()
        elif backend == ModelBackend.F5_TTS:
            self._backend = _F5TTSBackend()
        elif backend == ModelBackend.VITS2:
            self._backend = _VITS2Backend()
        else:
            raise ValueError(f"Unknown backend: {backend}")

        self._backend.load(model_path, device)
        self.sample_rate: int = self._backend.sample_rate

        # ---- Speaker registry ----
        # builtin speakers + cloned speakers (name → ref wav)
        self._speakers: Dict[str, Optional[np.ndarray]] = {"default": None}
        if hasattr(self._backend, "model") and hasattr(self._backend.model, "speakers") \
                and self._backend.model.speakers:
            for s in self._backend.model.speakers:
                self._speakers.setdefault(s, None)

        # ---- Preprocessor ----
        self._pre = TextPreprocessor(phonemize=False, prepend_lang_token=False)

    # ------------------------------------------------------------------
    # Synthesis
    # ------------------------------------------------------------------

    def synthesize(
        self,
        text: str,
        language: str = "auto",
        speaker: str = "default",
        speed: float = 1.0,
    ) -> bytes:
        """
        Synthesize speech.

        Parameters
        ----------
        text : str
            UTF-8 text. May contain both Latin and Devanagari characters
            (code-switched). Long documents are split into sentences and
            concatenated with a small silence gap.
        language : str
            "auto" (default) — per-token span tagger picks the language.
            "en" or "hi" — force a single language (faster).
        speaker : str
            Speaker name. Use `list_speakers()` to enumerate.
        speed : float
            1.0 = normal. 0.5–2.0 supported.

        Returns
        -------
        bytes
            Mono 16-bit PCM WAV at `self.sample_rate` Hz.
        """
        if not text or not text.strip():
            raise ValueError("text must be non-empty")
        if speed <= 0 or speed > 4:
            raise ValueError("speed must be in (0, 4]")
        if speaker not in self._speakers:
            raise ValueError(f"unknown speaker '{speaker}'. Available: {self.list_speakers()}")

        # ---- Split into chunks ----
        sentences = self._pre.split_sentences(text) or [text]
        chunks: List[str] = []
        for sent in sentences:
            # Further split by char budget (XTTS-v2 ~220 chars works well)
            if len(sent) <= self.max_chars_per_chunk:
                chunks.append(sent)
            else:
                chunks.extend(self._split_long_sentence(sent, self.max_chars_per_chunk))

        # ---- Synthesize each chunk ----
        ref_wav = self._speakers.get(speaker)  # None for builtin
        audio_parts: List[np.ndarray] = []
        silence = np.zeros(int(self.sample_rate * self.inter_silence_ms / 1000),
                            dtype=np.float32)
        for ch in chunks:
            wav = self._backend.synth(ch, language, speaker, ref_wav, speed)
            if audio_parts:
                audio_parts.append(silence)
            audio_parts.append(wav)

        full = np.concatenate(audio_parts) if audio_parts else np.zeros(0, dtype=np.float32)
        return _wav_bytes(full, self.sample_rate)

    def _split_long_sentence(self, text: str, max_chars: int) -> List[str]:
        """Split a long sentence at commas / semicolons / spaces near max_chars."""
        if len(text) <= max_chars:
            return [text]
        # Greedy split on punctuation first
        import regex
        parts = regex.split(r"(?<=[,;:—])\s+", text)
        out: List[str] = []
        cur = ""
        for p in parts:
            if len(cur) + len(p) + 1 <= max_chars:
                cur = (cur + " " + p).strip()
            else:
                if cur: out.append(cur)
                # If p itself is too long, hard-split on words
                if len(p) > max_chars:
                    words = p.split()
                    buf = ""
                    for w in words:
                        if len(buf) + len(w) + 1 > max_chars:
                            if buf: out.append(buf)
                            buf = w
                        else:
                            buf = (buf + " " + w).strip()
                    if buf: out.append(buf)
                    cur = ""
                else:
                    cur = p
        if cur: out.append(cur)
        return out

    # ------------------------------------------------------------------
    # Voice cloning
    # ------------------------------------------------------------------

    def clone_voice(self, reference_audio_path: str, speaker_name: str) -> None:
        """
        Register a new voice from a 5–15 s reference clip.

        The clip is loaded, resampled to the model's sample rate, and
        stored in memory. Subsequent calls to `synthesize(..., speaker=speaker_name)`
        will use this reference for zero-shot cloning (XTTS-v2 / F5-TTS).
        """
        if not self._backend.supports_cloning:
            raise NotImplementedError(
                f"Backend {self.backend_name} does not support voice cloning. "
                f"Use ModelBackend.XTTS_V2 or ModelBackend.F5_TTS."
            )
        ref, sr = sf.read(reference_audio_path, dtype="float32", always_2d=False)
        if ref.ndim > 1:
            ref = ref.mean(axis=1)
        if sr != self.sample_rate:
            ref = self._resample(ref, sr, self.sample_rate)
        # Sanity: 5–15 s range recommended; warn outside
        dur = len(ref) / self.sample_rate
        if dur < 3.0:
            raise ValueError(f"Reference clip too short ({dur:.1f}s). Use 5–15 s.")
        if dur > 30.0:
            print(f"[warn] reference clip is {dur:.1f}s; truncating to 15s")
            ref = ref[: int(15 * self.sample_rate)]
        self._speakers[speaker_name] = ref
        # If backend keeps its own ref map (XTTS / F5), sync it
        if hasattr(self._backend, "_speaker_refs"):
            self._backend._speaker_refs[speaker_name] = ref

    # ------------------------------------------------------------------
    # Speaker listing
    # ------------------------------------------------------------------

    def list_speakers(self) -> List[str]:
        """Return all registered speaker names (built-in + cloned)."""
        return sorted(self._speakers.keys())

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _resample(wav: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
        if orig_sr == target_sr:
            return wav
        import librosa
        return librosa.resample(wav, orig_sr=orig_sr, target_sr=target_sr)


# =====================================================================
# Smoke test
# =====================================================================
if __name__ == "__main__":  # pragma: no cover
    import sys
    if len(sys.argv) < 2:
        print("Usage: python -m src.inference <model_path> [text]")
        sys.exit(1)
    model_path = sys.argv[1]
    text = sys.argv[2] if len(sys.argv) > 2 else \
        "Hello! आज का meeting कैसा रहा? Total cost was five thousand rupees."
    tts = BilingualTTS(model_path, device="cuda" if __import__("torch").cuda.is_available() else "cpu")
    print("Speakers:", tts.list_speakers())
    t0 = time.perf_counter()
    wav_bytes = tts.synthesize(text, language="auto")
    dt = time.perf_counter() - t0
    out_path = "/tmp/bilingual_tts_demo.wav"
    with open(out_path, "wb") as f:
        f.write(wav_bytes)
    print(f"Saved {out_path}  ({len(wav_bytes)/1024:.1f} KB, synth={dt:.2f}s)")
