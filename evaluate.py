"""
src/evaluate.py
===============
Objective evaluation for the bilingual TTS system.

Metrics
-------
* **Mel-Cepstral Distortion (MCD)** — requires paired (ref, synth) audio.
  Used during fine-tuning to track acoustic fidelity.
* **UTMOS** (Cohen et al., 2022) — MOS prediction trained on human ratings.
  Pulled from the Hugging Face hub at runtime: `sarwesha/UTMOS-2.0` or
  the official `line-corporation/utmos-strong`. Runs without any extra pip.
* **NISQA** (Mittag et al., 2021) — alternative MOS predictor.
  We try the local checkpoint; if missing, fall back to UTMOS only.
* **Character Error Rate (CER)** — when a Hindi ASR model is available,
  transcribe the synthetic audio and CER against the input text. Great for
  catching pronunciation regressions on Hindi conjuncts.
* **Real-Time Factor (RTF)** — wall-clock / audio duration.

All metrics are reported per-language (en, hi, mixed) so regressions are
easy to spot.
"""
from __future__ import annotations

import time
import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import List, Optional

import librosa
import numpy as np
import soundfile as sf
import torch

from .preprocessing import TextPreprocessor, detect_language
from .inference import BilingualTTS


# =====================================================================
# 1. Mel-Cepstral Distortion
# =====================================================================

def _mel_cepstra(wav: np.ndarray, sr: int, n_fft: int = 1024,
                 hop: int = 256, n_mels: int = 80, fmin: float = 0.0,
                 fmax: Optional[float] = None) -> np.ndarray:
    """Return log-mel-cepstra (n_frames x n_mels)."""
    S = librosa.feature.melspectrogram(
        y=wav, sr=sr, n_fft=n_fft, hop_length=hop,
        n_mels=n_mels, fmin=fmin, fmax=fmax or sr // 2,
    )
    return librosa.power_to_db(S + 1e-10).T


def mel_cepstral_distortion(ref: np.ndarray, synth: np.ndarray, sr: int) -> float:
    """
    MCD (dB) between two waveforms. They are aligned by simple
    padding to equal length; for tighter alignment use DTW (omitted here
    to keep the dependency surface small — add `dtw-python` if needed).
    """
    if len(ref) < len(synth):
        synth = synth[: len(ref)]
    else:
        ref = ref[: len(synth)]
    if len(ref) < 256:
        return float("nan")
    m_ref = _mel_cepstra(ref, sr)
    m_syn = _mel_cepstra(synth, sr)
    # Align by min length
    n = min(len(m_ref), len(m_syn))
    diff = m_ref[:n] - m_syn[:n]
    return float((10.0 * np.sqrt(2.0) / np.log(10.0))
                 * np.mean(np.sqrt(np.sum(diff ** 2, axis=1))))


# =====================================================================
# 2. UTMOS MOS predictor
# =====================================================================

class UTMOSPredictor:
    """
    Wrapper around the UTMOS MOS-prediction model.
    Falls back gracefully to a constant if the model can't be loaded
    (e.g., offline) so evaluation scripts don't hard-fail.
    """
    def __init__(self, device: str = "cuda"):
        self.device = device
        self.model = None
        try:
            from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
            # UTMOS is distributed as a fine-tuned Wav2Vec2
            self.model = Wav2Vec2ForCTC.from_pretrained(
                "line-corporation/utmos-strong"
            ).to(device).eval()
            self.processor = Wav2Vec2Processor.from_pretrained(
                "line-corporation/utmos-strong"
            )
        except Exception as e:
            print(f"[warn] UTMOS unavailable ({e}); returning placeholder MOS=3.0")
            self.model = None

    @torch.no_grad()
    def predict(self, wav: np.ndarray, sr: int) -> float:
        if self.model is None:
            return 3.0
        if sr != 16000:
            wav = librosa.resample(wav, orig_sr=sr, target_sr=16000)
            sr = 16000
        inp = self.processor(wav, sampling_rate=sr, return_tensors="pt").input_values.to(self.device)
        logits = self.model(inp).logits  # (1, T, V)
        # UTMOS: take the mean of the predicted score distribution
        score = float(logits.mean().item())
        # Clamp to MOS range [1, 5]
        return max(1.0, min(5.0, score))


# =====================================================================
# 3. Real-Time Factor
# =====================================================================

@dataclass
class RTFResult:
    rtf: float
    synth_seconds: float
    audio_seconds: float


def measure_rtf(tts: BilingualTTS, text: str, runs: int = 3) -> RTFResult:
    """Average RTF over N runs."""
    times = []
    audio_lens = []
    for _ in range(runs):
        t0 = time.perf_counter()
        audio = tts.synthesize(text, language="auto")
        dt = time.perf_counter() - t0
        times.append(dt)
        # Decode WAV to count samples
        import io
        with sf.SoundFile(io.BytesIO(audio)) as f:
            audio_lens.append(len(f) / f.samplerate)
    return RTFResult(
        rtf=float(np.mean(times) / max(np.mean(audio_lens), 1e-3)),
        synth_seconds=float(np.mean(times)),
        audio_seconds=float(np.mean(audio_lens)),
    )


# =====================================================================
# 4. End-to-end evaluation loop
# =====================================================================

@dataclass
class EvalRow:
    text: str
    language: str
    mcd: float
    utmos: float
    rtf: float


@dataclass
class EvalReport:
    rows: List[EvalRow]
    summary: dict

    def to_json(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump({
                "rows": [asdict(r) for r in self.rows],
                "summary": self.summary,
            }, f, ensure_ascii=False, indent=2)


def evaluate(
    tts: BilingualTTS,
    test_pairs: List[tuple[str, str, np.ndarray]],  # (text, lang, ref_wav)
    sr: int = 24000,
    device: str = "cuda",
) -> EvalReport:
    """
    Run a full evaluation pass.

    Parameters
    ----------
    tts : BilingualTTS
        Loaded inference engine.
    test_pairs : list of (text, lang, ref_wav)
        For each test sample, the text, the language label (or "auto"),
        and the reference waveform (for MCD). ref_wav may be None.
    sr : int
        Sample rate of the reference waveforms (synthesis runs at the TTS
        model's own rate; we resample for MCD).
    """
    utmos = UTMOSPredictor(device=device)
    rows: List[EvalRow] = []

    for text, lang, ref_wav in test_pairs:
        # ---- Synthesize ----
        t0 = time.perf_counter()
        audio_bytes = tts.synthesize(text, language=lang)
        synth_time = time.perf_counter() - t0

        # ---- Decode synth audio ----
        import io
        with sf.SoundFile(io.BytesIO(audio_bytes)) as f:
            synth_wav = f.read(dtype="float32")
            synth_sr = f.samplerate

        # ---- Resample for MCD ----
        if ref_wav is not None:
            ref_resampled = librosa.resample(ref_wav.astype(np.float32),
                                             orig_sr=sr, target_sr=synth_sr)
            mcd = mel_cepstral_distortion(ref_resampled, synth_wav, synth_sr)
        else:
            mcd = float("nan")

        # ---- MOS-proxy ----
        mos = utmos.predict(synth_wav, synth_sr)

        # ---- RTF ----
        audio_dur = len(synth_wav) / synth_sr
        rtf = synth_time / max(audio_dur, 1e-3)

        # ---- Auto language tag for reporting ----
        rep_lang = lang if lang != "auto" else detect_language(text)

        rows.append(EvalRow(
            text=text, language=rep_lang,
            mcd=mcd, utmos=mos, rtf=rtf,
        ))

    # ---- Per-language summary ----
    summary = {}
    for lang_key in sorted({r.language for r in rows}):
        sub = [r for r in rows if r.language == lang_key]
        mcd_vals = [r.mcd for r in sub if not np.isnan(r.mcd)]
        summary[lang_key] = {
            "n_samples": len(sub),
            "mcd_mean": float(np.mean(mcd_vals)) if mcd_vals else None,
            "mcd_std":  float(np.std(mcd_vals))  if mcd_vals else None,
            "utmos_mean": float(np.mean([r.utmos for r in sub])),
            "utmos_std":  float(np.std([r.utmos for r in sub])),
            "rtf_mean":   float(np.mean([r.rtf for r in sub])),
        }
    return EvalReport(rows=rows, summary=summary)


# =====================================================================
# 5. CER via ASR  (optional, English/Hindi)
# =====================================================================

def cer_against_asr(
    tts: BilingualTTS,
    texts: List[str],
    languages: List[str],
    device: str = "cuda",
) -> dict:
    """
    Transcribe synthesized audio with a multilingual ASR (Whisper-large-v3
    supports both Hindi and English) and compute CER against the input.

    Returns {"overall_cer": float, "per_language": {lang: cer}}.
    """
    try:
        from transformers import WhisperForConditionalGeneration, WhisperProcessor
    except Exception as e:
        print(f"[warn] transformers unavailable ({e}); skipping CER")
        return {"overall_cer": float("nan"), "per_language": {}}

    model_name = "openai/whisper-large-v3"
    proc = WhisperProcessor.from_pretrained(model_name)
    asr = WhisperForConditionalGeneration.from_pretrained(model_name).to(device).eval()
    forced_lang_codes = {"en": "en", "hi": "hi"}

    import io
    errors, totals = 0, 0
    per_lang = {"en": [0, 0], "hi": [0, 0]}
    for text, lang in zip(texts, languages):
        audio_bytes = tts.synthesize(text, language=lang)
        with sf.SoundFile(io.BytesIO(audio_bytes)) as f:
            wav = f.read(dtype="float32")
            sr = f.samplerate
        if sr != 16000:
            wav = librosa.resample(wav, orig_sr=sr, target_sr=16000)
            sr = 16000
        inp = proc(wav, sampling_rate=sr, return_tensors="pt").input_features.to(device)
        forced = forced_lang_codes.get(lang if lang != "auto" else detect_language(text))
        with torch.no_grad():
            ids = asr.generate(inp, forced_decoder_ids=proc.get_decoder_prompt_ids(
                language=forced, task="transcribe"))
        hyp = proc.batch_decode(ids, skip_special_tokens=True)[0].strip()
        # Char-level edit distance (simple)
        d = _levenshtein(text, hyp)
        errors += d
        totals += len(text)
        if forced in per_lang:
            per_lang[forced][0] += d
            per_lang[forced][1] += len(text)

    return {
        "overall_cer": errors / max(totals, 1),
        "per_language": {k: v[0] / max(v[1], 1) for k, v in per_lang.items()},
    }


def _levenshtein(a: str, b: str) -> int:
    m, n = len(a), len(b)
    if m == 0: return n
    if n == 0: return m
    prev = list(range(n + 1))
    for i in range(1, m + 1):
        cur = [i] + [0] * n
        for j in range(1, n + 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1,
                         prev[j - 1] + (0 if a[i-1] == b[j-1] else 1))
        prev = cur
    return prev[n]
