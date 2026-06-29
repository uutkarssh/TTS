"""
src/data_loader.py
==================
Unified dataset / manifest handling for bilingual TTS fine-tuning.

The single source of truth is a JSONL manifest. Each line:

    {
      "audio_path": "/abs/path/clip.wav",
      "text": "original transcript",
      "text_normalized": "normalized transcript (after preprocessing)",
      "language": "en" | "hi",
      "speaker": "ljspeech_001" | "vctk_speaker_p225" | "indic_hi_spk_03",
      "duration": 5.42,
      "sample_rate": 22050
    }

Loaders for each raw corpus convert their native format into this manifest
once (see scripts/prepare_data.py). At training time we read the manifest
and yield model-ready batches.

Datasets & licenses
-------------------
* LJSpeech-1.1   (Public Domain)            — single-speaker EN (~24h)
* VCTK           (CC-BY-4.0)                — 110-speaker EN (~44h)
* LibriTTS-R     (CC-BY-4.0)                — multi-speaker EN (~585h)
* IndicTTS Hindi (CC-BY-4.0, research OK)   — multi-speaker HI
* Common Voice 16.1 HI (CC0)                — multi-speaker HI (~30h validated)
* IndicVoices-R  (CC-BY-4.0)                — multi-speaker HI (~140h)
"""
from __future__ import annotations

import json
import os
import random
import soundfile as sf
import librosa
import numpy as np
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterator, List, Optional

from .preprocessing import TextPreprocessor, detect_language


# =====================================================================
# 1. Manifest I/O
# =====================================================================

@dataclass
class ManifestEntry:
    audio_path: str
    text: str
    text_normalized: str
    language: str
    speaker: str
    duration: float
    sample_rate: int


def read_manifest(path: str) -> List[ManifestEntry]:
    out: List[ManifestEntry] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            out.append(ManifestEntry(**d))
    return out


def write_manifest(path: str, entries: List[ManifestEntry]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for e in entries:
            f.write(json.dumps(e.__dict__, ensure_ascii=False) + "\n")


# =====================================================================
# 2. Raw-corpus loaders  (each returns List[ManifestEntry])
# =====================================================================

def load_ljspeech(root: str, speaker_tag: str = "ljspeech") -> List[ManifestEntry]:
    """
    Expects the standard LJSpeech-1.1 layout:
        root/wavs/LJ001-0001.wav
        root/metadata.csv  (id|raw|normalized)
    """
    entries: List[ManifestEntry] = []
    meta = Path(root) / "metadata.csv"
    pre = TextPreprocessor(phonemize=False)
    with open(meta, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split("|")
            if len(parts) < 3:
                continue
            utt_id, raw, norm = parts[0], parts[1], parts[2]
            wav_path = Path(root) / "wavs" / f"{utt_id}.wav"
            if not wav_path.exists():
                continue
            info = sf.info(str(wav_path))
            entries.append(ManifestEntry(
                audio_path=str(wav_path),
                text=raw,
                text_normalized=pre(norm),
                language="en",
                speaker=speaker_tag,
                duration=info.duration,
                sample_rate=info.samplerate,
            ))
    return entries


def load_vctk(root: str) -> List[ManifestEntry]:
    """
    VCTK layout:
        root/wav48_silence_trimmed/p225/p225_001_mic1.flac
        root/txt/p225/p225_001.txt
    """
    entries: List[ManifestEntry] = []
    pre = TextPreprocessor(phonemize=False)
    txt_root = Path(root) / "txt"
    wav_root = Path(root) / "wav48_silence_trimmed"
    for spk_dir in sorted(txt_root.iterdir()):
        if not spk_dir.is_dir():
            continue
        speaker = spk_dir.name
        for txt_file in spk_dir.glob("*.txt"):
            utt_id = txt_file.stem
            text = txt_file.read_text(encoding="utf-8").strip()
            wav_path = wav_root / speaker / f"{utt_id}_mic1.flac"
            if not wav_path.exists():
                wav_path = wav_root / speaker / f"{utt_id}_mic2.flac"
            if not wav_path.exists():
                continue
            info = sf.info(str(wav_path))
            entries.append(ManifestEntry(
                audio_path=str(wav_path),
                text=text,
                text_normalized=pre(text),
                language="en",
                speaker=f"vctk_{speaker}",
                duration=info.duration,
                sample_rate=info.samplerate,
            ))
    return entries


def load_libritts(root: str) -> List[ManifestEntry]:
    """
    LibriTTS-R layout:
        root/train-clean-100/<spk>/<chap>/<spk>_<chap>_<utt>.wav
        + matching .normalized.txt (Lab inside the same dir)
    """
    entries: List[ManifestEntry] = []
    pre = TextPreprocessor(phonemize=False)
    for split_dir in Path(root).iterdir():
        if not split_dir.is_dir():
            continue
        for spk_dir in split_dir.iterdir():
            if not spk_dir.is_dir():
                continue
            for chap_dir in spk_dir.iterdir():
                if not chap_dir.is_dir():
                    continue
                for wav_path in chap_dir.glob("*.wav"):
                    utt = wav_path.stem
                    norm_path = chap_dir / f"{utt}.normalized.txt"
                    raw_path = chap_dir / f"{utt}.original.txt"
                    text = (norm_path.read_text(encoding="utf-8").strip()
                            if norm_path.exists()
                            else (raw_path.read_text(encoding="utf-8").strip()
                                  if raw_path.exists() else ""))
                    if not text:
                        continue
                    info = sf.info(str(wav_path))
                    entries.append(ManifestEntry(
                        audio_path=str(wav_path),
                        text=text,
                        text_normalized=pre(text),
                        language="en",
                        speaker=f"libri_{spk_dir.name}",
                        duration=info.duration,
                        sample_rate=info.samplerate,
                    ))
    return entries


def load_indic_tts_hindi(root: str) -> List[ManifestEntry]:
    """
    AI4Bharat IndicTTS Hindi layout (typical):
        root/hindi/female/utterance_001.wav  + .txt
        root/hindi/male/utterance_002.wav    + .txt
    """
    entries: List[ManifestEntry] = []
    pre = TextPreprocessor(phonemize=False)
    for spk_dir in Path(root).rglob("*"):
        if not spk_dir.is_dir():
            continue
        for wav_path in spk_dir.glob("*.wav"):
            txt_path = wav_path.with_suffix(".txt")
            if not txt_path.exists():
                continue
            text = txt_path.read_text(encoding="utf-8").strip()
            if not text:
                continue
            speaker = f"indic_hi_{spk_dir.name}"
            info = sf.info(str(wav_path))
            entries.append(ManifestEntry(
                audio_path=str(wav_path),
                text=text,
                text_normalized=pre(text),
                language="hi",
                speaker=speaker,
                duration=info.duration,
                sample_rate=info.samplerate,
            ))
    return entries


def load_common_voice_hindi(root: str) -> List[ManifestEntry]:
    """
    Mozilla Common Voice 16.1 HI layout:
        root/hi/validated.tsv
        root/hi/clips/<clip>.mp3
    """
    import csv
    entries: List[ManifestEntry] = []
    pre = TextPreprocessor(phonemize=False)
    tsv = Path(root) / "hi" / "validated.tsv"
    clips = Path(root) / "hi" / "clips"
    with open(tsv, encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            mp3_path = clips / row["path"]
            if not mp3_path.exists():
                continue
            text = row.get("sentence", "").strip()
            if not text:
                continue
            # Common Voice MP3s need probing; use librosa.duration
            try:
                dur = librosa.get_duration(path=str(mp3_path))
            except Exception:
                continue
            entries.append(ManifestEntry(
                audio_path=str(mp3_path),
                text=text,
                text_normalized=pre(text),
                language="hi",
                speaker=f"cv_hi_{row.get('client_id', 'anon')[:8]}",
                duration=dur,
                sample_rate=48000,  # CV is 48kHz
            ))
    return entries


def load_indic_voices_r(root: str) -> List[ManifestEntry]:
    """
    AI4Bharat IndicVoices-R provides per-language JSON metadata + audio.
    Layout assumption:
        root/hi/data/<utt>.wav
        root/hi/metadata.jsonl
    """
    entries: List[ManifestEntry] = []
    pre = TextPreprocessor(phonemize=False)
    meta = Path(root) / "hi" / "metadata.jsonl"
    audio_dir = Path(root) / "hi" / "data"
    with open(meta, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            wav_path = audio_dir / d["audio_filename"]
            if not wav_path.exists():
                continue
            text = d.get("text", "").strip()
            entries.append(ManifestEntry(
                audio_path=str(wav_path),
                text=text,
                text_normalized=pre(text),
                language="hi",
                speaker=f"ivr_hi_{d.get('speaker_id', 'anon')}",
                duration=float(d.get("duration", 0.0)),
                sample_rate=int(d.get("sample_rate", 16000)),
            ))
    return entries


# =====================================================================
# 3. Cleaning & filtering
# =====================================================================

def trim_silence(wav: np.ndarray, sr: int, threshold_db: float = -40.0,
                 frame: int = 2048, hop: int = 512) -> np.ndarray:
    """Trim leading/trailing silence using librosa."""
    import librosa
    yt, _ = librosa.effects.trim(wav, top_db=-threshold_db, frame_length=frame, hop_length=hop)
    return yt


def resample_wav(wav: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr:
        return wav
    import librosa
    return librosa.resample(wav, orig_sr=orig_sr, target_sr=target_sr)


def estimate_snr(wav: np.ndarray, sr: int) -> float:
    """Crude SNR estimate (dB). Used to drop low-quality clips."""
    rms = float(np.sqrt(np.mean(wav ** 2)) + 1e-12)
    noise = float(np.std(wav - np.median(wav))) + 1e-12
    return 20.0 * np.log10(rms / noise)


def clean_entries(
    entries: List[ManifestEntry],
    target_sr: int = 24000,
    min_duration: float = 1.0,
    max_duration: float = 22.0,
    max_text_len: int = 400,
    silence_threshold_db: float = -40.0,
    min_snr_db: float = 15.0,
    write_cleaned_audio: bool = False,
    cleaned_audio_root: Optional[str] = None,
) -> List[ManifestEntry]:
    """
    Apply all cleaning filters. Optionally also writes resampled+trimmed
    audio so training never re-decodes the same MP3 twice.
    """
    cleaned: List[ManifestEntry] = []
    for e in entries:
        if not (min_duration <= e.duration <= max_duration):
            continue
        if len(e.text) > max_text_len or len(e.text.strip()) == 0:
            continue
        try:
            wav, sr = librosa.load(e.audio_path, sr=None, mono=True)
        except Exception:
            continue

        # SNR filter
        if estimate_snr(wav, sr) < min_snr_db:
            continue

        # Transcript-vs-duration sanity: rough rule of thumb 50ms < char < 500ms
        char_dur = e.duration / max(len(e.text), 1)
        if not (0.02 < char_dur < 0.7):
            continue

        # Resample + trim
        wav = resample_wav(wav, sr, target_sr)
        wav = trim_silence(wav, target_sr, threshold_db=silence_threshold_db)
        new_dur = len(wav) / target_sr
        if not (min_duration <= new_dur <= max_duration):
            continue

        out_path = e.audio_path
        if write_cleaned_audio and cleaned_audio_root is not None:
            rel = Path(e.audio_path).name
            out_path = str(Path(cleaned_audio_root) / rel)
            sf.write(out_path, wav, target_sr)

        cleaned.append(ManifestEntry(
            audio_path=out_path,
            text=e.text,
            text_normalized=e.text_normalized,
            language=e.language,
            speaker=e.speaker,
            duration=new_dur,
            sample_rate=target_sr,
        ))
    return cleaned


# =====================================================================
# 4. Train / val / test split  (stratified by language & speaker)
# =====================================================================

def split_manifest(
    entries: List[ManifestEntry],
    val_frac: float = 0.05,
    test_frac: float = 0.05,
    seed: int = 42,
) -> tuple[List[ManifestEntry], List[ManifestEntry], List[ManifestEntry]]:
    rng = random.Random(seed)
    # Group by (language, speaker)
    by_group: dict[str, List[ManifestEntry]] = {}
    for e in entries:
        by_group.setdefault(f"{e.language}::{e.speaker}", []).append(e)

    train, val, test = [], [], []
    for g, items in by_group.items():
        rng.shuffle(items)
        n = len(items)
        n_val = max(1, int(n * val_frac))
        n_test = max(1, int(n * test_frac))
        val.extend(items[:n_val])
        test.extend(items[n_val:n_val + n_test])
        train.extend(items[n_val + n_test:])
    rng.shuffle(train); rng.shuffle(val); rng.shuffle(test)
    return train, val, test


# =====================================================================
# 5. PyTorch Dataset  (used by src/train.py)
# =====================================================================

import torch
from torch.utils.data import Dataset, DataLoader


@dataclass
class TTSCollateSample:
    text: str
    audio_path: str
    language: str
    speaker: str


class BilingualTTSDataset(Dataset):
    """
    Lightweight dataset. For XTTS-v2 fine-tuning we yield (text, audio_path,
    language, speaker) tuples — the trainer loads audio lazily because the
    model's own GPT-style dataloader handles mel extraction.
    """
    def __init__(self, entries: List[ManifestEntry], shuffle_speakers: bool = False):
        self.entries = entries
        self.shuffle_speakers = shuffle_speakers
        self.speaker_to_id: dict[str, int] = {
            spk: i for i, spk in enumerate(sorted({e.speaker for e in entries}))
        }
        self.lang_to_id = {"en": 0, "hi": 1}

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, idx: int) -> dict:
        e = self.entries[idx]
        return {
            "text": e.text_normalized,
            "audio_path": e.audio_path,
            "language": e.language,
            "language_id": self.lang_to_id.get(e.language, 0),
            "speaker": e.speaker,
            "speaker_id": self.speaker_to_id[e.speaker],
            "duration": e.duration,
        }


def collate_fn(batch: list[dict]) -> dict:
    """Identity collate — keeps variable-length metadata as lists."""
    return {
        "text": [b["text"] for b in batch],
        "audio_path": [b["audio_path"] for b in batch],
        "language": [b["language"] for b in batch],
        "language_id": torch.tensor([b["language_id"] for b in batch]),
        "speaker": [b["speaker"] for b in batch],
        "speaker_id": torch.tensor([b["speaker_id"] for b in batch]),
        "duration": torch.tensor([b["duration"] for b in batch]),
    }


def make_dataloader(
    entries: List[ManifestEntry],
    batch_size: int = 8,
    num_workers: int = 4,
    shuffle: bool = True,
) -> DataLoader:
    return DataLoader(
        BilingualTTSDataset(entries),
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=shuffle,
        collate_fn=collate_fn,
        pin_memory=True,
    )
