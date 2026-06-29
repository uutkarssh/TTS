"""
scripts/prepare_data.py
=======================
One-shot script that ingests raw corpus directories and writes the unified
JSONL manifest expected by src/train.py.

Usage
-----
    python scripts/prepare_data.py \
        --en-ljspeech ./data/LJSpeech-1.1 \
        --en-vctk     ./data/VCTK \
        --en-libritts ./data/LibriTTS-R \
        --hi-indic    ./data/indic-tts-hi \
        --hi-cv       ./data/common-voice-16.1 \
        --hi-ivr      ./data/indic-voices-r \
        --out         ./data/manifest.jsonl \
        --target-sr   24000

Each loader is optional; pass only what you have on disk.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Make the src package importable when running the script standalone
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_loader import (
    ManifestEntry, write_manifest,
    load_ljspeech, load_vctk, load_libritts,
    load_indic_tts_hindi, load_common_voice_hindi, load_indic_voices_r,
    clean_entries, split_manifest,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--en-ljspeech", default=None)
    ap.add_argument("--en-vctk", default=None)
    ap.add_argument("--en-libritts", default=None)
    ap.add_argument("--hi-indic", default=None)
    ap.add_argument("--hi-cv", default=None)
    ap.add_argument("--hi-ivr", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--target-sr", type=int, default=24000)
    ap.add_argument("--min-duration", type=float, default=1.0)
    ap.add_argument("--max-duration", type=float, default=22.0)
    ap.add_argument("--max-text-len", type=int, default=400)
    ap.add_argument("--silence-threshold-db", type=float, default=-40.0)
    ap.add_argument("--min-snr-db", type=float, default=15.0)
    ap.add_argument("--write-cleaned-audio", action="store_true",
                    help="Write resampled+trimmed audio alongside the manifest")
    ap.add_argument("--cleaned-audio-root", default="./data/cleaned")
    ap.add_argument("--val-frac", type=float, default=0.05)
    ap.add_argument("--test-frac", type=float, default=0.05)
    args = ap.parse_args()

    entries = []
    if args.en_ljspeech:
        print(f"[prepare] loading LJSpeech from {args.en_ljspeech}")
        entries += load_ljspeech(args.en_ljspeech)
    if args.en_vctk:
        print(f"[prepare] loading VCTK from {args.en_vctk}")
        entries += load_vctk(args.en_vctk)
    if args.en_libritts:
        print(f"[prepare] loading LibriTTS-R from {args.en_libritts}")
        entries += load_libritts(args.en_libritts)
    if args.hi_indic:
        print(f"[prepare] loading IndicTTS-Hindi from {args.hi_indic}")
        entries += load_indic_tts_hindi(args.hi_indic)
    if args.hi_cv:
        print(f"[prepare] loading Common Voice HI from {args.hi_cv}")
        entries += load_common_voice_hindi(args.hi_cv)
    if args.hi_ivr:
        print(f"[prepare] loading IndicVoices-R from {args.hi_ivr}")
        entries += load_indic_voices_r(args.hi_ivr)

    if not entries:
        print("[err] no entries loaded. Pass at least one --en-* or --hi-* flag.")
        sys.exit(1)
    print(f"[prepare] raw entries: {len(entries)}")

    # ---- Clean ----
    cleaned = clean_entries(
        entries,
        target_sr=args.target_sr,
        min_duration=args.min_duration,
        max_duration=args.max_duration,
        max_text_len=args.max_text_len,
        silence_threshold_db=args.silence_threshold_db,
        min_snr_db=args.min_snr_db,
        write_cleaned_audio=args.write_cleaned_audio,
        cleaned_audio_root=args.cleaned_audio_root if args.write_cleaned_audio else None,
    )
    print(f"[prepare] cleaned entries: {len(cleaned)}  "
          f"(en={sum(1 for e in cleaned if e.language=='en')}, "
          f"hi={sum(1 for e in cleaned if e.language=='hi')})")

    # ---- Split & write ----
    train, val, test = split_manifest(cleaned, val_frac=args.val_frac,
                                      test_frac=args.test_frac)
    out_dir = Path(args.out).parent
    write_manifest(args.out, train)
    write_manifest(str(out_dir / "val.jsonl"), val)
    write_manifest(str(out_dir / "test.jsonl"), test)
    print(f"[prepare] wrote:\n  train: {args.out} ({len(train)})\n"
          f"  val:   {out_dir/'val.jsonl'} ({len(val)})\n"
          f"  test:  {out_dir/'test.jsonl'} ({len(test)})")

    # ---- Quick stats ----
    en_hours = sum(e.duration for e in train if e.language == "en") / 3600
    hi_hours = sum(e.duration for e in train if e.language == "hi") / 3600
    print(f"[stats] train hours — en: {en_hours:.1f}h  hi: {hi_hours:.1f}h")
    if en_hours < 5:
        print("[warn] EN training data < 5h — quality may be poor for fine-tuning.")
    if hi_hours < 5:
        print("[warn] HI training data < 5h — quality may be poor for fine-tuning.")


if __name__ == "__main__":
    main()
