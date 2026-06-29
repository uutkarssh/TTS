"""
scripts/run_eval.py
===================
CLI wrapper around src.evaluate that reads a test manifest, runs the
synthesis + objective metric loop, and writes a JSON report.

Usage
-----
    python scripts/run_eval.py \
        --ckpt ./checkpoints/xtts_ft/best.pth \
        --test-manifest ./data/test.jsonl \
        --out ./outputs/eval_report.json \
        --device cuda
"""
from __future__ import annotations

import argparse
import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import soundfile as sf

from src.inference import BilingualTTS
from src.data_loader import read_manifest
from src.evaluate import evaluate, cer_against_asr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--backend", default="xtts_v2", choices=["xtts_v2", "f5_tts", "vits2"])
    ap.add_argument("--test-manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=200, help="Max samples per language")
    ap.add_argument("--cer", action="store_true", help="Also compute CER via Whisper ASR")
    args = ap.parse_args()

    tts = BilingualTTS(args.ckpt, device=args.device, backend=args.backend)
    test = read_manifest(args.test_manifest)

    # Sample up to `limit` per language
    by_lang = {"en": [], "hi": []}
    for e in test:
        if e.language in by_lang and len(by_lang[e.language]) < args.limit:
            by_lang[e.language].append(e)

    pairs = []
    for lang, items in by_lang.items():
        for e in items:
            try:
                ref, sr = sf.read(e.audio_path, dtype="float32", always_2d=False)
                if ref.ndim > 1:
                    ref = ref.mean(axis=1)
            except Exception:
                ref = None
            pairs.append((e.text, lang, ref if ref is not None else None))

    print(f"[eval] {len(pairs)} samples (en={len(by_lang['en'])}, hi={len(by_lang['hi'])})")
    report = evaluate(tts, pairs, sr=24000, device=args.device)
    report.to_json(args.out)
    print(f"[eval] wrote {args.out}")
    print(json.dumps(report.summary, ensure_ascii=False, indent=2))

    if args.cer:
        cer = cer_against_asr(
            tts,
            texts=[p[0] for p in pairs],
            languages=[p[1] for p in pairs],
            device=args.device,
        )
        print("[cer] ", json.dumps(cer, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
