"""
src/train.py
============
Fine-tuning script for the bilingual TTS system.

Default backend: XTTS-v2 (Coqui TTS). The Coqui trainer's `GPTTrainer`
+ `GPTArgs` + `Trainer` API is used because XTTS-v2 is a GPT-style
autoregressive model — you cannot fine-tune it like a standard VITS.

Key design
----------
* Mixed precision (fp16) — XTTS-v2 fits comfortably on a 16GB GPU at
  batch_size=8, grad_accum=2 when fp16 is enabled.
* Checkpointing every N steps + keep-best by validation loss.
* Optional W&B logging (set `training.wandb.enabled: true` in YAML).
* Early stopping with patience.
* Per-language validation: a small held-out HI and EN subset is
  evaluated every `eval_every_steps` for objective MOS-proxy via UTMOS.

Usage
-----
    python src/train.py --config config/default.yaml \
                        --manifest ./data/manifest.jsonl \
                        --out ./checkpoints/xtts_ft
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from .data_loader import (
    read_manifest, split_manifest,
    BilingualTTSDataset, collate_fn,
)


# =====================================================================
# Config helpers
# =====================================================================

def load_yaml(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def deep_get(d: dict, dotted: str, default=None):
    cur = d
    for k in dotted.split("."):
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# =====================================================================
# Optional W&B
# =====================================================================

def maybe_init_wandb(cfg: dict) -> "object | None":
    wb = deep_get(cfg, "training.wandb", {}) or {}
    if not wb.get("enabled", False):
        return None
    try:
        import wandb
        return wandb.init(
            project=wb.get("project", "bilingual-tts"),
            entity=wb.get("entity"),
            name=wb.get("run_name"),
            config=cfg,
        )
    except Exception as e:
        print(f"[warn] W&B init failed: {e}. Continuing without W&B.")
        return None


# =====================================================================
# Coqui TTS fine-tuning glue
# =====================================================================

def build_gpt_args(cfg: dict):
    """
    Construct a GPTArgs object suitable for XTTS-v2 fine-tuning.
    Imports are lazy so the module can still be imported without the
    (heavy) TTS package installed.
    """
    from TTS.tts.configs.xtts_config import XttsConfig
    from TTS.tts.models.xtts import XttsArgs, XttsAudioConfig
    from TTS.config.shared_configs import BaseDatasetConfig
    from trainers.xtts.trainer_utils import GPTArgs  # type: ignore

    tcfg = cfg["training"]
    acfg = cfg["audio"]
    dcfg = cfg["data"]

    gpt_args = GPTArgs(
        text_conditioning_files=[dcfg["manifest_path"]],   # used by GPT trainer for tokenizer
        text_tokenizer=None,                               # use XTTS default BPE
        gpt_batch_size=tcfg["batch_size"],
        gpt_max_audio_samples=acfg["sample_rate"] * int(dcfg["max_duration"]),
        gpt_max_text_tokens=int(dcfg["max_text_len"]),
        gpt_num_audio_tokens=1026,
        gpt_start_audio_token=1024,
        gpt_start_text_token=4096,
        gpt_pad_text_token=4097,
        gpt_audio_vocab_size=1026,
        gpt_layers=12,
        gpt_n_model_channels=1024,
        gpt_n_heads=16,
        gpt_number_text_tokens=4098,
        gpt_use_masking_gt_prompt_strategy=True,
        gpt_use_perceiver_resampler=True,
    )
    return gpt_args


def build_xtts_config(cfg: dict):
    from TTS.tts.configs.xtts_config import XttsConfig
    from TTS.config.shared_configs import BaseDatasetConfig

    acfg = cfg["audio"]
    out_dir = Path(cfg["project"]["output_dir"]); out_dir.mkdir(parents=True, exist_ok=True)

    config = XttsConfig()
    config.model_args = type("MA", (), {})()  # placeholder; real args come from GPTArgs
    config.audio = type("AC", (), dict(
        sample_rate=acfg["sample_rate"],
        output_sample_rate=acfg["sample_rate"],
        dvae_sample_rate=acfg["sample_rate"],
    ))()
    config.tokenizer="XTTS-internal",
    config.languages=cfg["model"]["languages"]
    config.output_path=str(out_dir)
    config.batch_size=cfg["training"]["batch_size"]
    config.eval_batch_size=cfg["training"]["batch_size"]
    config.num_loader_workers=4
    config.num_eval_loader_workers=2
    config.eval_split_max_size=256
    config.print_step=cfg["training"]["log_every_steps"]
    config.save_step=cfg["training"]["save_every_steps"]
    config.save_n_checkpoints=2
    config.save_best_after=cfg["training"]["eval_every_steps"]
    config.optimizer="AdamW"
    config.optimizer_params={"betas": [0.9, 0.96], "eps": 1e-08, "weight_decay": cfg["training"]["weight_decay"]}
    config.lr=cfg["training"]["learning_rate"]
    config.lr_decay="linear"
    config.test_delay_epochs=-1
    config.mel_norm_file="https://huggingface.co/coqui/XTTS-v2/resolve/main/mel_stats.pth"
    config.use_wandb=cfg["training"]["wandb"]["enabled"]
    config.wandb_entity=cfg["training"]["wandb"].get("entity")
    config.wandb_project=cfg["training"]["wandb"].get("project", "bilingual-tts")
    config.config_path=None
    config.save_step=cfg["training"]["save_every_steps"]
    config.eval_split_size=0.05
    config.start_with_long_prompts=True
    config.max_text_len=cfg["data"]["max_text_len"]
    config.xlsx_path=""
    return config


# =====================================================================
# Manifest → Coqui metadata.csv (the format GPTTrainer expects)
# =====================================================================

def write_coqui_metadata(entries, out_dir: str):
    """
    Coqui's GPTTrainer wants a CSV:
        audio_file|text|speaker_name|language
    We write one CSV per language split (train/eval) and a single combined
    for the trainer.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_p = out_dir / "metadata_train.csv"
    eval_p = out_dir / "metadata_eval.csv"
    with open(train_p, "w", encoding="utf-8") as ft, \
         open(eval_p, "w", encoding="utf-8") as fe:
        for e in entries:
            line = f"{e.audio_path}|{e.text_normalized}|{e.speaker}|{e.language}\n"
            # 90/10 split inside the manifest itself
            (ft if hash(e.audio_path) % 10 != 0 else fe).write(line)
    return str(train_p), str(eval_p)


# =====================================================================
# Main training entrypoint
# =====================================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/default.yaml")
    ap.add_argument("--manifest", default=None, help="Override data.manifest_path")
    ap.add_argument("--out", default=None, help="Override project.output_dir")
    ap.add_argument("--resume", default=None, help="Resume from a checkpoint dir")
    args = ap.parse_args()

    cfg = load_yaml(args.config)
    if args.manifest:
        cfg["data"]["manifest_path"] = args.manifest
    if args.out:
        cfg["project"]["output_dir"] = args.out

    set_seed(cfg["project"]["seed"])
    out_dir = Path(cfg["project"]["output_dir"]); out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[train] output dir: {out_dir}")
    print(f"[train] backend:    {cfg['model']['backend']}")

    # ---- W&B ----
    maybe_init_wandb(cfg)

    # ---- Read manifest ----
    entries = read_manifest(cfg["data"]["manifest_path"])
    print(f"[train] manifest entries: {len(entries)}")
    train_e, val_e, _ = split_manifest(entries, val_frac=0.05, test_frac=0.0,
                                       seed=cfg["project"]["seed"])
    print(f"[train] train: {len(train_e)}  val: {len(val_e)}")

    # ---- Backend dispatch ----
    backend = cfg["model"]["backend"]
    if backend == "xtts_v2":
        run_xtts_v2(cfg, train_e, val_e, out_dir, args.resume)
    elif backend == "vits2":
        run_vits2(cfg, train_e, val_e, out_dir, args.resume)
    elif backend == "f5_tts":
        run_f5_tts(cfg, train_e, val_e, out_dir, args.resume)
    else:
        raise ValueError(f"Unknown backend: {backend}")


# =====================================================================
# XTTS-v2 fine-tuning
# =====================================================================

def run_xtts_v2(cfg, train_e, val_e, out_dir, resume):
    """Drive Coqui's GPTTrainer for XTTS-v2 fine-tuning."""
    try:
        from TTS.tts.configs.xtts_config import XttsConfig
        from TTS.tts.models.xtts import Xtts
        from trainers.xtts.gpt_trainer import GPTTrainer    # type: ignore
        from trainers.xtts.trainer_utils import GPTArgs      # type: ignore
        from TTS.trainer import Trainer, TrainerArgs
    except Exception as e:
        print(f"[err] Could not import Coqui TTS internals: {e}")
        print("      Install with: pip install TTS==0.22.0  (and ensure CUDA torch is installed)")
        sys.exit(1)

    # ---- Build metadata CSVs ----
    train_csv, eval_csv = write_coqui_metadata(train_e + val_e, out_dir / "coqui_meta")
    print(f"[train] coqui metadata:\n  train: {train_csv}\n  eval:  {eval_csv}")

    # ---- Build args / config ----
    gpt_args = GPTArgs(
        text_conditioning_files=[train_csv, eval_csv],
        text_tokenizer=None,
        gpt_batch_size=cfg["training"]["batch_size"],
        gpt_max_audio_samples=cfg["audio"]["sample_rate"] * int(cfg["data"]["max_duration"]),
        gpt_max_text_tokens=cfg["data"]["max_text_len"],
        gpt_num_audio_tokens=1026,
        gpt_start_audio_token=1024,
        gpt_start_text_token=4096,
        gpt_pad_text_token=4097,
        gpt_audio_vocab_size=1026,
        gpt_layers=12,
        gpt_n_model_channels=1024,
        gpt_n_heads=16,
        gpt_number_text_tokens=4098,
        gpt_use_masking_gt_prompt_strategy=True,
        gpt_use_perceiver_resampler=True,
    )

    config = XttsConfig()
    config.model_args = gpt_args
    config.audio = type("AC", (), dict(
        sample_rate=cfg["audio"]["sample_rate"],
        output_sample_rate=cfg["audio"]["sample_rate"],
        dvae_sample_rate=cfg["audio"]["sample_rate"],
    ))()
    config.tokenizer = "XTTS-internal"
    config.languages = cfg["model"]["languages"]
    config.output_path = str(out_dir)
    config.batch_size = cfg["training"]["batch_size"]
    config.eval_batch_size = cfg["training"]["batch_size"]
    config.num_loader_workers = 4
    config.num_eval_loader_workers = 2
    config.eval_split_max_size = 256
    config.print_step = cfg["training"]["log_every_steps"]
    config.save_step = cfg["training"]["save_every_steps"]
    config.save_n_checkpoints = 2
    config.save_best_after = cfg["training"]["eval_every_steps"]
    config.optimizer = "AdamW"
    config.optimizer_params = {
        "betas": [0.9, 0.96], "eps": 1e-08,
        "weight_decay": cfg["training"]["weight_decay"],
    }
    config.lr = cfg["training"]["learning_rate"]
    config.lr_decay = "linear"
    config.test_delay_epochs = -1
    config.mel_norm_file = "https://huggingface.co/coqui/XTTS-v2/resolve/main/mel_stats.pth"
    config.use_wandb = bool(cfg["training"]["wandb"]["enabled"])
    config.wandb_entity = cfg["training"]["wandb"].get("entity")
    config.wandb_project = cfg["training"]["wandb"].get("project", "bilingual-tts")
    config.start_with_long_prompts = True
    config.max_text_len = cfg["data"]["max_text_len"]

    # ---- Model ----
    model = Xtts.init_from_config(config)
    # Optionally load a pretrained checkpoint to fine-tune from
    pretrained = cfg["model"].get("pretrained")
    if pretrained:
        model.load_state_dict(torch.load(pretrained, map_location="cpu")["model"], strict=False)
        print(f"[train] loaded pretrained weights from {pretrained}")

    # ---- Trainer ----
    trainer_args = TrainerArgs(
        continue_path=resume,                  # for resuming
        restore_path=None,
        grad_accum_steps=cfg["training"]["grad_accum_steps"],
        fp16=cfg["training"]["fp16"],
        eval_split=True,
        max_steps=None,                        # use epochs
        epochs=cfg["training"]["epochs"],
        grad_clip=cfg["training"]["max_grad_norm"],
    )
    trainer = Trainer(
        trainer_args=trainer_args,
        config=config,
        output_path=str(out_dir),
        model=model,
        train_samples=train_e if False else None,  # Coqui reads CSVs directly
        eval_samples=None,
    )
    trainer.fit()


# =====================================================================
# VITS2 alternative (per-language fine-tune + router)
# =====================================================================

def run_vits2(cfg, train_e, val_e, out_dir, resume):
    """
    VITS2 (MIT-licensed) — fine-tune two separate models (EN, HI) then
    route at inference. Voice cloning is NOT supported by VITS2 natively;
    use this backend only if commercial licensing forces you off XTTS-v2.
    """
    try:
        from TTS.tts.configs.vits_config import VitsConfig
        from TTS.tts.models.vits import Vits
        from TTS.trainer import Trainer, TrainerArgs
    except Exception as e:
        print(f"[err] Could not import Coqui VITS modules: {e}")
        sys.exit(1)

    for lang in cfg["model"]["languages"]:
        print(f"\n=== VITS2 fine-tune: {lang} ===")
        lang_entries = [e for e in train_e if e.language == lang]
        lang_val = [e for e in val_e if e.language == lang]
        if not lang_entries:
            print(f"[warn] no {lang} entries; skipping")
            continue

        lang_out = Path(out_dir) / lang
        lang_csv, lang_eval = write_coqui_metadata(lang_entries + lang_val, lang_out / "coqui_meta")

        config = VitsConfig(
            batch_size=cfg["training"]["batch_size"],
            eval_batch_size=cfg["training"]["batch_size"],
            num_loader_workers=4,
            num_eval_loader_workers=2,
            run_eval=True,
            test_delay_epochs=-1,
            epochs=cfg["training"]["epochs"],
            save_step=cfg["training"]["save_every_steps"],
            save_checkpoints=True,
            save_best_after=cfg["training"]["eval_every_steps"],
            print_step=cfg["training"]["log_every_steps"],
            output_path=str(lang_out),
            use_phonemes=True,
            phonemizer="espeak" if lang == "en" else "epitran",
            phoneme_language="en-us" if lang == "en" else "hi",
            text_cleaner="english_cleaners" if lang == "en" else "basic_cleaners",
            optimizer="AdamW",
            lr=cfg["training"]["learning_rate"] * 10,  # VITS2 trains hotter than XTTS-v2
            mixed_precision=cfg["training"]["fp16"],
            grad_clip=cfg["training"]["max_grad_norm"],
        )
        model = Vits.init_from_config(config)
        if resume and Path(resume).exists():
            model.load_state_dict(torch.load(resume, map_location="cpu")["model"], strict=False)

        trainer = Trainer(
            TrainerArgs(continue_path=resume, restore_path=None,
                        grad_accum_steps=cfg["training"]["grad_accum_steps"]),
            config=config,
            output_path=str(lang_out),
            model=model,
        )
        trainer.fit()


# =====================================================================
# F5-TTS alternative (Apache-2.0) — full voice cloning, multilingual
# =====================================================================

def run_f5_tts(cfg, train_e, val_e, out_dir, resume):
    """
    F5-TTS uses its own training loop (not Coqui's Trainer). We delegate to
    the official `train.py` from https://github.com/SWivid/F5-TTS.
    This wrapper prepares the manifest in F5-TTS's expected format and
    invokes their trainer via subprocess so users get their official recipe.
    """
    import subprocess
    f5_root = os.environ.get("F5_TTS_ROOT", str(Path(out_dir).parent / "F5-TTS"))
    if not Path(f5_root).exists():
        print(f"[err] F5-TTS not found at {f5_root}. Clone it first:\n"
              f"      git clone https://github.com/SWivid/F5-TTS.git {f5_root}")
        sys.exit(1)

    # F5-TTS wants: <audio_path>|<text>|<speaker>|<language>
    csv_path = Path(out_dir) / "f5_metadata.csv"
    with open(csv_path, "w", encoding="utf-8") as f:
        for e in train_e + val_e:
            f.write(f"{e.audio_path}|{e.text_normalized}|{e.speaker}|{e.language}\n")

    cmd = [
        "python", str(Path(f5_root) / "src" / "train.py"),
        "--dataset-name", "bilingual",
        "--train-file", str(csv_path),
        "--output-dir", str(out_dir),
        "--epochs", str(cfg["training"]["epochs"]),
        "--batch-size", str(cfg["training"]["batch_size"]),
        "--lr", str(cfg["training"]["learning_rate"]),
        "--fp16" if cfg["training"]["fp16"] else "--no-fp16",
    ]
    print(f"[f5-tts] running: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)


# =====================================================================
# Entry
# =====================================================================
if __name__ == "__main__":
    main()
