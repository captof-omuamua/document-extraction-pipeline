#!/usr/bin/env python3
"""LoRA fine-tune of Qwen3.5-4B on CORD train (800 receipts) + GST train (1,000 invoices).

Adapted from visual-product-tagging's train.py (Unsloth, vision layers frozen, rank 16).
Each example is the exact inference request (same prompt, images resized the same way) and
the label as compact JSON (no spaces), which is how the fine-tuned model will answer.

Run (training environment; ~45-60 min, log: logs/train.log):
  ~/catalog-vlm-cascade/.venv-train/bin/python scripts/train.py > logs/train.log 2>&1
Out: outputs/docx-qwen35-4b-merged (16-bit, for vLLM), reports/train.json
"""

import argparse
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from docx_extract.cord import normalise  # noqa: E402
from docx_extract.doctypes import DOC_TYPES  # noqa: E402


def compact(d: dict) -> str:
    return json.dumps(d, ensure_ascii=False, separators=(",", ":"))


def examples(max_side: int, limit: int) -> list[dict]:
    from PIL import Image

    def load(path):
        img = Image.open(path).convert("RGB")
        img.thumbnail((max_side, max_side))
        return img

    rows = []
    cord_prompt = DOC_TYPES["receipt"][1]
    for line in (ROOT / "data/cord/train.jsonl").open():
        r = json.loads(line)
        rows.append(([r["image"]], cord_prompt, compact(normalise(r["gt"]))))
    gst_prompt = DOC_TYPES["gst_invoice"][1]
    for line in (ROOT / "data/gst/train.jsonl").open():
        r = json.loads(line)
        rows.append((r["pages"], gst_prompt, compact(r["label"])))
    random.Random(0).shuffle(rows)
    rows = rows[: limit or None]
    return [
        {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        *({"type": "image", "image": load(p)} for p in pages),
                        {"type": "text", "text": prompt},
                    ],
                },
                {"role": "assistant", "content": [{"type": "text", "text": target}]},
            ]
        }
        for pages, prompt, target in rows
    ]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=8)  # 16 examples per update
    ap.add_argument("--max-side", type=int, default=1280)
    ap.add_argument("--max-length", type=int, default=6144)
    ap.add_argument("--limit", type=int, default=0, help="train on this many examples (smoke)")
    ap.add_argument("--name", default="docx-qwen35-4b")
    args = ap.parse_args()

    # Unsloth patches transformers and TRL, so it must be imported before them.
    from unsloth import FastVisionModel, is_bf16_supported  # isort: skip
    from unsloth.trainer import UnslothVisionDataCollator  # isort: skip
    import torch  # isort: skip
    from trl import SFTConfig, SFTTrainer  # isort: skip

    sys.path.insert(0, str(Path.home() / "catalog-vlm-cascade/scripts/stage1"))
    from train_smoke import accepted  # drops arguments a library version lacks

    dataset = examples(args.max_side, args.limit)
    print(f"{len(dataset)} training examples", flush=True)
    model, processor = FastVisionModel.from_pretrained(
        args.model, load_in_4bit=False, use_gradient_checkpointing="unsloth"
    )
    model = FastVisionModel.get_peft_model(
        model,
        finetune_vision_layers=False,
        finetune_language_layers=True,
        finetune_attention_modules=True,
        finetune_mlp_modules=True,
        r=args.rank,
        lora_alpha=args.rank,
        lora_dropout=0,
        bias="none",
        random_state=3407,
    )
    FastVisionModel.for_training(model)

    bf16 = bool(is_bf16_supported())
    config = SFTConfig(
        **accepted(
            SFTConfig,
            {
                "output_dir": str(ROOT / "outputs" / f"{args.name}-train"),
                "per_device_train_batch_size": args.batch_size,
                "gradient_accumulation_steps": args.grad_accum,
                "num_train_epochs": args.epochs,
                "warmup_ratio": 0.03,
                "learning_rate": 1e-4,
                "lr_scheduler_type": "cosine",
                "weight_decay": 0.01,
                "optim": "adamw_torch",
                "logging_steps": 10,
                "seed": 3407,
                "bf16": bf16,
                "fp16": not bf16,
                "report_to": "none",
                "save_strategy": "no",
                "remove_unused_columns": False,
                "dataset_text_field": "",
                "dataset_kwargs": {"skip_prepare_dataset": True},
                "max_length": args.max_length,
                "max_seq_length": args.max_length,
            },
        )
    )
    common = {
        "model": model,
        "data_collator": UnslothVisionDataCollator(model, processor),
        "train_dataset": dataset,
        "args": config,
    }
    try:
        trainer = SFTTrainer(processing_class=processor, **common)
    except TypeError:  # older TRL named it `tokenizer`
        trainer = SFTTrainer(tokenizer=processor, **common)

    torch.cuda.reset_peak_memory_stats()
    start = time.time()
    trainer.train()
    losses = [round(float(h["loss"]), 4) for h in trainer.state.log_history if "loss" in h]
    merged_dir = ROOT / "outputs" / f"{args.name}-merged"
    model.save_pretrained(str(ROOT / "outputs" / f"{args.name}-lora"))
    model.save_pretrained_merged(str(merged_dir), processor, save_method="merged_16bit")
    report = {
        "examples": len(dataset),
        "epochs": args.epochs,
        "rank": args.rank,
        "max_side": args.max_side,
        "train_min": round((time.time() - start) / 60, 1),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1024**3, 2),
        "loss_first": losses[0] if losses else None,
        "loss_last": losses[-1] if losses else None,
        "losses": losses,
    }
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "train.json").write_text(json.dumps(report, indent=2))
    print(
        f"Done in {report['train_min']} min, loss {report['loss_first']} -> "
        f"{report['loss_last']}; merged in {merged_dir}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
