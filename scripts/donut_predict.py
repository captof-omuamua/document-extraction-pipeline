"""Run the official Donut CORD checkpoint on CORD v2 test (scorer-parity diagnostic, step 1).

Needs torch + transformers (the training environment), so it only writes predictions;
scripts/score_cord.py scores them with Donut's own evaluator.

Run: ~/catalog-vlm-cascade/.venv-train/bin/python scripts/donut_predict.py
Out: outputs/predictions/cord_test_donut.jsonl
"""

import json
import re
import sys
import time
from pathlib import Path

import torch
from PIL import Image
from transformers import DonutProcessor, VisionEncoderDecoderModel

ROOT = Path(__file__).resolve().parents[1]
CKPT = "naver-clova-ix/donut-base-finetuned-cord-v2"


def main(split: str = "test") -> None:
    processor = DonutProcessor.from_pretrained(CKPT)
    # fp16, as in Donut's own test.py (pretrained_model.half())
    model = VisionEncoderDecoderModel.from_pretrained(CKPT).half().to("cuda").eval()
    rows = [json.loads(line) for line in (ROOT / f"data/cord/{split}.jsonl").open()]
    out = ROOT / f"outputs/predictions/cord_{split}_donut.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    prompt_ids = processor.tokenizer(
        "<s_cord-v2>", add_special_tokens=False, return_tensors="pt"
    ).input_ids.to("cuda")
    start = time.time()
    with out.open("w") as f, torch.no_grad():
        for r in rows:
            pixel_values = processor(
                Image.open(r["image"]).convert("RGB"), return_tensors="pt"
            ).pixel_values.to("cuda", torch.float16)
            ids = model.generate(
                pixel_values,
                decoder_input_ids=prompt_ids,
                max_length=model.decoder.config.max_position_embeddings,
                pad_token_id=processor.tokenizer.pad_token_id,
                eos_token_id=processor.tokenizer.eos_token_id,
                use_cache=True,
                num_beams=1,
                bad_words_ids=[[processor.tokenizer.unk_token_id]],
            )
            seq = processor.batch_decode(ids)[0]
            seq = seq.replace(processor.tokenizer.eos_token, "").replace(
                processor.tokenizer.pad_token, ""
            )
            seq = re.sub(r"<.*?>", "", seq, count=1).strip()  # drop the task start token
            f.write(json.dumps({"id": r["id"], "pred": processor.token2json(seq)}) + "\n")
    print(f"{len(rows)} receipts in {time.time() - start:.0f}s -> {out}")


if __name__ == "__main__":
    main(*sys.argv[1:])
