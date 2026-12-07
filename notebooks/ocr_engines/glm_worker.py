"""Transcribe images with the pinned GLM-OCR checkpoint. Emit raw lines as JSON."""

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

import torch
import transformers
from transformers import AutoModelForImageTextToText, AutoProcessor


MODEL = "zai-org/GLM-OCR"
REVISION = "ca5d8b3e287e52589e37c28385d9655ee4372f9d"
PROMPT = "Text Recognition:"
MAX_NEW_TOKENS = 512
MAX_PIXELS = 1024 * 1024


def log(**record):
    print(json.dumps(record), file=sys.stderr, flush=True)


def run(paths, device):
    start = perf_counter()
    dtype = torch.float32 if device == "cpu" else torch.bfloat16
    processor = AutoProcessor.from_pretrained(MODEL, revision=REVISION)
    # The HF image processor interprets longest_edge as a pixel-area budget.
    processor.image_processor.size["longest_edge"] = MAX_PIXELS
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL, revision=REVISION, dtype=dtype, attn_implementation="sdpa"
    ).to(device).eval()
    log(model=MODEL, revision=REVISION, device=device, dtype=str(dtype), prompt=PROMPT,
        max_new_tokens=MAX_NEW_TOKENS, max_pixels=MAX_PIXELS, attention="sdpa",
        torch=torch.__version__, transformers=transformers.__version__,
        model_load_seconds=round(perf_counter() - start, 3))

    predictions = {}
    with torch.inference_mode():
        for path in paths:
            start = perf_counter()
            messages = [{"role": "user", "content": [
                {"type": "image", "url": str(path.resolve())},
                {"type": "text", "text": PROMPT},
            ]}]
            inputs = processor.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt",
            ).to(model.device)
            inputs.pop("token_type_ids", None)
            output = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
            tokens = output[0, inputs["input_ids"].shape[1]:].tolist()
            text = processor.decode(tokens, skip_special_tokens=True)
            predictions[path.name] = text.splitlines()
            stop_ids = model.generation_config.eos_token_id
            stop_ids = stop_ids if isinstance(stop_ids, list) else [stop_ids]
            log(image=path.name, seconds=round(perf_counter() - start, 3),
                generated_tokens=len(tokens), reached_token_limit=len(tokens) == MAX_NEW_TOKENS,
                truncated=len(tokens) == MAX_NEW_TOKENS and tokens[-1] not in stop_ids)
    return predictions


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", nargs="+", type=Path)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"))
    args = parser.parse_args()
    device = args.device
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    print(json.dumps(run(args.images, device), ensure_ascii=False))
