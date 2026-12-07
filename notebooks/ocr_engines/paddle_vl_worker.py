"""Read prepared PNGs using the standalone PaddleOCR-VL-1.8 recognizer."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

from PIL import Image
import torch
import transformers
from transformers import AutoModelForImageTextToText, AutoProcessor


MODEL = "PaddlePaddle/PaddleOCR-VL-1.8"
REVISION = "ca6cbfe01cd8f7a226fdc4d0fcfed35f81695e0f"
PROMPT = "OCR:"
MAX_NEW_TOKENS = 512


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path, nargs="+")
    parser.add_argument("--max-pixels", type=int, help="Override the checkpoint's image pixel-area budget")
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    if device == "mps" and len(args.images) > 1:
        # On Apple Silicon, Metal retains compiled graphs across image shapes.
        # Process one page per child so the next page has the full memory budget.
        command = [sys.executable, "-B", str(Path(__file__).resolve())]
        if args.max_pixels is not None:
            command.extend(["--max-pixels", str(args.max_pixels)])
        results = {}
        for image in args.images:
            output = subprocess.check_output([*command, str(image)], text=True)
            results.update(json.loads(output))
        print(json.dumps(results, ensure_ascii=False, indent=2))
        return
    dtype = torch.float32 if device == "cpu" else torch.bfloat16
    started = perf_counter()
    processor = AutoProcessor.from_pretrained(MODEL, revision=REVISION)
    min_pixels = processor.image_processor.size["shortest_edge"]
    max_pixels = processor.image_processor.size["longest_edge"] if args.max_pixels is None else args.max_pixels
    if max_pixels < min_pixels:
        parser.error(f"--max-pixels must be at least the checkpoint minimum of {min_pixels}")
    model, loading = AutoModelForImageTextToText.from_pretrained(
        MODEL, revision=REVISION, dtype=dtype, attn_implementation="sdpa", output_loading_info=True,
    )
    for key in ("missing_keys", "mismatched_keys", "error_msgs"):
        if loading.get(key):
            raise RuntimeError(f"Incomplete PaddleOCR-VL checkpoint load: {key}={loading[key]}")
    model.to(device).eval()
    print(json.dumps(dict(model=MODEL, revision=REVISION, device=device, dtype=str(dtype),
                          attention="sdpa", torch=torch.__version__, transformers=transformers.__version__,
                          prompt=PROMPT, max_new_tokens=MAX_NEW_TOKENS, use_cache=True,
                          max_pixels=max_pixels,
                          model_load_seconds=round(perf_counter() - started, 3))), file=sys.stderr, flush=True)
    results = {}
    with torch.inference_mode():
        for path in args.images:
            started = perf_counter()
            with Image.open(path) as source:
                image = source.convert("RGB")
            messages = [{"role": "user", "content": [
                {"type": "image", "image": image}, {"type": "text", "text": PROMPT},
            ]}]
            inputs = processor.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True, return_tensors="pt", return_dict=True,
                processor_kwargs={"images_kwargs": {"size": {
                    "shortest_edge": min_pixels, "longest_edge": max_pixels,
                }}},
            ).to(device)
            # Cache image and text representations for subsequent decoding steps.
            output = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False, use_cache=True)
            tokens = output[0, inputs["input_ids"].shape[1]:].tolist()
            stop_ids = model.generation_config.eos_token_id
            stop_ids = stop_ids if isinstance(stop_ids, list) else [stop_ids]
            print(json.dumps(dict(image=path.name, seconds=round(perf_counter() - started, 3),
                                  image_grid_thw=inputs["image_grid_thw"].tolist(),
                                  generated_tokens=len(tokens), reached_token_limit=len(tokens) == MAX_NEW_TOKENS,
                                  truncated=len(tokens) == MAX_NEW_TOKENS and tokens[-1] not in stop_ids)),
                  file=sys.stderr, flush=True)
            results[path.name] = processor.decode(tokens, skip_special_tokens=True).strip().splitlines()
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
