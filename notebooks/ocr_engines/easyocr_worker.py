"""Read prepared diagram PNGs with English EasyOCR and emit one JSON object."""

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

import easyocr
import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", nargs="+", type=Path)
    parser.add_argument("--model-dir", type=Path, help="Directory for EasyOCR's model weights")
    args = parser.parse_args()
    if len({path.name for path in args.images}) != len(args.images):
        parser.error("Input images must have unique filenames.")

    torch.set_num_threads(4)
    started = perf_counter()
    reader = easyocr.Reader(
        ["en"], gpu=False, quantize=False, verbose=False, model_storage_directory=args.model_dir
    )
    print(json.dumps({"model_load_seconds": round(perf_counter() - started, 3)}), file=sys.stderr, flush=True)
    predictions = {}
    for path in args.images:
        started = perf_counter()
        predictions[path.name] = reader.readtext(str(path), detail=0, paragraph=False)
        print(json.dumps({"image": path.name, "seconds": round(perf_counter() - started, 3)}),
              file=sys.stderr, flush=True)
    print(json.dumps(predictions, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
