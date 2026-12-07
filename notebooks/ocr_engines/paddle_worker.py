"""Read PNGs with the PP-OCRv6-small detector and recognizer on CPU."""

import argparse
from contextlib import redirect_stdout
import json
from pathlib import Path
import sys
from time import perf_counter

from rapidocr import EngineType, ModelType, OCRVersion, RapidOCR


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", nargs="+", type=Path)
    parser.add_argument("--model-dir", type=Path, help="Optional RapidOCR weight cache")
    args = parser.parse_args()

    params = {
        "Global.use_cls": False,  # The development diagrams are upright.
        "Det.engine_type": EngineType.ONNXRUNTIME,
        "Rec.engine_type": EngineType.ONNXRUNTIME,
        "Det.ocr_version": OCRVersion.PPOCRV6,
        "Rec.ocr_version": OCRVersion.PPOCRV6,
        "Det.model_type": ModelType.SMALL,
        "Rec.model_type": ModelType.SMALL,
        "Det.lang_type": "en",
        "Rec.lang_type": "en",
        "EngineConfig.onnxruntime.intra_op_num_threads": 2,
        "EngineConfig.onnxruntime.inter_op_num_threads": 1,
    }
    if args.model_dir is not None:
        params["Global.model_root_dir"] = str(args.model_dir)

    predictions = {}
    with redirect_stdout(sys.stderr):
        started = perf_counter()
        engine = RapidOCR(params=params)
        print(json.dumps({"model_load_seconds": round(perf_counter() - started, 3)}), flush=True)
        for image in args.images:
            started = perf_counter()
            result = engine(str(image))
            predictions[image.name] = list(result.txts or ())
            print(json.dumps({"image": image.name, "seconds": round(perf_counter() - started, 3)}), flush=True)
    print(json.dumps(predictions, ensure_ascii=False))


if __name__ == "__main__":
    main()
