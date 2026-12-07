"""Find arrowheads in the notebook 05 pilot using Grounding DINO Tiny and a text query."""

from dataclasses import asdict
from hashlib import file_digest
from importlib.metadata import version
from pathlib import Path

from huggingface_hub import snapshot_download
import torch
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor


MODEL = "IDEA-Research/grounding-dino-tiny"
REVISION = "a2bb814dd30d776dcf7e30523b00659f4f141c71"
WEIGHT_SHA256 = "1a2412ef99bd74bcd3c2a246fa1e48581f8889a1300c9051974741314fc042f3"
PROMPT = "arrowhead."


def main():
    from common import run_detector

    try:
        snapshot = Path(snapshot_download(MODEL, revision=REVISION, local_files_only=True))
    except OSError as exc:
        raise SystemExit(
            f"Download once using: hf download {MODEL} config.json preprocessor_config.json "
            f"tokenizer_config.json tokenizer.json special_tokens_map.json added_tokens.json vocab.txt "
            f"model.safetensors --revision {REVISION}"
        ) from exc
    with (snapshot / "model.safetensors").open("rb") as weights:
        if file_digest(weights, "sha256").hexdigest() != WEIGHT_SHA256:
            raise ValueError("Grounding DINO weights do not match the pinned snapshot")

    torch.set_num_threads(3)
    processor = AutoProcessor.from_pretrained(snapshot, local_files_only=True)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(
        snapshot, local_files_only=True, use_safetensors=True
    ).eval()

    @torch.inference_mode()
    def infer_tile(tile):
        inputs = processor(images=tile, text=PROMPT, return_tensors="pt")
        outputs = model(**inputs)
        # The processor restores coordinates on the original tile after model resizing.
        # Threshold 0 keeps all queries for the shared confidence floor and native-image NMS.
        result = processor.post_process_grounded_object_detection(
            outputs, input_ids=inputs.input_ids, threshold=0., text_threshold=.05,
            target_sizes=[(tile.height, tile.width)]
        )[0]
        return zip(result["scores"].tolist(), result["boxes"].tolist())

    run_detector("dino-text", {
        "model": MODEL, "revision": REVISION, "weights_sha256": WEIGHT_SHA256,
        "prompt": PROMPT, "device": "cpu", "threads": torch.get_num_threads(), "dtype": "float32",
        "packages": {name: version(name) for name in ("transformers", "torch", "torchvision", "Pillow")},
        "score": "Maximum sigmoid token score per object query (Transformers grounded postprocessor)",
        "processor_size": {k: v for k, v in asdict(processor.image_processor.size).items() if v is not None},
    }, infer_tile)


if __name__ == "__main__":
    main()
