"""Run the fixed text and exemplar queries with OWLv2 on the 12 local pilot PNGs."""
import argparse
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

from PIL import Image
import torch
from transformers import AutoProcessor, Owlv2ForObjectDetection


ROOT = Path(__file__).resolve().parents[2]
MODEL = "google/owlv2-base-patch16-ensemble"
REVISION = "cfd3195ba4ea9592eec887ded089f4c08eff231d"
WEIGHT_SHA256 = "e1e130b9e404cf91a75ad45644c1da9d7fa5284085eecc864266a6923efb99e7"
TEXT = "arrowhead."
EXAMPLE = {
    "image": "data/flowgen-dev/graphviz_121.png",
    "image_sha256": "a76950d5dc446c96bfe8f94b5da17ea4c99a5e19bafb76b17a92b5b74c80e3af",
    "crop": [265, 703, 284, 724],
    "canvas": [27, 27],
}


def example_image():
    path = ROOT / EXAMPLE["image"]
    if sha256(path.read_bytes()).hexdigest() != EXAMPLE["image_sha256"]:
        raise ValueError("The teaching PNG has changed")
    with Image.open(path) as original:
        crop = original.convert("RGBA").crop(EXAMPLE["crop"])
    canvas = Image.new("RGB", EXAMPLE["canvas"], "white")
    offset = ((canvas.width - crop.width) // 2, (canvas.height - crop.height) // 2)
    canvas.paste(crop, offset, crop.getchannel("A"))
    return canvas


def scored_boxes(logits, boxes, width, height):
    """Raw, cross-tile comparable sigmoid scores and native tile-relative xyxy."""
    scores = logits[0, :, 0].sigmoid()
    keep = scores >= 0.05
    center_x, center_y, w, h = boxes[0, keep].unbind(-1)
    corner_boxes = torch.stack(((center_x - w/2)*width, (center_y - h/2)*height,
                                (center_x + w/2)*width, (center_y + h/2)*height), dim=-1)
    return list(zip(scores[keep].tolist(), corner_boxes.tolist()))


def prepare_mode(model, processor, mode):
    if mode == "text":
        def infer_text(tile):
            inputs = processor(images=tile, text=[[TEXT]], return_tensors="pt")
            out = model(**inputs)
            return scored_boxes(out.logits, out.pred_boxes, *tile.size)
        return infer_text

    # Cache the single visual query once. These are the same three head operations
    # as image_guided_detection(), without recomputing the exemplar for each tile.
    pixels = processor(images=example_image(), return_tensors="pt").pixel_values
    query_map = model.image_embedder(pixels)[0]
    query_embedding, _, _ = model.embed_image_query(query_map.flatten(1, 2), query_map)
    if query_embedding is None:
        raise RuntimeError("OWLv2 returned no visual embedding for the fixed teaching crop")

    def infer_example(tile):
        pixels = processor(images=tile, return_tensors="pt").pixel_values
        feature_map = model.image_embedder(pixels)[0]
        features = feature_map.flatten(1, 2)
        logits, _ = model.class_predictor(features, query_embedding)
        boxes = model.box_predictor(features, feature_map)
        return scored_boxes(logits, boxes, *tile.size)

    return infer_example


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["text", "example", "both"], default="both")
    parser.add_argument("--download", action="store_true", help="Allow a first-time download of the pinned checkpoint")
    args = parser.parse_args()
    from common import run_detector
    from huggingface_hub import hf_hub_download
    from hashlib import file_digest

    torch.set_num_threads(4)
    start = perf_counter()
    weights = hf_hub_download(MODEL, "model.safetensors", revision=REVISION, local_files_only=not args.download)
    with open(weights, "rb") as source:
        if file_digest(source, "sha256").hexdigest() != WEIGHT_SHA256:
            raise ValueError("Unexpected OWLv2 checkpoint hash")
    processor = AutoProcessor.from_pretrained(MODEL, revision=REVISION, local_files_only=not args.download)
    model = Owlv2ForObjectDetection.from_pretrained(MODEL, revision=REVISION,
                                                     local_files_only=not args.download).eval()
    metadata = dict(model=MODEL, revision=REVISION, weights_sha256=WEIGHT_SHA256,
                    device="cpu", packages={p: version(p) for p in ("torch", "transformers", "torchvision", "pillow")},
                    load_seconds=round(perf_counter() - start, 3), cpu_threads=torch.get_num_threads())
    modes = ["text", "example"] if args.mode == "both" else [args.mode]
    with torch.inference_mode():
        for mode in modes:
            start = perf_counter()
            infer = prepare_mode(model, processor, mode)
            query = {"prompt": TEXT} if mode == "text" else {"exemplar": EXAMPLE}
            run_detector(f"owl-{mode}", dict(metadata, **query, query_prepare_seconds=round(perf_counter()-start, 3)), infer)


if __name__ == "__main__":
    main()
