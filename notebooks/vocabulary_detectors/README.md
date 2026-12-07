# Reproduce the open-vocabulary arrowhead pilot

[Notebook 05](../05-open-vocabulary-arrowheads.ipynb) compares one Grounding DINO text query and two OWLv2 queries on the twelve notebook 03 pilot diagrams. It reads the saved detections and routes in [data/arrow-vocabulary](../../data/arrow-vocabulary). Use the project notebook environment for rescoring. Fetch the source PNGs and text references once with `python data/flowgen-study/fetch.py`.

## Run inference locally

From the project root, install the optional detector dependencies in a Python 3.12 environment with the base requirements. Allow a one-time model download. The workers verify the weight hashes. Images and prompts are processed locally on CPU.

```sh
python -m pip install -r requirements.txt -r notebooks/vocabulary_detectors/requirements.txt
hf download IDEA-Research/grounding-dino-tiny config.json preprocessor_config.json tokenizer_config.json tokenizer.json special_tokens_map.json added_tokens.json vocab.txt model.safetensors --revision a2bb814dd30d776dcf7e30523b00659f4f141c71
python notebooks/vocabulary_detectors/dino.py
python notebooks/vocabulary_detectors/owl.py --download
python notebooks/vocabulary_study.py trace
```

For subsequent offline OWLv2 runs omit `--download`. Use `--mode text` or `--mode example` to repeat a single query. The Grounding DINO worker always reads the local pinned snapshot. Each run saves original-image boxes with scores, model revision, query, package versions, and per-image detector time. The routing step uses the saved detections and the same node boxes and tracer as notebook 04.

## Queries and comparison

Both text runs use `arrowhead.`. The visual run uses the same upward, filled black tip for every tile. Its source is the separate FlowGen teaching PNG `graphviz_121.png`, with half-open crop coordinates (265, 703, 284, 724), centered on a 27 × 27 white canvas. The worker fixes the crop before running on the pilot.

Each model sees the same 960-pixel tile windows as YOLO, composites transparency on white, and applies its own image processor. Every result is mapped back into PNG coordinates before image-wide non-maximum suppression at IoU 0.45. The visual query uses raw sigmoid scores throughout. Primary cutoffs are 0.25 for Grounding DINO and 0.10 for OWLv2. All three cutoffs in the notebook use the same scored detections. Confidence values are specific to each model and query.

The model cards list Apache 2.0 for both checkpoints. FlowGen separately supplies the PNGs and reference triples under Apache 2.0. [Grounding DINO weights](https://huggingface.co/IDEA-Research/grounding-dino-tiny/tree/a2bb814dd30d776dcf7e30523b00659f4f141c71) · [OWLv2 weights](https://huggingface.co/google/owlv2-base-patch16-ensemble/tree/cfd3195ba4ea9592eec887ded089f4c08eff231d) · [FlowGen license](../../data/flowgen-dev/LICENSE)
