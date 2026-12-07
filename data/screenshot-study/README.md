# Screenshot-only benchmark

To recover a new image, run `python notebooks/screenshot_recovery.py your-image.png` from the project root. The CLI needs only the screenshot. The files and commands below reproduce the benchmark.

Both methods read the local PNG. Geometry finds shapes and traces connectors with OpenCV. The optional YOLO method detects components and arrowheads with the published flowchart-specific model, then traces backward from predicted heads. Both read node crops with English Tesseract. The predictor uses no FlowGen text, renderer files, or manual geometry. The two splits contain the 12 pilot diagrams and 60 held-out diagrams, five per renderer and difficulty. [FlowGen sample and license](../arrow-heads/README.md) · [YOLO weight provenance and license](../../notebooks/arrow_detector/README.md)

## Read the scores

[The report](report.json) contains per-diagram results and renderer summaries. The scorer compares saved predictions to the original published triples. Counts pool over all diagrams. Precision, recall, and F1 are arithmetic means of individual diagram scores. Empty predictions on these nonempty diagrams score zero. Node-label matches require exact text after case folding and whitespace normalization. Every detected node counts, including duplicates and unreadable text. Only the first predicted occurrence of a duplicated label can match a reference node. Directed-edge credit requires two matched endpoint labels in the correct order. Each directed pair of node IDs is counted once. Edge captions and group containment are outside these metrics.

The complete-graph count requires all scored labels and directed pairs to match. The Tesseract language model and the optional YOLO detector come pretrained. Recovery requires no project-specific training. OCR errors can therefore lower both scores even when a shaft visually reaches the right shape. These scores measure the recovered editable graph and do not measure pixel-level box or path accuracy.

## Reproduce locally

Use the project environment and Tesseract setup in the [project README](../../README.md). Populate both pinned FlowGen caches with `python data/flowgen-study/fetch.py` and `python data/arrow-heads/fetch_sample.py`. Run the geometry benchmark from the project directory.

```sh
python notebooks/screenshot_study.py predict --method geometry --split pilot
python notebooks/screenshot_study.py predict --method geometry --split heldout
```

YOLO-assisted predictions use the cached detector outputs. To regenerate detections, use the [local detector setup](../../notebooks/arrow_detector/README.md), then regenerate the two splits and the report from the project directory.

```sh
notebooks/arrow_detector/.venv/bin/python notebooks/screenshot_detector.py --batch pilot
notebooks/arrow_detector/.venv/bin/python notebooks/screenshot_detector.py --batch heldout
python notebooks/screenshot_study.py predict --method yolo --split pilot
python notebooks/screenshot_study.py predict --method yolo --split heldout
python notebooks/screenshot_study.py report
```

The last command only reads saved predictions and published references for offline rescoring. Each method records its code and runtime settings and the input image checksums. The bench runs the pilot first and checks the same settings for the held-out set. The benchmark covers clean synthetic diagrams from four renderers.
