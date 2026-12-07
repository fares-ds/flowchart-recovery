# Flowchart recovery from screenshots with OCR

Turn a flowchart screenshot into an editable Mermaid graph. Give the local tool a PNG and it automatically finds node shapes, reads their text, and traces directed connectors. The default uses OpenCV and Tesseract’s general English OCR model. It needs no marked boxes, ground-truth graph, or flowchart model training. [Input screenshot](data/flowgen-dev/graphviz_121.png) · [Recovered Mermaid](data/screenshot-study/example/graphviz_121.mmd) · [Predicted boxes and routes](data/screenshot-study/example/graphviz_121.json)

## Recover a screenshot

Install Python 3.12 and Tesseract 5 with English data (`brew install tesseract` on macOS or `apt install tesseract-ocr tesseract-ocr-eng` on Debian/Ubuntu). Run these commands from the project directory.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python notebooks/screenshot_recovery.py data/flowgen-dev/graphviz_121.png --output-dir recovered
```

Replace the image path with your own. Recovery runs offline and writes Mermaid and JSON with OCR text, boxes and arrow paths. Use `--detector fork-geometry` for notebook 08’s node detector with notebook 07’s connector tracer, or `--tracer connectors` for the same tracer with the original boxes. The separate `--detector yolo` option uses third-party weights trained on labeled diagrams. [Optional detector setup](notebooks/arrow_detector/README.md)

## Notebook guide

- **00 · Problem and EDA.** Trace one annotated arrow, then compare image sizes, captions, branching and nested groups across 240 exploration diagrams. [Explore the data](notebooks/00-problem-and-eda.ipynb)
- **01 · Flowchart baseline.** On 240 held-out diagrams, Tesseract plus reading order scored 15.5% mean node-label F1 and 1.3% mean directed-arrow F1. It recovered every scored node and arrow on 0 of 240 diagrams. [Inspect the predictions](notebooks/01-flowchart-baseline.ipynb)
- **02 · OCR comparison.** GLM-OCR led on held-out exact node-label F1 (65.1%), 7.8 percentage points above PP-OCRv6-small (95% paired bootstrap interval 4.7–11.0). PaddleOCR-VL-1.8 had the highest mean transcript coverage (86.1%). [Five-engine comparison](notebooks/02-compare-ocr.ipynb)
- **03 · Arrow recovery.** Given manually marked nodes on 12 exploration images, connector tracing scored 50.8% mean directed-edge F1 versus 31.6% for reading order. It improved on all four renderer averages and met the threshold for a larger study. Mean recall was 36.6%. [Inspect the arrows and failure cases](notebooks/03-arrow-recovery.ipynb)
- **04 · Arrowhead-guided tracing.** On 12 pilot diagrams with reviewed node boxes, local YOLO26-guided tracing raised mean directed-edge F1 from 50.8% to 58.4% (94 vs. 78 correct connections out of 235). Graphviz F1 fell. Human-head and shaft scores form a separate optional diagnostic. [Open the experiment](notebooks/04-arrowhead-tracing.ipynb) · [Sample and local reviewer](data/arrow-heads/README.md)
- **05 · Open-vocabulary arrowheads.** On 12 pilot diagrams with reviewed node boxes, OWLv2 text scored 52.7% mean directed-edge F1, Grounding DINO text 9.4%, and OWLv2 with one example crop 0%. YOLO26 led at 58.4%. [Compare detections and traced edges](notebooks/05-open-vocabulary-arrowheads.ipynb) · [Local model setup](notebooks/vocabulary_detectors/README.md)
- **06 · Screenshot-only recovery.** On 60 held-out diagrams the default method scored 49.1% mean exact node-label F1 and 15.5% mean directed-edge F1 (120/1,241 connections). Optional YOLO scored 10.8% mean directed-edge F1. The default recovered the complete set of nodes and arrows on 0/60. [Run the notebook](notebooks/06-screenshot-recovery.ipynb) · [Results and scoring](data/screenshot-study/README.md)
- **07 · Generated arrow tracing.** With automatic boxes, the new tracer raised mean directed-edge F1 from 86.9% to 95.2% on 72 generated Graphviz test images and from 15.5% to 17.7% on the same 60 FlowGen test images as notebook 06. It recovered 0/24 shared-trunk branch arms with automatic boxes and 24/24 with renderer boxes. [Experiment](notebooks/07-generated-arrow-tracing.ipynb) · [Generated corpus](data/generated-arrows/README.md) · [Missed branch](data/generated-arrows/images/test-branch-07-treatment.png)
- **08 · Node detection at forks.** The new detector restored 24/24 previously missed branch arms. On 40 fresh Graphviz images it cut extra boxes from 60 to 42, retained the same 392/400 real nodes and raised mean directed-edge F1 from 58.6% to 69.6%. Both detectors scored 17.7% edge F1 on the 60 FlowGen screenshots. [Before and after](notebooks/08-node-detection-at-forks.ipynb) · [Recovered Mermaid](data/fork-study/example/test-branch-07-treatment.mmd) · [Missed blank node](data/fork-study/images/fresh-cycle-00-treatment.png)
- **09 · OCR on detected nodes.** On 12 fresh FlowGen test diagrams, replacing Tesseract with GLM-OCR on the same 186 crops raised mean node-label F1 from 51.5% to 73.3% and directed-edge F1 from 22.3% to 39.3%. Of 108 fixed predictions, 43 → 68 had correct endpoint labels and direction. Both engines missed all 53 reference arrows on the Diagrams renderer. [Notebook and label swap](notebooks/09-ocr-on-detected-nodes.ipynb) · [Study data](data/crop-ocr-study/README.md) · [Clipped label](data/crop-ocr-study/diagrams-196-n1-context.png)

Start exploring with `jupyter lab notebooks/00-problem-and-eda.ipynb`, or open notebook 06 for the complete screenshot workflow. Earlier notebooks use their own study manifests, saved predictions and optional review tools. [FlowGen study data](data/flowgen-study/README.md) · [OCR model setup](notebooks/ocr_engines/README.md)
