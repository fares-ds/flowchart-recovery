# Flowchart recovery from screenshots with OCR

A technical writer has a flowchart screenshot and needs an editable Mermaid graph. The study measures how well OCR reads node labels and how well image-based tracing recovers directed connections. The OCR study uses 480 clean FlowGen diagrams. A further 60 test diagrams are reserved for arrowhead-guided tracing. Both studies cover four renderers and three difficulty levels. Eight earlier diagrams serve as separate worked examples. [Full FlowGen dataset](https://huggingface.co/datasets/Anonymous112233/FlowGen) · [Worked examples](data/flowgen-dev/README.md)

## Notebook guide

- **00 · Problem and EDA.** Trace one annotated arrow, then compare image sizes, captions, branching and nested groups across 240 exploration diagrams. [Explore the data](notebooks/00-problem-and-eda.ipynb)
- **01 · Flowchart baseline.** On 240 held-out diagrams, Tesseract plus reading order scored 15.5% mean node-label F1 and 1.3% mean directed-arrow F1. It recovered every scored node and arrow on 0 of 240 diagrams. [Inspect the predictions](notebooks/01-flowchart-baseline.ipynb)
- **02 · OCR comparison.** GLM-OCR led on held-out exact node-label F1 (65.1%), 7.8 percentage points above PP-OCRv6-small (95% paired bootstrap interval 4.7–11.0). PaddleOCR-VL-1.8 had the highest mean transcript coverage (86.1%). [Five-engine comparison](notebooks/02-compare-ocr.ipynb)
- **03 · Arrow recovery.** Given manually marked nodes on 12 exploration images, connector tracing scored 50.8% mean directed-edge F1 versus 31.6% for reading order. It improved on all four renderer averages and met the threshold for a larger study. Mean recall was 36.6%. [Inspect the arrows and failure cases](notebooks/03-arrow-recovery.ipynb)
- **04 · Arrowhead-guided tracing.** On 12 pilot diagrams with reviewed node boxes, local YOLO26-guided tracing raised mean directed-edge F1 from 50.8% to 58.4% (94 vs. 78 correct connections out of 235). Graphviz F1 fell. Human-head and shaft scores await review, as does the 60-image evaluation. [Open the experiment](notebooks/04-arrowhead-tracing.ipynb) · [Sample and local reviewer](data/arrow-heads/README.md)

## Run the notebooks

Use Python 3.12 and Tesseract 5 with English data. On macOS, run `brew install tesseract`. On Debian or Ubuntu, install `tesseract-ocr` and `tesseract-ocr-eng`. From the project directory, run the following commands.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
jupyter lab notebooks/00-problem-and-eda.ipynb
```

Use **Restart Kernel and Run All Cells** in JupyterLab. To rescore the 480-diagram OCR and reading-order study offline, run `python notebooks/flowgen_study.py report`. For notebook 03 or fresh inference, fetch the original PNGs and annotations once with `python data/flowgen-study/fetch.py`. [Sample and checksums](data/flowgen-study/README.md) · [OCR setup and model versions](notebooks/ocr_engines/README.md)
