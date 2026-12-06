# Flowchart recovery from screenshots with Tesseract OCR

This Python project explores flowchart recognition and directed graph extraction from screenshots. The Jupyter notebook uses Tesseract OCR to predict a JSON graph of nodes and arrows, then compares it with labeled FlowGen diagrams. The eventual goal is an editable Mermaid flowchart for a technical writer who only has the screenshot.

## First experiment

Trace an arrow in the source image, inspect the predicted graph, and see which connections survived. The experiment uses eight synthetic training diagrams from FlowGen, with their images, reference triples, revision, and checksums bundled for offline use. [Executed baseline notebook](notebooks/01-flowchart-baseline.ipynb) · [Sample and attribution](data/flowgen-dev/README.md)

The baseline uses Tesseract to read text blocks and connects them in reading order. It matched **43 of 79 node labels** and **5 of 83 directed arrows**. It predicted 228 nodes and 220 arrows, giving pooled F1 scores of **28.0% for labels** and **3.3% for directed edges**. None of the eight graphs matched exactly.

On the example diagram, the baseline correctly connected *Livestock Disease Prevention* to *Microchipping*. It also turned the arrow caption *inspects* into an extra step. That makes this a good diagram for testing whether finding the node shapes before reading their text reduces false detections.

## Run the notebook

Use Python 3.12 and Tesseract 5 with the English language data. The recorded run used Tesseract 5.5.5. On macOS, `brew install tesseract` provides the binary. For Debian or Ubuntu, install `tesseract-ocr` and `tesseract-ocr-eng`.

From this project directory, run the following commands.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
jupyter lab notebooks/01-flowchart-baseline.ipynb
```

Choose **Restart Kernel and Run All Cells** to reproduce the scores. Change `sample_id` in the image cell to trace a different diagram. The evaluation always covers the same eight images.
