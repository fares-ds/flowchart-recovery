# Flowchart recovery from screenshots with OCR

Turn a flowchart from a process manual or runbook into editable Mermaid and graph JSON. Upload a PNG or JPEG, choose an OCR engine to read the labels, and compare the result with the original. OpenCV finds the nodes and traces the arrows automatically from the screenshot. No annotated diagrams are required.

**Need this for your team’s diagrams?** I build custom document extraction tools. Tell me what your diagrams look like and where the recovered data needs to go. [Discuss a project with Fares on LinkedIn](https://www.linkedin.com/in/fares-sayah/)

## Watch a recovery

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/media/flowchart-recovery-preview.jpg">
  <source type="image/webp" srcset="docs/media/flowchart-recovery.webp">
  <img src="docs/media/flowchart-recovery.gif" alt="A flowchart screenshot is uploaded, recovered as Mermaid, edited from a vertical to a horizontal layout, and downloaded.">
</picture>

[Full-resolution recording (MP4, 22 seconds)](docs/media/flowchart-recovery.mp4)

The demo uses GLM-OCR on an Apple GPU. On this FlowGen screenshot in Docker, all four OCR engines read all eight node labels exactly, and the shared tracer recovered all nine directed arrows. [Original image](data/flowgen-dev/graphviz_361.png) · [Traced arrows](data/connector-study/example-routes.png) · [Accuracy on 60 diagrams and a failure case](data/connector-study/README.md)

## Run the UI and API with Docker

Start Docker, then run this command from the project directory.

```sh
docker compose up --build
```

Open [the local editor](http://127.0.0.1:8080) once the server starts. The first run builds the image with English Tesseract (about 2.2 GB on ARM64) and downloads about 2.7 GB of neural model files. A named Docker volume keeps the models for subsequent starts. Inference runs on CPU inside the container. We tested GLM on Docker Desktop with 7.75 GiB of RAM allocated. Screenshots and the Mermaid renderer stay local.

Choose **GLM-OCR**, **PP-OCRv6-small**, **EasyOCR (English)**, or **Tesseract (English)**. All four read the same node boxes and use the same arrow tracer. GLM is the default when available. Tesseract is the fast option. Upload, drop, or paste an image, or use **Try an example**. Editing the Mermaid updates the preview and Mermaid download. The JSON download preserves the original detections.

Stop with `docker compose down`. Once the image and weights are cached, `docker compose up --no-build` also starts offline. If port 8080 is in use, start with `FLOWCHART_PORT=8081 docker compose up --build` and open port 8081.

## Call the API

```sh
curl -sS http://127.0.0.1:8080/api/capabilities
curl -sS -F image=@data/flowgen-dev/graphviz_361.png \
  -F ocr=ppocr http://127.0.0.1:8080/api/recover
```

The optional `ocr` field accepts `glm`, `ppocr`, `easyocr`, or `tesseract`. Recovery returns `{graph, mermaid}` with OCR text, node boxes, directed paths, and the original file’s SHA-256. The API accepts one request at a time, up to 10 MiB and 16 million pixels per screenshot. [API schema](http://127.0.0.1:8080/openapi.json)

For native development, use Python 3.12 and Tesseract 5 with English data. Install `requirements-api.txt` in a virtual environment and run `python -m uvicorn app.main:app` (port 8000). For all four local engines, also install `requirements-ocr.txt` and run `python -m app.download_models`. The original CLI is `python notebooks/screenshot_recovery.py INPUT.png --output-dir recovered`. [OCR experiments and setup](notebooks/ocr_engines/README.md)

## Notebook guide

Install `requirements.txt` and run `jupyter lab notebooks/00-problem-and-eda.ipynb` to start exploring. Saved results open offline. [FlowGen study data](data/flowgen-study/README.md) · [OCR engine setup](notebooks/ocr_engines/README.md)

| Notebook | Result |
| --- | --- |
| [00 · Problem and EDA](notebooks/00-problem-and-eda.ipynb) | Image sizes, captions, branches and nested groups across 240 exploration diagrams. |
| [01 · Reading-order baseline](notebooks/01-flowchart-baseline.ipynb) | On 240 held-out diagrams, 15.5% mean node-label F1 and 1.3% directed-arrow F1. |
| [02 · Five OCR engines](notebooks/02-compare-ocr.ipynb) | GLM-OCR led on exact node-label F1 (65.1%). PaddleOCR-VL-1.8 led on mean transcript coverage (86.1%). |
| [03 · Connector tracing](notebooks/03-arrow-recovery.ipynb) | With reviewed boxes on 12 pilot diagrams, tracing reached 50.8% mean directed-edge F1 versus 31.6% for reading order. |
| [04 · Arrowhead-guided tracing](notebooks/04-arrowhead-tracing.ipynb) | YOLO26 raised mean directed-edge F1 to 58.4% on the 12 pilot diagrams. |
| [05 · Open-vocabulary arrowheads](notebooks/05-open-vocabulary-arrowheads.ipynb) | On the same pilot, OWLv2 reached 52.7% mean directed-edge F1 and Grounding DINO reached 9.4%. |
| [06 · Screenshot-only baseline](notebooks/06-screenshot-recovery.ipynb) | Automatic recovery on 60 held-out diagrams reached 49.1% mean label F1 and 15.5% edge F1. All 60 had at least one error. |
| [07 · Generated arrow tracing](notebooks/07-generated-arrow-tracing.ipynb) | The connector tracer reached 95.2% mean edge F1 on 72 generated Graphviz images and 17.7% on the 60 FlowGen diagrams. |
| [08 · Node detection at forks](notebooks/08-node-detection-at-forks.ipynb) | Fork-aware boxes restored 24/24 previously missed branch arms. Mean edge F1 rose from 58.6% to 69.6% on 40 fresh generated images. |
| [09 · OCR on detected nodes](notebooks/09-ocr-on-detected-nodes.ipynb) | On 12 fresh FlowGen diagrams, GLM-OCR recovered 68 correctly labeled connections versus 43 for Tesseract with the same boxes and routes. |
| [10 · Color-aware arrow recovery](notebooks/10-color-aware-arrow-recovery.ipynb) | The app’s stricter tracer recovered 376/1,212 directed connections on 60 fresh FlowGen diagrams, up from 321. Pooled precision rose from 65.2% to 66.0%, mean directed-edge F1 from 36.2% to 40.2%. [Nine-arrow example](data/connector-study/example-routes.png) · [Results and limitations](data/connector-study/README.md) |

FlowGen images and annotations use Apache-2.0. The repository declares no separate license for its original code or generated diagrams. Mermaid and GLM-OCR use MIT licenses. PP-OCRv6-small and the EasyOCR project use Apache-2.0. [FlowGen license](data/flowgen-dev/LICENSE) · [Generated assets](data/generated-arrows/README.md) · [Mermaid](web/vendor/mermaid-LICENSE.txt) · [GLM-OCR](https://huggingface.co/zai-org/GLM-OCR) · [EasyOCR](https://github.com/JaidedAI/EasyOCR) · [PP-OCRv6-small](https://huggingface.co/PaddlePaddle/PP-OCRv6_small_rec) · [Download sources, including RapidAI’s ONNX export](app/download_models.py)

**Have a similar workflow?** Share the diagram format you work with and the output your team needs. [Discuss a project with Fares on LinkedIn](https://www.linkedin.com/in/fares-sayah/)
