# Reproduce the OCR comparison

Open [02 · Compare OCR engines](../02-compare-ocr.ipynb) in the regular project environment to rescore saved predictions offline. The original eight teaching diagrams use filename-keyed transcripts in `results/`. The larger study saves checkpoints in `results/study/<split>/<engine>.json`, keyed by the full upstream diagram ID.

## Run the larger study

After preparing the study sample as described in the [project README](../../README.md), run one engine at a time from the project root. The [study runner](run_study.py) accepts `tesseract`, `easyocr`, `ppocr`, `glm` or `paddle_vl`.

```sh
python notebooks/ocr_engines/run_study.py --engine glm --split exploration
```

Use `--worker-python /path/to/python` for an engine installed separately. An initial `--limit 3` processes three pending diagrams. Rerunning the command resumes the checkpoint. Use `--retry-errors` to repeat failed inputs. Set `--split heldout` after freezing all settings on the exploration set. Each completed record includes the output items and inference time. Generative models also report token counts, whether they reached 512 new tokens, and whether that limit cut off output before the end token. Engine errors have their own status. Companion metadata binds each run to its manifest and inference code.

## Model settings

| Engine | Configuration used |
|---|---|
| Tesseract 5.5.5 | English, sparse-text mode 11, 300 DPI, one candidate per OCR block. [Baseline implementation](../ocr_baseline.py) |
| EasyOCR 1.7.2 | CRAFT detection, English generation-2 recognition, CPU with four Torch threads, quantization off, paragraph grouping off. [Worker](easyocr_worker.py) |
| PP-OCRv6-small | RapidOCR 3.10.0, ONNX Runtime 1.25.0, small v6 detection and recognition models, CPU with two intra-op threads, orientation classification off. [Worker](paddle_worker.py) |
| GLM-OCR | Standalone recognizer at revision `ca5d8b3e287e52589e37c28385d9655ee4372f9d`, prompt `Text Recognition:`, greedy decoding capped at 512 new tokens. Apple M4 GPU, BF16 and a 1,048,576-pixel internal image budget. [Worker](glm_worker.py) |
| PaddleOCR-VL-1.8 | Standalone recognizer at revision `ca6cbfe01cd8f7a226fdc4d0fcfed35f81695e0f`, prompt `OCR:`, greedy decoding capped at 512 new tokens, generation cache enabled. Apple M4 GPU, BF16, default 1,003,520-pixel internal budget. The paired run uses `--max-pixels 501760`. [Worker](paddle_vl_worker.py) |

Every engine starts with the same grayscale pixels. Notebook 01 composites transparency onto white and scales by up to 2× with a 2,400-pixel longest-side cap. Model-specific resizing, layout assumptions and grouping can affect the result. The document benchmark in notebook 02 reports the publishers' or benchmark maintainers' page-parsing scores. Our runs use text-recognition outputs from local inference on flowcharts.

On Apple Silicon the PaddleOCR-VL worker runs each diagram in a fresh process. Each process releases its GPU allocations when the page finishes. This allowed the default image budget to fit on a 16 GB Mac.

## Install engines and rerun a teaching example

Notebook 02 defaults to the kernel's Python interpreter (`worker_python = sys.executable`). For **GLM-OCR** and **PaddleOCR-VL-1.8**, select the project's `.venv` kernel and run this command once from the project root.

```sh
uv pip install --python .venv/bin/python -r notebooks/ocr_engines/requirements-vlm.txt
```

If your environment has pip, you can also run `.venv/bin/python -m pip install -r notebooks/ocr_engines/requirements-vlm.txt`. Then set `rerun_engine = "GLM-OCR"` or `"PaddleOCR-VL-1.8"` and rerun the last cell. Each inference run starts a fresh worker process.

For the other neural engines, install these packages in the Python 3.12 environment you want to use.

| Engine | Install in the worker environment |
|---|---|
| EasyOCR | `python -m pip install easyocr==1.7.2 torch==2.10.0 torchvision==0.25.0` |
| PP-OCRv6-small | `python -m pip install rapidocr==3.10.0 onnxruntime==1.25.0` |

If you use a separate environment, set `worker_python` to its Python executable. The notebook prepares the same input as the recorded run and prints the fresh result. Set `run_all_images = True` to repeat the complete comparison for the selected engine. Model downloads may be required on the first run. The workers emit JSON on stdout and diagnostic messages on stderr.
