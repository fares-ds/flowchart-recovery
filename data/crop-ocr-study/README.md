# OCR on detected flowchart nodes

[Notebook 09](../../notebooks/09-ocr-on-detected-nodes.ipynb) compares Tesseract with GLM-OCR on the same node crops. The 12 pilot diagrams reuse notebook 08’s fork-aware boxes and connector predictions. The confirmation panel was selected from FlowGen’s clean test split before scoring. Each panel has one image per renderer and difficulty. Confirmation required a pilot increase in both mean directed-edge F1 and the number of correctly labeled predicted connections. [Frozen pilot graphs](../fork-study/results/flowgen-pilot.json) · [Confirmation sample](confirmation-samples.json)

The crop manifests preserve node IDs, boxes, order, prepared PNG hashes and directed edges. Tesseract uses English, page segmentation mode 6 and 300 DPI. GLM-OCR reads each crop separately with the prompt `Text Recognition:`, greedy decoding and a 64-new-token limit. The checkpoint records the raw output and truncation flag for each crop. A blank reading remains blank. FlowGen’s published labels enter at scoring time. [Tesseract crop preparation](../../notebooks/screenshot_recovery.py) · [Local GLM worker](../../notebooks/ocr_engines/crop_worker.py)

On the pilot GLM gained 27 correctly labeled arrows. On confirmation it gained 25 and lost none, raising mean directed-edge F1 by 17.0 percentage points (descriptive 95% paired interval +9.2 to +25.3). The 12-image confirmation panel has three diagrams per renderer. The context image shows how a shape box can clip text in the Diagrams renderer. [Pilot scores](pilot-report.json) · [Confirmation scores](confirmation-report.json) · [Clipped crop in context](diagrams-196-n1-context.png)

## Reproduce

The notebook opens in the regular project environment and rescores the bundled predictions offline. Its optional live GLM cell reruns just the two endpoints of a selected arrow. To rebuild the pilot crops and rescore from the publisher’s original files, run these commands from the project root.

```sh
python data/flowgen-study/fetch.py
python notebooks/crop_ocr_study.py prepare --split pilot
python notebooks/crop_ocr_study.py score --split pilot
```

To repeat model inference with your own settings-compatible runtime, install the optional dependencies and cache the pinned model once. This download only requests model files. The worker then runs offline. Use a separate output path for your own run.

```sh
python -m pip install -r notebooks/ocr_engines/requirements-vlm.txt
python -c "from huggingface_hub import snapshot_download; snapshot_download('zai-org/GLM-OCR', revision='ca5d8b3e287e52589e37c28385d9655ee4372f9d')"
python notebooks/ocr_engines/crop_worker.py --split pilot --output /tmp/flowchart-pilot-glm.json
python notebooks/crop_ocr_study.py score --split pilot --glm /tmp/flowchart-pilot-glm.json
```

For confirmation, `python data/crop-ocr-study/confirmation.py fetch` obtains the 12 registered input/reference pairs. The `verify` action checks the local files and `freeze` rebuilds boxes and directed edges. Apply the same prepare, infer and score commands with `--split confirmation`. When scoring a new confirmation run, pass the corresponding pilot output with `--pilot-glm`.

FlowGen by Kaiwen Shi, Sichen Liu, Ziyue Lin, Hangrui Guo and Gong Cheng is Apache-2.0 licensed. The bundled crops are thresholded, scaled and padded derivatives, and the context example adds the detected box. GLM-OCR is released under the MIT license and its weights are downloaded separately. [FlowGen license](../flowgen-dev/LICENSE) · [Pinned dataset](https://huggingface.co/datasets/Anonymous112233/FlowGen/tree/61803d14034df2dc26e6c70b1f89606f33cc0e9c) · [GLM-OCR model card](https://huggingface.co/zai-org/GLM-OCR)
