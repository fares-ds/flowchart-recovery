# Local arrowhead detector for notebook 04

Condition C uses the `arrow_end` class of the public flowchart-specific YOLO26m checkpoint. Its output is a set of boxes, in original PNG pixels, for the same backward tracer used with human-reviewed boxes. A saved entry with an empty list means inference completed and found zero accepted heads. All images stay on the machine. [Model card and AGPL-3.0 weight license](https://huggingface.co/tsumugi404/yolo26_flowchart_component/tree/ad0b876ba600cc5de319a971f7b45274e006b6fe) · [Ultralytics package license](https://github.com/ultralytics/ultralytics/blob/v8.4.41/LICENSE)

From the project root, create a separate Python 3.12 environment. The commands fetch dependencies and weights once. The worker then runs offline on CPU.

```sh
python3.12 -m venv notebooks/arrow_detector/.venv
notebooks/arrow_detector/.venv/bin/python -m pip install -r notebooks/arrow_detector/requirements.txt
curl -fL --retry 2 -o notebooks/arrow_detector/.venv/yolo26m_best.pt https://huggingface.co/tsumugi404/yolo26_flowchart_component/resolve/ad0b876ba600cc5de319a971f7b45274e006b6fe/yolo26m_best.pt
notebooks/arrow_detector/.venv/bin/python notebooks/arrow_detector/detect.py --split pilot
```

The worker verifies the SHA-256 of each input and the model before loading it. The model hash is `7ee09df074c5d18983321edb664db6a5861eb2c3547d08fa7975b394152947a2`. The project does not distribute the checkpoint. FlowGen's diagrams have separate [source and licensing information](../../data/flowgen-study/README.md).

The worker composites each PNG on white, uses native-resolution 960-pixel tiles with a maximum stride of 800, pads with white, and accepts class 8 at confidence ≥ 0.25. Across tiles it keeps the higher-confidence detection where intersection over union exceeds 0.45. It writes `pilot-heads.json` or `heldout-heads.json` next to the worker. Each diagram ID maps to integer `[left, top, right, bottom)` boxes. The neighboring `.meta.json` file records the settings, runtime packages and hashes of the worker, requirements, weights, and output. After pilot review and the notebook 04 method freeze, use `--split heldout`. This checks the frozen study before reading held-out images. Use `--study-python` to select the notebook interpreter if it lives outside the project’s standard environment.
