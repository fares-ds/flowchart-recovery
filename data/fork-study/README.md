# Fork and node detection study

The fresh split contains 40 original Graphviz screenshots with 400 true node boxes and 452 directed connections. Each of five features has four pairs, one per quarter-turn orientation. Each pair keeps its graph, positions, drawing style and viewport fixed except for the intervention below. All graphs have ten nodes, compared with four to nine in the [earlier corpus](../generated-arrows/README.md). Source graphs and render settings were chosen before evaluating either detector on this split. [Ground truth and file hashes](manifest.json)

| Feature | Control and treatment | Edges tracked in both variants |
| --- | --- | --- |
| Fork | Add a connector between the children of a shared outgoing trunk. The new stroke closes the rectangular space between branches. [Control](images/fresh-fork-00-control.png) · [Treatment](images/fresh-fork-00-treatment.png) | Both outgoing arms |
| Merge | Reverse the fork graph and add a connector between the two sources in the treatment. The merge has two logical edges sharing a physical shaft and arrowhead. [Treatment](images/fresh-merge-00-treatment.png) | Both incoming arms |
| Blank | Erase the label inside a true, connected box while preserving its outline and fill. [Treatment](images/fresh-blank-00-treatment.png) | Both outgoing arms of the real node |
| Adjacent | Move two labeled nodes closer together. The treatment leaves 4–10 Graphviz points between their boundaries before raster scaling. [Treatment](images/fresh-adjacent-00-treatment.png) | Both incoming arrows to the neighboring nodes |
| Cycle | Close a four-node outer loop. A genuine blank node inside has its own incoming and outgoing arrow in both variants. [Treatment](images/fresh-cycle-00-treatment.png) | Both arrows attached to the inner node |

The manifest stores each PNG's half-open node boxes, directed paths, head boxes and stroke widths in native pixels. `probe_nodes` identifies the junction and its branches or the true boxes under test. `changed` marks the two **focal edges** within each variant, including edges whose geometry stays fixed. The blank and cycle probes contain 12 actual empty labels in total. Directions and node matching can therefore be scored independently of OCR. The five layouts cover clean rectangles, orthogonal or straight connectors, and filled arrowheads. The four rotations also vary line styling and size, so rotation effects cannot be isolated.

## Reproduce

[Notebook 08](../../notebooks/08-node-detection-at-forks.ipynb) compares the original and fork-aware detectors with the same connector tracer. The [fresh results](results/fresh.json) include predictions, matched boxes and focal edges per diagram. On the [original failure](../generated-arrows/images/test-branch-07-treatment.png), both outgoing arms appear in the [recovered graph](example/test-branch-07-treatment.mmd).

To repeat detection and tracing locally, run `python notebooks/fork_node_study.py --split dev`, then rerun that command for `regression` and `fresh`. For the 60-image FlowGen comparison, fetch the [benchmark cache](../screenshot-study/README.md) and run `python notebooks/fork_transfer.py --split heldout`.

From the project root, run the first two commands with the project requirements to verify the bundled files and inspect a DOT source. The final three commands regenerate all PNGs and references using the same optional renderer as notebook 07.

```sh
python -m unittest discover -s tests -p test_fork_cases.py
python notebooks/fork_cases.py --print-dot fresh-fork-00-treatment
python -m pip install resvg-py==0.2.6
npm install --prefix /tmp/flowchart-viz @viz-js/viz@3.31.0
python notebooks/fork_cases.py --viz-module /tmp/flowchart-viz/node_modules/@viz-js/viz/dist/viz.cjs
```

The [generator](../../notebooks/fork_cases.py) uses Graphviz 16.1.0, resvg-py 0.2.6 and Pillow 12.3.0's bundled Aileron font. Reference geometry comes from the Graphviz SVG used for each PNG. Code and generated assets are original to this project, with no separate redistribution license declared. Rendering and evaluation run locally. The fresh corpus uses no outside images, manual annotations or model weights. [Renderer provenance and licenses](../generated-arrows/README.md#reproduce-a-case)
