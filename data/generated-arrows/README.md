# Generated arrow tracing diagrams

These 144 original Graphviz PNGs let us score directed connections and visible routes without labeling diagrams by hand. Each split contains 12 matched pairs for each of three experiments. Development graphs have 4–6 nodes and test graphs have 7–9, so a graph cannot appear in both splits even after renaming its nodes. Both splits use the same three diagram designs. [Notebook 07](../../notebooks/07-generated-arrow-tracing.ipynb) · [Manifest](manifest.json)

| Experiment | What changes in the treatment |
| --- | --- |
| Crossing | Move an equal-length detour across another connector exactly once. The two edges have four distinct endpoints. [Control](images/dev-crossing-00-control.png) · [Treatment](images/dev-crossing-00-treatment.png) |
| Branch | Add one outgoing edge. It shares the existing shaft up to the fork and then reaches a different node. [Control](images/dev-branch-00-control.png) · [Treatment](images/dev-branch-00-treatment.png) |
| Dashed | Change one solid edge to Graphviz’s dashed stroke. Every node and edge follows the same geometry. [Control](images/dev-dashed-00-control.png) · [Treatment](images/dev-dashed-00-treatment.png) |

Node positions, labels, viewport and styling stay fixed within each pair. Seeds vary orientation, scale, context arrows, node dimensions, ink and fill across pairs. The manifest records directed endpoints, shaft polylines (through the head tip), stroke widths, head boxes and node boxes in native PNG pixels from the top left. All coordinates come from the same Graphviz SVG used to rasterize the image. These small diagrams contain rectangular nodes, triangular heads and simple text. Curved connectors, captions, compression artifacts and other rendering engines need independent evaluation.

## Reproduce a case

The saved PNGs and manifest are ready to use with the project requirements. From the project root, print the exact DOT for one case or regenerate the corpus locally with the pinned optional renderer.

```sh
python notebooks/generated_diagrams.py --print-dot dev-crossing-00-treatment
python -m pip install resvg-py==0.2.6
npm install --prefix /tmp/flowchart-viz @viz-js/viz@3.31.0
python notebooks/generated_diagrams.py --viz-module /tmp/flowchart-viz/node_modules/@viz-js/viz/dist/viz.cjs
python -m unittest discover -s tests -p test_generated_diagrams.py
```

The published renders used Graphviz 16.1.0 in Viz.js, resvg-py 0.2.6 and Pillow 12.3.0’s bundled Aileron Regular font. A system Graphviz installation with `neato -n2` also supports regeneration by omitting `--viz-module`. Other Graphviz versions can change pixels. SHA-256 digests in the manifest identify each DOT source and PNG. [Generator](../../notebooks/generated_diagrams.py)

All graphs and sample images were created locally for this project. The corpus uses no FlowGen images, human annotations or model weights. This repository declares no separate redistribution license for its original code or generated images. Renderer packages retain their own licenses. [Viz.js](https://github.com/mdaines/viz-js) · [Graphviz](https://graphviz.org/license/) · [resvg-py](https://github.com/baseplate-admin/resvg-py) · [Pillow](https://github.com/python-pillow/Pillow)
