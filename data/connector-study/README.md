# Color-aware arrow recovery

[Notebook 10](../../notebooks/10-color-aware-arrow-recovery.ipynb) compares the current connector tracer, a fallback that groups ink by arrowhead color, and a fallback that also checks stroke direction and dash spacing. Each method receives the same screenshot and automatically detected boxes. A filled arrowhead supplies the destination and stroke color. Color-only recovery requires its connected ink to reach exactly one other node. At a crossing the strict tracer can also resolve a multi-node component if one continuation is clearly aligned. It follows its centerline backward, checks whether neighboring dashes align, and abstains at ambiguous turns. Each added connection includes a source-to-target pixel path. Missed arrowheads remain a limit. FlowGen references and renderer geometry are used only for sampling and scoring.

## Results

The strict tracer passed all promotion criteria and is used by the local API with every OCR engine. The screenshot improved from 3/9 to 9/9 correct connections. Across 112 generated diagrams, mean path F1 at two stroke widths rose from 89.09% to 89.35%.

| Fresh FlowGen panel (60 diagrams, 1,212 reference connections) | Correct | Extra | Missed | Reversed | Pooled precision | Pooled recall | Mean directed-edge F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Existing tracer | 321 | 171 | 891 | 6 | 65.2% | 26.5% | 36.2% |
| Color only | 391 | 216 | 821 | 8 | 64.4% | 32.3% | 41.0% |
| Color and direction | 376 | 194 | 836 | 6 | 66.0% | 31.0% | 40.2% |

The strict tracer gained 55 correct directed connections and 23 extra predictions. Its mean F1 gain was 4.0 percentage points (descriptive paired 95% interval +2.7 to +5.4). Each new prediction scored as extra had at least one unmatched endpoint label. Its physical route therefore needs separate evidence. Across the 15 images from the Diagrams renderer, all three methods recovered zero exactly labeled connections. [Unmatched endpoint example](failure-routes.png)

## Reading the results

- [Development example](example.json) and [overlays](example-routes.png) show which of the nine directed connections are recovered on [graphviz_361.png](../flowgen-dev/graphviz_361.png). This screenshot was used for development.
- [Generated results](generated-report.json) score 72 generated test screenshots plus the 40 fork-study images. Boxes are the same fork-aware predictions used in notebook 08. Directed endpoints are scored independently of OCR via box matching. Path F1 measures how closely predictions follow rendered paths at one and two stroke widths. Direction is scored separately.
- [FlowGen results](flowgen-report.json) use 60 fresh diagrams from the pinned clean test split, five for each renderer and difficulty. The sampler excludes previously studied images and isomorphic directed graphs. All methods share [frozen boxes](boxes.json) and [local GLM-OCR readings](labels.json). Direction and both normalized endpoint labels must match. A bad label can count against an otherwise correctly traced path. Precision and recall pool edges. Mean F1 weights each diagram equally. Reversals are a subset of extra predictions.
- [Promotion decision](decision.json) compares the strict tracer with the current tracer on the nine-arrow example, fresh-panel correct count, pooled precision, mean directed-edge F1, and combined generated mean path F1 at two stroke widths. The paired F1 interval resamples diagrams within renderer and difficulty. [Saved routes](routes.json) contain the baseline and only the additions for each fallback, in native pixel coordinates simplified to half-pixel tolerance for display.

## Reproduce locally

The notebook reads the bundled reports offline. To repeat the measurements, run the commands below from the project root using the project environment. The sampler downloads public PNGs and reference text to the ignored FlowGen cache. Install and cache the pinned optional GLM model before regenerating labels. [Local GLM setup](../crop-ocr-study/README.md)

```sh
python data/connector-study/sample.py fetch
python notebooks/color_connector_study.py boxes
python notebooks/color_connector_study.py labels
python notebooks/color_connector_study.py routes
python notebooks/color_connector_study.py score
python notebooks/color_route_example.py
python notebooks/color_route_evaluation.py
python notebooks/color_route_decision.py
```

The panel has 993 automatically detected node crops. If local GPU memory runs out, rerun the labels command in a fresh process. Each collection step resumes completed diagrams from its cache. The `score` step reuses saved OCR and routes. Use `python data/connector-study/sample.py verify` to check the pinned sample offline and `select` to repeat the deterministic sampling. The [sample manifest](samples.json) records individual checksums.

FlowGen by Kaiwen Shi, Sichen Liu, Ziyue Lin, Hangrui Guo and Gong Cheng is distributed under Apache-2.0. The example overlays are derivatives. The generated images were rendered for this project. GLM-OCR uses separately downloaded MIT-licensed weights. [FlowGen license](../flowgen-dev/LICENSE) · [Generated corpus](../generated-arrows/README.md) · [Model card](https://huggingface.co/zai-org/GLM-OCR)
