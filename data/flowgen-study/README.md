# FlowGen study sample

The [manifest](manifest.json) records 480 PNG/annotation pairs from the [pinned FlowGen release](https://huggingface.co/datasets/Anonymous112233/FlowGen/tree/61803d14034df2dc26e6c70b1f89606f33cc0e9c). Exploration uses 240 training diagrams. Evaluation uses 240 clean test diagrams. Each split contains 20 diagrams per renderer and graph difficulty. The [eight teaching examples](../flowgen-dev/README.md) are separate.

From the project directory, run `python data/flowgen-study/fetch.py` to populate the ignored local cache. Run the same command with `--verify` to check the files offline or with `--reselect` to reproduce the selection from the upstream file listing.

Run `python notebooks/flowgen_study.py prepare` on the verified cache to regenerate `references.jsonl` and `exploration-gallery.jpg`. To rescore saved predictions offline, run `python notebooks/flowgen_study.py report`.

After inspecting the exploration data, we fixed the five engines' [preprocessing and model settings](../../notebooks/ocr_engines/README.md) to those used on the original eight diagrams. Each engine runs on exploration before evaluation. The primary comparison is GLM-OCR minus PP-OCRv6-small in mean exact node-label F1 per held-out diagram. The 95% percentile interval uses 10,000 paired bootstrap draws with seed 2026, sampling diagrams within each renderer and difficulty. An execution error earns zero and is counted in the report. Pending images withhold the group's score. A token-limited transcript is scored as returned.

The graph baseline scores node names and directed arrows with and without captions. Its exact-match count covers all those features. `partOf` describes containment. Some Graphviz annotations name a node as its own container, so group counts for those diagrams are unavailable. [Notebook results](../../notebooks/01-flowchart-baseline.ipynb)

The selection script shuffles the sorted, complete PNG/TXT pairs in each group using seed `20261206` and the upstream folder name. It visits exploration before evaluation, skips previously used images or labeled graphs, and takes the first 20 eligible diagrams in each group. The manifest records upstream paths, per-file SHA-256 hashes and a graph fingerprint computed from the sorted, whitespace-normalized, case-folded set of reference triples. Reference annotations are used for sampling checks and scoring. Inference reads only PNGs.

The source data are *FlowGen* by Kaiwen Shi, Sichen Liu, Ziyue Lin, Hangrui Guo, and Gong Cheng, ICLR 2026. [Project](https://github.com/nju-websoft/FlowGen) · [Apache 2.0 license](../flowgen-dev/LICENSE)
