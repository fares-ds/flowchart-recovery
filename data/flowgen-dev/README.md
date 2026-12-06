# FlowGen development sample

These eight synthetic diagrams come from the easy training split of FlowGen. To cover two rendering styles with a small download, we took every 240th ID starting at 1 for Mermaid and 121 for Graphviz, four per renderer. Use them for exploratory comparisons. Reserve the official test split for final evaluation and use separate real screenshots to assess transfer. [Pinned dataset release](https://huggingface.co/datasets/Anonymous112233/FlowGen/tree/61803d14034df2dc26e6c70b1f89606f33cc0e9c)

Each PNG is an inference input. Its matching TXT contains one reference `<source node label, edge label, target node label>` per line. For example, the first line of `mermaid_1.txt` represents an unlabeled arrow from Account Closure to Financial Reporting. The upstream parser uses `connectedTo` when an arrow has no label. [FlowGen parser](https://github.com/nju-websoft/FlowGen/blob/main/triples_parser.py)

The [manifest](manifest.json) lists each local pair, its SHA-256 hashes, and the original path stem. To retrieve either original file, join the manifest fields as `{dataset_url}/resolve/{revision}/{source_stem}.png` or use the same URL with a `.txt` extension.

The PNG and TXT files are unmodified copies from *FlowGen* by Kaiwen Shi, Sichen Liu, Ziyue Lin, Hangrui Guo, and Gong Cheng (ICLR 2026), distributed under the [Apache License, Version 2.0](LICENSE). [Authors' project](https://github.com/nju-websoft/FlowGen) · [Paper](https://openreview.net/forum?id=uimrBBfDCH)
