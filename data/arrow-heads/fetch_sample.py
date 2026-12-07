"""Fetch or reproduce notebook 04's held-out sample from the pinned FlowGen release."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import sys

import networkx as nx


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
sys.path.insert(0, str(PROJECT / "data" / "flowgen-study"))
sys.path.insert(0, str(PROJECT / "notebooks"))
import fetch as upstream
from flowgen_study import graph_reference, normalize, read_triples


MANIFEST = HERE / "manifest.json"
SEED = "arrow-heads-v1"
PER_GROUP = 5
SOURCE_SUFFIX = {"graphviz": ".dot", "diagrams": ".dot", "mermaid": ".mmd", "plantuml": ".puml"}
GROUPS = [("heldout", r, d) for r in upstream.RENDERERS for d in upstream.LEVELS]


def directed_graph(triples):
    labels, edges, _ = graph_reference(triples)
    graph = nx.DiGraph()
    graph.add_nodes_from(normalize(label) for label in labels)
    graph.add_edges_from((normalize(a), normalize(b)) for a, _, b in edges)
    return graph


class Exclusions:
    """Group by degree counts, then compare exact directed structure ignoring label names."""

    def __init__(self):
        self.stems = set()
        self.images = set()
        self.graphs = defaultdict(list)

    def add(self, row, triples):
        graph = directed_graph(triples)
        degrees = tuple(sorted((graph.in_degree(n), graph.out_degree(n)) for n in graph))
        duplicates = self.graphs[degrees]
        used = (row["source_stem"] in self.stems or row["image_sha256"] in self.images
                or any(nx.is_isomorphic(graph, other) for other in duplicates))
        # Also reserve IDs and images of structurally duplicate previous studies.
        self.stems.add(row["source_stem"])
        self.images.add(row["image_sha256"])
        if not used:
            duplicates.append(graph)
        return not used


def existing_studies():
    exclusions = Exclusions()
    teaching = json.loads((upstream.TEACHING / "manifest.json").read_text())["samples"]
    for row in teaching:
        exclusions.add(row, read_triples(upstream.TEACHING / row["triples"]))
    prior = json.loads(upstream.MANIFEST.read_text())["samples"]
    refs = {r["id"]: r["triples"] for r in map(json.loads, (upstream.HERE / "references.jsonl").read_text().splitlines())}
    if len(prior) != 480 or len(teaching) != 8 or refs.keys() != {row["id"] for row in prior}:
        raise ValueError("Expected all 480 study references and eight teaching examples")
    pilot = {}
    for row in prior:
        exclusions.add(row, refs[row["id"]])
        if row["split"] == "exploration":
            pilot.setdefault((row["renderer"], row["difficulty"]), row)
    return exclusions, list(pilot.values())


def attach_source(row):
    name = row["id"] + SOURCE_SUFFIX[row["renderer"]]
    blob, _ = upstream.request(f"{upstream.DATASET}/resolve/{upstream.REVISION}/{name}")
    upstream.atomic_write(upstream.CACHE / name, blob)
    return dict(row, source=name, source_sha256=upstream.checksum(blob))


def select():
    exclusions, pilot = existing_studies()
    samples = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for group, candidates in zip(GROUPS, pool.map(upstream.group_candidates, GROUPS)):
            ranked = sorted(candidates, key=lambda c: upstream.checksum(f"{SEED}:{c[0]}".encode()))
            available = iter(c for c in ranked if c[0] not in exclusions.stems)
            chosen = []
            while len(chosen) < PER_GROUP:
                batch = [next(available) for _ in range(PER_GROUP - len(chosen))]
                for row in pool.map(upstream.fetch_candidate, batch, [group] * len(batch)):
                    if exclusions.add(row, read_triples(upstream.CACHE / row["triples"])):
                        chosen.append(row)
            samples.extend(chosen)
            print(f"{group[1]} / {group[2]}: five fresh diagrams", flush=True)
        samples = list(pool.map(attach_source, samples))
        pilot_sources = [{k: row[k] for k in ("id", "source", "source_sha256")} for row in pool.map(attach_source, pilot)]
    return {"dataset_url": upstream.DATASET, "revision": upstream.REVISION, "seed": SEED,
            "samples": samples, "pilot_sources": pilot_sources}


def verify(manifest, download):
    if (manifest["dataset_url"], manifest["revision"], manifest["seed"]) != (upstream.DATASET, upstream.REVISION, SEED):
        raise ValueError("Unexpected FlowGen source, revision, or seed")
    exclusions, pilot = existing_studies()
    samples = manifest["samples"]
    counts = Counter((s["split"], s["renderer"], s["difficulty"]) for s in samples)
    if counts != {g: PER_GROUP for g in GROUPS}:
        raise ValueError(f"Unbalanced arrow study sample: {counts}")

    def verify_row(row):
        stem = row["source_stem"]
        renderer = row["renderer"]
        folder = f"test/{renderer}/graph_{row['difficulty']}"
        if stem != row["id"] or not re.fullmatch(rf"{folder}/{renderer}_\d+", stem):
            raise ValueError(f"Invalid test split stem: {stem}")
        for key, suffix in (("image", ".png"), ("triples", ".txt"), ("source", SOURCE_SUFFIX[renderer])):
            if row[key] != stem + suffix:
                raise ValueError(f"Invalid upstream {key} path for {stem}")
            blob = verify_file(row, key, download)
            if key == "triples" and upstream.graph_signature(blob) != row["graph_sha256"]:
                raise ValueError(f"Reference fingerprint mismatch: {stem}")
        return read_triples(upstream.CACHE / row["triples"])

    sources = {s["id"]: s for s in manifest["pilot_sources"]}
    if len(manifest["pilot_sources"]) != 12 or set(sources) != {s["id"] for s in pilot}:
        raise ValueError("Pilot sources differ from notebook 03's twelve diagrams")
    with ThreadPoolExecutor(max_workers=8) as pool:
        for row, triples in zip(samples, pool.map(verify_row, samples)):
            if not exclusions.add(row, triples):
                raise ValueError(f"Previously used image, ID or isomorphic directed graph: {row['id']}")
        for row in pilot:
            if sources[row["id"]]["source"] != row["id"] + SOURCE_SUFFIX[row["renderer"]]:
                raise ValueError(f"Unexpected pilot renderer source: {row['id']}")
        list(pool.map(lambda row: verify_file(row, "source", download), sources.values()))
    print("Verified 60 fresh images with references and renderer sources, plus 12 pilot sources. No directed graph overlaps with the prior 488 diagrams.")


def verify_file(row, key, download):
    name, expected = row[key], row[key + "_sha256"]
    blob = upstream.get_file(name, expected) if download else (upstream.CACHE / name).read_bytes()
    if upstream.checksum(blob) != expected:
        raise ValueError(f"Checksum mismatch: {name}")
    return blob


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--reselect", action="store_true", help="rebuild manifest from the pinned test directories")
    actions.add_argument("--verify", action="store_true", help="check the cached data offline")
    args = parser.parse_args()
    if args.reselect:
        manifest = select()
        verify(manifest, download=False)
        upstream.atomic_write(MANIFEST, (json.dumps(manifest, indent=2) + "\n").encode())
    else:
        verify(json.loads(MANIFEST.read_text()), download=not args.verify)
