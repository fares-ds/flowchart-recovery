"""Fetch or verify the balanced, pinned FlowGen study sample."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import random
import re
import tempfile
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


HERE = Path(__file__).resolve().parent
CACHE = HERE / "cache"
MANIFEST = HERE / "manifest.json"
TEACHING = HERE.parent / "flowgen-dev"
DATASET = "https://huggingface.co/datasets/Anonymous112233/FlowGen"
REVISION = "61803d14034df2dc26e6c70b1f89606f33cc0e9c"
SEED = 20261206
PER_GROUP = 20
RENDERERS = ("diagrams", "graphviz", "mermaid", "plantuml")
LEVELS = ("easy", "medium", "hard")


def request(url):
    for attempt in range(6):
        try:
            with urlopen(Request(url, headers={"User-Agent": "flowchart-recovery/1"}), timeout=60) as response:
                return response.read(), response.headers.get("Link", "")
        except (HTTPError, URLError, TimeoutError, ConnectionError) as exc:
            retry_after = 0
            if isinstance(exc, HTTPError):
                if exc.code not in (408, 429, 500, 502, 503, 504):
                    raise
                retry_after = int(exc.headers.get("Retry-After", 0) or 0)
            if attempt == 5:
                raise
            time.sleep(max(2 ** attempt, retry_after))


def atomic_write(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        temp.write(content)
    Path(temp.name).replace(path)


def checksum(data):
    return hashlib.sha256(data).hexdigest()


def graph_signature(text):
    # Equality of labeled graphs is independent of reference line order and spacing.
    lines = {" ".join(line.casefold().split()) for line in text.decode("utf-8-sig").splitlines() if line.strip()}
    return checksum("\n".join(sorted(lines)).encode())


def reference_fingerprints():
    teaching = json.loads((TEACHING / "manifest.json").read_text())["samples"]
    images = {r["image_sha256"] for r in teaching}
    graphs = {graph_signature((TEACHING / r["triples"]).read_bytes()) for r in teaching}
    return images, graphs, {r["source_stem"] for r in teaching}


def get_file(name, expected=None, git_oid=None):
    path = CACHE / name
    def valid(blob):
        if expected:
            return checksum(blob) == expected
        return hashlib.sha1(f"blob {len(blob)}\0".encode() + blob).hexdigest() == git_oid

    if path.is_file():
        blob = path.read_bytes()
        if valid(blob):
            return blob
    blob, _ = request(f"{DATASET}/resolve/{REVISION}/{name}")
    if not valid(blob):
        raise ValueError(f"Downloaded bytes do not match the pinned revision for {name}")
    atomic_write(path, blob)
    return blob


def group_candidates(group):
    split, renderer, level = group
    folder = f"train/{renderer}/{level}" if split == "exploration" else f"test/{renderer}/graph_{level}"
    url = f"https://huggingface.co/api/datasets/Anonymous112233/FlowGen/tree/{REVISION}/{folder}?limit=1000"
    files = {}
    while url:
        raw, links = request(url)
        files.update((item["path"], item) for item in json.loads(raw) if item["type"] == "file")
        next_link = re.search(r'<([^>]+)>;\s*rel="next"', links)
        url = next_link.group(1) if next_link else None
    stems = sorted(name[:-4] for name in files if name.endswith(".png") and name[:-4] + ".txt" in files)
    expected_count = 960 if split == "exploration" else 360
    if len(stems) != expected_count:
        raise ValueError(f"{folder}: expected {expected_count} complete image/reference pairs, found {len(stems)}")
    random.Random(f"{SEED}:{folder}").shuffle(stems)
    return [(stem, files[stem + ".png"], files[stem + ".txt"]) for stem in stems]


def fetch_candidate(candidate, group):
    stem, png_meta, txt_meta = candidate
    split, renderer, level = group
    image = get_file(stem + ".png", png_meta.get("lfs", {}).get("oid"), png_meta["oid"])
    triples = get_file(stem + ".txt", txt_meta.get("lfs", {}).get("oid"), txt_meta["oid"])
    return {
        "id": stem, "split": split, "renderer": renderer, "difficulty": level,
        "source_stem": stem, "image": stem + ".png", "triples": stem + ".txt",
        "image_sha256": checksum(image), "triples_sha256": checksum(triples),
        "graph_sha256": graph_signature(triples),
    }


def groups():
    return [(s, r, d) for s in ("exploration", "heldout") for r in RENDERERS for d in LEVELS]


def select():
    images, graphs, used = reference_fingerprints()
    samples = []
    with ThreadPoolExecutor(max_workers=10) as pool:
        candidates = pool.map(group_candidates, groups())
        for group, ranked in zip(groups(), candidates):
            available = iter(candidate for candidate in ranked if candidate[0] not in used)
            chosen = []
            while len(chosen) < PER_GROUP:
                batch = [next(available) for _ in range(PER_GROUP - len(chosen))]
                futures = [pool.submit(fetch_candidate, item, group) for item in batch]
                for future in futures:
                    row = future.result()
                    if row["image_sha256"] in images or row["graph_sha256"] in graphs:
                        continue
                    images.add(row["image_sha256"])
                    graphs.add(row["graph_sha256"])
                    chosen.append(row)
            samples.extend(chosen)
            print(f"{' / '.join(group)}: {len(chosen)} verified", flush=True)
    return {"dataset_url": DATASET, "revision": REVISION, "seed": SEED, "samples": samples}


def verify(manifest, download):
    if (manifest["revision"], manifest["dataset_url"], manifest["seed"]) != (REVISION, DATASET, SEED):
        raise ValueError("Unexpected dataset revision, URL or sampling seed")
    images, graphs, used = reference_fingerprints()
    counts = Counter()
    def verify_files(row):
        for key in ("image", "triples"):
            name, expected = row[key], row[key + "_sha256"]
            blob = get_file(name, expected) if download else (CACHE / name).read_bytes()
            if checksum(blob) != expected or (key == "triples" and graph_signature(blob) != row["graph_sha256"]):
                raise ValueError(f"Checksum mismatch for {name}")

    for row in manifest["samples"]:
        group = (row["split"], row["renderer"], row["difficulty"])
        split, renderer, level = group
        folder = f"train/{renderer}/{level}" if split == "exploration" else f"test/{renderer}/graph_{level}"
        stem = row["source_stem"]
        if (row["id"] != stem or not re.fullmatch(rf"{folder}/{renderer}_\d+", stem)
                or row["image"] != stem + ".png" or row["triples"] != stem + ".txt"):
            raise ValueError(f"Unexpected upstream path: {stem}")
        if stem in used or row["image_sha256"] in images or row["graph_sha256"] in graphs:
            raise ValueError(f"Duplicate image, graph, or ID: {stem}")
        counts[group] += 1
        used.add(stem)
        images.add(row["image_sha256"])
        graphs.add(row["graph_sha256"])
    if counts != {g: PER_GROUP for g in groups()}:
        raise ValueError(f"Unexpected stratum counts: {counts}")
    with ThreadPoolExecutor(max_workers=10) as pool:
        list(pool.map(verify_files, manifest["samples"]))
    print(f"Verified {sum(counts.values())} unique images and reference graphs across {len(counts)} strata.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--verify", action="store_true", help="verify the cached sample offline")
    actions.add_argument("--reselect", action="store_true", help="reproduce the manifest from the pinned upstream file listing")
    args = parser.parse_args()
    if args.reselect:
        result = select()
        verify(result, download=False)
        atomic_write(MANIFEST, (json.dumps(result, indent=2) + "\n").encode())
    else:
        verify(json.loads(MANIFEST.read_text()), download=not args.verify)
